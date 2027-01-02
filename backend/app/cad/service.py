"""Инженерният режим върху папката на задачата (крайните точки са в main.py):

job/photos/top.jpg, front.jpg, back.jpg, right.jpg, left.jpg, bottom.jpg  - снимките (както при сканиране); нужна е
                      само отгоре, другите са по желание (колкото повече, толкова по-сигурно)
job/cad/shots.json  - очертанията на детайла на всяка снимка в пиксели (изрязването се прави веднъж на снимка)
job/cad/draft.json  - текущото описание (от него са картинките към въпросите и наложените очертания)
job/cad/out/        - последният построен детайл: part.step, part.py, part.stl, part.glb, чертежът (drawing.*) и
                      проверката му по снимките (check.json, check-<снимка>.jpg)

Редът: read (без мерки) -> общите размери, всеки с линия върху снимка -> assemble (с тях) -> "Какво виждам" ->
мерките, по една, с линия върху снимката -> build. Всичко става веднага (секунди), не в опашката на сканиранията.

Цилиндър (третият вариант в приложението, cylinder.py): снимките top (изправен), bottom (обърнат) и front (легнал,
профилът); job/cad/mode съдържа "cylinder" от първото четене (за имената на снимките в съобщенията)."""

import json
import logging
import math
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
from shapely.geometry import Point, Polygon

from . import assemble as AS
from . import circle
from . import cylinder as C
from . import design as D
from . import fit
from . import levels as LV
from . import sculpt as SC
from . import strap as ST
from . import photos as P
from . import rank
from . import render as R
from . import turn as TN
from . import upright as UP

VIEWS = P.NAMES + tuple(P.LEGACY)  # имената на снимките (и от първия вариант: side, end)
FILES = {"part.step": "model/step", "part.py": "text/x-python; charset=utf-8", "part.stl": "model/stl",
         "part.glb": "model/gltf-binary", "drawing.pdf": "application/pdf", "drawing.dxf": "image/vnd.dxf",
         "drawing.png": "image/png", "cut.dxf": "image/vnd.dxf"}  # fmt: skip
_session = None
_session_lock = threading.Lock()
_busy = threading.BoundedSemaphore(2)  # най-много две четения на снимки наведнъж (процесорът е общ със сканиранията)
# Строенето на детайла (build.py) е в отделен процес с ограничено време, най-много две наведнъж: описанието идва от
# приложението и сървърът не бива да спира или да се претовари заради него.
_builds = threading.BoundedSemaphore(2)
_checks = threading.BoundedSemaphore(1)  # проверката по снимките не бива да бави строенето
BUILD_TIMEOUT_S = 180
BUILD_WAIT_S = 90
_job_locks: dict[str, threading.Lock] = {}


log = logging.getLogger("uvicorn.error")


def lock(job: Path, what: str = "") -> threading.Lock:
    with _session_lock:
        return _job_locks.setdefault(job.name + what, threading.Lock())


def session():
    """IS-Net на сканирането, с нишките на инженерния режим (VI.THREADS), а не с дела за няколко модела наведнъж."""
    global _session
    with _session_lock:
        if _session is None:
            from .. import segment as S
            from . import vision as VI

            _session = S.session(threads=VI.THREADS)
        return _session


def photo_path(job: Path, name: str) -> Path | None:
    names = [name] + [old for old, new in P.LEGACY.items() if new == name]
    for n in names:
        for ext in ("jpg", "jpeg"):
            p = job / "photos" / f"{n}.{ext}"
            if p.exists():
                return p
    return None


def present(job: Path) -> list[str]:
    return [n for n in P.NAMES if photo_path(job, n)]


def is_cylinder(job: Path) -> bool:
    mode = job / "cad" / "mode"
    return mode.exists() and mode.read_text(encoding="utf-8").strip() == "cylinder"


def set_mode(job: Path, cylinder: bool) -> None:
    (job / "cad").mkdir(parents=True, exist_ok=True)
    mode = job / "cad" / "mode"
    if cylinder:
        mode.write_text("cylinder", encoding="utf-8")
    elif mode.exists():
        mode.unlink()


def title(job: Path, name: str) -> str:
    """Как се казва снимката в приложението ("отгоре", "отстрани")."""
    return C.TITLE.get(name, P.TITLE[name]) if is_cylinder(job) else P.TITLE[name]


KEPT = 10  # толкова от последните изоставени детайли на собственика се пазят за проверка


def kept_root() -> Path:
    from .. import jobs

    return jobs.DATA.parent / "cad-kept"  # извън DATA: не е задача (jobs.count, почистването)


def keep_abandoned(job: Path) -> bool:
    """Незавършен детайл на собственика, изоставен в приложението (то трие задачата): снимките и прочетеното от тях
    (cad/*.json) се пазят, последните KEPT, за да може да се види какво не е разчетено, вместо да се гадае.
    Моделите и останалото не се пазят."""
    if not present(job):
        return False
    root = kept_root()
    dest = root / job.name
    try:
        shutil.rmtree(dest, ignore_errors=True)
        (dest / "cad").mkdir(parents=True)
        for f in sorted((job / "photos").glob("*.jp*g")):
            shutil.copy2(f, dest / f.name)
        for f in sorted((job / "cad").glob("*.json")):
            shutil.copy2(f, dest / "cad" / f.name)
        write_json(dest / "kept.json", {"time": time.time(), "photos": present(job)})
        old = sorted((d for d in root.iterdir() if d.is_dir()), key=lambda d: d.stat().st_mtime, reverse=True)
        for d in old[KEPT:]:
            shutil.rmtree(d, ignore_errors=True)
        return True
    except OSError as e:
        log.warning("keeping abandoned %s: %s", job.name, e)
        return False


def kept_list() -> list[dict]:
    root = kept_root()
    if not root.exists():
        return []
    out = []
    for d in sorted(root.iterdir(), key=lambda d: d.stat().st_mtime, reverse=True):
        info = d / "kept.json"
        if d.is_dir() and info.exists():
            out.append({"id": d.name} | json.loads(info.read_text(encoding="utf-8")))
    return out


def kept_zip(job_id: str) -> bytes | None:
    """Пазените снимки и прочетеното от тях като zip (без компресия: JPEG не се свива)."""
    import io
    import zipfile

    d = kept_root() / job_id
    if not (d / "kept.json").exists():
        return None
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for f in sorted(d.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(d).as_posix())
    return buf.getvalue()


def write_json(path: Path, data) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def response(job: Path, d: dict, warnings: list[str] | None = None) -> dict:
    """Това, което приложението показва: описанието, разпознатото, въпросите и кои снимки има."""
    out = job / "cad"
    out.mkdir(exist_ok=True)
    write_json(out / "draft.json", d)
    stamp = str(int(time.time() * 1000))
    return {"design": d, "items": D.describe(d), "questions": rank.questions(d), "notes": d.get("notes", []),
            "warnings": warnings or [], "views": present(job), "stamp": stamp}  # fmt: skip


def shots(job: Path) -> dict:
    """Очертанията на детайла на всички снимки (в пиксели), прочетени веднъж на снимка."""
    if not photo_path(job, "top"):
        raise D.DesignError("Липсва снимката отгоре.")
    out = job / "cad"
    out.mkdir(exist_ok=True)
    cache = out / "shots.json"
    with lock(job):
        from . import vision as VI

        stored = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
        result, todo = {}, []
        for name in present(job):
            path = photo_path(job, name)
            key = [path.name, path.stat().st_mtime, path.stat().st_size]
            if name in stored and stored[name].get("key") == key:
                result[name] = stored[name]
            else:
                todo.append((name, path, key))
        if todo:
            with _busy:
                sess = session()
                for name, path, key in todo:
                    try:
                        result[name] = VI.segment(sess, path) | {"key": key}
                    except ValueError as e:
                        if str(e) == "cut":
                            raise D.DesignError(f"На снимката {title(job, name)} предметът не се събира целият в "
                                                "кадъра: снимайте я отново от по-високо.") from e  # fmt: skip
                        raise D.DesignError(f"На снимката {title(job, name)} не се вижда целият предмет: снимайте я "
                                            "отново, предметът в средата, на контрастна повърхност.") from e  # fmt: skip
        fresh = not is_cylinder(job) and any(q.get("strap_v") != ST.VERSION for q in result.values())
        if fresh:  # каишка или кабел в очертанието: без тях, а всичко по него се чете наново
            for name, q in ST.cleaned(result).items():
                result[name] = {k: v for k, v in result[name].items() if k not in ("profiles", "details_v", "rounds_v")} | q
            result = {name: q | {"strap_v": ST.VERSION} for name, q in result.items()}
        old = [n for n in result if result[n].get("profiles") != VI.PROFILES]  # от по-стара версия: без изрязване
        for name in old:
            im, outer = VI.load(photo_path(job, name)), np.asarray(result[name]["outer"])
            result[name] |= {"lines": VI.line_profiles(im, outer), "looks": VI.looks(im, outer),
                             "profiles": VI.PROFILES}  # fmt: skip
        plain = [n for n in result if result[n].get("details_v") != VI.DETAILS_V]  # без детайлите по стената
        if plain:
            with _busy:
                for name in plain:
                    result[name] |= VI.find_details(VI.load(photo_path(job, name)), np.asarray(result[name]["outer"]))
        rough = [n for n in result if result[n].get("rounds_v") != VI.ROUNDS_V]  # без кръговете по стената
        for name in rough:
            result[name] |= VI.find_rounds(VI.load(photo_path(job, name)), np.asarray(result[name]["outer"]))
        if todo or fresh or old or plain or rough:
            write_json(cache, result)
        return result


CUT_ERRORS = {
    "cut": "Така очертанието стига до ръба на снимката: докоснете самия детайл, не повърхността или ръката.",
    "no sam": "Поправката с докосване още не е налична на сървъра: снимайте тази страна отново.",
    "no object": "Там не се вижда детайл: докоснете върху самия детайл.",
}


def retrace(job: Path, name: str, points: list[list[float]]) -> None:
    """Очертанието на снимката `name` наново, по точките, които потребителят е докоснал върху детайла (x, y от 0 до
    1; с трето число 0 - "това не е детайлът"), когато автоматичното е грешно (ръка, телефон, сянка). Без точки:
    отново автоматичното. Важи, докато снимката не се смени."""
    from . import vision as VI

    name = P.LEGACY.get(name, name)
    path = photo_path(job, name) if name in P.NAMES else None
    if not path:
        raise D.DesignError("Няма такава снимка.")
    shots(job)  # останалите снимки (и кешът) са готови
    try:
        with _busy:
            got = VI.segment(session(), path, points or None)
    except ValueError as e:
        raise D.DesignError(CUT_ERRORS.get(str(e), CUT_ERRORS["no object"])) from e
    key = [path.name, path.stat().st_mtime, path.stat().st_size]
    cache = job / "cad" / "shots.json"
    with lock(job):
        stored = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
        stored[name] = got | {"key": key, **({"points": points} if points else {})}
        write_json(cache, stored)


OUTLINE_SIDE = 1400  # дългата страна на снимката с очертанието за проверка в приложението


def outline_jpg(job: Path, name: str) -> bytes:
    """Снимката (цялата, не завъртяна) с очертанието, което е изрязано от нея: за проверка в приложението, където
    докосване върху нея (дял от ширината и височината) е точка за retrace."""
    import io

    from PIL import ImageDraw

    from .vision import load

    name = P.LEGACY.get(name, name)
    path = photo_path(job, name) if name in P.NAMES else None
    if not path:
        raise D.DesignError("Няма такава снимка.")
    sh = shots(job)
    if name not in sh:
        raise D.DesignError("Снимката още не е прочетена.")
    im = load(path)
    k = OUTLINE_SIDE / max(im.size)
    im = im.resize((round(im.size[0] * k), round(im.size[1] * k)))
    d = ImageDraw.Draw(im)
    w = max(3, round(im.size[0] / 300))
    for poly in [sh[name]["outer"]] + sh[name]["holes"]:
        xy = [(x * k, y * k) for x, y in poly]
        d.line(xy + [xy[0]], fill=(20, 20, 20), width=w + 4, joint="curve")  # тъмна подложка: видимо и на светло
        d.line(xy + [xy[0]], fill=R.ACCENT, width=w, joint="curve")
    for p in sh[name].get("points", []):
        x, y, r = p[0] * im.size[0], p[1] * im.size[1], 3 * w
        ok = len(p) < 3 or p[2]
        d.ellipse((x - r, y - r, x + r, y + r), fill=(40, 200, 90) if ok else (230, 50, 50), outline="white",
                  width=max(2, w // 2))  # fmt: skip
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=85)
    return buf.getvalue()


FLAT_RATIO = 0.2  # дебелина под толкова от по-малката страна отгоре: плосък детайл (кука, пластина, шайба)


def read(job: Path, L: float | None = None, W: float | None = None, H: float | None = None,
         flips: dict | None = None, flat: bool = False, cylinder: bool = False) -> dict:  # fmt: skip
    """Чете снимките. Без мерки: кои общи размери да се измерят и на коя снимка (overall). С мерки (първият
    вариант на приложението): направо описанието, като assemble. flat: плосък детайл (третият размер е дебелина).
    cylinder: цилиндър от три снимки (cylinder.py): диаметърът и височината."""
    set_mode(job, cylinder)
    if cylinder:
        sh = shots(job)
        lay = C.layout(sh)
        write_json(job / "cad" / "plan.json", lay)
        return {"photos": present(job), "overall": guesses(sh, lay, C.overall(lay)), "warnings": lay["warnings"],
                "round": lay["round"], "stamp": str(int(time.time() * 1000))}  # fmt: skip
    if L and W and H:
        return assemble(job, {"L": L, "W": W, "H": H}, flips, flat)
    sh = shots(job)
    lay = P.layout(sh) | {"flat": bool(flat)}
    write_json(job / "cad" / "plan.json", lay)
    if not flat:
        warm_levels(job, sh)
    return {"photos": present(job), "overall": guesses(sh, lay, P.overall(lay, flat)), "warnings": lay["warnings"],
            "round": lay["round"], "stamp": str(int(time.time() * 1000))}  # fmt: skip


RATIO_ASK = 1.2  # мярка, различна от снимката с повече от толкова: приложението пита "сигурни ли сте?"


def photo_ratio(shot: dict, o: dict) -> float:
    """Колко пъти размерът напряко (ev) на снимката е по-голям от този по eu."""
    f = P.Frame(shot)
    return f.ext(np.asarray(o["ev"], float)) / max(f.ext(np.asarray(o["eu"], float)), 1e-9)


def guesses(sh: dict, lay: dict, overall: list[dict]) -> list[dict]:
    """Към всеки общ размер, който се вижда на една снимка с вече измерен: колко е по снимката спрямо него
    ("guess": {"of": размерът, "k": множителят}). Приложението го показва ("по снимката: около 24 мм") и пита, ако
    въведеното се разминава: ширина 54 вместо 24 на ключ (дължината, измерена втори път) правеше квадратна плоча."""
    out = []
    for q in overall:
        q = dict(q)
        o = lay["orient"].get(q.get("photo") or "")
        try:
            if o is not None and q["photo"] in sh:
                r = photo_ratio(sh[q["photo"]], o)
                if lay.get("cylinder") and q["id"] == "H":  # отстрани: височината по оста, диаметърът напряко
                    q["guess"] = {"of": "D", "k": round(1 / r, 4)}
                elif q["id"] == "W":
                    q["guess"] = {"of": "L", "k": round(r, 4)}
                elif q["id"] == "H" and q.get("known"):
                    q["guess"] = {"of": q["known"], "k": round(r, 4)}
        except (ValueError, ZeroDivisionError, KeyError):
            pass
        out.append(q)
    return out


def check_sizes(sh: dict, lay: dict, L: float, W: float) -> None:
    """Дължината и ширината трябва да пасват на снимката отгоре: иначе тя не се ползва и детайлът става
    правоъгълник (ключ 54 x 24 мм, въведен като 54 x 54, излезе квадратна плоча). Тогава грешката е в мярката:
    DesignError с това, което показва снимката, вместо модел, който не прилича на предмета."""
    o = lay["orient"].get("top")
    if o is None or "top" not in sh or lay.get("round", {}).get("top"):
        return
    r = photo_ratio(sh["top"], o)
    if abs(math.log((W / L) / max(r, 1e-9))) > math.log(P.RATIO_DROP):
        raise D.DesignError(f"Ширината {D.mm(W)} мм не пасва на снимката отгоре: при дължина {D.mm(L)} мм по нея "
                            f"ширината е около {D.mm(round(L * r))} мм. Проверете двете мерки (Назад).")  # fmt: skip


TURNS = "turns.json"  # снимките, обърнати не както казва приложението: {изглед: [по u, по v]}


def read_photos(job: Path, sh: dict, size: tuple, flips: dict, flat: bool) -> tuple[dict, dict, list[str], dict | None]:
    """(подреждането на снимките, изгледите, предупрежденията, картите на височините). Снимка отстрани, обърната не както
    казва приложението, се познава по останалите (upright.py) и се помни за детайла; обръщането на ръка е след това."""

    def look(by: dict) -> tuple:
        lay = layout(job, sh, size, by)
        check_sizes(sh, lay, *size[:2])
        return lay, *P.views_mm(sh, lay, *size), {} if flat else level_maps(job, sh, lay, *size)

    (job / "cad" / TURNS).unlink(missing_ok=True)
    got = look({})
    lay, views, _, maps = got
    turned = {}
    if maps:
        try:
            note = {}
            turned = UP.turns(maps, views, lay, note)
            if UP.unsure(turned, maps, views, note):
                turned = UP.settled(spare_maps(job, sh, lay, maps, size) | maps, views, note)
        except Exception:  # noqa: BLE001 - без проверката снимките са обърнати, както казва приложението
            log.exception("не личи как са обърнати снимките")
    if turned:
        log.info("обърнати снимки: %s", turned)
        (job / "cad" / TURNS).write_text(json.dumps(turned), encoding="utf-8")
    return look(flips) if turned or any(map(any, flips.values())) else got


def assemble(job: Path, values: dict, flips: dict | None = None, flat: bool = False, cylinder: bool = False) -> dict:
    """Описанието от снимките и измерените общи размери (L, W, H или D за кръглото сечение). flat: плосък детайл
    (избран в приложението или тънък спрямо размерите отгоре): само очертанието отгоре с една дебелина, а ръбовете
    отгоре и отдолу може да са заоблени. Снимките отстрани на такъв детайл са в ръка и само развалят формата.
    cylinder: цилиндър от три снимки (D и H: cylinder.assemble)."""
    if cylinder:
        set_mode(job, True)
        try:
            C.resolve(values)
        except ValueError as e:
            raise D.DesignError("Въведете диаметъра и височината в милиметри.") from e
        d, warnings = C.assemble(shots(job), values, sanitize_flips(flips))
        return response(job, d, warnings)
    sh = shots(job)
    try:
        L, W, H = P.resolve(P.layout(sh), {k: v for k, v in values.items() if v})
    except ValueError as e:
        raise D.DesignError("Въведете общите размери в милиметри.") from e
    flips = sanitize_flips(flips)
    chosen = bool(flat)
    flat = chosen or H <= FLAT_RATIO * min(L, W)
    lay, views, warnings, maps = read_photos(job, sh, (L, W, H), flips, flat)
    if flat:
        sides = [P.TITLE[n] for n in ("front", "back", "right", "left")]  # предупрежденията за тях не важат
        warnings = [w for w in warnings if not any(t in w for t in sides)]
        lay = lay | {"warnings": [w for w in lay["warnings"] if not any(t in w for t in sides)]}
    for name in ("cameras.json", SC.FILE):
        (job / "cad" / name).unlink(missing_ok=True)
    if maps:
        views = LV.better_views(views, maps)
        maps = LV.reframed(maps, views)
    d = AS.assemble(views, L, W, H, flat=flat)
    if maps and d["kind"] == "block":
        keep_seen(job, sh, lay, maps, views, (L, W, H))  # преди нивата: те понякога обръщат снимка, за да пасне джоб
        d = with_levels(job, d, maps, views)
    elif maps is None:
        d["notes"].append(NO_LEVELS)
    xs = [D.coord(d, lid) for lid, spec in d["levels"].items() if spec["axis"] == "x"] + LV.edges(maps or {})
    for x, x_bottom in seams(job, sh, lay, L, W, H):
        if all(abs(x - lx) > 0.04 * L for lx in xs):  # не е ръбът на стъпало
            d = D.add_split(d, x, x_bottom)
    if flat and not chosen and d["kind"] == "block" and any(n in sh for n in ("front", "back", "right", "left")):
        try:
            found = bump(job, sh, lay, L, W, H)
        except Exception:  # noqa: BLE001 - издатината е допълнение: без нея, ако нещо в снимките не се чете
            log.exception("издатината не се прочете")
            found = None
        if found:
            AS.add_boss(d, found, max(L, W))
    add_details(d, sh, lay, L, W, H, flat, maps)
    if (scale := AS.port_check(d)) is not None:
        warnings = [*warnings, scale]
    rb = fit.round_body(views["top"]["outer"], L, W, H) if flat and d["kind"] == "block" and "top" in views else None
    if rb:  # "плосък" детайл, дебел колкото широк (химикалка): кръгъл, а не плоча с очертанието отгоре
        d = D.add_round(d, rb)
        d["notes"].append("Детайлът е дебел колкото широк, затова е взет като кръгъл (сечението е кръг). Ако е "
                          "ъглест, махнете „Кръгло тяло“ или го снимайте и отстрани.")  # fmt: skip
    elif flat and d["kind"] == "block":
        d = D.add_feature(d, {"t": "fillet", "edges": "flat"})
        f = d["features"][-1]
        dim = d["dims"][f["r"]]
        dim["name"] = "Радиус на заоблените ръбове"
        dim["ask"] = "Радиус на заоблянето по дебелината (ръбовете отгоре и отдолу)"
        dim["hint"] = "Ако ръбовете са остри, въведете 0. Най-много половината от дебелината."
    elif d["kind"] == "block" and "end" not in views and not d["views"]["end"].get("round"):
        r = side_rounding(job, sh, lay, L, W, H)
        if r:
            rid = D.add_dim(d, "r", r, "Радиус на заоблените страни", "Радиус на заоблените дълги ръбове",
                            "Оценен по светлината на снимката; без снимка отстрани не се вижда точно.", "radius",
                            optional=True, show={"view": "end", "radius": True})  # fmt: skip
            d["views"]["end"] = {"pts": [["y0", "z0", rid], ["yW", "z0", rid], ["yW", "zH", rid], ["y0", "zH", rid]]}
            d["notes"].append("Заоблените страни са оценени по светлината на снимката: за точност снимайте и края.")
    circle.circles(d)
    d["flips"] = flips
    d["flat"] = flat
    return response(job, d, lay["warnings"] + warnings)


_warming: set[str] = set()


def warm_levels(job: Path, sh: dict) -> None:
    """Дълбочината (около 10 секунди на снимка) се смята, докато човекът мери: после описанието излиза веднага."""
    if not LEVELS or not LV.available() or job.name in _warming:
        return

    def run() -> None:
        try:
            LV.warm(job, sh, {n: photo_path(job, n) for n in sh})
        except Exception:  # noqa: BLE001 - само предварително: assemble ще я сметне сам
            log.exception("дълбочината не се сметна предварително")
        finally:
            _warming.discard(job.name)

    _warming.add(job.name)
    threading.Thread(target=run, name="cad-warm", daemon=True).start()


NO_LEVELS = ("Стъпалата, джобовете и издатините не се прочетоха от снимките (сървърът е зает). Върнете се назад и опитайте "
             "пак след минута; иначе детайлът е само по очертанията си.")  # fmt: skip


def spare_maps(job: Path, sh: dict, lay: dict, maps: dict, size: tuple) -> dict:
    """Картите и на снимките, чиито пропорции не стигат за джобове и стъпала, но показват повърхността."""
    rest = {n: q for n, q in sh.items() if n not in maps}
    return level_maps(job, rest, lay, *size, loose=SC.LOOSE) or {} if rest else {}


def keep_seen(job: Path, sh: dict, lay: dict, maps: dict, views: dict, size: tuple) -> None:
    """Картите за извитата повърхност (sculpt.py)."""
    if not SCULPT:
        return
    try:
        SC.save(job / "cad" / SC.FILE, spare_maps(job, sh, lay, maps, size) | maps, views, size)
    except Exception:  # noqa: BLE001 - без нея остава построеното от описанието
        log.exception("картите за извитата повърхност не се запазиха")


def level_maps(job: Path, sh: dict, lay: dict, L: float, W: float, H: float, loose: float = 0.0) -> dict | None:
    """Картите на височините от снимките (levels.py); празно без модела за дълбочина, None при грешка."""
    if not LEVELS or not LV.available():
        return {}
    try:
        return LV.read(job, sh, lay, {n: photo_path(job, n) for n in sh}, L, W, H, loose)
    except Exception:  # noqa: BLE001 - без нивата детайлът е по очертанията, както преди
        log.exception("нивата не се прочетоха")
        return None


NOT_TRUSTED = ("Стъпалата, джобовете и издатините от снимките не се построиха добре, затова детайлът е само по очертанията "
               "си. Добавете ги ръчно или снимайте отново.")  # fmt: skip
TRUST_WAIT_S = 20


def trusted(job: Path, new: dict, plain: dict, views: dict, read: LV.Model) -> bool:
    """Дали построеният с нивата детайл прилича на снимките (trust.py, в отделен процес). Ако проверката не стане, важи
    прочетеното, както без нея. read: формата, прочетена от картите."""
    req = job / "cad" / "trust.json"
    outers = {v: np.asarray(q["outer"], float).tolist() for v, q in views.items() if v in ("top", "side", "end")}
    own = {v: read.shadow(a).astype(int).tolist() for v, a in (("top", "z"), ("side", "y"), ("end", "x"))}
    task = {"new": new, "plain": plain, "outers": outers, "share": float(read.occ.mean()), "own": own}
    req.write_text(json.dumps(task, ensure_ascii=False), encoding="utf-8")
    if not _builds.acquire(timeout=TRUST_WAIT_S):
        return True
    try:
        from .. import jobs as J

        r = subprocess.run([sys.executable, "-m", "app.cad.trust", str(req)], cwd=Path(__file__).parents[2], capture_output=True,
                           text=True, errors="replace", timeout=BUILD_TIMEOUT_S, **J.low_priority(True))  # fmt: skip
        said = json.loads(r.stdout.strip().splitlines()[-1])
        log.warning("проверка на нивата: %s", said)
        return bool(said["keep"])
    except Exception:  # noqa: BLE001
        log.exception("нивата не се провериха")
        return True
    finally:
        _builds.release()
        req.unlink(missing_ok=True)


def with_levels(job: Path, d: dict, maps: dict, views: dict) -> dict:
    """Описанието с джобовете, стъпалата и издатините от картите, ако с тях още може да се построи."""
    import copy

    plain, reader, got = copy.deepcopy(d), None, None
    try:
        if (part := TN.find(views, maps, *(D.value(d, k) for k in ("L", "W", "H")))) is not None:
            first = LV.Reader(copy.deepcopy(d), copy.deepcopy(maps), copy.deepcopy(views))
            read = first.run()
            if (part := TN.needed(part, first.model)) is None:  # и без завъртане кръглото вече е кръгло
                reader, got = first, read
            else:
                TN.add(d, part)
                TN.add(plain, part)
    except Exception:  # noqa: BLE001 - без него тялото е по очертанията, както досега
        log.exception("кръглото тяло не се прочете")
    try:
        if reader is None:
            reader = LV.Reader(d, maps, views)
            got = reader.run()
        maps |= reader.false | reader.maps  # вече се знае как са обърнати снимките
        D.check(got)
        if not trusted(job, got, plain, views, reader.model):
            plain["notes"].append(NOT_TRUSTED)
            return plain
        (job / "cad" / "cameras.json").write_text(json.dumps(LV.cameras(reader.maps)), encoding="utf-8")
        return got
    except Exception:  # noqa: BLE001
        log.exception("нивата не влязоха в описанието")
        return plain


LEVELS = True  # стъпалата, джобовете и издатините от картата на височините (levels.py)

DETAIL_VIEW = {"top": "top", "bottom": "top", "front": "side", "back": "side", "right": "end", "left": "end"}


def add_details(d: dict, sh: dict, lay: dict, L: float, W: float, H: float, flat: bool, maps: dict | None = None) -> None:
    """Детайлите по стените от снимките (екранът, портовете, бутонът - vision.find_details) като глухи елементи от
    стената си: в мм на изгледа (по снимката), без тези на мястото на вече намерен елемент. Плосък детайл - само
    отгоре и отдолу (снимките отстрани са в ръка)."""
    if d["kind"] != "block":
        return
    for name, view in DETAIL_VIEW.items():
        if name not in sh or name not in lay["orient"] or (flat and view != "top"):
            continue
        o = lay["orient"][name]
        if o["view"] != view or not sh[name].get("details"):
            continue
        U, V = P.view_sizes(view, L, W, H)
        A = np.asarray(P.placement(sh[name], o, U, V)["A"], float)
        inv = np.linalg.inv(A[:, :2])
        axis, m = {"top": "z", "side": "y", "end": "x"}[view], (maps or {}).get(name)
        for found in sh[name]["details"]:
            mm = (np.asarray(found["pts"], float) - A[:, 2]) @ inv.T
            poly = Polygon(mm).buffer(0)
            if poly.is_empty or poly.geom_type != "Polygon" or taken(d, axis, poly):
                continue
            if m is not None and any(taken(d, axis, LV.at_height(m, found["pts"], h)) for h in np.linspace(0, m["T"], 13)):
                continue  # отвор по-навътре в детайла: заради перспективата на снимката изглежда встрани от мястото си
            if LV.covered(maps or {}, name, poly) or (found["kind"] == "port" and LV.printed(maps or {}, name, poly)):
                continue
            dirs = {k: (inv @ np.asarray(found[k], float)).tolist() for k in ("light", "wide") if found.get(k)}
            AS.add_detail(d, np.asarray(poly.exterior.coords)[:-1], axis, view, max(U, V), P.FACE[name],
                          found["kind"], dirs)
    AS.same_port_sides(d)


def taken(d: dict, axis: str, poly: Polygon) -> bool:
    """На това място по оста вече има елемент (отвор, издатина, канал)."""
    for f in d["features"]:
        if f.get("axis") != axis or f["t"] not in ("hole", "rect", "slot") or not D.present(d, f):
            continue
        try:
            place = D.feature_place(d, f)
        except D.DesignError:
            continue
        if poly.distance(Point(place["u"], place["v"])) < 0.5:
            return True
    return False


BUMP_RISE = 0.1  # издатина: стърчи поне толкова от дебелината на тялото на снимката отстрани
BUMP_MIN = 0.05  # и е поне толкова от дължината на изгледа
BUMP_MAX = 0.7  # и най-много толкова (иначе е самото тяло, наклонено)


def side_bump(pl: dict) -> dict | None:
    """Издатина на снимка отстрани на тънък детайл (камерата на гърба на телефон): {"lo", "hi" (мм по изгледа),
    "side" ("-" към v = 0 или "+"), "rise" (дял от дебелината на тялото)}. Очертанието е в мащаба на дължината (по
    v е както на снимката, а не свито до измерената дебелина)."""
    q = np.asarray(pl["outer"], float).copy()
    q[:, 1] /= pl["ratio"]  # v в същия мащаб като u
    poly = Polygon(q).buffer(0)
    if poly.is_empty:
        return None
    U = pl["U"]
    xs = np.linspace(0.02 * U, 0.98 * U, 200)
    lo = np.full(len(xs), np.nan)
    hi = np.full(len(xs), np.nan)
    from shapely.geometry import LineString

    big = float(np.ptp(q[:, 1])) + 10
    for i, x in enumerate(xs):
        c = poly.intersection(LineString([(x, -big), (x, big)]))
        if not c.is_empty:
            lo[i], hi[i] = c.bounds[1], c.bounds[3]
    ok = ~np.isnan(lo)
    if ok.sum() < 50:
        return None
    # Тялото: издатината може да е повече от половината ширина (камерата отстрани), затова не средното, а там,
    # където тялото е най-тънко без самите заоблени краища.
    lo_b, hi_b = float(np.nanpercentile(lo, 70)), float(np.nanpercentile(hi, 30))
    body = hi_b - lo_b
    best = None
    for side, out in (("-", lo_b - lo), ("+", hi - hi_b)):
        up = ok & (out > BUMP_RISE * body)
        k, n = 0, len(xs)
        while k < n:  # най-дългата поредица
            if not up[k]:
                k += 1
                continue
            j = k
            while j + 1 < n and up[j + 1]:
                j += 1
            length = xs[j] - xs[k]
            if BUMP_MIN * U <= length <= BUMP_MAX * U and (best is None or length > best["hi"] - best["lo"]):
                rise = float(np.median(out[k:j + 1])) / body
                best = {"lo": float(xs[k]), "hi": float(xs[j]), "side": side, "rise": rise}
            k = j + 1
    return best


def bump(job: Path, sh: dict, lay: dict, L: float, W: float, H: float) -> dict | None:
    """Издатина на тънък детайл, видяна на снимките отстрани (камерата на телефон): {"face" ("top"/"bottom"),
    "pts" (очертанието ѝ в мм отгоре, от снимката на стената ѝ с MobileSAM), "height" (мм), "outside" (измерената
    дебелина е без нея)}. Къде е по дължината и ширината - от снимките отпред/отзад и отстрани; точното очертание
    (кръг, правоъгълник) - от снимката на стената, по която стърчи; коя е тя - тази, на която MobileSAM вижда там
    отделен предмет с такъв размер."""
    from scipy import ndimage
    from skimage import color, measure

    from .vision import load, sam, sam_candidates

    found = {"side": [], "end": []}
    for name, o in lay["orient"].items():
        if o["view"] not in found or name not in sh:
            continue
        U = L if o["view"] == "side" else W
        try:
            b = side_bump(P.placement(sh[name], o, U, H))
        except (ValueError, ZeroDivisionError):
            b = None
        if b:
            found[o["view"]].append(b)
    if not found["side"] and not found["end"]:
        return None
    models = sam()
    if models is None:
        return None
    rise = float(np.median([b["rise"] for v in found.values() for b in v]))
    xs = found["side"] or [{"lo": 0.0, "hi": L}]
    ys = found["end"] or [{"lo": 0.0, "hi": W}]
    x0, x1 = float(np.median([b["lo"] for b in xs])), float(np.median([b["hi"] for b in xs]))
    y0, y1 = float(np.median([b["lo"] for b in ys])), float(np.median([b["hi"] for b in ys]))
    size = (x1 - x0) * (y1 - y0)
    best = None
    for face in ("bottom", "top"):
        if face not in sh or not photo_path(job, face):
            continue
        o = lay["orient"][face]
        pl = P.placement(sh[face], o, L, W)
        A = np.asarray(pl["A"], float)
        im = load(photo_path(job, face))
        lab = color.rgb2lab(np.asarray(im.convert("RGB"), np.float32) / 255)
        outline = Polygon(np.asarray(pl["outer"])).buffer(0)
        # Посоките по дължината и ширината на снимките отстрани може да са огледални: всички четири места.
        for cx in {(x0 + x1) / 2, L - (x0 + x1) / 2}:
            for cy in {(y0 + y1) / 2, W - (y0 + y1) / 2}:
                px = A[:, :2] @ [cx, cy] + A[:, 2]
                hx, hy = BUMP_BOX * (x1 - x0) / 2, BUMP_BOX * (y1 - y0) / 2
                corners = np.array([[cx - hx, cy - hy], [cx + hx, cy - hy], [cx + hx, cy + hy], [cx - hx, cy + hy]])
                cp = corners @ A[:, :2].T + A[:, 2]
                box = (*cp.min(0), *cp.max(0))
                # Мястото от снимките отстрани като кутия за MobileSAM и всички негови предложения: издатината е
                # предметът в кутията (кръгът на камерата), а не цялото.
                for logits, _ in sam_candidates(models, im, [(float(px[0]), float(px[1]))], box):
                    m = logits > 0
                    ring = ndimage.binary_dilation(m, iterations=12) & ~ndimage.binary_dilation(m, iterations=4)
                    core = ndimage.binary_erosion(m, iterations=4)
                    if core.sum() < 100 or ring.sum() < 100:
                        continue
                    contrast = float(np.linalg.norm(np.median(lab[core], 0) - np.median(lab[ring], 0)))
                    if contrast < BUMP_CONTRAST:
                        continue  # петно без ръб (част от екрана), а не отделен предмет
                    cs = measure.find_contours(np.pad(m.astype(float), 1), 0.5)
                    if not cs:
                        continue
                    pts = max(cs, key=len)[:, ::-1] - 1
                    mm = (pts - A[:, 2]) @ np.linalg.inv(A[:, :2]).T
                    poly = Polygon(mm).buffer(0)
                    if poly.is_empty or poly.geom_type != "Polygon" or not outline.contains(poly.centroid):
                        continue
                    if not BUMP_AREA[0] * size <= poly.area <= BUMP_AREA[1] * size or poly.area > 0.5 * outline.area:
                        continue  # не е с размера на мястото от снимките отстрани (или е целият детайл)
                    bx0, by0, bx1, by1 = poly.bounds
                    err = abs(math.log((bx1 - bx0) / (x1 - x0))) + abs(math.log((by1 - by0) / (y1 - y0)))
                    if best is None or err < best[0]:
                        best = (err, face, np.asarray(poly.exterior.coords)[:-1])
    if best is None:
        return None
    body = H  # измерената дебелина: без издатината, ако снимките отстрани са по-дебели с нея (дебелината е по
    # тялото, както в приложението - "най-дебелото място", но хората мерят тялото), иначе с нея
    ratios = [P.placement(sh[n], o, L if o["view"] == "side" else W, H)["ratio"] for n, o in lay["orient"].items()
              if o["view"] in found and n in sh]  # fmt: skip
    total_ratio = float(np.median(ratios)) if ratios else 1.0  # < 1: на снимката е по-дебел от измереното
    outside = abs(math.log(total_ratio * (1 + rise))) < abs(math.log(total_ratio))
    height = rise * body if outside else H * rise / (1 + rise)
    return {"face": best[1], "pts": best[2], "height": float(height), "outside": bool(outside)}


BUMP_AREA = (0.3, 3.0)  # очертанието от MobileSAM е толкова пъти лицето на мястото от снимките отстрани
BUMP_CONTRAST = 15.0  # издатината се различава от стената около нея поне толкова (Lab): кръгът на камерата
BUMP_BOX = 1.3  # кутията за MobileSAM е толкова по-голяма от мястото (снимките отстрани не са съвсем точни)


def side_rounding(job: Path, sh: dict, lay: dict, L: float, W: float, H: float) -> float | None:
    """Заоблени дълги ръбове без снимка от края: на снимката отгоре (или отдолу, която е по-равномерна, без печат)
    закръгленият ръб е ивица, в която светлината се мени, а равната страна е еднаква. Широчината на ивицата от двете
    страни е радиусът (ако е само от едната страна, е сянка или видяна стена, а не заобляне)."""
    from scipy import ndimage

    from .vision import load

    best = None
    for name in ("top", "bottom"):
        o = lay["orient"].get(name)
        if o is None or o["view"] != "top" or name not in sh:
            continue
        A = P.placement(sh[name], o, L, W)["A"]
        im = np.asarray(load(photo_path(job, name)).convert("L"), np.float32)
        us = np.linspace(0.3 * L, 0.6 * L, 60)
        vs = np.arange(0.0, W, W / 230)
        uu, vv = np.meshgrid(us, vs, indexing="ij")
        px = A[:, :2] @ np.stack([uu.ravel(), vv.ravel()]) + A[:, 2:3]
        prof = np.median(ndimage.map_coordinates(im, [px[1], px[0]], order=1).reshape(len(us), len(vs)), 0)
        mid = (vs > 0.35 * W) & (vs < 0.65 * W)
        flat = float(np.median(prof[mid]))
        mad = float(np.median(np.abs(prof[mid] - flat))) * 1.48
        if mad > 0.03 * flat:
            continue  # печат или неравна светлина по средата: не става
        off = np.abs(prof - flat) >= max(3 * mad, 0.03 * flat, 3.0)
        a, b = vs < 0.3 * W, vs > 0.7 * W
        w0 = float(vs[a][off[a]].max()) if off[a].any() else 0.0
        w1 = float(W - vs[b][off[b]].min()) if off[b].any() else 0.0
        if min(w0, w1) < 0.15 * H:
            continue
        if best is None or mad < best[0]:
            best = (mad, min((w0 + w1) / 2, 0.45 * H))
    return round(best[1], 2) if best else None


SEAM_COVER = 0.9  # колко от ширината трябва да пресича линия, за да е граница между части


SEAM_SIDE = 1.5  # косата граница личи на снимката отстрани поне толкова пъти по-силно наобратно: снимката е обърната


def layout(job: Path, sh: dict, sizes: tuple, flips: dict) -> dict:
    """photos.layout с обръщането отпред по косата граница между частите. Предмет, еднакъв отгоре и отдолу
    (флашка), се вижда отстрани еднакво и обърнат: само границата капачка/тяло, по-близо до края отгоре, отколкото
    отдолу, казва коя страна на снимката отстрани е горната. Иначе всичко отпред (скосеният край, стъпалата) е
    наобратно спрямо снимката отгоре."""
    path = job / "cad" / TURNS
    turned = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}  # познатите по другите снимки
    lay = P.layout(sh, sizes, turned)
    if seam_turned(job, sh, sizes, lay):
        fu, fv = turned.get("side", [False, False])
        turned["side"] = [fu, not fv]
        lay = P.layout(sh, sizes, turned)
    if not any(map(any, flips.values())):
        return lay
    none = [False, False]
    return P.layout(sh, sizes, {v: [a != b for a, b in zip(flips.get(v, none), turned.get(v, none))] for v in ("side", "end")})


def seam_turned(job: Path, sh: dict, sizes: tuple, lay: dict) -> bool:
    """Обърната ли е снимката отстрани според косата граница между частите."""
    L, W, H = sizes
    side = next((n for n, o in lay["orient"].items() if o["view"] == "side" and o["primary"]), None)
    if side is None or H <= FLAT_RATIO * min(L, W):
        return False
    try:
        cuts = [(x, xb) for x, xb in seams(job, sh, lay, L, W, H) if xb is not None and abs(x - xb) > D.SPLIT_SLANT]
    except Exception:  # noqa: BLE001 - снимка, която не се чете: без проверката
        return False
    if not cuts:
        return False
    same, flipped = seam_side(job, sh, lay, L, H, cuts)
    return flipped >= SEAM_SIDE * same and flipped - same >= 3.0


def seam_side(job: Path, sh: dict, lay: dict, L: float, H: float, cuts: list) -> tuple[float, float]:
    """Колко силно личи косата граница на снимките отстрани (промяната на яркостта напряко на линията): както е
    (X отгоре при Z = H) и обърната отгоре-надолу."""
    from scipy import ndimage

    from .vision import load

    score = [0.0, 0.0]
    t = np.linspace(0.15, 0.85, 40)
    for name, o in lay["orient"].items():
        if o["view"] != "side" or name not in sh or not photo_path(job, name):
            continue
        A = P.placement(sh[name], o, L, H)["A"]
        im = ndimage.gaussian_filter(np.asarray(load(photo_path(job, name)).convert("L"), np.float32), 1.0)
        for x, xb in cuts:
            for k, (za, zb) in enumerate(((H, 0.0), (0.0, H))):
                a, b = np.array([x, za]), np.array([xb, zb])
                d = (b - a) / np.linalg.norm(b - a)
                n = np.array([-d[1], d[0]])
                p = a + np.outer(t, b - a)
                vals = []
                for off in np.linspace(-1.0, 1.0, 9):  # профил напряко на линията, ±1 мм
                    px = A[:, :2] @ (p + off * n).T + A[:, 2:3]
                    vals.append(ndimage.map_coordinates(im, [px[1], px[0]], order=1))
                score[k] += float(np.median(np.abs(np.diff(np.array(vals), axis=0)).max(0)))
    return score[0], score[1]


def seams(job: Path, sh: dict, lay: dict, L: float, W: float, H: float = 0.0) -> list:
    """Границите между две части по дължината (капачка и тяло, два материала): права линия през цялата ширина на
    предмета на снимката отгоре (рязка смяна на яркостта по дължината в поне 90% от ширината; надписите и отворите
    не я пресичат цялата). Ако има и снимка отдолу, там трябва да има линия наблизо (до 10% от дължината); иначе
    е рисунка само отгоре. Връща [(X отгоре, X отдолу или None)] в мм (до две)."""
    from scipy import ndimage

    from .vision import load

    found = {}
    for name in ("top", "bottom"):
        o = lay["orient"].get(name)
        if o is None or o["view"] != "top" or name not in sh:
            continue
        A = P.placement(sh[name], o, L, W)["A"]
        im = np.asarray(load(photo_path(job, name)).convert("L"), np.float32)
        im = ndimage.gaussian_filter(im, 1.0)
        step = L / 500
        us = np.arange(0.06 * L, 0.94 * L, step)
        vs = np.linspace(0.12 * W, 0.88 * W, 60)
        uu, vv = np.meshgrid(us, vs, indexing="ij")
        px = A[:, :2] @ np.stack([uu.ravel(), vv.ravel()]) + A[:, 2:3]
        g = ndimage.map_coordinates(im, [px[1], px[0]], order=1).reshape(len(us), len(vs))
        k = max(2, round(0.4 / step))
        diff = np.abs(g[k:] - g[:-k])
        thr = max(3 * float(np.median(diff)), 6.0)
        cover = ndimage.uniform_filter1d((diff > thr).mean(1), 3)
        half = max(1, round(2.0 / step))
        peaks = [float(us[i + k // 2]) for i in range(len(cover))
                 if cover[i] >= SEAM_COVER and cover[i] == cover[max(0, i - half):i + half + 1].max()]  # fmt: skip
        merged = []
        for x in peaks:
            if not merged or x - merged[-1] > 2.0:
                merged.append(x)
        found[name] = merged
        # По-слабите линии (поне 60% от ширината): границата отдолу на размазана снимка.
        weak = [float(us[i + k // 2]) for i in range(len(cover))
                if cover[i] >= 0.6 and cover[i] == cover[max(0, i - half):i + half + 1].max()]  # fmt: skip
        found[name + "_weak"] = weak
        found[name + "_cover"] = [(float(us[i + k // 2]), float(cover[i])) for i in range(len(cover))]
    # Отгоре: линиите една до друга (ръбът на капачката и нещо под прозрачната пластмаса) са една граница - най-ясната;
    # другите от групата са "вътрешни" (виждат се през пластмасата и отдолу на същото място, затова не са границата).
    groups: list[list[float]] = []
    for x in sorted(found.get("top", [])):
        if groups and x - groups[-1][-1] <= 0.08 * L:
            groups[-1].append(x)
        else:
            groups.append([x])
    names = [n for n in ("front", "back") if n in lay["orient"] and lay["orient"][n]["view"] == "side"]
    out = []
    for g in groups:
        x = max(g, key=lambda v: top_cover(found, v))
        inner = [v for v in g if v != x]
        bottom = None
        if "bottom" in found:
            cands = [y for y in found["bottom"] + found.get("bottom_weak", []) if abs(x - y) <= 0.12 * L
                     and all(abs(y - v) > 0.6 for v in inner)]  # fmt: skip
            sides = [v for v in (slant(job, sh, lay, x, L, H, n) for n in names) if v is not None]
            side = float(np.mean(sides)) if sides and max(sides) - min(sides) <= 1.5 else None
            if cands and side is not None:  # отдолу и отстрани: линията отдолу, която пасва на диагонала
                y = min(cands, key=lambda c: abs(c - side))
                bottom = y if abs(y - side) <= 2.0 else side
            elif cands:
                bottom = min(cands, key=lambda c: abs(c - x))
            elif side is not None:
                bottom = side
            elif top_cover(found, x) < 0.97:
                continue  # не е потвърдена отдолу и не е съвсем ясна отгоре: печат, не граница
        else:
            sides = [v for v in (slant(job, sh, lay, x, L, H, n) for n in names) if v is not None]
            bottom = float(np.mean(sides)) if sides and max(sides) - min(sides) <= 1.5 else None
        out.append((x, bottom))
    return out[:2]


def slant(job: Path, sh: dict, lay: dict, x: float, L: float, H: float, name: str = "front") -> float | None:
    """Къде е границата на долната страна по снимката отпред: на 9 височини най-рязката смяна на светлината по
    дължината близо до x, права през тях (по най-много съгласни точки). Кой край на правата е горната страна се
    решава по x от снимката отгоре (отпред симетричен предмет може да е обърнат наопаки)."""
    from scipy import ndimage

    from .vision import load

    if name not in lay["orient"]:
        return None
    o = lay["orient"][name]
    A = P.placement(sh[name], o, L, H)["A"]
    im = ndimage.gaussian_filter(np.asarray(load(photo_path(job, name)).convert("L"), np.float32), 1.0)
    us = np.arange(max(0.0, x - 0.15 * L), min(L, x + 0.15 * L), L / 600)
    pts = []
    for z in np.linspace(0.1 * H, 0.9 * H, 9):
        zs = np.linspace(z - 0.04 * H, z + 0.04 * H, 5)
        uu, zz = np.meshgrid(us, zs, indexing="ij")
        px = A[:, :2] @ np.stack([uu.ravel(), zz.ravel()]) + A[:, 2:3]
        g = ndimage.map_coordinates(im, [px[1], px[0]], order=1).reshape(len(us), len(zs)).mean(1)
        d = np.abs(np.gradient(ndimage.gaussian_filter1d(g, 2)))
        if d.max() >= 2 * np.median(d) + 0.5:
            pts.append((float(z), float(us[int(np.argmax(d))])))
    if len(pts) < 4:
        return None
    best = None
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            (z1, x1), (z2, x2) = pts[i], pts[j]
            k = (x2 - x1) / (z2 - z1)
            inl = [(z, xx) for z, xx in pts if abs(x1 + k * (z - z1) - xx) < 0.8]
            if best is None or len(inl) > len(best):
                best = inl
    if len(best) < 4:
        return None
    zz, xx = np.array(best).T
    k, c = np.polyfit(zz, xx, 1)
    ends = (float(c), float(c + k * H))  # при z = 0 и z = H на снимката
    near = min(ends, key=lambda e: abs(e - x))
    if abs(near - x) > 0.06 * L:
        return None  # отпред не е същата граница
    other = ends[1] if near is ends[0] else ends[0]
    return float(np.clip(other, 0, L))


def top_cover(found: dict, x: float) -> float:
    return max((c for xx, c in found.get("top_cover", []) if abs(xx - x) < 0.6), default=0.0)


def edit(job: Path, raw: dict, op: dict) -> dict:
    """Промяна от приложението: values, remove, add, through, flip (наново от прочетеното, мерките се губят)."""
    from .build import clean

    d = clean(raw)
    d["flips"] = sanitize_flips(raw.get("flips"))
    d["flat"] = bool(raw.get("flat"))
    if "values" in op:
        vals = {}
        for k, v in (op["values"] or {}).items():
            vals[str(k)] = None if v is None else float(v)
        d = D.set_values(d, vals)
    elif "remove" in op:
        d = D.remove(d, str(op["remove"]))
    elif "add" in op:
        d = D.add_feature(d, op["add"] if isinstance(op["add"], dict) else {})
    elif "through" in op:
        fid, through = op["through"]
        d = set_through(d, str(fid), bool(through))
    elif "relief" in op:
        if op["relief"] not in ("on", "off"):
            raise D.DesignError("Непозната промяна.")
        d["relief"] = op["relief"]
    elif "flip" in op:
        view, axis = op["flip"]
        view = {"front": "side", "back": "side", "right": "end", "left": "end"}.get(view, view)
        if view not in ("side", "end") or axis not in (0, 1):
            raise D.DesignError("Непознато обръщане.")
        flips = d["flips"]
        cur = flips.get(view, [False, False])
        cur[axis] = not cur[axis]
        flips[view] = cur
        L, W, H = sizes(d)
        if d.get("upright"):  # цилиндър: обръщане на снимката отстрани - горният край и дъното си сменят местата
            return assemble(job, {"H": L, "D": W}, flips, cylinder=True)
        got = assemble(job, {"L": L, "W": W, "H": H}, flips, d["flat"])
        if d.get("relief"):  # описанието е ново: изборът за релефа остава
            got = response(job, got["design"] | {"relief": d["relief"]})
        return got
    else:
        raise D.DesignError("Непозната промяна.")
    d["flips"] = sanitize_flips(raw.get("flips"))
    d["flat"] = bool(raw.get("flat"))
    return response(job, d)


def sizes(d: dict) -> tuple[float, float, float]:
    """(L, W, H) на описанието (детайл от струг: W = H = D)."""
    if d["kind"] == "turned":
        return D.value(d, "L"), D.value(d, "D"), D.value(d, "D")
    return D.value(d, "L"), D.value(d, "W"), D.value(d, "H")


def sanitize_flips(f) -> dict:
    out = {}
    if isinstance(f, dict):
        for k in ("side", "end"):
            v = f.get(k)
            if isinstance(v, list) and len(v) == 2:
                out[k] = [bool(v[0]), bool(v[1])]
    return out


def set_through(d: dict, fid: str, through: bool) -> dict:
    import copy

    d = copy.deepcopy(d)
    f = next((f for f in d["features"] if f["id"] == fid), None)
    if f is None or f["t"] not in ("hole", "rect", "slot") or f.get("keep"):
        raise D.DesignError("Непознат елемент.")
    if f.get("open"):
        raise D.DesignError("Каналът до стената минава по целия детайл.")
    if through:
        f.pop("depth", None)
        D.unused_cleanup(d)
    elif not f.get("depth"):
        face = f.get("face") or "top"
        f["depth"] = D.add_dim(d, "t", None, "Дълбочина", f"Измерете дълбочината от {D.face_name(d, face)}",
                               "С дълбокомера на шублера.", show={"feature": fid})  # fmt: skip
    return d


def draft(job: Path) -> dict:
    p = job / "cad" / "draft.json"
    if not p.exists():
        raise D.DesignError("Още няма прочетени снимки.")
    return json.loads(p.read_text(encoding="utf-8"))


def view_photos(job: Path, d: dict) -> dict:
    """{изглед на описанието: {"image", "A", "name"}}: основната снимка на всеки изглед и как мм от изгледа отиват на
    нея (по размерите на описанието). Празно, ако снимките още не са прочетени."""
    from .vision import load

    cache = job / "cad" / "shots.json"
    if not cache.exists():
        return {}
    sh = {k: v for k, v in json.loads(cache.read_text(encoding="utf-8")).items() if photo_path(job, k)}
    if "top" not in sh:
        return {}
    L, W, H = sizes(d)
    if d.get("upright"):
        if "front" not in sh:
            return {}
        lay = C.layout(sh, (L, W), d.get("flips") or {})
        out = {}
        for name, o in lay["orient"].items():
            U, V = P.view_sizes(o["view"], L, W, H)
            key = {"front": "top", "top": "end", "bottom": "end:left"}[name]
            out[key] = {"image": load(photo_path(job, name)), "A": photo_A(sh[name], o, U, V), "name": C.TITLE[name],
                        "face": CYL_FACE[name]}  # fmt: skip
        return out
    lay = layout(job, sh, (L, W, H), d.get("flips") or {})
    out = {}
    for name, o in lay["orient"].items():
        if not o["primary"]:
            continue
        U, V = P.view_sizes(o["view"], L, W, H)
        out[o["view"]] = {"image": load(photo_path(job, name)), "A": P.placement(sh[name], o, U, V)["A"],
                          "name": name}  # fmt: skip
    return out


CYL_FACE = {"top": "right", "bottom": "left", "front": None}  # краят на цилиндъра на всяка снимка


def photo_A(shot: dict, o: dict, U: float, V: float) -> np.ndarray:
    """От мм на изгледа към пиксели на снимката: краищата на цилиндъра - по мащаба на края (cylinder.end_scale)."""
    return np.asarray(o["A"], float) if "A" in o else P.placement(shot, o, U, V)["A"]


def photo_layout(job: Path, d: dict, sh: dict, name: str) -> tuple[dict, str | None]:
    """Как е снимката `name` в описанието: (ориентацията ѝ, краят на детайла на нея за отворите)."""
    L, W, H = sizes(d)
    if d.get("upright"):
        return C.layout(sh, (L, W), d.get("flips") or {})["orient"][name], CYL_FACE.get(name)
    return layout(job, sh, (L, W, H), d.get("flips") or {})["orient"][name], P.FACE.get(name)


def question_png(job: Path, dim: str) -> bytes:
    """Картинката към въпроса: върху снимката с линия, където да се мери. Общите размери преди описанието: от
    плана на четенето (plan.json)."""
    draft_path = job / "cad" / "draft.json"
    if draft_path.exists():
        d = draft(job)
        if dim in d["dims"]:
            return png(R.question(d, dim, view_photos(job, d)))
    if dim not in P.ASK:
        raise D.DesignError("Непознат размер.")
    plan_path = job / "cad" / "plan.json"
    if not plan_path.exists():
        raise D.DesignError("Още няма прочетени снимки.")
    from .vision import load

    lay = json.loads(plan_path.read_text(encoding="utf-8"))
    plan = C.overall(lay) if lay.get("cylinder") else P.overall(lay, lay.get("flat", False))
    q = next((q for q in plan if q["id"] == dim), None)
    if q is None:
        raise D.DesignError("Непознат размер.")
    if q["photo"] is None:
        return png(R.overall(None, None, 1, 1, dim, q["along"]))
    sh = shots(job)
    o = lay["orient"][q["photo"]]
    f = P.Frame(sh[q["photo"]])
    U, V = f.ext(o["eu"]), f.ext(o["ev"])  # пиксели като мм: само за положението на линията
    A = np.asarray(P.placement(sh[q["photo"]], o, U, V)["A"], float)
    outer = np.asarray(sh[q["photo"]]["outer"], float)
    outline = (outer - A[:, 2]) @ np.linalg.inv(A[:, :2]).T  # пикселите на очертанието в мм на изгледа
    name = C.TITLE[q["photo"]] if lay.get("cylinder") else q["photo"]
    return png(R.overall(load(photo_path(job, q["photo"])), A, U, V, dim, q["along"], name, q.get("known"),
                         outline))  # fmt: skip


def photo_jpg(job: Path, name: str) -> bytes:
    """Снимката с очертанието от текущото описание."""
    from .vision import load

    name = P.LEGACY.get(name, name)
    d = draft(job)
    cache = job / "cad" / "shots.json"
    path = photo_path(job, name)
    if not path or not cache.exists():
        raise D.DesignError("Няма такава снимка.")
    sh = json.loads(cache.read_text(encoding="utf-8"))
    if name not in sh:
        raise D.DesignError("Снимката още не е прочетена.")
    L, W, H = sizes(d)
    o, face = photo_layout(job, d, {k: v for k, v in sh.items() if photo_path(job, k)}, name)
    U, V = P.view_sizes(o["view"], L, W, H)
    im = R.overlay(d, o["view"], load(path), photo_A(sh[name], o, U, V), face=face)
    import io

    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=86)
    return buf.getvalue()


def tap(job: Path, name: str, x: float, y: float) -> dict:
    """Кой елемент е докоснат на снимката с очертанието (photo_jpg) в x, y от 0 до 1: {"id", "text"} или {"id":
    None}. Приложението пита дали да го махне (отвор от отблясъка на светкавицата, който го няма)."""
    from .vision import load

    name = P.LEGACY.get(name, name)
    d = draft(job)
    cache = job / "cad" / "shots.json"
    path = photo_path(job, name)
    if not path or not cache.exists():
        raise D.DesignError("Няма такава снимка.")
    sh = json.loads(cache.read_text(encoding="utf-8"))
    if name not in sh:
        raise D.DesignError("Снимката още не е прочетена.")
    L, W, H = sizes(d)
    o, face = photo_layout(job, d, {k: v for k, v in sh.items() if photo_path(job, k)}, name)
    U, V = P.view_sizes(o["view"], L, W, H)
    fid = R.feature_at(d, o["view"], load(path), photo_A(sh[name], o, U, V), x, y, face=face)
    if fid is None:
        return {"id": None}
    f = next(f for f in d["features"] if f["id"] == fid)
    where = f" в {D.face_name(d, f['face'])}" if f.get("face") else ""
    return {"id": fid, "text": D.label(d, f) + where}


def png(im) -> bytes:
    import io

    buf = io.BytesIO()
    im.save(buf, "PNG", optimize=True)
    return buf.getvalue()


def isolated(d: dict, work: Path, adjusted: list[str] | None = None) -> dict:
    """build.build(d, work, adjusted) в отделен процес: срив, зацикляне или твърде много памет в OpenCascade спира
    само него. Връща отчета; DesignError със съобщение за човека при грешка в описанието или неуспех."""
    work.mkdir(parents=True, exist_ok=True)
    req = work.with_name(work.name + ".json")
    req.write_text(json.dumps({"design": d, "adjusted": list(adjusted or [])}, ensure_ascii=False), encoding="utf-8")
    if not _builds.acquire(timeout=BUILD_WAIT_S):
        req.unlink(missing_ok=True)
        raise D.DesignError("Сървърът строи други детайли в момента. Опитайте след малко.")
    try:
        from .. import jobs as J

        r = subprocess.run([sys.executable, "-m", "app.cad.build", str(req), str(work)], cwd=Path(__file__).parents[2],
                           capture_output=True, text=True, errors="replace", timeout=BUILD_TIMEOUT_S,
                           **J.low_priority(True))  # fmt: skip
    except subprocess.TimeoutExpired:
        raise D.DesignError("Детайлът е твърде сложен за построяване. Опростете го и опитайте отново.") from None
    finally:
        _builds.release()
        req.unlink(missing_ok=True)
    if r.returncode == 3 and (work / "error.json").exists():
        raise D.DesignError(json.loads((work / "error.json").read_text(encoding="utf-8"))["error"])
    if r.returncode != 0 or not (work / "report.json").exists():
        log.warning("cad build failed (%s): %s", r.returncode, r.stderr[-2000:])
        raise D.DesignError("Моделът не се построи с тези размери: проверете дали отворите и изрезите са в детайла.")
    return json.loads((work / "report.json").read_text(encoding="utf-8"))


def build(job: Path, raw: dict) -> dict:
    """Строи детайла, записва файловете и модела за приложението (model.ply с най-дълга страна 100, като всеки модел;
    истинският размер е real_mm). Връща отчета на задачата."""
    import trimesh

    from .. import mesh as M
    from .build import clean

    d = clean(raw)
    d["flips"] = sanitize_flips(raw.get("flips"))
    missing = [q for q in D.questions(d) if d["dims"][q["id"]]["v"] is None]
    if missing:
        raise D.DesignError(f"Липсва размерът „{missing[0]['name']}“.")
    adjusted = D.fit_notes(d, D.fit_radii(d))  # и чертежът, и запазеното описание са със свитите радиуси
    with lock(job):
        work = job / "cad" / "build.tmp"
        shutil.rmtree(work, ignore_errors=True)
        report = isolated(d, work, adjusted)
        report |= surface(job, d, work, report)
        d["dims"] = json.loads((work / "design.json").read_text(encoding="utf-8"))["dims"]  # с намаленото заобляне
        out = job / "cad" / "out"
        shutil.rmtree(out, ignore_errors=True)
        os.replace(work, out)
        response(job, d)
        real = history_model(job, out)
        solid = trimesh.load(out / "part.stl", force="mesh")  # затворено (за обема и повърхнината в отчета)
        solid.apply_translation(-solid.bounds.mean(0) * [1, 1, 0] - [0, 0, solid.bounds[0][2]])
        solid.apply_scale(100.0 / real)
    return M.report(solid) | {"ai": "cad", "real_mm": round(real, 3), "object": "", "suitable": True,
                              "cad": report}  # fmt: skip


SHEET_STYLE = 1  # видът на чертежа (sheet.py): при промяна запазените се правят наново
SHEET_TIMEOUT_S = 120


def drawing(job: Path, name: str, title: str = "") -> Path:
    """Техническият чертеж на построения детайл (sheet.py: PDF, DXF и PNG наведнъж): прави се при първото отваряне и
    наново, когато сканирането е преименувано (името е в основния надпис). В отделен процес, както строенето; ако не
    стане, картинката и PDF файлът са с по-простите изгледи на render.drawing."""
    out = job / "cad" / "out"
    title = " ".join(title.split())[:60] or "Детайл"
    stamp = json.dumps({"title": title, "style": SHEET_STYLE}, ensure_ascii=False)
    mark = out / "drawing.json"
    with lock(job):
        if not (out / "part.step").exists():
            raise D.DesignError("Детайлът още не е построен.")
        if (out / name).exists() and mark.exists() and mark.read_text(encoding="utf-8") == stamp:
            return out / name
        if not _builds.acquire(timeout=BUILD_WAIT_S):
            raise D.DesignError("Сървърът строи други детайли в момента. Опитайте след малко.")
        try:
            from .. import jobs as J

            r = subprocess.run([sys.executable, "-m", "app.cad.sheet", str(out), title, job.name[:8]],
                               cwd=Path(__file__).parents[2], capture_output=True, text=True, errors="replace",
                               timeout=SHEET_TIMEOUT_S, **J.low_priority(True))  # fmt: skip
            why = r.stderr[-2000:] if r.returncode else ""
        except subprocess.TimeoutExpired:
            why = "timeout"
        finally:
            _builds.release()
        if not why:
            mark.write_text(stamp, encoding="utf-8")
            return out / name
        log.warning("cad drawing of %s failed: %s", job.name, why)
        if name.endswith(".dxf"):
            raise D.DesignError("Чертежът за този детайл не стана. Изтеглете STEP файла: отваря се в същите програми.")
        plain = R.drawing(json.loads((out / "design.json").read_text(encoding="utf-8")))
        plain.save(out / name, **({"optimize": True} if name.endswith(".png") else {"resolution": 200}))
        return out / name


CHECK_STYLE = 1  # видът на проверката (check.py): при промяна запазените се правят наново
CHECK_TIMEOUT_S = 300
CHECK_WAIT_S = 240


def check(job: Path) -> dict:
    """Проверката на построения детайл по снимките (check.py): {"photos": по един ред на снимка, "stamp": за
    картинките, check_photo}. Прави се при първото отваряне, в отделен процес, и не спира нито чертежа, нито ново
    строене: ако междувременно детайлът е построен наново, резултатът за стария не се пази."""
    out = job / "cad" / "out"
    with lock(job, "/check"):
        if not (out / "part.step").exists():
            raise D.DesignError("Детайлът още не е построен.")
        saved = out / "check.json"
        if saved.exists():
            got = json.loads(saved.read_text(encoding="utf-8"))
            if got.get("style") == CHECK_STYLE:
                return got
        built = (out / "part.step").stat().st_mtime_ns
        work = job / "cad" / "check.tmp"
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir()
        if not _checks.acquire(timeout=CHECK_WAIT_S):
            raise D.DesignError("Сървърът проверява други детайли в момента. Опитайте след малко.")
        try:
            from .. import jobs as J

            r = subprocess.run([sys.executable, "-m", "app.cad.check", str(job), str(work)], cwd=Path(__file__).parents[2],
                               capture_output=True, text=True, errors="replace", timeout=CHECK_TIMEOUT_S,
                               **J.low_priority(True))  # fmt: skip
            why = r.stderr[-2000:] if r.returncode else ""
        except subprocess.TimeoutExpired:
            why = "timeout"
        finally:
            _checks.release()
        if why or not (work / "photos.json").exists():
            log.warning("photo check of %s failed: %s", job.name, why)
            shutil.rmtree(work, ignore_errors=True)
            raise D.DesignError("Проверката по снимките за този детайл не стана.")
        photos = json.loads((work / "photos.json").read_text(encoding="utf-8"))
        with lock(job):
            step = out / "part.step"
            if not step.exists() or step.stat().st_mtime_ns != built:
                raise D.DesignError("Детайлът беше построен наново. Отворете проверката пак.")
            for f in work.glob("check-*.jpg"):
                os.replace(f, out / f.name)
            got = {"photos": photos, "stamp": format(built, "x"), "style": CHECK_STYLE}
            saved.write_text(json.dumps(got, ensure_ascii=False), encoding="utf-8")
        shutil.rmtree(work, ignore_errors=True)
        return got


def check_photo(job: Path, name: str) -> Path:
    path = job / "cad" / "out" / f"check-{P.LEGACY.get(name, name)}.jpg"
    if name not in VIEWS or not path.exists():
        raise D.DesignError("Няма такава проверка.")
    return path


SCULPT = True  # извитата повърхност от снимките (app/cad/sculpt.py)
SCULPT_TIMEOUT_S = 240
CURVED = ("Формата е извита, затова моделът за преглед и печат е направо от снимките. STEP файлът и чертежът са с прави стени "
          "по измерените размери.")  # fmt: skip


def surface(job: Path, d: dict, work: Path, report: dict) -> dict:
    """Повърхността от снимките върху построеното в `work`: извитата (sculpt.py), а ако детайлът е от прави стени - релефът
    по горното и долното лице. Връща новото за отчета."""
    got = sculpt(job, d, work, report)
    if not got.get("used"):
        return {"relief": relief(job, d, work), **({"sculpt": got} if got else {})}
    return {"relief": [], "sculpt": got, "volume_mm3": got["volume_mm3"], "triangles": got["triangles"],
            "adjusted": [*report.get("adjusted", []), CURVED]}  # fmt: skip


def sculpt(job: Path, d: dict, work: Path, report: dict) -> dict:
    """Извитата повърхност вместо построеното в part.stl и прегледа, ако описанието не прилича на снимките. В отделен
    процес; при грешка, от няколко части или с изключен релеф остава построеното."""
    seen = job / "cad" / SC.FILE
    if not SCULPT or d.get("relief") == "off" or d["kind"] != "block" or d.get("flat") or not seen.exists():
        return {}
    if report.get("solids", 1) != 1:
        return {}
    req, out = work.with_name(work.name + ".sculpt.json"), work / "part.sculpt.stl"
    req.write_text(json.dumps({"seen": str(seen), "stl": str(work / "part.stl"), "out": str(out), "size": sizes(d),
                               "cuts": SC.measured(d)}), encoding="utf-8")  # fmt: skip
    if not _builds.acquire(timeout=BUILD_WAIT_S):
        req.unlink(missing_ok=True)
        return {}
    try:
        from .. import jobs as J

        r = subprocess.run([sys.executable, "-m", "app.cad.sculpt", str(req)], cwd=Path(__file__).parents[2],
                           capture_output=True, text=True, errors="replace", timeout=SCULPT_TIMEOUT_S,
                           **J.low_priority(True))  # fmt: skip
        if r.returncode:
            raise ValueError(f"{r.returncode}: {r.stderr[-2000:]}")
        got = json.loads(r.stdout.strip().splitlines()[-1])
        if got["used"]:
            from .build import glb

            os.replace(out, work / "part.stl")
            glb(work / "part.stl", work / "part.glb")
        return got
    except (subprocess.TimeoutExpired, ValueError, IndexError, OSError) as e:
        log.warning("sculpt of %s: %s", job.name, e)
        return {}
    finally:
        _builds.release()
        req.unlink(missing_ok=True)
        out.unlink(missing_ok=True)


RELIEF = True  # релефът по горното и долното лице (app/cad/relief.py); тестовете с празни снимки го изключват
RELIEF_TIMEOUT_S = 240


def relief_faces(job: Path, d: dict) -> list[dict]:
    """Снимките отгоре и отдолу и как мм на изгледа отгоре (X, Y на детайла) отиват на тях: заявката за relief.py.
    Празно за цилиндър (краищата му са на други снимки) и без прочетени снимки."""
    from .. import depth as DP

    cache = job / "cad" / "shots.json"
    if d.get("upright") or not cache.exists():
        return []
    sh = {k: v for k, v in json.loads(cache.read_text(encoding="utf-8")).items() if photo_path(job, k)}
    if "top" not in sh:
        return []
    L, W, H = sizes(d)
    lay = layout(job, sh, (L, W, H), d.get("flips") or {})
    faces = []
    for name in ("top", "bottom"):
        o = lay["orient"].get(name)
        if name not in sh or o is None or o["view"] != "top":
            continue
        path = photo_path(job, name)
        st = path.stat()
        stamp = f"{name}-{st.st_mtime_ns}-{st.st_size}-{DP.MODEL.stem}"  # нова снимка или нов модел: наново
        faces.append({"name": name, "side": P.SIDE[name], "A": np.asarray(P.placement(sh[name], o, L, W)["A"]).tolist(),
                      "photo": str(path), "size": sh[name].get("size"),
                      "cache": str(job / "cad" / "relief" / f"{stamp}.npz")})  # fmt: skip
    return faces


def relief(job: Path, d: dict, work: Path) -> list[dict]:
    """Релефът от снимките отгоре и отдолу върху построения детайл в `work`: само part.stl и прегледът (part.glb,
    display.ply), не STEP и part.py. В отделен процес (моделът за дълбочина е голям); при грешка или без релеф
    детайлът остава както е построен. Връща за всяко лице дали е с релеф (за отчета). Релефът е винаги (проверката
    по сенките не различава монета при равна светлина от печат, 2026-12-10), освен d["relief"] == "off" от
    превключвателя в приложението (стикер, дърво): гладки лица."""
    if not RELIEF or d.get("relief") == "off":
        return []
    try:
        faces = relief_faces(job, d)
    except Exception as e:  # noqa: BLE001 - без релеф, но детайлът се строи
        log.warning("relief faces of %s: %s", job.name, e)
        return []
    if not faces:
        return []
    req = work.with_name(work.name + ".relief.json")
    out = work / "part.relief.stl"
    req.write_text(json.dumps({"stl": str(work / "part.stl"), "out": str(out), "faces": faces,
                               "force": True}), encoding="utf-8")
    if not _builds.acquire(timeout=BUILD_WAIT_S):
        req.unlink(missing_ok=True)
        return []
    try:
        from .. import jobs as J

        r = subprocess.run([sys.executable, "-m", "app.cad.relief", str(req)], cwd=Path(__file__).parents[2],
                           capture_output=True, text=True, errors="replace", timeout=RELIEF_TIMEOUT_S,
                           env=os.environ | {"PAR_MODELS": "1"},  # един модел за дълбочина: с половината ядра
                           **J.low_priority(True))  # fmt: skip
        got = json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 and out.exists() else None
        if got is None:
            log.warning("relief of %s failed (%s): %s", job.name, r.returncode, r.stderr[-2000:])
    except (subprocess.TimeoutExpired, ValueError, IndexError) as e:
        log.warning("relief of %s: %s", job.name, e)
        got = None
    finally:
        _builds.release()
        req.unlink(missing_ok=True)
    if got is None:
        out.unlink(missing_ok=True)
        return []
    if not any(f["relief"] for f in got["faces"]):
        out.unlink(missing_ok=True)
        return got["faces"]
    from .build import glb

    os.replace(out, work / "part.stl")
    glb(work / "part.stl", work / "part.glb")
    return got["faces"]


def history_model(job: Path, out: Path) -> float:
    """Моделът в историята (model.ply) е същият като прегледа: цветни части, остри ръбове (без сливане на върховете
    при зареждане: main.result), най-дълга страна 100 като всеки модел. Връща истинския размер (real_mm)."""
    import trimesh

    display = out / "display.ply"
    model = trimesh.load(display if display.exists() else out / "part.stl", force="mesh", process=False)
    real = float(max(model.extents))
    model.apply_translation(-model.bounds.mean(0) * [1, 1, 0] - [0, 0, model.bounds[0][2]])
    model.apply_scale(100.0 / real)
    tmp = job / "model.tmp.ply"
    model.export(tmp)
    os.replace(tmp, job / "model.ply")
    return real


def print_model(job: Path):
    """Моделът за печат на детайл от няколко части (капачка и тяло): едно затворено тяло с размерите и мястото на
    model.ply, който пази частите отделно заради цветовете им. None: детайл от една част или не е детайл."""
    import trimesh

    stl, report = job / "cad" / "out" / "part.stl", job / "cad" / "out" / "report.json"
    try:
        if not stl.exists() or json.loads(report.read_text(encoding="utf-8")).get("solids", 1) < 2:
            return None
        mesh = trimesh.load(stl, force="mesh")
    except (OSError, ValueError):
        return None
    if not mesh.is_watertight:  # построен преди обединяването
        return None
    mesh.apply_translation(-mesh.bounds.mean(0) * [1, 1, 0] - [0, 0, mesh.bounds[0][2]])
    mesh.apply_scale(100.0 / float(max(mesh.extents)))
    return mesh


def refresh(job: Path) -> bool:
    """Детайл, построен преди цветните части и острите ръбове в прегледа (без display.ply): прегледът и моделът в
    историята се правят наново от същото тяло (part.py, записан при строенето), така че да изглежда като новите.
    Размерите и файловете за изработка не се променят. False, ако не стане: остава старият вид."""
    from .build import glb, solid

    out = job / "cad" / "out"
    if (out / "display.ply").exists() or not (out / "part.py").exists():
        return False
    try:
        with lock(job):
            if not (out / "display.ply").exists():
                glb(out / "part.stl", out / "part.glb", solid((out / "part.py").read_text(encoding="utf-8")))
                history_model(job, out)
        return True
    except Exception as e:  # стар или повреден детайл: показва се както досега
        log.warning("cad refresh of %s: %s", job.name, e)
        return False


PREVIEW_STYLE = 4  # видът на прегледа (build.glb): при промяна запазените прегледи се правят наново


def preview(job: Path) -> Path:
    """GLB на текущото описание с оценките (за проверка на посоките преди мерките). Елементи без размер (добавени
    ръчно, още неизмерени) се пропускат."""
    import copy
    import hashlib

    from .build import clean

    d = draft(job)
    stamp = hashlib.sha1(json.dumps([PREVIEW_STYLE, d], sort_keys=True).encode()).hexdigest()[:16]
    out = job / "cad" / "preview"
    glb = out / "part.glb"
    if glb.exists() and (out / "stamp").exists() and (out / "stamp").read_text() == stamp:
        return glb
    p = copy.deepcopy(d)
    missing = {i for i, dim in p["dims"].items() if dim["v"] is None}
    if missing:
        p["features"] = [f for f in p["features"] if not any(f.get(k) in missing for k in
                                                             ("d", "w", "h", "len", "depth", "r", "c"))]  # fmt: skip
        D.unused_cleanup(p)
    with lock(job):
        work = job / "cad" / "preview.tmp"
        shutil.rmtree(work, ignore_errors=True)
        surface(job, clean(p), work, isolated(clean(p), work))  # и извитото или релефът, както ще е построен
        (work / "stamp").write_text(stamp)
        shutil.rmtree(out, ignore_errors=True)
        os.replace(work, out)
    return glb
