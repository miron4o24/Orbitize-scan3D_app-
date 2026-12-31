"""Описание на детайла -> кодът на CadQuery -> твърдо тяло -> файловете.

Кодът (part.py) е това, което сървърът изпълнява, затова STEP файлът и кодът са винаги едно и също: всеки размер е
именувана променлива най-горе, а геометрията е изразена чрез тях (промяна на число и ново изпълнение дава новия
детайл). Описанието идва от приложението, затова първо се проверява изцяло (clean): в кода влизат само имена по
DIM_ID, числа и изброени стойности, никога текст от заявката (освен в коментари, без нови редове)."""

import json
import keyword
import logging
import math
import re
from pathlib import Path

from . import cut as CUT
from . import design as D
from . import ports as PT

log = logging.getLogger(__name__)

RESERVED = {"cq", "math", "plane", "outline", "cut_tool", "rounded_rect", "std_port", "round_view", "body", "result",
            "top", "side", "end", "profile", "top_solid", "side_solid", "end_solid", "lambda", "None", "True", "False",
            "turn_profile", "narrow_end", "inside", "curve", "shaped", "tidy", "round_body", "round_profile", "boss", "lower", "cut", "common",
            "joined", "sure", "volume", "whole", "traced", "NUDGE", "slope", "turned"}
OPEN = 1.0  # мм: с толкова изрязването на канал до стената излиза извън нея от двете страни (без допиращи се стени)
FEATURE_KEYS = {"hole": ("d", "depth"), "rect": ("w", "h", "depth", "r"), "slot": ("len", "w", "depth"),
                "fillet": ("r",), "chamfer": ("c",), "split": (), "round": ("fin",), "layer": ("depth",), "turn": ()}  # fmt: skip


# --- Проверка на описанието от приложението ------------------------------------------------------------------------


def _txt(s, n=120) -> str:
    return re.sub(r"[\r\n\t]+", " ", str(s or ""))[:n]


MAX_MM = 5000.0  # по-голям размер (или NaN, безкрайност) не е детайл, а опит да се претовари строенето


def number(v) -> float | None:
    """Размер от описанието: None или крайно число до MAX_MM мм по абсолютна стойност."""
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float, str)):
        raise D.DesignError("Непознат размер.")
    try:
        x = float(v)
    except ValueError:
        raise D.DesignError("Непознат размер.") from None
    if not math.isfinite(x) or abs(x) > MAX_MM:
        raise D.DesignError(f"Размерите трябва да са до {MAX_MM:g} мм.")
    return x


def clean_turn(f: dict) -> dict:
    """Кръглото тяло от приложението: {"axis", "c", "profile"}, само числа от 0 до 1 и растящи височини."""

    def share(x) -> float:
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not 0 <= x <= 1:
            raise D.DesignError("Непознато кръгло тяло.")
        return float(x)

    c, parts, last = f.get("c"), f.get("profile"), -1.0
    if f.get("axis") not in ("x", "y", "z") or not (isinstance(c, list) and len(c) == 2) or not (isinstance(parts, list) and 1 <= len(parts) <= 20):
        raise D.DesignError("Непознато кръгло тяло.")
    rows = []
    for part in parts:
        if not (isinstance(part, list) and 2 <= len(part) <= 400 and all(isinstance(q, list) and len(q) == 2 for q in part)):
            raise D.DesignError("Непознато кръгло тяло.")
        rows.append([[share(x), share(r)] for x, r in part])
        for x, r in rows[-1]:
            if x < last or r <= 0:
                raise D.DesignError("Непознато кръгло тяло.")
            last = x
        if rows[-1][-1][0] <= rows[-1][0][0]:
            raise D.DesignError("Непознато кръгло тяло.")
    return {"axis": f["axis"], "c": [share(x) for x in c], "profile": rows}


def clean(raw: dict) -> dict:
    """Описанието, проверено по форма (имена, видове, препратки). DesignError при нещо непознато."""
    if not isinstance(raw, dict) or raw.get("kind") not in ("block", "turned"):
        raise D.DesignError("Непознато описание на детайла.")
    d = {"v": 1, "kind": raw["kind"], "dims": {}, "levels": {}, "views": {}, "features": [],
         "notes": [_txt(n, 300) for n in (raw.get("notes") or [])[:20]]}  # fmt: skip
    if raw.get("flat"):
        d["flat"] = True
    if raw.get("relief") in ("on", "off"):  # релефът по лицата, избран на ръка (без него: автоматично, relief.py)
        d["relief"] = raw["relief"]
    if raw.get("upright") and raw["kind"] == "turned":  # изправен цилиндър (cylinder.py): файловете стоят на дъното
        d["upright"] = True
    if len(raw.get("dims") or {}) > 400 or len(raw.get("levels") or {}) > 400:
        raise D.DesignError("Твърде много размери.")
    for i, dim in (raw.get("dims") or {}).items():
        if not D.DIM_ID.match(i) or i in RESERVED or keyword.iskeyword(i) or not isinstance(dim, dict):
            raise D.DesignError("Непознат размер.")
        v, est = number(dim.get("v")), number(dim.get("est"))
        d["dims"][i] = {"v": v, "est": est,
                        "src": dim.get("src") if dim.get("src") in ("measured", "photo", "skipped", "standard")
                        else "photo",
                        "name": _txt(dim.get("name"), 60), "ask": _txt(dim.get("ask"), 240), "hint": _txt(dim.get("hint"), 240),
                        "kind": dim.get("kind") if dim.get("kind") in ("length", "position", "diameter", "radius")
                        else "length", "optional": bool(dim.get("optional")),
                        "show": dim.get("show") if isinstance(dim.get("show"), dict) else {},
                        **({"hidden": True} if dim.get("hidden") else {}),
                        **({"noask": True} if dim.get("noask") else {}),
                        **({"unsure": True} if dim.get("unsure") else {})}  # fmt: skip
    for k in ("L", "D") if raw["kind"] == "turned" else ("L", "W", "H"):
        if k not in d["dims"]:
            raise D.DesignError("Липсват общите размери.")
    for lid, spec in (raw.get("levels") or {}).items():
        if (not D.DIM_ID.match(lid) or lid in RESERVED or keyword.iskeyword(lid) or lid in d["dims"] or not isinstance(spec, dict) or spec.get("axis") not in ("x", "y", "z", "r")
                or spec.get("dim") not in d["dims"] or spec.get("from") not in ("start", "end", "diameter")):
            raise D.DesignError("Непознато ниво.")  # fmt: skip
        d["levels"][lid] = {"axis": spec["axis"], "dim": spec["dim"], "from": spec["from"],
                            "tag": "edge" if spec.get("tag") == "edge" else "own"}
    allowed_views = ("profile",) if raw["kind"] == "turned" else ("top", "side", "end")
    for view, spec in (raw.get("views") or {}).items():
        if view not in allowed_views or not isinstance(spec, dict):
            raise D.DesignError("Непознат изглед.")
        a, b = D.VIEW_AXES[view]
        pts = []
        for row in spec.get("pts") or []:
            u, v, r = (list(row) + [None])[:3]
            if not (level_ok(d, u, a) and level_ok(d, v, b) and (r is None or r in d["dims"])):
                raise D.DesignError("Непознат ъгъл на очертание.")
            pts.append([u, v, r])
        if not 3 <= len(pts) <= MOST_POINTS:
            raise D.DesignError("Очертанието трябва да има поне 3 ъгъла.")
        d["views"][view] = {"pts": pts, **({"free": True} if spec.get("free") else {}),
                            **({"round": True} if spec.get("round") and view != "profile" else {})}  # fmt: skip
        if spec.get("curve") and view != "profile":
            corners = spec.get("corners") or []
            if not isinstance(corners, list) or not all(isinstance(i, int) and 0 <= i < len(pts) for i in corners):
                raise D.DesignError("Непознат ъгъл на очертание.")
            d["views"][view] |= {"curve": True, "free": True, "corners": sorted(set(corners)),
                                 "arcs": clean_arcs(spec.get("arcs"), corners)}  # fmt: skip
            if type(spec.get("teeth")) is int and 4 * spec["teeth"] == len(pts):
                d["views"][view]["teeth"] = spec["teeth"]
    for f in (raw.get("features") or [])[:60]:
        t = f.get("t") if isinstance(f, dict) else None
        if t not in FEATURE_KEYS or not D.DIM_ID.match(str(f.get("id", ""))):
            raise D.DesignError("Непознат елемент.")
        g = {"id": f["id"], "t": t}
        for key in FEATURE_KEYS[t]:
            if f.get(key) is not None:
                if f[key] not in d["dims"]:
                    raise D.DesignError("Елемент с непознат размер.")
                g[key] = f[key]
        if t == "split":
            if not level_ok(d, f.get("at"), "x"):
                raise D.DesignError("Непозната граница между части.")
            g.update({"axis": "x", "at": f["at"], "view": "top"})
            if f.get("at2") is not None:
                if not level_ok(d, f["at2"], "x"):
                    raise D.DesignError("Непозната граница между части.")
                g["at2"] = f["at2"]
            d["features"].append(g)
            continue
        if f.get("on") is not None:  # повърхността, от която се мери дълбочината (levels.py)
            if not (isinstance(f["on"], str) and D.DIM_ID.match(f["on"])):
                raise D.DesignError("Непозната повърхност под елемент.")
            g["on"] = f["on"]
            if f.get("up"):
                g["up"] = True
        if f.get("islands") is not None:  # издатините, около които се маха (levels.py)
            ids = f["islands"]
            if not (isinstance(ids, list) and len(ids) <= 60 and all(isinstance(i, str) and D.DIM_ID.match(i) for i in ids)):
                raise D.DesignError("Непознати издатини.")
            g["islands"] = list(ids)
        if t == "layer":
            if f.get("face") not in D.FACES or "depth" not in g:
                raise D.DesignError("Непознато стъпало.")
            g["axis"], g["side"] = D.FACES[f["face"]]
            g["face"] = f["face"]
            if f.get("thick"):
                g["thick"] = True
            if f.get("view") in D.VIEW_AXES:
                g["view"] = f["view"]
            d["features"].append(g)
            continue
        if t == "round":  # кръгло тяло по снимката отгоре (D.add_round)
            prof = f.get("profile")
            if not (isinstance(prof, list) and 3 <= len(prof) <= 400 and level_ok(d, f.get("y"), "y")):
                raise D.DesignError("Непознато кръгло тяло.")
            rows = []
            for q in prof:
                if not (isinstance(q, (list, tuple)) and len(q) == 2 and all(isinstance(x, (int, float)) for x in q)):
                    raise D.DesignError("Непознато кръгло тяло.")
                rows.append([min(max(float(q[0]), 0.0), 1.0), min(max(float(q[1]), 0.0), 1.0)])
            g.update({"y": f["y"], "profile": rows, "view": "top"})
            fx = f.get("fin_x")
            if isinstance(fx, list) and len(fx) == 2 and all(isinstance(x, (int, float)) for x in fx):
                g["fin_x"] = sorted(min(max(float(x), 0.0), 1.0) for x in fx)
            d["features"].append(g)
            continue
        if t == "turn":  # кръгло тяло по височината (turn.py)
            g |= clean_turn(f)
            d["features"].append(g)
            continue
        if t in ("fillet", "chamfer"):
            if f.get("edges") not in D.EDGE_SETS:
                raise D.DesignError("Непознати ръбове.")
            g["edges"] = f["edges"]
            if ("r" if t == "fillet" else "c") not in g:
                raise D.DesignError("Липсва размер на заобляне или фаска.")
        else:
            if f.get("axis") not in ("x", "y", "z") or f.get("side") not in ("+", "-"):
                raise D.DesignError("Непозната посока на елемент.")
            g["axis"], g["side"] = f["axis"], f["side"]
            if f.get("face") in D.FACES:
                g["face"] = f["face"]
            if f.get("view") in D.VIEW_AXES:
                g["view"] = f["view"]
            a, b = D.plane_axes(g["axis"])
            for key, ax in (("u", a), ("v", b)):
                p = f.get(key) or {}
                if not level_ok(d, p.get("lvl"), ax) or p.get("anchor") not in ("min", "max", "center"):
                    raise D.DesignError("Непознато положение на елемент.")
                g[key] = {"lvl": p["lvl"], "anchor": p["anchor"]}
            need = {"hole": ("d",), "rect": ("w", "h"), "slot": ("len", "w")}[t]
            if any(k not in g for k in need):
                raise D.DesignError("Липсва размер на елемент.")
            if t == "slot":
                g["angle"] = 90 if f.get("angle") == 90 else 0
            if t == "rect" and f.get("shape") is not None:
                g["shape"], g["corners"] = clean_shape(f.get("shape"), f.get("corners"))
                g["arcs"] = clean_arcs(f.get("arcs"), g["corners"])
            if f.get("kind") in D.DETAIL_TITLE:  # детайл по стената (assemble.add_detail)
                g["kind"] = f["kind"]
            if t == "rect" and f.get("port") in PT.PORTS:  # стандартен порт (assemble.add_port): с езичето
                if not g.get("depth"):
                    raise D.DesignError("Порт без дълбочина.")
                g["port"], g["turned"], g["flip"] = f["port"], bool(f.get("turned")), bool(f.get("flip"))
            if f.get("boss"):  # издатина (assemble.add_boss): навън, с височина
                if not g.get("depth"):
                    raise D.DesignError("Издатина без височина.")
                g["boss"], g["outside"] = True, bool(f.get("outside"))
            if f.get("keep"):
                g["keep"] = True
            if f.get("tilt") is not None:  # наклонена повърхност (levels.py)
                g["tilt"], g["keep"] = clean_tilt(d, t, f["tilt"]), True
            if t == "rect" and f.get("over"):  # страните му са на ръба на детайла: изрязването излиза извън него
                if not (isinstance(f["over"], list) and set(f["over"]) <= {"u-", "u+", "v-", "v+"}):
                    raise D.DesignError("Непознат изрез.")
                g["over"] = sorted(set(f["over"]))
            if t == "rect" and f.get("open"):  # канал до стената (assemble.add_notch)
                o = f["open"]
                if not (isinstance(o, dict) and len(o) == 1 and next(iter(o)) in ("u", "v")
                        and next(iter(o.values())) in ("+", "-")):  # fmt: skip
                    raise D.DesignError("Непознат канал.")
                g["open"] = dict(o)
            if t == "hole" and f.get("thread"):
                g["thread"] = re.sub(r"[^A-Za-z0-9.,x×/ -]", "", str(f["thread"]))[:12]
            if f.get("polar") is not None:  # на окръжност: в края на цилиндъра (cylinder.py) или наредени в кръг (circle.py)
                pol = f["polar"]
                real = lambda x: isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)  # noqa: E731
                if not (t == "hole" and (raw["kind"] != "turned" or g["axis"] == "x") and isinstance(pol, dict)
                        and pol.get("pcd") in d["dims"] and real(pol.get("a"))
                        and (pol.get("n") is None or real(pol["n"]) and 3 <= pol["n"] <= 99)):  # fmt: skip
                    raise D.DesignError("Непознато положение на отвор.")
                g["polar"] = {"pcd": pol["pcd"], "a": round(float(pol["a"]) % 360, 3)}
                if pol.get("n"):
                    g["polar"]["n"] = int(pol["n"])
        d["features"].append(g)
    surfaces(d)
    return d


def surfaces(d: dict) -> None:
    """Проверява повърхностите, от които се мерят дълбочините: стъпало или издатина на същата стена, без кръг."""
    byid = {f["id"]: f for f in d["features"]}
    for f in d["features"]:
        g, seen = f, {f["id"]}
        while g.get("on"):
            on = byid.get(g["on"])
            if on is None or on["id"] in seen or not (on["t"] == "layer" or on.get("keep")) \
                    or (on["axis"], on["side"]) != (f["axis"], f["side"]):  # fmt: skip
                raise D.DesignError("Непозната повърхност под елемент.")
            seen.add(on["id"])
            g = on


MOST_POINTS = 400  # на едно очертание (trace.POINTS)


def clean_tilt(d: dict, t: str, tilt) -> dict:
    """Накъде е наклонът и колко под стената са двата му края: поне единият е размер."""
    ends = [tilt.get(k) for k in ("lo", "hi")] if isinstance(tilt, dict) else []
    known = [i for i in ends if i is not None]
    if t != "rect" or not known or tilt.get("along") not in ("u", "v") or not all(isinstance(i, str) and i in d["dims"] for i in known):
        raise D.DesignError("Непознат наклон.")
    return {"along": tilt["along"], "lo": ends[0], "hi": ends[1]}


def clean_arcs(arcs, corners) -> list[int]:
    """Кои от ъглите започват дъга (trace.lined): само измежду самите ъгли."""
    known = set(corners or [])
    return sorted({i for i in arcs if type(i) is int and i in known}) if isinstance(arcs, list) else []


def clean_shape(shape, corners) -> tuple[list, list]:
    """Формата на отвор по снимката: точки (дял от ширината и височината, 0..1) и индексите на острите ъгли."""
    if not isinstance(shape, list) or not 3 <= len(shape) <= MOST_POINTS:
        raise D.DesignError("Непозната форма на отвор.")
    pts = []
    for q in shape:
        if not (isinstance(q, (list, tuple)) and len(q) == 2 and all(isinstance(x, (int, float)) for x in q)):
            raise D.DesignError("Непозната форма на отвор.")
        a, b = float(q[0]), float(q[1])
        if not (0 <= a <= 1 and 0 <= b <= 1):
            raise D.DesignError("Непозната форма на отвор.")
        pts.append([round(a, 5), round(b, 5)])
    cs = corners if isinstance(corners, list) else []
    cs = sorted({int(c) for c in cs if isinstance(c, int) and not isinstance(c, bool) and 0 <= c < len(pts)})
    return pts, cs


FRAC = re.compile(r"^[xyz]~(0(\.\d{1,6})?|1(\.0{1,6})?)\Z")


def level_ok(d: dict, lvl, axis: str) -> bool:
    if not isinstance(lvl, str):
        return False
    if lvl in (f"{axis}0", f"{axis}c", D.end_level(axis)):
        return True
    if FRAC.match(lvl):
        return lvl[0] == axis
    return lvl in d["levels"] and d["levels"][lvl]["axis"] == axis


# --- Кодът ---------------------------------------------------------------------------------------------------------

HELPERS = '''
def plane(axis, at):
    """Равнина, перпендикулярна на оста `axis` при координата `at`, с изтегляне в положителна посока по оста
    (по Y: от `at` надолу към по-малки Y). Локалните оси: XY за Z, XZ за Y, YZ за X."""
    if axis == "z":
        return cq.Plane((0, 0, at), (1, 0, 0), (0, 0, 1))
    if axis == "y":
        return cq.Plane((0, at, 0), (1, 0, 0), (0, -1, 0))
    return cq.Plane((at, 0, 0), (0, 1, 0), (1, 0, 0))


def tidy(pts):
    """Без повторените ъгли (размер 0: стъпалото го няма) и без ъглите по права линия."""
    pts = [p for k, p in enumerate(pts) if math.dist(p[:2], pts[k - 1][:2]) > 1e-6] or pts[:1]
    k = 0
    while len(pts) > 3 and k < len(pts):
        a, b, c = pts[k - 1], pts[k], pts[(k + 1) % len(pts)]
        cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
        if abs(cross) < 1e-9 * max(1.0, math.dist(a[:2], c[:2]) ** 2):
            pts.pop(k)
            k = 0
        else:
            k += 1
    return pts


def outline(pl, pts):
    """Затворено очертание от ъгли (u, v, радиус) в равнината `pl`; радиус > 0 заобля ъгъла с дъга, допирателна
    към двете страни."""
    pts = tidy(list(pts))
    n = len(pts)

    def corner(k):
        u, v, r = pts[k]
        if r <= 0:
            return (u, v), None, (u, v)
        pu, pv, _ = pts[k - 1]
        nu, nv, _ = pts[(k + 1) % n]
        a, b = (pu - u, pv - v), (nu - u, nv - v)
        la, lb = math.hypot(*a), math.hypot(*b)
        a, b = (a[0] / la, a[1] / la), (b[0] / lb, b[1] / lb)
        ang = math.acos(max(-1.0, min(1.0, a[0] * b[0] + a[1] * b[1])))
        t = r / math.tan(ang / 2)
        bis = (a[0] + b[0], a[1] + b[1])
        lbis = math.hypot(*bis)
        c = r / math.sin(ang / 2)
        mid = (u + bis[0] / lbis * (c - r), v + bis[1] / lbis * (c - r))
        return (u + a[0] * t, v + a[1] * t), mid, (u + b[0] * t, v + b[1] * t)

    cs = [corner(k) for k in range(n)]
    wp = cq.Workplane(pl).moveTo(*cs[0][2])
    here = cs[0][2]
    for k in list(range(1, n)) + [0]:
        p1, mid, p2 = cs[k]
        if math.dist(here, p1) > 1e-7:
            wp = wp.lineTo(*p1)
        if mid is not None:
            wp = wp.threePointArc(mid, p2)
        here = p2
    return wp.close()


def traced(wp, xy, corners, arcs):
    """Затвореното очертание през точките xy, което се чупи само в `corners`: между два съседни ъгъла без точки помежду
    им е права, от ъглите в `arcs` тръгва дъга (през средната точка), а останалото е гладка крива."""
    n = len(xy)
    if not corners:
        return wp.spline(xy, periodic=True, includeCurrent=False).close()
    wp = wp.moveTo(*xy[corners[0]])
    for a, b in zip(corners, corners[1:] + [corners[0] + n]):
        run = [xy[k % n] for k in range(a + 1, b + 1)]
        if len(run) == 1:
            wp = wp.lineTo(*run[0])
        elif a in arcs:
            (x0, y0), (x1, y1), (x2, y2) = xy[a], run[len(run) // 2 - 1], run[-1]
            bow = abs((x2 - x0) * (y1 - y0) - (y2 - y0) * (x1 - x0))
            flat = bow < 1e-4 * ((x2 - x0) ** 2 + (y2 - y0) ** 2)
            wp = wp.lineTo(x2, y2) if flat else wp.threePointArc((x1, y1), (x2, y2))
        else:
            wp = wp.spline(run, includeCurrent=True)
    return wp.close()


def curve(pl, pts, corners, arcs=()):
    """Очертание по снимката през точките (u, v) в равнината `pl` (traced)."""
    return traced(cq.Workplane(pl), [(u, v) for u, v, *_ in pts], corners, arcs)


def cut_tool(axis, side, u, v, size, depth, sketch):
    """Тяло за изрязване по оста `axis` в (u, v) на стената: през целия детайл (depth None) или до `depth` от
    страната `side` ("+" горе/отзад/вдясно). `sketch(wp)` рисува сечението около (0, 0)."""
    if depth is None:
        lo, hi = -1.0, size + 1.0
    elif side == "+":
        lo, hi = size - depth, size + 1.0
    else:
        lo, hi = -1.0, depth
    at = hi if axis == "y" else lo
    return sketch(cq.Workplane(plane(axis, at)).center(u, v)).extrude(hi - lo)


def volume(wp):
    try:
        return sum(s.Volume() for s in wp.vals() if hasattr(s, "Volume"))
    except Exception:
        return 0.0


NUDGE = (0.0021, 0.0013, 0.0017)  # мм: толкова не се вижда, но две стени вече не са точно една в друга


def whole(wp):
    """Тялото е цяло (без липсващи или пресечени стени)."""
    try:
        return all(s.isValid() for s in wp.vals())
    except Exception:
        return False


def sure(ways, good):
    """Първият опит, който е цяло тяло с възможен обем. При точно допиращи се стени (кръгла дръжка в квадрат със същия
    размер) ядрото понякога мълчаливо връща празно, цялото или скъсано тяло: тогава се опитва с малък допуск и с
    инструмента, преместен с 2 микрона."""
    last = None
    for way in ways:
        try:
            out = way()
        except Exception:
            continue
        if good(volume(out)):
            if whole(out):
                return out
            last = out
    if last is None:
        raise ValueError("boolean operation failed")
    return last


def cut(body, tool):
    """body без tool. Сливането на лицата след рязане понякога не успява (много криви ръбове): тогава без него."""
    a, b = volume(body), volume(tool)
    good = lambda v: a - b - 1e-3 * a <= v <= a * (1 + 1e-6)  # noqa: E731
    return sure([lambda: body.cut(tool), lambda: body.cut(tool, clean=False), lambda: body.cut(tool, clean=False, tol=1e-3),
                 lambda: body.cut(tool.translate(NUDGE)), lambda: body.cut(tool.translate(NUDGE), clean=False)], good)


def common(body, tool, least=0.0):
    """Общото на двете; least: поне толкова от tool се очаква да е в body. Двете са в една кутия и това, което не се
    събира в нея, е общо: ядрото понякога връща здраво тяло само от няколко парчета."""
    a, b = volume(body), volume(tool)
    ends = [s.BoundingBox() for s in (*body.vals(), *tool.vals())]
    room = math.prod(max(getattr(e, k + "max") for e in ends) - min(getattr(e, k + "min") for e in ends) for k in "xyz")
    low = max(least * b, a + b - room * (1 + 1e-3))
    good = lambda v: low < v <= min(a, b) * (1 + 1e-4)  # noqa: E731
    return sure([lambda: body.intersect(tool), lambda: tool.intersect(body), lambda: body.intersect(tool, clean=False),
                 lambda: body.intersect(tool, clean=False, tol=1e-3), lambda: body.intersect(tool.translate(NUDGE)),
                 lambda: body.intersect(tool.translate(NUDGE), clean=False)], good)


def joined(body, more):
    a, b = volume(body), volume(more)
    good = lambda v: max(a, b) * (1 - 1e-4) <= v <= (a + b) * (1 + 1e-4)  # noqa: E731
    return sure([lambda: body.union(more), lambda: body.union(more, clean=False),
                 lambda: body.union(more, clean=False, tol=1e-3), lambda: body.union(more.translate(NUDGE)),
                 lambda: body.union(more.translate(NUDGE), clean=False)], good)


def lower(body, axis, side, size, depth, area, islands):
    """Стената е по-ниска с `depth`: маха се всичко над това ниво в `area` (u, v, сечение; None: цялата стена), а
    издатините `islands` (u, v, сечение, колко е върхът под стената) се връщат от предишното тяло. Рязане около тях
    оставяше слепени стени и тялото се разпадаше."""
    if area is None:
        bb = body.val().BoundingBox()
        span = 2 * max(bb.xmax, bb.ymax, bb.zmax) + 10
        area = (0, 0, lambda wp: wp.rect(span, span))
    out = cut(body, cut_tool(axis, side, area[0], area[1], size, depth, area[2]))
    root = min(0.5, (size - depth) / 2)  # издатината влиза малко в основата
    lost = []
    for k, (u, v, sketch, top) in enumerate(islands):
        if top >= depth:
            continue
        lo, hi = (size - depth - root, size - top) if side == "+" else (top, depth + root)
        at = hi if axis == "y" else lo
        post = sketch(cq.Workplane(plane(axis, at)).center(u, v)).extrude(hi - lo)
        if volume(body) - volume(body.cut(post, clean=False)) < 0.02 * volume(post):
            continue  # там вече няма материал: изрязан е откъм другата стена и няма какво да се връща
        try:
            out = joined(out, common(body, post, 0.02))
        except ValueError:
            lost.append(k)
    if lost:
        error = ValueError("boolean operation failed")
        error.islands = lost
        raise error
    return out


def slope(body, axis, side, u, v, size, sketch, along, middle, long, lo, hi):
    """Наклонена повърхност в сечението `sketch` около (u, v): над нея няма нищо. Тя е права по оста `along` от `lo` под
    стената в началото на дължината `long` (около `middle`) до `hi` в края ѝ."""
    if max(lo, hi) <= 0:
        return body
    tool = cut_tool(axis, side, u, v, size, max(lo, hi), sketch)
    third = next(a for a in "xyz" if a not in (axis, along))
    k, far = (hi - lo) / long, long / 2 + 2.0  # малко извън очертанието от двете страни
    ends = [(middle + s * far, (lo + hi) / 2 + s * far * k) for s in (-1, 1)]
    out = size + 2.0 if side == "+" else -2.0
    pts = [(s, size - t if side == "+" else t) for s, t in ends] + [(s, out) for s, _ in reversed(ends)]
    if along + axis not in ("xy", "xz", "yz"):  # осите на равнината са по азбучен ред
        pts = [(b, a) for a, b in pts]
    bb = tool.val().BoundingBox()
    lo3, hi3 = {"x": (bb.xmin, bb.xmax), "y": (bb.ymin, bb.ymax), "z": (bb.zmin, bb.zmax)}[third]
    at = hi3 + 1 if third == "y" else lo3 - 1
    above = cq.Workplane(plane(third, at)).polyline(pts).close().extrude(hi3 - lo3 + 2)
    return cut(body, common(tool, above))


def round_view(pl, u, v, u0=0.0, v0=0.0):
    """Кръг или елипса, вписани в правоъгълника u x v на равнината `pl` (от u0 до u0 + u и от v0 до v0 + v)."""
    wp = cq.Workplane(pl).center(u0 + u / 2, v0 + v / 2)
    if abs(u - v) < 1e-6:
        return wp.circle(u / 2)
    return wp.ellipse(u / 2, v / 2)


def inside(pts, y0, y1, z0, z1, W, H):
    """Очертанието отстрани (u, v, радиус от 0 до W и H), умалено в правоъгълника y0..y1, z0..z1: сечението на
    по-тесния край, като на тялото (заобленото сечение на флашка)."""
    ky, kz = (y1 - y0) / W, (z1 - z0) / H
    return [(y0 + u * ky, z0 + v * kz, r * min(ky, kz)) for u, v, r in pts]


def boss(body, axis, side, u, v, size, height, sketch, outside):
    """Издатина с очертанието `sketch` в (u, v) на стената `side` по оста `axis`: извън детайла с височина `height`
    (outside: измерената дебелина е без нея), или в него - тогава около нея тялото е по-тънко с толкова."""
    if outside:
        lo, hi = (size, size + height) if side == "+" else (-height, 0.0)
    else:
        lo, hi = (size - height, size) if side == "+" else (0.0, height)
    at = hi if axis == "y" else lo  # равнината по Y изтегля към по-малки Y
    prism = sketch(cq.Workplane(plane(axis, at)).center(u, v)).extrude(hi - lo)
    if outside:
        return joined(body, prism)
    bb = body.val().BoundingBox()
    span = 2 * max(bb.xlen, bb.ylen, bb.zlen) + 2
    layer = cq.Workplane(plane(axis, at)).rect(span, span).extrude(hi - lo)
    return cut(body, cut(layer, prism))


def round_body(top_solid, L, W, H, yc, profile, fin, fin_x=(0.0, 1.0)):
    """Кръгло тяло: профилът (дял от дължината, дял от радиуса H / 2) завъртян около оста по дължината на
    височина H / 2 и при Y = yc; издатината встрани (щипката) - очертанието отгоре с дебелина `fin` около оста,
    между fin_x (дял от дължината)."""
    pts = [(L * x, max(H / 2 * r, 0.02 * H)) for x, r in profile]
    pts = [(0.0, pts[0][1])] + [p for p in pts if 1e-6 < p[0] < L - 1e-6] + [(L, pts[-1][1])]
    wp = cq.Workplane("XY").moveTo(0, 0).lineTo(*pts[0]).spline(pts[1:-1], includeCurrent=True).lineTo(*pts[-1])
    solid = wp.lineTo(L, 0).close().revolve(360, (0, 0, 0), (1, 0, 0)).translate((0, yc, H / 2))
    if fin > 0:
        x0, x1 = L * fin_x[0], L * fin_x[1]
        slab = cq.Workplane(plane("z", H / 2 - fin / 2)).center((x0 + x1) / 2, W / 2).rect(x1 - x0, W + 2).extrude(fin)
        solid = solid.union(top_solid.intersect(slab))
    return solid


def turned(body, axis, u, v, parts, size):
    """Кръгло тяло около оста `axis` през (u, v): между височините на всяко парче [(височина, радиус)] тялото е
    завъртеният профил, а извън тях остава каквото е. Не се пресича с очертанията: те само го допират."""
    span = 4 * size + 2 * max(r for part in parts for _, r in part) + 10
    rest, solids = body, []
    for part in parts:
        lo, hi = part[0][0], part[-1][0]
        at = hi if axis == "y" else lo
        rest = None if hi - lo > size - 1e-6 else cut(rest, cq.Workplane(plane(axis, at)).center(u, v).rect(span, span).extrude(hi - lo))
        pts = [(0.0, lo), *((r, h) for h, r in part), (0.0, hi)]
        solid = cq.Workplane("XZ").polyline(pts).close().revolve(360, (0, 0, 0), (0, 1, 0))
        if axis == "x":
            solid = solid.rotate((0, 0, 0), (0, 1, 0), 90).translate((0, u, v))
        elif axis == "y":
            solid = solid.rotate((0, 0, 0), (1, 0, 0), -90).translate((u, 0, v))
        else:
            solid = solid.translate((u, v, 0))
        solids.append(solid)
    out = rest
    for solid in solids:
        out = solid if out is None or volume(out) <= 1e-6 else joined(out, solid)
    return out


def narrow_end(body, sign, x_bottom, x_top, section):
    """По-тесен край по дължината ("+" отдясно, "-" отляво): тялото свършва по наклонената равнина от x_bottom на
    долната страна до x_top на горната, а отвъд нея остава само сечението `section` (функция от равнина X)."""
    bb = body.val().BoundingBox()
    lo, hi = bb.zmin, bb.zmax
    k = (x_top - x_bottom) / max(hi - lo, 1e-9)
    far = bb.xmax + 1 if sign == "+" else bb.xmin - 1
    pts = [(x_bottom - k, lo - 1), (far, lo - 1), (far, hi + 1), (x_top + k, hi + 1)]
    zone = cq.Workplane(plane("y", bb.ymax + 1)).polyline(pts).close().extrude(bb.ymax - bb.ymin + 2)
    keep = section(plane("x", bb.xmin - 1)).extrude(bb.xmax - bb.xmin + 2)
    return cut(body, cut(zone, keep))


def shaped(w, h, pts, corners, arcs=()):
    """Отвор по формата от снимката, вписан в правоъгълника w x h около (0, 0): точките са дял от него (traced)."""
    return lambda wp: traced(wp, [((a - 0.5) * w, (b - 0.5) * h) for a, b in pts], corners, arcs)


def rounded_rect(w, h, r):
    def draw(wp):
        if r and r > 0:
            return wp.placeSketch(cq.Sketch().rect(w, h).vertices().fillet(min(r, w / 2 - 1e-3, h / 2 - 1e-3)))
        return wp.rect(w, h)
    return draw


def std_port(body, axis, side, u, v, size, w, h, depth, spec, turned=False, flip=False):
    """Стандартен порт (USB) в (u, v) на стената: отворът w x h (по стандарта: заоблените ъгли или скосеното дъно
    на micro-USB) с дълбочина depth и езичето вътре, от дъното към отвора. turned: портът е изправен (дългата
    страна по v); flip: езичето (и широката страна на micro-USB) е към по-малките координати."""
    s = -1.0 if flip else 1.0

    def opening(wp):
        if not spec.get("bottom"):
            return rounded_rect(w, h, spec.get("r"))(wp)
        long_, short = (h, w) if turned else (w, h)
        c = (long_ - spec["bottom"]) / 2  # скосеното (45 градуса) от двете страни на дъното
        pts = [(-long_ / 2, s * short / 2), (long_ / 2, s * short / 2), (long_ / 2, s * (c - short / 2)),
               (spec["bottom"] / 2, -s * short / 2), (-spec["bottom"] / 2, -s * short / 2),
               (-long_ / 2, s * (c - short / 2))]
        if turned:
            pts = [(y, x) for x, y in pts]
        return wp.polyline(pts).close()

    body = cut(body, cut_tool(axis, side, u, v, size, depth, opening))
    t = spec["tongue"]
    length = min(t["len"], depth - 0.2)
    if length <= 0:
        return body
    tw, tt = (t["t"], t["w"]) if turned else (t["w"], t["t"])
    du, dv = (s * t["off"], 0.0) if turned else (0.0, s * t["off"])
    sk = rounded_rect(tw, tt, t.get("r"))
    deep = cut_tool(axis, side, u + du, v + dv, size, depth + 0.3, sk)  # 0,3 мм в стената: езичето е от нея
    tongue = deep.cut(cut_tool(axis, side, u + du, v + dv, size, depth - length, sk))
    return joined(body, tongue)
'''


def num(v: float) -> str:
    return repr(round(float(v), 4))


class Step(str):
    """Ред от кода, който строи елемента (или изгледа) owner."""

    owner: str


def step(owner: str, text: str) -> Step:
    s = Step(text)
    s.owner = owner
    return s


def code(d: dict, owners: dict | None = None) -> str:
    """part.py за описанието (вече проверено от clean и check). owners: попълва се с {номер на ред: елементът му}."""
    lines = ['"""CAD модел от Orbitize (инженерен режим): размерите са в мм.', ""]
    est = [i for i in D.used_dims(d) if d["dims"][i]["src"] not in D.KNOWN]
    lines.append("Всички размери са измерени с шублер." if not est else
                 "Размерите с „оценено“ са от снимките, а не от шублера: проверете ги преди изработка.")  # fmt: skip
    lines += ["Промяна на число по-долу и ново изпълнение (CadQuery) дава новия детайл.", '"""', "",
              "import math", "", "import cadquery as cq", "", "# --- Размери (мм) ---"]  # fmt: skip
    for i in D.used_dims(d):
        dim = d["dims"][i]
        src = {"measured": "измерено", "skipped": "оценено от снимките", "photo": "оценено от снимките",
               "standard": "по стандарта"}[dim["src"]]
        lines.append(f"{i} = {num(dim['v'])}  # {_txt(dim['name'], 60)} ({src})")
    lines += ["", "# --- Нива: разстояния от началото на оста ---"]
    names = {}
    for lid, spec in d["levels"].items():
        if spec["dim"] not in d["dims"]:
            continue
        tot = axis_total_expr(d, spec["axis"])
        expr = {"start": spec["dim"], "end": f"{tot} - {spec['dim']}", "diameter": f"{spec['dim']} / 2"}[spec["from"]]
        names[lid] = lid
        lines.append(f"{lid} = {expr}")
    lines += [HELPERS, "", "# --- Тяло ---"]

    def lv(lvl: str) -> str:
        if lvl in names:
            return names[lvl]
        ax, rest = lvl[0], lvl[1:]
        if rest == "0":
            return "0.0"
        if lvl == D.end_level(ax) or rest in ("L", "W", "H", "D"):
            return axis_total_expr(d, ax)
        if rest == "c":
            return f"{axis_total_expr(d, ax)} / 2"
        if rest[:1] == "~":
            return f"{axis_total_expr(d, ax)} * {rest[1:]}"
        return names[lvl]

    def pts_expr(view: str) -> str:
        rows = [f"({lv(u)}, {lv(v)}, {r or '0.0'})" for u, v, r in d["views"][view]["pts"]]
        return "[" + ", ".join(rows) + "]"

    if d["kind"] == "turned":
        lines.append(f"profile = {pts_expr('profile')}  # (по оста X, радиус)")
        lines.append("body = (outline(plane('z', 0), profile).revolve(360, (0, 0, 0), (1, 0, 0))")
        lines.append("        .translate((0, D / 2, D / 2)))  # оста по средата на кутията D x D")
    else:
        parts = []
        for view, axis, size in (("top", "z", "H"), ("side", "y", "W"), ("end", "x", "L")):
            spec = d["views"].get(view)
            if not spec or (is_box(view, spec) and not spec.get("round")):
                continue
            at = "W" if axis == "y" else "0"
            if spec.get("round"):
                a, b = (D.AXIS_TOTAL[k] for k in D.VIEW_AXES[view])
                lines.append(step(f"view:{view}", f"{view}_solid = round_view(plane('{axis}', {at}), {a}, {b})"
                                  f".extrude({size})  # {D.VIEW_NAME[view]}: кръг/елипса"))  # fmt: skip
            elif spec.get("curve"):
                lines.append(f"{view} = {pts_expr(view)}  # {D.VIEW_NAME[view]}: гладка форма по снимката")
                lines.append(step(f"view:{view}", f"{view}_solid = curve(plane('{axis}', {at}), {view}, "
                                  f"{marks_expr(spec)}).extrude({size})"))  # fmt: skip
            else:
                lines.append(f"{view} = {pts_expr(view)}  # {D.VIEW_NAME[view]}")
                lines.append(step(f"view:{view}", f"{view}_solid = outline(plane('{axis}', {at}), {view}).extrude({size})"))
            parts.append(view)
        if not parts:
            lines.append("body = cq.Workplane(plane('z', 0)).moveTo(L / 2, W / 2).rect(L, W).extrude(H)")
        else:
            lines.append(step(f"view:{parts[0]}", f"body = {parts[0]}_solid"))
            for p in parts[1:]:
                lines.append(step(f"view:{p}", f"body = common(body, {p}_solid)"))
        for n in D.narrow_ends(d):
            lines += narrow_lines(d, n, lv)
        for f in d["features"]:
            if f["t"] == "round" and D.present(d, f):
                prof = ", ".join(f"({num(x)}, {num(r)})" for x, r in f["profile"])
                fin = f.get("fin") if f.get("fin") and not D.zero(d, f.get("fin")) else "0.0"
                fx = f.get("fin_x") or [0.0, 1.0]
                lines += ["", "# --- Кръгло тяло по снимката отгоре: профилът е дял от дължината и от радиуса ---",
                          f"round_profile = [{prof}]",
                          f"body = round_body(body, L, W, H, {lv(f['y'])}, round_profile, {fin}, "
                          f"({num(fx[0])}, {num(fx[1])}))"]
        for f in d["features"]:
            if f["t"] == "turn":
                a, b = (axis_total_expr(d, q) for q in D.plane_axes(f["axis"]))
                size = axis_total_expr(d, f["axis"])
                parts = ", ".join("[" + ", ".join(f"({size} * {num(x)}, ({a} + {b}) / 2 * {num(r)})" for x, r in part) + "]" for part in f["profile"])
                lines += ["", "# --- Кръгло тяло: профилът (височина, радиус) е завъртян около оста ---", f"turn_profile = [{parts}]",
                          step(f["id"], f"body = turned(body, '{f['axis']}', {a} * {num(f['c'][0])}, {b} * {num(f['c'][1])}, turn_profile, {size})")]
    feats = [f for f in d["features"] if D.present(d, f)]  # с размер 0 ги няма
    edge_feats = [f for f in feats if f["t"] in ("fillet", "chamfer")]
    byid = {f["id"]: f for f in feats}
    levels = [f for f in feats if f["t"] == "layer" or f.get("islands") or f.get("keep")]
    cut_feats = [f for f in feats if f["t"] in ("rect", "slot") and f not in levels]
    holes = [f for f in feats if f["t"] == "hole" and f not in levels]
    if edge_feats:
        lines += ["", "# --- Заобляния и фаски ---"]
        for f in edge_feats:
            op = f"fillet({f['r']})" if f["t"] == "fillet" else f"chamfer({f['c']})"
            if f["edges"] == "flat":  # до половината от дебелината (точно половината OpenCascade не може)
                op = f"fillet(min({f['r']}, H * 0.49))" if f["t"] == "fillet" else f"chamfer(min({f['c']}, H * 0.49))"
            lines.append(f"body = {edge_select('body', f['edges'], d['kind'])}.{op}  # {D.label(d, f)}")
    if levels:
        lines += ["", "# --- Нива: стъпала, джобове и издатините в тях ---"]
        for f in levels:
            if f.get("keep"):
                continue  # строи се със стъпалото или джоба, в който е
            keep = "[" + ", ".join(area_expr(byid[i], lv)[:-1] + f", {top_expr(d, byid[i])})"
                                   for i in f.get("islands") or [] if i in byid) + "]"  # fmt: skip
            area = "None" if f["t"] == "layer" else area_expr(f, lv)
            lines.append(step(f["id"], f"body = lower(body, '{f['axis']}', '{f['side']}', "
                              f"{axis_total_expr(d, f['axis'])}, {D.depth_expr(d, f) or 'None'}, {area}, {keep})"
                              f"  # {_txt(D.label(d, f), 80)}"))  # fmt: skip
        for f in levels:
            if f.get("tilt"):
                t = f["tilt"]
                axis = D.plane_axes(f["axis"])["uv".index(t["along"])]
                lines.append(step(f["id"], f"body = slope(body, '{f['axis']}', '{f['side']}', {pos_expr(f, 'u', lv)}, {pos_expr(f, 'v', lv)}, "
                                  f"{axis_total_expr(d, f['axis'])}, {sketch_expr(f)}, '{axis}', {pos_expr({k: v for k, v in f.items() if k != 'over'}, t['along'], lv)}, "
                                  f"{f['w'] if t['along'] == 'u' else f['h']}, {t['lo'] or '0.0'}, {t['hi'] or '0.0'})"
                                  f"  # {_txt(D.label(d, f), 80)}"))  # fmt: skip
    for title, group in (("Изрези, джобове и канали", cut_feats), ("Отвори", holes)):
        if not group:
            continue
        lines += ["", f"# --- {title} ---"]
        for f in group:
            a, b = D.plane_axes(f["axis"])
            u = pos_expr(f, "u", lv)
            v = pos_expr(f, "v", lv)
            size = axis_total_expr(d, f["axis"])
            depth = D.depth_expr(d, f) or "None"
            if f["t"] == "rect" and f.get("port"):  # стандартен порт: отворът и езичето вътре
                spec = PT.PORTS[f["port"]]
                spec = {k: spec[k] for k in ("r", "bottom", "tongue") if k in spec}
                note = D.label(d, f) + (f", {D.face_name(d, f['face'])}" if f.get("face") else "")
                lines.append(step(f["id"], f"body = std_port(body, '{f['axis']}', '{f['side']}', {u}, {v}, {size}, "
                                  f"{f['w']}, {f['h']}, {depth}, {spec!r}, {f.get('turned', False)}, "
                                  f"{f.get('flip', False)})  # {_txt(note, 80)}"))  # fmt: skip
                continue
            sk = sketch_expr(f)
            note = D.label(d, f) + (f", {D.face_name(d, f['face'])}" if f.get("face") else "")
            if f.get("boss") and f.get("depth"):  # издатина (камерата на телефон): навън от стената си
                lines.append(step(f["id"], f"body = boss(body, '{f['axis']}', '{f['side']}', {u}, {v}, {size}, "
                                  f"{depth}, {sk}, {bool(f.get('outside'))})  # {_txt(note, 70)}"))  # fmt: skip
                continue
            lines.append(step(f["id"], f"body = cut(body, cut_tool('{f['axis']}', '{f['side']}', {u}, {v}, {size}, "
                              f"{depth}, {sk}))  # {_txt(note, 80)}"))  # fmt: skip
    splits = [f for f in feats if f["t"] == "split"]
    if splits:
        lines += ["", "# --- Части (например капачка и тяло): отделни тела ---"]
        for f in splits:
            if f.get("at2"):  # по диагонал: на горната страна при at, на долната при at2
                top, low, h = lv(f["at"]), lv(f["at2"]), axis_total_expr(d, "z")
                lines.append(f"body = body.copyWorkplane(cq.Workplane(cq.Plane(({low}, 0, 0), (0, 1, 0), ({h}, 0, "
                             f"-({top} - {low}))))).split(keepTop=True, keepBottom=True)")  # fmt: skip
            else:
                lines.append(f"body = body.copyWorkplane(cq.Workplane(plane('x', {lv(f['at'])}))).split(keepTop=True, "
                             "keepBottom=True)")  # fmt: skip
    if d.get("upright"):  # изправен цилиндър: оста X (от дъното) става Z, дъното е на масата
        lines += ["", "# --- Изправен: дъното на масата (Z = 0), оста нагоре ---",
                  "body = body.rotate((0, 0, 0), (0, 1, 0), -90).translate((D, 0, 0))"]
    lines += ["", "result = body", ""]
    if owners is not None:
        at = 1
        for ln in lines:
            if isinstance(ln, Step):
                owners[at] = ln.owner
            at += ln.count("\n") + 1
    return "\n".join(lines)


def sketch_expr(f: dict) -> str:
    """Сечението на елемент като код (функция, която го рисува около (0, 0))."""
    if f["t"] == "hole":
        return f"lambda wp: wp.circle({f['d']} / 2)"
    if f["t"] == "slot":
        return f"lambda wp: wp.slot2D({f['len']}, {f['w']}, {f.get('angle', 0)})"
    if f.get("shape"):
        return f"shaped({f['w']}, {f['h']}, {f['shape']}, {marks_expr(f)})"
    if f.get("open"):  # канал до стената: изрязването излиза OPEN мм извън нея
        key = next(iter(f["open"]))
        w = f"{f['w']} + {2 * OPEN:g}" if key == "u" else f["w"]
        h = f"{f['h']} + {2 * OPEN:g}" if key == "v" else f["h"]
        return f"rounded_rect({w}, {h}, 0.0)"
    if f.get("over"):
        w = f["w"] + f" + {OPEN * sum(s[0] == 'u' for s in f['over']):g}"
        h = f["h"] + f" + {OPEN * sum(s[0] == 'v' for s in f['over']):g}"
        return f"rounded_rect({w}, {h}, 0.0)"
    return f"rounded_rect({f['w']}, {f['h']}, {f.get('r') or '0.0'})"


def marks_expr(spec: dict) -> str:
    """Ъглите на очертание по снимката и кои от тях започват дъга, като аргументи на curve и shaped."""
    return f"{spec.get('corners') or []}" + (f", {spec['arcs']}" if spec.get("arcs") else "")


def top_expr(d: dict, f: dict) -> str:
    """Колко под стената е върхът на издатината, като код; на наклонена - по-високият ѝ край."""
    if f.get("tilt"):
        ends = [f["tilt"][k] for k in ("lo", "hi")]
        return f"min({', '.join(ends)})" if all(ends) else "0.0"
    return D.depth_expr(d, f) or "0.0"


def area_expr(f: dict, lv) -> str:
    return f"({pos_expr(f, 'u', lv)}, {pos_expr(f, 'v', lv)}, {sketch_expr(f)})"


def axis_total_expr(d: dict, axis: str) -> str:
    if axis == "r":
        return "(D / 2)"
    if d["kind"] == "turned" and axis in "yz":
        return "D"
    return D.AXIS_TOTAL[axis]


def present_item(d: dict, item_id: str) -> bool:
    """Разпознатото, което е в построения модел: елемент с размер 0 (махнат) го няма в отчета."""
    f = next((f for f in d["features"] if f["id"] == item_id), None)
    return f is None or D.present(d, f)


def pos_expr(f: dict, key: str, lv) -> str:
    if f.get("over"):  # по-голямото изрязване е отместено към страните, които са на ръба
        off = OPEN / 2 * ((f"{key}+" in f["over"]) - (f"{key}-" in f["over"]))
        inner = pos_expr({k: v for k, v in f.items() if k != "over"}, key, lv)
        return f"({inner} + {off:g})" if off else inner
    p = f[key]
    c = lv(p["lvl"])
    if f.get("polar"):  # на окръжност около (u, v) (D.feature_place); n: мери се между два съседни от толкова отвора
        trig, n = "cos" if key == "u" else "sin", f["polar"].get("n")
        half = f"{f['polar']['pcd']} / " + (f"(2 * math.sin(math.pi / {n}))" if n else "2")
        return f"({c} + {half} * math.{trig}(math.radians({num(f['polar']['a'])})))"
    if f["t"] in ("rect", "slot") and p["anchor"] in ("min", "max"):
        if f["t"] == "rect":
            size = f["w"] if key == "u" else f["h"]
        else:  # канал: дължината е по u при ъгъл 0, иначе по v
            along_u = f.get("angle", 0) == 0
            size = f["len"] if (key == "u") == along_u else f["w"]
        if f.get("open", {}).get(key):  # по-голямото изрязване на канал до стената: средата му е OPEN мм навън
            return f"({c} + {size} / 2 - {OPEN:g})" if p["anchor"] == "min" else f"({c} - {size} / 2 + {OPEN:g})"
        return f"({c} + {size} / 2)" if p["anchor"] == "min" else f"({c} - {size} / 2)"
    return c


def edge_select(body: str, edges: str, kind: str) -> str:
    if edges == "flat":
        return f'{body}.faces(">Z or <Z").edges()'
    if edges == "vertical":
        return f'{body}.edges("|Z")'
    if edges == "top":
        return f'{body}.faces(">Z").edges()'
    if edges == "bottom":
        return f'{body}.faces("<Z").edges()'
    if edges == "ends":
        return f'{body}.faces("<X or >X").edges()'
    return f"{body}.edges()"


def narrow_lines(d: dict, n: dict, lv) -> list[str]:
    """Кодът за по-тесния край (D.narrow_ends): тялото свършва по наклона от стъпалото долу до това горе, а
    по-нататък остава само по-тесният край с умаленото сечение на тялото (или правоъгълно). Без наклон и със
    същото правоъгълно сечение - нищо (очертанията вече го дават)."""
    bottom, top = lv(n["bottom"]), lv(n["top"])
    y0, y1, z0, z1 = lv(n["y"][0]), lv(n["y"][1]), lv(n["z"][0]), lv(n["z"][1])
    end = d["views"].get("end") or {}
    if n["round"] and end.get("round"):
        section = f"lambda pl: round_view(pl, {y1} - {y0}, {z1} - {z0}, {y0}, {z0})"
    elif n["round"] and end.get("curve"):
        section = f"lambda pl: curve(pl, inside(end, {y0}, {y1}, {z0}, {z1}, W, H), {marks_expr(end)})"
    elif n["round"]:
        section = f"lambda pl: outline(pl, inside(end, {y0}, {y1}, {z0}, {z1}, W, H))"
    elif n["bottom"] == n["top"]:
        return []
    else:
        section = (f"lambda pl: cq.Workplane(pl).center(({y0} + {y1}) / 2, ({z0} + {z1}) / 2)"
                   f".rect({y1} - {y0}, {z1} - {z0})")
    where = "отдясно" if n["sign"] == "+" else "отляво"
    return ["", f"# --- По-тесният край {where}: тялото свършва по наклона между стъпалата, после само сечението ---",
            f"body = narrow_end(body, '{n['sign']}', {bottom}, {top}, {section})"]


def is_box(view: str, spec: dict) -> bool:
    """Изгледът е само правоъгълникът на общите размери (сечението с него не променя нищо)."""
    a, b = D.VIEW_AXES[view]
    return {tuple(p) for p in map(tuple, spec["pts"])} == {tuple(p) for p in D.box(a, b)}


# --- Изпълнение и файлове ------------------------------------------------------------------------------------------


def solid(text: str):
    """Изпълнява кода (създаден от `code`, никога от заявка) и връща твърдото тяло."""
    import cadquery as cq

    ns: dict = {}
    exec(compile(text, "part.py", "exec"), ns)  # noqa: S102 (кодът е създаден тук от проверено описание)
    result = ns["result"]
    shape = result.val() if isinstance(result, cq.Workplane) else result
    if isinstance(result, cq.Workplane) and len(result.vals()) > 1:
        shape = cq.Compound.makeCompound(result.vals())
    return shape


def failing(d: dict) -> set[str]:
    """Елементите и изгледите, след които тялото вече не е цяло: кодът се изпълнява ред по ред, а сгрешеният се
    прескача."""
    import ast

    owners: dict[int, str] = {}
    text = code(d, owners)
    ns: dict = {}
    bad: set[str] = set()
    for node in ast.parse(text).body:
        owner = owners.get(node.lineno)
        before = ns.get("body")
        try:
            exec(compile(ast.Module([node], []), "part.py", "exec"), ns)  # noqa: S102 (както solid)
            body = ns.get("body")
            if owner and body is not None and body is not before and not (ns["volume"](body) > 0 and ns["whole"](body)):
                raise ValueError("invalid")
        except Exception as e:  # noqa: BLE001 (OpenCascade)
            if owner is None:
                return bad
            lost = getattr(e, "islands", None)
            if lost:  # без тези издатини, а не без целия джоб: иначе кух детайл става плътен
                ids = {f["id"] for f in d["features"]}
                posts = next(([i for i in f["islands"] if i in ids] for f in d["features"] if f["id"] == owner and f.get("islands")), [])
                if len(posts) > max(lost):
                    bad |= {posts[k] for k in lost}
                    ns["body"] = before
                    continue
            bad.add(owner)
            if owner.startswith("view:"):
                return bad
            ns["body"] = before
    return bad


def mended(d: dict, bad: set[str], adjusted: list[str]) -> dict:
    """Описанието без това, което не може да се построи (с бележка): дъгите и кривите на изглед стават прави, после
    изгледът - правоъгълник, а отвор или джоб се пропуска. По-добре детайл без един джоб, отколкото никакъв."""
    for i in sorted(bad):
        if i.startswith("view:"):
            view = i[5:]
            spec = d["views"][view]
            if spec.get("curve"):
                d["views"][view] = {"pts": [[u, v, None] for u, v, _ in spec["pts"]], "free": True}
                adjusted.append(f"Очертанието {D.VIEW_NAME[view]} е от прави вместо от криви: така се получава цяло тяло.")
            else:
                d = D.remove(d, i)
                adjusted.append(f"Очертанието {D.VIEW_NAME[view]} не може да се построи с тези размери и е взето като правоъгълник.")
            continue
        f = next((f for f in d["features"] if f["id"] == i), None)
        if f:
            where = f" в {D.face_name(d, f['face'])}" if f.get("face") else ""
            adjusted.append(f"{D.label(d, f)}{where}: не може да се построи с тези размери и е пропуснат.")
            d = D.remove(d, i)
    return d


MENDS = 4  # най-много толкова поправки, после грешката


def made(raw: dict, adjusted: list[str] | None = None) -> tuple:
    """(описанието, както се построи, кодът, тялото, бележките). Радиусите, които не се събират, първо се свиват, а това,
    което ядрото не може, се опростява или пропуска (mended)."""
    d = clean(raw)
    adjusted = list(adjusted or []) + D.fit_notes(d, D.fit_radii(d))
    D.check(d)
    for k in range(MENDS + 1):
        try:
            text, shape = solid_with_edges(d, adjusted)
            break
        except D.DesignError:
            bad = failing(d) if k < MENDS else set()
            if not bad:
                raise
            log.warning("не се построи: %s", ", ".join(sorted(bad)))
            d = mended(d, bad, adjusted)
    return d, text, shape, adjusted


def build(raw: dict, out: Path, adjusted: list[str] | None = None) -> dict:
    """Строи детайла в `out`: part.py, part.step, part.stl, part.glb, design.json. Връща отчета. Радиусите, които не
    се събират, първо се свиват (D.fit_radii); adjusted: бележките за вече свитите (service.build)."""
    import cadquery as cq

    d, text, shape, adjusted = made(raw, adjusted)
    out.mkdir(parents=True, exist_ok=True)
    (out / "part.py").write_text(text, encoding="utf-8")
    (out / "design.json").write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    wp = cq.Workplane().add(shape)
    cq.exporters.export(wp, str(out / "part.step"))
    bb = shape.BoundingBox()
    size = max(bb.xlen, bb.ylen, bb.zlen)
    fine = triangulate(shape, size)
    shape.exportStl(str(out / "part.stl"), fine[0], fine[1], relative=False)
    mesh = glb(out / "part.stl", out / "part.glb", shape, fine)
    s = D.summary(d)
    volume = float(shape.Volume())
    if any(v.get("curve") for v in d["views"].values()):  # OpenCascade смята обема на сплайн неточно (до 3%): мрежата
        volume = abs(float(mesh.volume))
    report = {"size_mm": [round(bb.xlen, 3), round(bb.ylen, 3), round(bb.zlen, 3)],
              "volume_mm3": round(volume, 1), "solids": len(shape.Solids()),
              "kind": d["kind"], "measured": len(s["measured"]), "estimated": len(s["estimated"]),
              "estimated_names": [d["dims"][i]["name"] for i in s["estimated"]],
              "elements": [x["text"] for x in D.describe(d) if present_item(d, x["id"])],
              "triangles": int(len(mesh.faces)),
              "adjusted": adjusted}  # fmt: skip
    try:
        report["cut_mm"] = CUT.write(shape, volume, out / "cut.dxf")  # дебелината на листа, None: не е за рязане
    except Exception as e:  # noqa: BLE001 (без него детайлът пак е готов)
        log.warning("контурът за рязане не стана: %r", e)
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
    return report


MOST_FACES = 400_000  # толкова триъгълника стигат и за най-сложния детайл; повече само тежат на телефона


def triangulate(shape, size: float) -> tuple[float, float]:
    """(отклонението в мм, ъгълът) на мрежата: колкото може по-ситна, но не над MOST_FACES (вълнист сплайн на сложен
    профил даваше 1,6 милиона триъгълника и паметта не стигаше)."""
    from OCP.BRep import BRep_Tool
    from OCP.BRepTools import BRepTools
    from OCP.TopLoc import TopLoc_Location

    for k in (1.0, 2.5, 6.0, 15.0):
        tol, angle = max(0.005, size / 4000) * k, min(0.08 * k, 0.5)
        BRepTools.Clean_s(shape.wrapped)
        shape.mesh(tol, angle)
        nets = (BRep_Tool.Triangulation_s(face.wrapped, TopLoc_Location()) for face in shape.Faces())
        if sum(net.NbTriangles() for net in nets if net is not None) <= MOST_FACES:
            break
    return tol, angle


EDGE_TRIES = (1.0, 0.75, 0.5, 0.25, 0.0)  # заоблянето на ръбовете, ако OpenCascade не може с измереното


def solid_with_edges(d: dict, adjusted: list[str]):
    """(кодът, тялото). Заобляне или фаска на ръбовете, което OpenCascade не може да направи (близо до половината
    дебелина при остър вътрешен ъгъл на куката), се намалява на стъпки, накрая без него, с бележка в отчета: моделът
    се строи, вместо да спре на последния въпрос с "намалете го". Без заобляния: грешката както преди."""
    edges = [f for f in d["features"] if f["t"] in ("fillet", "chamfer") and D.present(d, f)]
    keys = {f["r" if f["t"] == "fillet" else "c"] for f in edges}
    orig = {i: D.value(d, i) for i in keys}
    half = min(D.total(d, a) for a in ("x", "y", "z")) / 2  # по-голямо от половината на детайла: грешка, не намаляване
    possible = keys and all(f["edges"] == "flat" or orig[f["r" if f["t"] == "fillet" else "c"]] < half for f in edges)
    error: Exception | None = None
    for k in EDGE_TRIES if possible else (1.0,):
        for i in keys:
            d["dims"][i]["v"] = round(orig[i] * k, 3)
        text = code(d)
        try:
            shape = solid(text)
        except D.DesignError:
            raise
        except Exception as e:  # OpenCascade: заобляне, по-голямо от ръба, и подобни
            error = error or e
            continue
        if shape.isValid() and shape.Volume() > 0:
            if k < 1:
                H = D.total(d, "z")
                for f in edges:
                    i = f["r" if f["t"] == "fillet" else "c"]
                    was = min(orig[i], 0.49 * H) if f["edges"] == "flat" else orig[i]
                    now = f"{D.mm(min(orig[i] * k, was))} мм" if k > 0 else "без него"
                    adjusted.append(f"{D.label(d, f)}: {D.mm(was)} мм не става с това очертание, построено {now}.")
            return text, shape
        error = error or ValueError("invalid")
    for i in keys:
        d["dims"][i]["v"] = orig[i]
    if isinstance(error, ValueError) and str(error) == "invalid":
        raise D.DesignError("Тялото не се получи цяло: проверете размерите на изрезите и заобляниятa.")
    raise D.DesignError(failure_text(d, error)) from error


def failure_text(d: dict, e: Exception) -> str:
    msg = str(e)
    if any(f["t"] == "fillet" for f in d["features"]) and ("fillet" in msg.lower() or "BRep_API" in msg):
        return "Заоблянето не може да се направи с този радиус: намалете го или изберете други ръбове."
    if any(f["t"] == "chamfer" for f in d["features"]) and "chamfer" in msg.lower():
        return "Фаската не може да се направи с този размер: намалете я."
    return "Моделът не се построи с тези размери: проверете дали отворите и изрезите са в детайла."


# Частите в ясно различни цветове (и под силната светлина на прегледа): тялото светлосиво, капачката оранжева
# (цветът на приложението), трета част синя.
PART_COLORS = ([200, 204, 212, 255], [242, 120, 32, 255], [40, 110, 220, 255])


def glb(stl: Path, dest: Path, shape=None, fine: tuple[float, float] | None = None):
    """GLB за прегледа в приложението, в мм: всяко тяло (капачка, тяло) в свой цвят, с нормали, при които острите
    ръбове (над 30°) са остри, а заоблените повърхности гладки. Без нормали прегледът сам решаваше как да осветява, а
    с общи нормали през ръбовете (както при сканиране) детайлът изглеждаше размазан и закръглен. Записва и
    display.ply (същото, за модела в историята: service.build). С shape и stl става едно леко затворено тяло
    (relief.slim)."""
    import numpy as np
    import trimesh

    from .. import mesh as M
    from .relief import slim

    solids = sorted(shape.Solids(), key=lambda x: -x.Volume()) if shape is not None else []
    parts = []
    if len(solids) <= 1:
        parts.append(trimesh.load(stl, force="mesh"))
    else:  # най-голямата част (тялото) е сива, по-малките (капачка) в цвят
        for sol in solids:
            bb = sol.BoundingBox()
            vs, fs = sol.tessellate(*(fine or (max(0.005, max(bb.xlen, bb.ylen, bb.zlen) / 4000), 0.08)))
            parts.append(trimesh.Trimesh(np.array([(v.x, v.y, v.z) for v in vs]), np.array(fs), process=True))
    shown = []
    for m in parts:
        trimesh.repair.fix_normals(m)
    light = [slim([m]) or m for m in parts]
    if shape is not None:  # файлът за печат: едно затворено тяло (релефът вече е такъв)
        solid_mesh = slim(parts)
        if solid_mesh is not None:
            solid_mesh.export(stl)
    for k, m in enumerate(light):
        m.visual = trimesh.visual.ColorVisuals(m, face_colors=np.tile(PART_COLORS[k % len(PART_COLORS)], (len(m.faces), 1)))
        shown.append(trimesh.graph.smooth_shade(m, angle=np.radians(30), facet_minarea=None))
    whole = trimesh.util.concatenate(shown) if len(shown) > 1 else shown[0]
    whole.export(dest.with_name("display.ply"))  # в мм, Z нагоре (за модела в историята: service.build)
    upright = whole.copy()
    upright.apply_transform(M.Y_UP)  # glTF е с Y нагоре: прегледът и историята показват детайла еднакво
    dest.write_bytes(M.glb(upright))
    return whole


BUILD_GB = 4.0  # най-много памет за строенето на един детайл (обикновено под 1)

# --- Отделен процес -------------------------------------------------------------------------------------------------
# Сървърът строи детайла в отделен процес (service.isolated): грешка или срив в OpenCascade при странно описание, или
# твърде дълго строене, спира само този процес, а не сървъра. python -m app.cad.build <заявка.json> <папка>.

if __name__ == "__main__":
    from .. import guard

    guard.limit(BUILD_GB)
    import sys

    req, dest = Path(sys.argv[1]), Path(sys.argv[2])
    task = json.loads(req.read_text(encoding="utf-8"))
    try:
        build(task["design"], dest, task.get("adjusted"))
    except D.DesignError as e:
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "error.json").write_text(json.dumps({"error": str(e)}, ensure_ascii=False), encoding="utf-8")
        sys.exit(3)
