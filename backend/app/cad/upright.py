"""Накъде е обърната всяка снимка отстрани. Приложението казва как да се обърне детайлът за нея, но човек може да го
завърти и иначе, а самото очертание не казва: купа, обърната с дъното нагоре, пак е купа. Кое е горе и кое е ляво, личи на
останалите снимки: всяко стъпало от очертанието отстрани е ръб и на снимката отгоре, точно на мястото си, а измерената
повърхност не може да излиза от него."""

import itertools
import math

import numpy as np
from scipy import ndimage
from shapely import contains_xy
from shapely.geometry import Polygon

from . import design as D
from . import photos as P
from . import rounds as RO
from . import walls as WA

ALIKE = 0.985  # очертание, което обърнато е почти същото: няма какво да се решава
TURNED = 4.0  # с толкова повече точки трябва да е снимката, обърната не както казва приложението
CLEAR = 3.0  # обърнатата води с под толкова: почти наравно, решава дълбочината на всички снимки заедно (settled)
THIN = 2  # за сравнението стига всеки втори пиксел на дълбочината
DEPTH = 16.0  # точки, ако снимките си противоречат e пъти по-малко (верни са и от 12 до 30)
FAR = 5.0  # с толкова точки назад обръщането е изключено и без дълбочината
ENDS = (4.0, 1.5)  # точки за единица съвпадение на краищата отгоре и отпред (photos.same_end); до толкова единици
LINE = (6.0, 0.35, -2.0, 3.0)  # точки за ръб, който личи по част s от дължината си: 6 (s - 0,35), от -2 до 3
LINES = 3.0  # колкото и ръбове да се чакат на една снимка, тя тежи най-много колкото толкова: слаба светлина ги скрива всички
OUT = (0.04, 1.5, 20.0)  # излизане от очертанието: до толкова е шум (дял от размера); % за една точка; най-много %
EDGE = 0.025  # до края на детайла (дял от размера) мрежата го смесва с масата
ALONG = 60  # точки по ръба
PLACES = 400  # места по оста, на които се мери докъде стига детайлът
LEVELS = 300
STEP = (0.02, 0.8)  # стъпало: поне толкова от размера и толкова мм
FLAT = (0.012, 0.2)  # горе до ръба е равно до толкова: иначе е обло и ръб няма
ASIDE = 0.006  # ръбът се търси до толкова встрани (дял от размера)
INNER = 0.016  # по-близо до края на детайла (дял от размера) ръбът не се различава от самия край


def faced(m: dict, fu: bool, fv: bool) -> dict:
    """Картата, както би била с обърнати посоки по u и/или по v (без да се чете наново: само мястото на телефона)."""
    from . import levels as LV

    if not fu and not fv:
        return m
    cam, eu, ev, Z, M = dict(m["cam"]), m["eu"], m["ev"], m["Z"], m["M"]
    if fu:
        eu, Z, M = -eu, Z[::-1], M[::-1]
        cam["a0"] = -cam["a0"] - m["U"] / cam["su"]
    if fv:
        ev, Z, M = -ev, Z[:, ::-1], M[:, ::-1]
        cam["b0"] = -cam["b0"] - m["V"] / cam["sv"]
    return m | {"cam": cam, "eu": eu, "ev": ev, "Z": Z, "M": M, "sign": LV.toward(m["view"], eu, ev)}


def mirrored(v: dict, fu: bool, fv: bool) -> np.ndarray:
    """Очертанието на изгледа, обърнато по u и/или по v."""
    q = np.array(v["outer"], float)
    if fu:
        q[:, 0] = v["U"] - q[:, 0]
    if fv:
        q[:, 1] = v["V"] - q[:, 1]
    return q


def profile(outer: np.ndarray, size: tuple[float, float], along: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(местата по оста along на очертанието, откъде и докъде стига детайлът напряко на нея там)."""
    a, b = size[along], size[1 - along]
    t, h = (np.arange(PLACES) + 0.5) / PLACES * a, (np.arange(LEVELS) + 0.5) / LEVELS * b
    X, Y = np.meshgrid(t, h, indexing="ij")
    inside = contains_xy(Polygon(outer).buffer(0), *((Y, X) if along else (X, Y)))
    some = inside.any(1)
    lo = np.where(some, h[inside.argmax(1)] - b / LEVELS / 2, np.nan)
    hi = np.where(some, h[LEVELS - 1 - inside[:, ::-1].argmax(1)] + b / LEVELS / 2, np.nan)
    return t, lo, hi


def steps(t: np.ndarray, h: np.ndarray, T: float) -> list[tuple[float, float]]:
    """[(мястото, височината на горния ръб)] на стъпалата в профила h, без облите места: там на снимката ръб няма."""
    gap, wide = 4, 8
    jump, least, out, i = np.abs(h[gap:] - h[:-gap]), max(STEP[0] * T, STEP[1]), [], 0
    while i < len(jump):
        if jump[i] < least:
            i += 1
            continue
        j = i
        while j + 1 < len(jump) and jump[j + 1] >= least:
            j += 1
        k = i + int(np.argmax(jump[i : j + 1]))
        up = h[k + gap] > h[k]
        top = h[j + gap : j + gap + wide] if up else h[max(i - wide + 1, 0) : i + 1]
        if len(top) and np.ptp(top) < FLAT[0] * T + FLAT[1]:
            out.append(((t[k] + t[k + gap]) / 2, float(max(h[k], h[k + gap]))))
        i = j + 1
    return out


def camera(m: dict, ends: tuple | None) -> dict:
    """Картата с мястото на телефона според това докъде стига детайлът на всяка височина (levels.reaches)."""
    from . import levels as LV

    if ends is None:
        return m
    (w, h), outer, c = m["shot"]["size"], np.asarray(m["shot"]["outer"], float), m["cam"]
    q = np.c_[outer[:, 0] - w / 2, h / 2 - outer[:, 1]]
    up = [e if m["sign"] > 0 else e[::-1] for e in ends]
    got = LV.framed(np.c_[q @ m["eu"], q @ m["ev"]] / c["fpx"], (c["zc"], c["a0"], c["b0"], c["su"], c["sv"]),
                    ((np.arange(LV.ENDS) + 0.5) / LV.ENDS * m["T"], *up), m["T"])  # fmt: skip
    return m if got is None else m | {"cam": c | dict(zip(("zc", "a0", "b0", "su", "sv"), got))}


def shown(e: RO.Edges, m: dict, i: int, at: float, high: float, span: tuple[float, float]) -> float | None:
    """Каква част от правия ръб на място at по оста i на изгледа, на височина high, личи на снимката; None: той е самият
    край на детайла."""
    from . import levels as LV

    pts = np.empty((ALONG, 2))
    pts[:, i], pts[:, 1 - i] = at, span[0] + (span[1] - span[0]) * np.linspace(0.12, 0.88, ALONG)
    p = LV.to_photo(m, pts, high)
    per = (LV.to_photo(m, pts + 0.2 * np.eye(2)[i], high) - p) / 0.2
    way = np.repeat(WA.unit(p[-1:] - p[:1]), ALONG, 0)
    fine = float(np.median(np.linalg.norm(per, axis=1))) * e.k
    aside = ASIDE * max(m["U"], m["V"])
    q = (p - e.at - 0.5) * e.k
    ok = ndimage.map_coordinates(e.room, [q[:, 1], q[:, 0]], order=0, cval=0.0) > RO.RIM + 2 + INNER * max(m["U"], m["V"]) * fine
    if ok.mean() < 0.4:
        return None
    s = np.arange(-aside, aside + 1e-9, 0.5 / max(fine, 0.2))
    rough = WA.edge(e, p[ok][:, None] + per[ok][:, None] * s[:, None], np.repeat(way[ok][:, None], len(s), 1))
    return float(np.minimum(rough / (2 * e.least), 1).mean(0).max())


def edges(m: dict) -> RO.Edges:
    """Ръбовете на снимката; пазят се при нея, защото после и четенето ги гледа."""
    from . import vision as VI

    if "edges" not in m["shot"]:
        m["shot"]["edges"] = RO.Edges(VI.load(m["photo"]), np.asarray(m["shot"]["outer"], float))
    return m["shot"]["edges"]


def points(m: dict, outers: dict, size: dict, ends: tuple | None, note: list | None = None) -> float:
    """Колко точки дава снимката m на очертанията outers {изглед: в мм}: има ли на нея ръб там, където стъпалата им
    казват, и излиза ли измерената повърхност от тях."""
    axis, plane = m["axis"], D.plane_axes(m["axis"])
    cam, T, seen, weight = camera(m, ends), m["T"], [], []
    limit = np.full(m["Z"].shape, T)
    reach, lack = {}, 0.0
    for view, outer in outers.items():
        axes = D.plane_axes(AXIS[view])
        if axis not in axes:
            continue
        i = 1 - axes.index(axis)  # другата ос на очертанието: тя е и на снимката
        t, lo, hi = profile(outer, (size[axes[0]], size[axes[1]]), i)
        reach[plane.index(axes[i])] = (t, np.nan_to_num(hi if m["sign"] > 0 else T - lo))
    for i, (t, h) in reach.items():
        n = m["Z"].shape[i]
        most = ndimage.maximum_filter1d(np.interp((np.arange(n) + 0.5) / n * t[-1], t, h), 5)
        limit = np.minimum(limit, most[:, None] if i == 0 else most[None, :])
        lack = max(lack, unseen(m, i, np.interp((np.arange(n) + 0.5) / n * t[-1], t, h)))
        for at, high in steps(t, h, T):
            span = (0.0, size[plane[1 - i]])
            if 1 - i in reach:
                s, other = reach[1 - i]
                on = s[other >= high - 0.03 * T]
                if not len(on):
                    continue
                span = (float(on.min()), float(on.max()))
            got = shown(edges(m), cam, i, at, high, span)
            if got is not None:
                seen.append(float(np.clip(LINE[0] * (got - LINE[1]), *LINE[2:])))
                weight.append(min(1.0, (span[1] - span[0]) / (0.3 * max(size.values()))))
                if note is not None:
                    note.append(f"{plane[i]}{at:.0f}@{high:.0f}:{got:.2f}")
    out = np.maximum(np.nan_to_num(m["Z"]) - limit - OUT[0] * T, 0)[m["M"]].sum() / max(m["M"].sum(), 1) / T * 100
    if note is not None:
        note.append(f"out {out:.1f} lack {lack:.1f}")
    lines = float(np.average(seen, weights=weight)) * min(sum(weight), LINES) if sum(weight) > 0 else 0.0
    return lines - (min(out, OUT[2]) + min(lack, OUT[2])) / OUT[1]


def unseen(m: dict, i: int, h: np.ndarray) -> float:
    """Колко (% от височината) по оста i очертанието h е над най-високото, което снимката вижда там: материал, който се
    вижда отстрани, се вижда и отгоре. По самия край мрежата показва по-ниско, той не се брои."""
    Z, n = np.where(m["M"], m["Z"], np.nan), len(h)
    Z, by = Z if i == 0 else Z.T, max(2, round(EDGE * n))
    some = np.isfinite(Z).sum(1) > 0.1 * Z.shape[1]
    top = np.zeros(n)
    top[some] = np.nanpercentile(Z[some], 97, axis=1)
    on = some & (np.arange(n) >= by) & (np.arange(n) < n - by)
    less = np.maximum(ndimage.minimum_filter1d(h, 5) - ndimage.maximum_filter1d(top, 5) - OUT[0] * m["T"], 0)
    return float(less[on].mean() / m["T"] * 100) if on.any() else 0.0


AXIS = {"top": "z", "side": "y", "end": "x"}


def unsure(turned: dict, maps: dict, views: dict, note: dict) -> bool:
    """Обръщането води почти наравно с това, което казва приложението (note: точките на turns)."""
    sides = [v for v in ("side", "end") if v in views]
    way = tuple(turned.get(v, (False, False)) for v in sides)
    return bool(turned) and len(maps) >= 4 and note[way][0] - note[((False, False),) * len(sides)][0] < CLEAR


def clash(maps: dict, views: dict, view: str, f: tuple[bool, bool]) -> float:
    """Колко си противоречат повърхностите от всички снимки, ако изгледът view е обърнат по f. Мястото на телефона е според
    очертанията отстрани, затова за всяка възможност се търси наново."""
    from . import levels as LV
    from . import sculpt as SC

    size = {}
    for m in maps.values():
        size |= dict(zip(D.plane_axes(m["axis"]), (m["U"], m["V"]))) | {m["axis"]: m["T"]}
    way = {n: faced(m, *f) if m["view"] == view else m for n, m in maps.items()}
    by = LV.better_views(views | {view: views[view] | {"outer": mirrored(views[view], *f)}}, way)
    way = {n: m | {"disp": m["disp"][::THIN, ::THIN]} for n, m in LV.reframed(way, by).items()}
    return SC.apart(way, by, tuple(size[a] for a in "xyz"))


def settled(maps: dict, views: dict, note: dict) -> dict:
    """Обръщането (най-много на едната двойка снимки), когато точките (note на turns) не решават: към тях се добавя колко
    по-малко си противоречат повърхностите от всички снимки. Обло тяло (ролетка) няма стъпала, по които да се познае, а
    дълбочината сама бърка при почти еднакви страни."""
    sides, no = [v for v in ("side", "end") if v in views], (False, False)
    plain = note[(no,) * len(sides)][0]
    ways = [(v, f) for v in sides for f in ((False, True), (True, False), (True, True))]
    points = {(v, f): note[k][0] - plain for v, f in ways if (k := tuple(f if x == v else no for x in sides)) in note}
    points = {w: p for w, p in points.items() if p > -FAR}
    if not points:
        return {}
    now = clash(maps, views, sides[0], no)
    total = {w: p + DEPTH * math.log(max(now, 1e-3) / max(clash(maps, views, *w), 1e-3)) for w, p in points.items()}
    best = max(total, key=total.get)
    return dict([best]) if total[best] > 0 else {}


def turns(maps: dict, views: dict, lay: dict | None = None, note: dict | None = None) -> dict[str, tuple[bool, bool]]:
    """{изглед отстрани: (обърнат по u, обърнат по v)} за очертанията, които другите снимки ясно показват обърнати.
    lay: подреждането (photos.layout): при кои обръщания срещуположната снимка пасва еднакво добре на основната и колко
    си приличат краищата отгоре и отпред."""
    from . import levels as LV

    size = {}
    for m in maps.values():
        size |= dict(zip(D.plane_axes(m["axis"]), (m["U"], m["V"]))) | {m["axis"]: m["T"]}
    sides = [v for v in ("side", "end") if v in views]
    if len(size) < 3 or not sides or not maps:
        return {}
    ways = {"top": [(False, False)]}
    for v in sides:
        was = P.largest(Polygon(views[v]["outer"]).buffer(0))
        ways[v] = [(False, False)]
        for f in ((False, True), (True, False), (True, True)):
            if P.iou(was, P.largest(Polygon(mirrored(views[v], *f)).buffer(0))) < ALIKE:
                ways[v].append(f)
    if all(len(ways[v]) == 1 for v in sides):
        return {}

    first = {}  # основната снимка на изгледа: срещуположната гледа другата стена
    for name in P.NAMES:
        if name in maps:
            first.setdefault(maps[name]["view"], maps[name])
    options = {}
    for name, m in maps.items():
        mine = [(a < 0, b < 0) for a, b in (lay or {}).get("alts", {}).get(name, [])]
        opts = [faced(m, *f) for f in {(False, False), *mine}]
        if m is not first[m["view"]]:
            opts = [o for o in opts if o["sign"] == -first[m["view"]]["sign"]] or opts
        options[name] = opts

    ends_match = max((lay or {}).get("ends", {}).values(), default=0.0)  # колко си пасват краищата, както е сега
    ends_match = ENDS[0] * float(np.clip(abs(ends_match) if ends_match < -P.END_EVIDENCE else ends_match, -ENDS[1], ENDS[1]))
    best = None
    for pair in itertools.product(*(ways[v] for v in sides)):
        way = dict(zip(sides, pair))
        outers = {v: mirrored(views[v], *way.get(v, (False, False))) for v in views if v in AXIS}
        now = {v: {"outer": q} for v, q in outers.items()}
        ends, told = {}, []
        total = -TURNED * sum(any(f) for f in pair) - ends_match * way.get("side", (False, False))[0]
        for name, opts in options.items():
            m = opts[0]
            if m["axis"] not in ends:
                ends[m["axis"]] = LV.reaches(now, m["axis"], size)
            got = []
            for o in opts:
                told.append([name])
                got.append(points(faced(o, *way.get(m["view"], (False, False))), outers, size, ends[m["axis"]], told[-1]))
            total += max(got)
        if note is not None:
            note[pair] = (total, told)
        if best is None or total > best[0] + 1e-9:
            best = (total, way)
    return {v: f for v, f in best[1].items() if any(f)}
