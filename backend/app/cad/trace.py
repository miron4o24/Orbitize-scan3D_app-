"""Сложно очертание (стъпала, ребра, скоби: повече ъгли, отколкото може да се измерят) -> прави, дъги и гладки криви.

Сплайн през точките на снимката повтаря и шума ѝ: стената на кутия ставаше вълниста, STEP файлът - 10 MB, а строенето
понякога не успяваше. Тук очертанието се разделя на възможно най-малко прави и дъги (pieces: динамично програмиране, в
което всяко парче струва нещо само по себе си и за отклонението от точките му). Почти хоризонталните и вертикалните
прави стават точно такива, ъглите са пресечните им точки, а заоблянията между тях - допирателни дъги: в STEP файла
стените са равнини, а ъглите цилиндри. Само поредица от дъги една до друга (крива без радиус: дръжка, гръб на мишка)
остава гладка крива."""

import math

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon

from . import fit, repeat

NODES = 240  # очертанието може да се чупи на толкова равни места и във върховете си (до CORNER от него)
CORNER = 0.0012
NOISE = 0.001  # шумът на очертанието от снимка: дял от размера
MOST = {"line": 0.0045, "arc": 0.0025}  # средно отклонение над толкова: не е права, съответно дъга
PIECE = {"line": 1.0, "arc": 2.0}  # колко струва още едно парче (по 42 очертания с известна форма)
SLANT = (0.8, 2.0, 1.0)  # наклонената права (от толкова до толкова градуса нататък) струва и толкова повече
WEIGHT = 1.5  # и отклонение колкото шума по дължина колкото размера
SHORT = 0.15  # късото парче се брои за толкова дълго: иначе цяла устна става една дъга
SWEEP = math.radians(14)  # дъга с по-малък ъгъл е права
WIDEST = 3.0  # и с по-голям радиус (размера)
SNAP = (5.0, 2.5)  # градуси до хоризонтала или вертикала: къса и дълга (над LONG) права
LONG = 0.12
EDGE = 0.012  # права, по-близка от толкова до края на изгледа, е на него: общият размер е измерен
LEVEL = 0.007  # прави на една височина до толкова са на едно ниво
BEVEL = 0.005  # преход между две прави се следва с къси прави до толкова от него
REACH = 0.03  # пресечната точка на две прави е ъгълът, ако очертанието минава поне толкова близо до нея
STRAIGHT = 0.2  # правите са поне толкова от обиколката; иначе формата е свободна (монета, ключ, кука)
ARC_STEP = math.radians(12)
CLOSE = 0.96  # очертанието трябва да съвпада със снимката поне толкова
FAR = 0.025  # и никъде да не се отклонява повече (дял от размера)
POINTS = 400  # най-много точки на очертание (build.clean)


def costs(q: np.ndarray, at: np.ndarray, size: float, step: float, rough: float = 1.0) -> dict[str, np.ndarray]:
    """{"line" | "arc": цената на парчето от точка at[i] до at[j]}; безкрайност: не е такова. Моментите са от натрупани
    суми, затова и всички парчета наведнъж са бързи; окръжността е по Kåsa."""
    x, y = ((q - q.mean(0)) / size).T
    z = x * x + y * y
    i, j = at[:, None], at[None, :]
    num = np.maximum(j - i + 1, 1)

    def mean(v):
        s = np.r_[0.0, np.cumsum(v)]
        return (s[np.minimum(j + 1, len(q))] - s[i]) / num

    mx, my, mz = mean(x), mean(y), mean(z)
    a, b, c = mean(x * x) - mx * mx, mean(y * y) - my * my, mean(x * y) - mx * my
    e, f, g = mean(x * z) - mx * mz, mean(y * z) - my * mz, mean(z * z) - mz * mz
    length = (j - i) * step / size
    with np.errstate(all="ignore"):
        off = {"line": (a + b) / 2 - np.sqrt(((a - b) / 2) ** 2 + c * c)}
        tilt = np.degrees(np.abs(np.arctan2(2 * c, a - b))) / 2  # на правата от най-близката ос
        tilt = np.minimum(tilt, 90 - tilt)
        slant = SLANT[2] * np.clip((tilt - SLANT[0]) / (SLANT[1] - SLANT[0]), 0, 1)
        det = a * b - c * c
        D, E = (f * c - e * b) / det, (e * c - f * a) / det
        r2 = (D * D + E * E) / 4 + mz + D * mx + E * my
        off["arc"] = (g + D * e + E * f) / (4 * r2)
        round_ = (det > 1e-14) & (r2 > 0) & (r2 < WIDEST**2) & (length > SWEEP * np.sqrt(np.maximum(r2, 0))) & (num >= 8)
        off["arc"] = np.where(round_, off["arc"], np.inf)
    out = {}
    for kind, mse in off.items():
        good = np.isfinite(mse) & (j > i)
        mse = np.where(good, np.maximum(mse, 0), 1.0) / rough**2
        more = np.nan_to_num(slant) if kind == "line" else 0.0
        out[kind] = np.where(good & (mse <= MOST[kind]**2),
                             PIECE[kind] + more + WEIGHT * np.maximum(length, SHORT) * mse / NOISE**2, np.inf)
    return out


def pieces(p: np.ndarray, size: float, rough: float = 1.0) -> tuple[list[tuple[int, int, str]], float] | None:
    """Затворената линия p (равни стъпки, първата точка е на ъгъл) -> най-евтиното разделяне: (от, до, вид) и цената."""
    n = len(p)
    q = np.r_[p, p[:1]]
    step = float(np.hypot(*np.diff(q, axis=0).T).mean())
    at = np.unique(np.r_[np.round(np.linspace(0, n, NODES + 1)).astype(int), fit.rdp(q, CORNER * rough * size)])
    cost = costs(q, at, size, step, rough)
    least = np.minimum(cost["line"], cost["arc"])
    best, back = np.full(len(at), np.inf), np.zeros(len(at), int)
    best[0] = 0.0
    for j in range(1, len(at)):
        ways = best[:j] + least[:j, j]
        back[j] = int(np.argmin(ways))
        best[j] = ways[back[j]]
    if not np.isfinite(best[-1]):
        return None
    out, j = [], len(at) - 1
    while j > 0:
        i = back[j]
        out.append((int(at[i]), int(at[j]), "line" if cost["line"][i, j] <= cost["arc"][i, j] else "arc"))
        j = i
    return out[::-1], float(best[-1])


def sharpest(p: np.ndarray, k: int) -> int:
    back, fwd = p - np.roll(p, k, 0), np.roll(p, -k, 0) - p
    return int(np.argmax(np.abs(np.arctan2(back[:, 0] * fwd[:, 1] - back[:, 1] * fwd[:, 0], (back * fwd).sum(1)))))


def line_of(seg: np.ndarray, size: float) -> dict:
    """Правата през средната част на парчето, изправена до хоризонтала или вертикала, ако е почти такава."""
    trim = min(int(0.15 * len(seg)), int(0.01 * size / max(np.linalg.norm(seg[1] - seg[0]), 1e-9)))
    mid = seg[trim:len(seg) - trim] if len(seg) - 2 * trim >= 3 else seg
    c = mid.mean(0)
    way = np.linalg.svd(mid - c)[2][0]
    way = way if way @ (seg[-1] - seg[0]) > 0 else -way
    long = float(np.linalg.norm(seg[-1] - seg[0]))
    ax = int(np.argmax(np.abs(way)))
    tilt = math.degrees(math.asin(min(1.0, abs(way[1 - ax]))))
    along = tilt < SNAP[int(long > LONG * size)]
    return {"kind": "line", "c": c, "d": np.eye(2)[ax] * np.sign(way[ax]) if along else way, "long": long,
            "axis": ax if along else None}  # fmt: skip


def aligned(lines: list[dict], U: float, V: float, loose: float = 1.0) -> None:
    """Хоризонталните (и вертикалните) прави на почти една височина са на едно ниво, а почти на ръба - на него."""
    size = max(U, V)
    for ax, total in ((0, V), (1, U)):
        rows = sorted((s for s in lines if s["axis"] == ax), key=lambda s: s["c"][1 - ax])
        groups: list[list[dict]] = []
        for s in rows:
            if groups and s["c"][1 - ax] - groups[-1][0]["c"][1 - ax] <= LEVEL * loose * size:
                groups[-1].append(s)
            else:
                groups.append([s])
        for g in groups:
            at = float(np.average([s["c"][1 - ax] for s in g], weights=[s["long"] for s in g]))
            near = EDGE * loose * size
            at = 0.0 if at < near else total if at > total - near else at
            for s in g:
                s["c"] = s["c"].copy()
                s["c"][1 - ax] = at


def whole(segs: list[dict]) -> list[dict]:
    """Съседни прави на едно ниво (страна, разделена от лека извивка на снимката) са една права."""
    same = lambda a, b: (a["kind"] == b["kind"] == "line" and a["axis"] is not None and a["axis"] == b["axis"]  # noqa: E731
                         and a["d"] @ b["d"] > 0 and abs(a["c"][1 - a["axis"]] - b["c"][1 - a["axis"]]) < 1e-9)
    out: list[dict] = []
    for s in segs:
        if out and same(out[-1], s):
            out[-1] |= {"j": s["j"], "long": out[-1]["long"] + s["long"]}
        else:
            out.append(s)
    if len(out) > 1 and same(out[-1], out[0]):
        out[0] |= {"i": out[-1]["i"], "long": out[-1]["long"] + out[0]["long"]}
        out.pop()
    return out


def foot(s: dict, q: np.ndarray) -> np.ndarray:
    return s["c"] + ((q - s["c"]) @ s["d"]) * s["d"]


def turn_of(d1: np.ndarray, d2: np.ndarray) -> float:
    return math.atan2(d1[0] * d2[1] - d1[1] * d2[0], float(d1 @ d2))


def joint(a: dict, b: dict, q: np.ndarray, size: float, loose: float = 1.0) -> list[np.ndarray]:
    """Къде се срещат две съседни парчета (q: където ги раздели очертанието): ъгъл или стъпало (две точки)."""
    if a["kind"] == "arc" and b["kind"] == "arc":
        return [q]
    if a["kind"] != b["kind"]:
        return [foot(a if a["kind"] == "line" else b, q)]
    if abs(math.sin(turn_of(a["d"], b["d"]))) > math.sin(math.radians(10)):
        x = fit.intersect(a["c"], a["d"], b["c"], b["d"])
        if x is not None and np.linalg.norm(x - q) <= REACH * loose * size:
            return [x]
    p1, p2 = foot(a, q), foot(b, q)
    return [p1, p2] if np.linalg.norm(p1 - p2) > 1e-3 * size else [(p1 + p2) / 2]


def fillet(a: dict, arc: dict, b: dict, j1: np.ndarray, j2: np.ndarray, size: float) -> tuple | None:
    """Дъга между две прави, която почти ги допира: точно допирателната (начало, среда, край); None: не е такава."""
    turn = turn_of(a["d"], b["d"])
    sweep = arc["sweep"]
    if sweep * turn < 0 and abs(abs(turn) - math.pi) > 0.3:
        return None
    r, c = arc["r"], arc["c"]
    side = 1.0 if sweep > 0 else -1.0  # средата е отляво на правата при завой наляво
    left = lambda s: side * np.array([-s["d"][1], s["d"][0]])  # noqa: E731
    if abs(abs(turn) - math.pi) < math.radians(12):  # полукръгъл край: радиусът е половината разстояние
        gap = abs(float((b["c"] - a["c"]) @ left(a)))
        if not 0.7 * r < gap / 2 < 1.3 * r:
            return None
        r = gap / 2
        c = foot(a, c) + r * left(a)
    else:
        x = fit.intersect(a["c"], a["d"], b["c"], b["d"])
        if x is None or abs(turn) < math.radians(12):
            return None
        t = r * math.tan(abs(turn) / 2)
        c = x - t * a["d"] + r * left(a)
    s, e = foot(a, c), foot(b, c)
    if max(np.linalg.norm(s - j1), np.linalg.norm(e - j2)) > max(0.35 * r, 0.02 * size):
        return None
    way = (s + e) / 2 - c if abs(abs(turn) - math.pi) >= math.radians(12) else a["d"]
    return s, c + r * way / max(np.linalg.norm(way), 1e-9), e


def arc_points(a: np.ndarray, mid: np.ndarray, b: np.ndarray) -> list[np.ndarray]:
    """Точките между a и b по окръжността през тях и mid, нечетен брой на равни ъгли: build.traced взема средната.
    [mid], ако трите са на една права."""
    circle = fit.circle_3(a, mid, b)
    if circle is None:
        return [mid]
    c, r = np.array(circle[:2]), circle[2]
    t0, t1, t2 = (math.atan2(*(q - c)[::-1]) for q in (a, mid, b))
    way = lambda x: (x + math.pi) % (2 * math.pi) - math.pi  # noqa: E731
    sweep = way(t1 - t0) + way(t2 - t1)
    k = 2 * max(1, math.ceil(abs(sweep) / ARC_STEP / 2))
    return [c + r * np.array([math.cos(t0 + sweep * i / k), math.sin(t0 + sweep * i / k)]) for i in range(1, k)]


EVEN = (0.007, 0.013)  # очертание до толкова от огледалното си (95% от точките, всички) е симетрично
EVEN_CELLS = 900  # мрежата за него: толкова клетки на по-големия размер


def even(outer: np.ndarray, U: float, V: float) -> np.ndarray:
    """Почти симетричното очертание става точно симетрично: повечето детайли са такива, а разликите между двете страни
    са шумът на снимката (и са вдвое по-малко размери за мерене). Средното е по разстоянието до двете линии."""
    from PIL import Image, ImageDraw
    from scipy import ndimage as nd
    from skimage import measure

    gear = repeat.teeth(outer, U, V)
    if gear is not None:  # зъбите рядко са симетрични спрямо осите на снимката: средното с огледалото ги размазва
        return np.array(gear[0])
    k = EVEN_CELLS / max(U, V)
    n, m = max(3, round(U * k)), max(3, round(V * k))
    im = Image.new("1", (n, m))
    ImageDraw.Draw(im).polygon([(u / U * n - 0.5, v / V * m - 0.5) for u, v in outer], fill=1)
    inside = np.pad(np.asarray(im).T, 8)
    far = nd.distance_transform_edt(inside) - nd.distance_transform_edt(~inside)  # до самата линия: +-0,5
    changed = False
    for ax in (0, 1):
        other = np.flip(far, ax)
        off = np.abs(other[np.abs(far) < 1.5])
        if len(off) and np.percentile(off, 95) <= EVEN[0] * EVEN_CELLS and off.max() <= EVEN[1] * EVEN_CELLS:
            far, changed = (far + other) / 2, True
    if not changed:
        return outer
    cs = measure.find_contours(far, 0.0)
    if not cs:
        return outer
    q = (max(cs, key=len)[:-1] - 8 + 0.5) / (n, m)
    lo, hi = q.min(0), q.max(0)
    return (q - lo) / np.maximum(hi - lo, 1e-9) * (U, V)


STRIP = 0.013  # очертание, което някъде се отклонява с ивица, по-дебела от толкова (дял от размера), губи детайли
BIT = 0.055  # ако ивицата е поне толкова дълга (по-късата е зъбец от снимката) или два пъти по-дебела
MEAN = 0.004  # или средно с повече от толкова


def apart(made: np.ndarray, outer: np.ndarray, size: float) -> bool:
    """Построеното очертание губи нещо от това на снимката: стъпало, устна, изрез."""
    a, b = Polygon(made).buffer(0), Polygon(outer).buffer(0)
    if a.is_empty or b.is_empty:
        return True
    off = a.symmetric_difference(b)
    if off.area > MEAN * size * b.length:
        return True
    thick = off.buffer(-STRIP * size / 2)
    for bit in getattr(thick, "geoms", [thick]):
        if bit.is_empty:
            continue
        x0, y0, x1, y1 = bit.bounds
        if max(x1 - x0, y1 - y0) + STRIP * size >= BIT * size or not bit.buffer(-STRIP * size / 2).is_empty:
            return True
    return False


def split(outer: np.ndarray, U: float, V: float, rough: float = 1.0) -> dict | None:
    """Очертанието, разделено на парчета: {"segs", "q": затворената линия, "raw": многоъгълникът, "cost"}."""
    from scipy import ndimage as nd

    size = max(U, V)
    raw = fit.largest_poly(Polygon(outer).buffer(0))
    if raw.is_empty:
        return None
    p = fit.resample(np.asarray(fit.ccw(np.asarray(raw.exterior.coords))), raw.length / 2000)
    step = raw.length / len(p)
    sigma = max(1.0, 0.0018 * rough * size / step)
    p = np.c_[nd.gaussian_filter1d(p[:, 0], sigma, mode="wrap"), nd.gaussian_filter1d(p[:, 1], sigma, mode="wrap")]
    p = np.roll(p, -sharpest(p, max(2, int(0.012 * size / step))), 0)
    got = pieces(p, size, rough)
    if got is None or not 2 <= len(got[0]) <= 60:
        return None
    q = np.r_[p, p[:1]]
    segs = []
    for i, j, kind in got[0]:
        seg = q[i:j + 1]
        if kind == "line":
            segs.append(line_of(seg, size) | {"i": i, "j": j})
            continue
        x, y, r, _ = fit.circle_fit(seg)
        t = np.unwrap(np.arctan2(seg[:, 1] - y, seg[:, 0] - x))
        segs.append({"kind": "arc", "c": np.array([x, y]), "r": r, "sweep": float(t[-1] - t[0]), "i": i, "j": j})
    return {"segs": segs, "q": q, "raw": raw, "cost": got[1]}


def cost(outer: np.ndarray, U: float, V: float) -> float:
    """Колко е сложно очертанието: правите (наклонените струват повече), дъгите и шумът около тях. От няколко снимки на
    един изглед вярната е най-простата: грешната перспектива добавя чупки и наклони."""
    got = split(outer, U, V)
    return got["cost"] if got else 200.0


def rounding(a: dict, b: dict, run: np.ndarray, sweep: float, size: float, loose: float) -> list | None:
    """Ъглите (u, v, r) на прехода run от права a към права b, ако той е заобляне: един ъгъл, или два при полукръгъл
    край. None: друга крива."""
    turn = turn_of(a["d"], b["d"])
    side = 1.0 if sweep > 0 else -1.0
    out = np.array([-a["d"][1], a["d"][0]]) * side  # към страната, в която завива
    if abs(abs(turn) - math.pi) < math.radians(12) and abs(abs(sweep) - math.pi) < math.radians(35):
        gap = float((b["c"] - a["c"]) @ out)
        if gap <= 0.01 * size:
            return None
        top = a["c"] + a["d"] * float(((run - a["c"]) @ a["d"]).max())
        got = [(top, gap / 2 * (1 - 1e-6)), (top + out * gap, gap / 2 * (1 - 1e-6))]
    else:
        if abs(turn) < math.radians(12) or abs(sweep - turn) > math.radians(30):
            return None
        x = fit.intersect(a["c"], a["d"], b["c"], b["d"])
        if x is None:
            return None
        half = (math.pi - abs(turn)) / 2
        r = float(np.linalg.norm(run - x, axis=1).min()) / (1 / math.sin(half) - 1)
        got = [(x, r)]
    ends = (foot(a, run[0]) - a["d"] * size, foot(b, run[-1]) + b["d"] * size)
    line = fit.rounded([(*ends[0], 0.0), *((*c, r) for c, r in got), (*ends[1], 0.0)], 24)
    off = shapely.distance(shapely.points(run), LineString(line)).max()
    if off > max(0.01 * loose * size, 0.12 * got[0][1]):
        return None
    return [(float(c[0]), float(c[1]), float(r)) for c, r in got]


def bevel(a: dict, b: dict, run: np.ndarray, size: float, loose: float) -> list | None:
    """Малък преход run между две прави, който не е заобляне (ръбът на устна): няколко къси прави. None: крива."""
    pts = np.r_[[foot(a, run[0])], run[1:-1], [foot(b, run[-1])]]
    got = pts[fit.rdp(pts, BEVEL * loose * size)]
    return [(float(u), float(v), 0.0) for u, v in got] if len(got) <= 5 else None


def cornered(segs: list[dict], q: np.ndarray, size: float, loose: float) -> list[tuple[float, float, float]] | None:
    """Ъглите (u, v, r), ако между правите има само заобляния и малки скосявания; None: има и други криви."""
    n = len(segs)
    lines = [k for k, s in enumerate(segs) if s["kind"] == "line"]
    if len(lines) < 2:
        return None
    out: list[tuple[float, float, float]] = []
    for a, b in zip(lines, lines[1:] + [lines[0] + n]):
        s1, s2 = segs[a], segs[b % n]
        if b - a == 1:
            out += [(float(x), float(y), 0.0) for x, y in joint(s1, s2, q[s2["i"]], size, loose)]
            continue
        i, j = s1["j"], s2["i"]
        run = q[i:j + 1] if j >= i else np.r_[q[i:-1], q[:j + 1]]
        got = (rounding(s1, s2, run, sum(segs[k % n]["sweep"] for k in range(a + 1, b)), size, loose)
               or bevel(s1, s2, run, size, loose))  # fmt: skip
        if got is None:
            return None
        out += got
    return out


def lined(outer: np.ndarray, U: float, V: float, rough: float = 1.0) -> dict | None:
    """Очертанието от прави и дъги: {"corners": ъглите (u, v, радиус), ако дъгите са само заобляния между прави, иначе
    None; "pts": точките по него, "marks": индексите на краищата на парчетата, "arcs": кои от тях започват дъга} (между
    два съседни края без точки е права, с точки - дъга или гладка крива). None: формата е свободна (малко прави) или
    не пасва на снимката. rough: колко пъти шумът е по-голям от обичайния (малък джоб, карта на дълбочините)."""
    got = split(outer, U, V, rough)
    if got is None:
        return None
    size, loose = max(U, V), min(rough, 2.0)
    segs, q, raw = got["segs"], got["q"], got["raw"]
    if sum(s["j"] - s["i"] for s in segs if s["kind"] == "line") < STRAIGHT * (len(q) - 1):
        return None
    aligned([s for s in segs if s["kind"] == "line"], U, V, loose)
    segs = whole(segs)
    if len(segs) < 2:
        return None

    def close(ring) -> bool:
        made = Polygon(ring)
        return (made.is_valid and made.intersection(raw).area >= (1 - (1 - CLOSE) * loose) * made.union(raw).area
                and made.exterior.hausdorff_distance(raw.exterior) <= FAR * loose * size)  # fmt: skip

    cs = cornered(segs, q, size, loose)
    if cs is not None and len(cs) >= 3:
        cs = [(min(max(u, 0.0), U), min(max(v, 0.0), V), r) for u, v, r in cs]
        cs = fit.fitting_arcs(cs)
        if not close(fit.rounded(cs)):
            cs = None
    pts, marks, arcs = drawn(segs, q, size, loose)
    flat = [(float(np.clip(u, 0, U)), float(np.clip(v, 0, V))) for u, v in pts]
    if not 3 <= len(flat) <= POINTS or not marks or not close(flat):
        return None if cs is None else {"corners": cs, "pts": None, "marks": None, "arcs": None}
    return {"corners": cs, "pts": flat, "marks": marks, "arcs": arcs}


def tagged(got: dict | None) -> list[tuple[float, float, float, str]] | None:
    """Очертанието от lined като ъгли (u, v, радиус, знак): "" - ъгъл, "arc" - ъгъл, от който тръгва дъга, "~" - точка
    по дъга или гладка крива до следващия ъгъл."""
    if not got:
        return None
    if got["corners"]:
        return [(u, v, r, "") for u, v, r in got["corners"]]
    marks, arcs = set(got["marks"]), set(got["arcs"])
    return [(u, v, 0.0, "arc" if i in arcs else "" if i in marks else "~") for i, (u, v) in enumerate(got["pts"])]


def ring(cs: list) -> list[tuple[float, float]]:
    """Точките по очертанието (tagged): заоблените ъгли с дъгите си."""
    return [c[:2] for c in cs] if any(c[3] for c in cs) else fit.rounded([c[:3] for c in cs])


def fills(cs: list, U: float, V: float, slack: float) -> bool:
    """Очертанието стига и четирите страни на рамката (до slack): общите размери са измерени и не може да са по-малки."""
    q = np.asarray(ring(cs), float)
    return bool((q.min(0) <= slack).all() and (q.max(0) >= np.array([U, V]) - slack).all())


def count(cs: list) -> float:
    """Колко числа описват очертанието: ъглите, радиусите, дъгите и точките по гладките криви. Наклонената стена е две:
    правите на детайла почти винаги са по осите му."""
    out, k, n = 0.0, 0, len(cs)
    while k < n:
        way = np.abs(np.subtract(cs[(k + 1) % n][:2], cs[k][:2]))
        slant = not cs[k][3] and cs[(k + 1) % n][3] != "~" and way.min() > math.tan(math.radians(SLANT[1])) * way.max()
        out += 1 + 0.5 * (cs[k][2] > 0) + (cs[k][3] == "arc") + slant
        k += 1
        smooth = cs[k - 1][3] != "arc"
        while k < n and cs[k][3] == "~":
            out += 0.5 * smooth
            k += 1
    return out


def walls(cs: list, U: float, V: float) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, bool]]:
    """Правите стени на очертанието: ъгълът, от който започва -> (начало, край, нормалата навън, по рамката ли е)."""
    q = np.array([c[:2] for c in cs], float)
    ahead = np.roll(q, -1, 0)
    turn = 1.0 if (q[:, 0] * ahead[:, 1] - ahead[:, 0] * q[:, 1]).sum() > 0 else -1.0
    near = 1e-3 * max(U, V)
    out = {}
    for k, c in enumerate(cs):
        a, b = q[k], ahead[k]
        long = float(np.hypot(*(b - a)))
        if c[3] or cs[(k + 1) % len(cs)][3] == "~" or long < 1e-9:
            continue
        frame = any(abs(a[i] - x) < near and abs(b[i] - x) < near for i, top in ((0, U), (1, V)) for x in (0.0, top))
        out[k] = (a, b, turn * np.array([b[1] - a[1], a[0] - b[0]]) / long, frame)
    return out


def shifted(cs: list, by: dict[int, float], U: float, V: float) -> list:
    """Очертанието с правите стени (от ъгъл k до следващия) по-навън с by[k] мм. Стените на една права се местят
    заедно, а тези по рамката U x V остават: общите размери са измерени."""
    size, all_walls = max(U, V), walls(cs, U, V)
    lines = []  # [нормалата, разстоянието, стените]
    for k, (a, _, n, frame) in all_walls.items():
        if frame or k not in by:
            continue
        same = next((g for g in lines if abs(g[0] @ n) > 1 - 1e-6 and abs(g[1] - a @ g[0]) < 1e-3 * size), None)
        if same is None:
            lines.append([n, float(a @ n), [k]])
        else:
            same[2].append(k)
    move = {}
    for n, _, on in lines:
        long = np.array([np.hypot(*(all_walls[k][1] - all_walls[k][0])) for k in on])
        go = float(np.average([by[k] * np.sign(all_walls[k][2] @ n) for k in on], weights=long))
        move |= {k: go * float(np.sign(all_walls[k][2] @ n)) for k in on}
    out = []
    for k, (u, v, r, tag) in enumerate(cs):
        at, before = np.array([u, v]), (k - 1) % len(cs)
        sides = [(all_walls[i][2], move.get(i, 0.0)) for i in (before, k) if i in all_walls]
        if len(sides) == 2 and abs(sides[0][0][0] * sides[1][0][1] - sides[0][0][1] * sides[1][0][0]) > 0.2:
            at = at + np.linalg.solve(np.array([s[0] for s in sides]), np.array([s[1] for s in sides]))
        elif sides:
            at = at + np.mean([n * go for n, go in sides], 0)
        out.append((float(np.clip(at[0], 0, U)), float(np.clip(at[1], 0, V)), r, tag))
    if not any(c[3] for c in out):
        out = [(*c, "") for c in fit.fitting_arcs([c[:3] for c in out])]
    return out if Polygon(ring(out)).is_valid else cs


def round_box(cs: list, U: float, V: float, needed) -> list:
    """Ъглите (trace.tagged) без изрезите по края на изгледа, които не трябват: на тяхно място е страната на
    правоъгълника U x V. needed(многоъгълник на изреза, заедно със заоблянията му) -> True: остава, False: маха се,
    None: и сам не е нужен (маха се, но заобленият ъгъл на правоъгълника остава)."""
    eps = 0.003 * max(U, V)
    total = 2 * (U + V)

    def place(u: float, v: float) -> float | None:  # по обиколката на правоъгълника, обратно на часовника
        if v <= eps:
            return u
        if u >= U - eps:
            return U + v
        if v >= V - eps:
            return U + V + (U - u)
        return 2 * U + V + (V - v) if u <= eps else None

    def begun(k: int) -> str:  # каква е линията през ъгъл k: дъга или гладка крива
        while cs[k][3] == "~":
            k -= 1
        return cs[k][3]

    box = [(0.0, (0.0, 0.0)), (U, (U, 0.0)), (U + V, (U, V)), (2 * U + V, (0.0, V))]
    snap = lambda x, top: 0.0 if x <= eps else top if x >= top - eps else x  # noqa: E731
    cs = [(snap(u, U), snap(v, V), *rest) for u, v, *rest in cs]
    pts: list[tuple[float, float]] = []  # очертанието с дъгите на ъглите и на кой ъгъл е всяка точка
    own: list[int] = []
    for k, c in enumerate(cs):
        arc = [c[:2]] if any(q[3] for q in cs) else fit.corner_arc(cs[k - 1], c, cs[(k + 1) % len(cs)])
        pts += [(snap(u, U), snap(v, V)) for u, v in arc]
        own += [k] * len(arc)
    at = [place(*q) for q in pts]
    n = len(pts)
    start = next((k for k in range(n) if at[k] is not None), None)
    if start is None:
        return cs

    runs = []  # от точка на рамката до следващата: (начало, точките между тях, ъглите на рамката между тях, остава ли)
    k = start
    while k < start + n:
        j = k + 1
        while at[j % n] is None:
            j += 1
        s0, s1 = at[k % n], at[j % n]
        s1 += total if s1 < s0 - 1e-9 else 0.0
        between = [c for m in (0, 1) for s, c in box if s0 + 1e-6 < s + m * total < s1 - 1e-6]
        inner = [i % n for i in range(k + 1, j)]
        whole = True
        if inner or between:  # изрез: през вътрешността или през ъгъл на правоъгълника
            hole = [pts[k % n], *(pts[i] for i in inner), pts[j % n], *reversed(between)]
            poly = Polygon(hole).buffer(0) if len(hole) >= 3 else Polygon()
            if not poly.is_empty:
                say = needed(poly)
                whole = len({own[i % n] for i in range(k, j + 1)}) == 1 if say is None else bool(say)
        runs.append((k % n, inner, between, whole))
        k = j

    gone = {own[i] for _, inner, _, whole in runs if not whole for i in inner}
    out: list[tuple[float, float, float, str]] = []
    done: set[int] = set()
    before = runs[-1][3]
    for p, inner, between, whole in runs:
        for i in (p, *(inner if whole else [])):
            k = own[i]
            if k in done:
                continue
            done.add(k)
            u, v, r, tag = cs[k]
            if k in gone:  # дъгата му е била в махнат изрез
                (u, v), r = pts[i], 0.0
            if i == p:  # остатъкът от срязана дъга започва оттук
                tag = (tag if before else begun(k)) if whole else ""
            out.append((u, v, r, tag))
        if not whole:
            out += [(*c, 0.0, "") for c in between]
        before = whole
    k = 0
    while k < len(out) and len(out) > 3:  # точките по самата страна вече не са ъгли
        (u0, v0), (u, v), (u1, v1) = out[k - 1][:2], out[k][:2], out[(k + 1) % len(out)][:2]
        straight = not out[k][3] and not out[k - 1][3] and out[(k + 1) % len(out)][3] != "~"
        if straight and abs((u - u0) * (v1 - v) - (v - v0) * (u1 - u)) < 1e-6 * max(U, V) ** 2:
            out.pop(k)
            k = 0
        else:
            k += 1
    return out if len(out) >= 3 else cs


def drawn(segs: list[dict], q: np.ndarray, size: float, loose: float) -> tuple[list, list[int], list[int]]:
    """Точките по парчетата, краищата им и кои от тях започват дъга (lined)."""
    n = len(segs)
    ends = [joint(segs[k - 1], segs[k], q[segs[k]["i"]], size, loose) for k in range(n)]  # краят преди парче k
    mids: dict[int, np.ndarray] = {}
    for k, s in enumerate(segs):
        if s["kind"] != "arc":
            continue
        a, b = segs[k - 1], segs[(k + 1) % n]
        exact = fillet(a, s, b, ends[k][-1], ends[(k + 1) % n][0], size) if a["kind"] == b["kind"] == "line" else None
        if exact:
            ends[k], mids[k], ends[(k + 1) % n] = [exact[0]], exact[1], [exact[2]]
    pts: list[np.ndarray] = []
    marks: list[int] = []
    arcs: list[int] = []
    curved = lambda k: segs[k % n]["kind"] == "arc" and any(  # noqa: E731
        all(segs[(k + s + t) % n]["kind"] == "arc" for t in range(3)) for s in (-2, -1, 0))
    for k, s in enumerate(segs):
        both = ends[k]
        for extra in both[:-1]:  # стъпалото между две успоредни прави
            marks.append(len(pts))
            pts.append(extra)
        if not (curved(k) and curved(k - 1)):  # три и повече дъги една до друга: една гладка крива през краищата им
            marks.append(len(pts))
        pts.append(both[-1])
        if s["kind"] == "line":
            continue
        end = ends[(k + 1) % n][0]
        mid = mids.get(k)
        if mid is None:
            way = q[(s["i"] + s["j"]) // 2] - s["c"]
            mid = s["c"] + s["r"] * way / max(np.linalg.norm(way), 1e-9)
        if not curved(k):
            arcs.append(marks[-1])
        pts += arc_points(both[-1], mid, end)
    return pts, marks, arcs
