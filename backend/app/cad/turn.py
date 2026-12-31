"""Кръглите тела: шийка, гнездо, конус. Трите очертания поотделно дават само общото си, затова сечение, по-тясно от това
отгоре, излизаше правоъгълно. Тук се намира на кои височини тялото е кръгло и там то се завърта около оста си.

Еднакви ширини отпред и отстрани не стигат: такъв е и квадратен стълб. На всички страни дълбочината трябва и да личи, че
се извива като кръг. Където сечението стига до очертанието отгоре, и то трябва да е кръг (зъбно колело не е)."""

import math

import numpy as np
from scipy import ndimage
from shapely.geometry import Point, Polygon

from . import design as D
from . import proof

ROWS = 300  # височини, на които се мерят ширините
WIDE = 500  # клетки напряко
SAME = 0.06  # ширините отпред и отстрани се различават най-много с толкова (дял от тях)
AXIS = 0.03  # средата им е на оста с точност до толкова (дял от размера)
FULL = 0.97  # силуетът е плътен: толкова от ширината му
STEP = 0.05  # стъпало: радиусът се сменя с толкова (дял от най-големия) от една височина на друга
SHORT = 0.05  # на парче, по-ниско от толкова (дял от височината), дълбочината не се мери: важи съседното със същата ширина
SLICE = 0.03  # дебелината на пластовете (дял от височината)
THIN = 3  # реда: толкова е преходът на самото стъпало
LIKE = 0.12  # толкова може да се различава ширината му
BEND = (0.5, 0.25)  # извивката (1: кръг, 0: равно): средно от всички страни и от по-слабата посока
NOISE = 0.13  # дял от радиуса: по-неравното не е нито кръг, нито равно
CIRCLE = 0.97  # очертанието отгоре е кръг, ако съвпада с него поне толкова
GAP = 0.05  # между кръгли места или до края на детайла: толкова от височината, което не личи добре, също е кръгло
LEAST = 0.01  # завъртането маха поне толкова от кутията, иначе не си струва
CORNER = (1.15, 0.04)  # ъгли: извън толкова радиуса има поне толкова от квадрата около кръга
SHEET = 0.01  # на толкова от края (дял от височината) радиусът не расте
FINE = 0.004  # дял от размера: с толкова профилът е по-прост от видяното
VIEWS = {"z": (("side", 0), ("end", 0)), "x": (("top", 1), ("side", 1)), "y": (("top", 0), ("end", 1))}  # изгледите, на които
#         се вижда оста, и коя тяхна ос е напряко на нея
ACROSS = {"z": "top", "x": "end", "y": "side"}  # изгледът по оста


def widths(outer, U: float, V: float, across: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(от, до, плътен ли е) силуетът на всяка височина по оста, в мм."""
    p = np.asarray(outer, float)
    p, wide, high = (p, U, V) if across == 0 else (p[:, ::-1], V, U)
    a = proof.fill(p * (WIDE / wide, ROWS / high), WIDE, ROWS)
    some = a.any(0)
    lo, hi = np.argmax(a, 0), WIDE - np.argmax(a[::-1], 0)
    solid = some & (a.sum(0) >= FULL * (hi - lo))
    return lo * wide / WIDE, hi * wide / WIDE, solid


def bend(m: dict, across: int, lo: float, hi: float) -> float | None:
    """Колко се извива повърхността напряко на оста между височините lo и hi (дялове): 1 като кръг, 0 равно."""
    Z = np.where(m["M"], m["over"], np.nan)
    Z = Z if across == 0 else Z.T
    n = Z.shape[1]
    part = Z[:, int(lo * n) : max(int(math.ceil(hi * n)), int(lo * n) + 1)]
    on = np.flatnonzero(np.isfinite(part).mean(1) > 0.6)
    if len(on) < 12:
        return None
    c, r = (on[0] + on[-1]) / 2, (on[-1] - on[0] + 1) / 2
    t = (on - c) / r
    mid = np.abs(t) < 0.85
    seen, unit = np.nanmedian(part[on[mid]], 1), r * m["step"][across]
    X = np.c_[np.sqrt(1 - t[mid] ** 2) * unit, np.ones(mid.sum())]
    k = np.linalg.lstsq(X, seen, rcond=None)[0]
    return float(k[0]) if np.std(seen - X @ k) < NOISE * unit else 0.0


def curved(maps: dict, axis: str, lo: float, hi: float) -> bool:
    """Личи ли по дълбочината от двете посоки, че между тези височини тялото е кръгло."""
    ways: dict[str, list[float]] = {}
    for m in maps.values():
        if m["axis"] == axis:
            continue
        across = 1 - D.plane_axes(m["axis"]).index(axis)
        cuts = np.linspace(lo, hi, max(1, round((hi - lo) / SLICE)) + 1)  # на тънки пластове: радиусът на конус се сменя
        each = [k for k in (bend(m, across, a, b) for a, b in zip(cuts, cuts[1:])) if k is not None]
        if each:
            ways.setdefault(m["axis"], []).append(min(float(np.median(each)), 1.5))
    if len(ways) < 2:
        return False
    each = [float(np.mean(q)) for q in ways.values()]
    return float(np.mean(each)) >= BEND[0] and min(each) >= BEND[1]


def runs(on: np.ndarray) -> list[tuple[int, int]]:
    lab, n = ndimage.label(on)
    return [(s[0].start, s[0].stop) for s in ndimage.find_objects(lab, n)]


def along(views: dict, maps: dict, axis: str, size: dict) -> tuple[float, dict] | None:
    """(колко от кутията маха, {"axis", "c": средата, "profile": [парче: [[височина, радиус]]]}) за кръглото тяло по тази ос."""
    if any(v not in views for v, _ in VIEWS[axis]) or ACROSS[axis] not in views:
        return None
    a, b = D.plane_axes(axis)
    (l1, h1, s1), (l2, h2, s2) = (widths(views[v]["outer"], views[v]["U"], views[v]["V"], k) for v, k in VIEWS[axis])
    r1, r2, c1, c2 = (h1 - l1) / 2, (h2 - l2) / 2, (h1 + l1) / 2, (h2 + l2) / 2
    r, most = (r1 + r2) / 2, min(size[a], size[b]) / 2
    on = s1 & s2 & (np.abs(r1 - r2) <= SAME * np.maximum(r1, r2)) & (r > 0.02 * most)
    if on.mean() < SHORT:
        return None
    c = float(np.median(c1[on])), float(np.median(c2[on]))
    on &= (np.abs(c1 - c[0]) <= AXIS * size[a]) & (np.abs(c2 - c[1]) <= AXIS * size[b])
    face = Polygon(np.asarray(views[ACROSS[axis]]["outer"], float)).buffer(0)
    if face.is_empty or not face.contains(Point(c)):
        return None
    inner = float(face.boundary.distance(Point(c)))
    disc = Point(c).buffer(math.sqrt(face.area / math.pi), 64)
    if face.intersection(disc).area < CIRCLE * face.union(disc).area:
        on &= r <= inner
    on = ndimage.binary_closing(np.pad(on, 3, mode="edge"), iterations=2)[3:-3] & s1 & s2
    r = ndimage.median_filter(r, 3, mode="nearest")
    parts = []
    for i, j in runs(on):  # между две стъпала
        cuts = [i, *(np.flatnonzero(np.abs(np.diff(r[i:j])) > STEP * most) + i + 1).tolist(), j]
        parts += [[p, q, None] for p, q in zip(cuts, cuts[1:]) if q > p]
    for p in parts:
        if p[1] - p[0] >= SHORT * ROWS:
            p[2] = curved(maps, axis, p[0] / ROWS, p[1] / ROWS)
    for _ in parts:
        for k, p in enumerate(parts):
            if p[2] is None:
                near = [q for q in parts[max(k - 1, 0) : k + 2] if q[2] and (q[1] == p[0] or q[0] == p[1])]
                here = float(np.median(r[p[0] : p[1]]))
                ends = [r[q[1] - 1] if q[1] == p[0] else r[q[0]] for q in near]
                if any(abs(e - here) <= LIKE * max(e, here) for e in ends) or (p[1] - p[0] <= THIN and len(near) == 2):
                    p[2] = True
    good = np.zeros(ROWS, bool)
    for i, j, yes in parts:
        good[i:j] |= bool(yes)
    if not good.any():
        return None
    for i, j in runs(~good):  # фаска, резба, самият край: иначе там остава цял тънък лист
        if j - i <= GAP * ROWS and not any(yes is False and p < j and q > i for p, q, yes in parts):
            near = np.interp(np.arange(i, j), np.flatnonzero(good), r[good])
            r[i:j] = np.where(s1[i:j] & s2[i:j], np.minimum(r[i:j], near), near)
            good[i:j] = True
    gain = float((r[good] ** 2).sum()) * (4 - math.pi) / (ROWS * size[a] * size[b])
    if gain < LEAST:
        return None
    unit, profile = (size[a] + size[b]) / 2, []
    for i, j in runs(good):
        line = np.c_[(np.arange(i, j) + 0.5) / ROWS, r[i:j] / unit]
        line = np.r_[[[i / ROWS, line[0, 1]]], line, [[j / ROWS, line[-1, 1]]]]
        line = simple(line)
        for end, by in ((-1, -2), (0, 1)):  # самият край без силует: като до него, а не цял тънък лист отгоре
            if abs(line[end, 0] - line[by, 0]) < SHEET and line[end, 1] > line[by, 1]:
                line[end, 1] = line[by, 1]
        profile.append([[round(float(x), 5), round(float(y), 5)] for x, y in line])
    return gain, {"axis": axis, "c": [round(c[0] / size[a], 5), round(c[1] / size[b], 5)], "profile": profile}


def simple(line: np.ndarray) -> np.ndarray:
    """Профилът без точките по права."""
    from shapely.geometry import LineString

    return np.array(LineString(line).simplify(FINE).coords)


def find(views: dict, maps: dict, L: float, W: float, H: float) -> dict | None:
    """Кръглото тяло по оста, по която завъртането маха най-много; None: няма."""
    size = {"x": L, "y": W, "z": H}
    found = [q for q in (along(views, maps, axis, size) for axis in "zxy") if q]
    return max(found, key=lambda q: q[0])[1] if found else None


def needed(got: dict, model) -> dict | None:
    """Само парчетата, на които прочетеното тяло (levels.Model) още има ъгли извън кръга. Където то вече е кръгло
    (цилиндър отгоре, дръжка с диаметър), остава то: мярката му е по-точна от силуета и човекът може да я поправи."""
    v, (a, b) = model.view(got["axis"]), D.plane_axes(got["axis"])
    size, n = model.size, v.shape
    x, y = ((np.arange(k) + 0.5) / k * size[q] - c * size[q] for k, q, c in zip(n[:2], (a, b), got["c"]))
    far = np.hypot(x[:, None], y[None])[..., None]
    at, keep, gain = (np.arange(n[2]) + 0.5) / n[2], [], 0.0
    for part in got["profile"]:
        r = radius(part, (size[a] + size[b]) / 2, at)
        box = np.maximum(4 * r**2, 1e-9) / (size[a] * size[b]) * n[0] * n[1]
        square = (r > 0) & ((v & (far > CORNER[0] * r)).sum((0, 1)) > CORNER[1] * box)
        if square.mean() >= SHORT:
            keep.append(part)
            gain += float((v & (far > r) & (r > 0)).mean())
    return got | {"profile": keep} if gain >= LEAST else None


def add(d: dict, got: dict) -> dict:
    """Кръглото тяло като елемент на описанието."""
    d["features"].append({"id": D.new_feature_id(d, "turn"), "t": "turn", **got})
    return d


def radius(profile: list, unit: float, at: np.ndarray) -> np.ndarray:
    """Радиусът (мм) на височините at (дялове); 0 извън профила."""
    q = np.asarray(profile, float)
    return np.where((at >= q[0, 0]) & (at <= q[-1, 0]), np.interp(at, q[:, 0], q[:, 1]) * unit, 0.0)
