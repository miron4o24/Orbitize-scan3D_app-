"""Зъбно колело: очертание, което се повтаря около средата си.

Между зъбите на снимката има сянка и отблясъци, затова няколко междузъбия излизат запълнени, а други - по-плитки.
Зъбите обаче са еднакви. Намира се колко са, всички се налагат един върху друг и се взима това, което показват повечето:
сгрешените са малко и не се броят. Когато зъбът е трапец, ъглите му са точни; иначе остава формата от снимката.
"""

import numpy as np
from shapely import contains_xy, prepare
from shapely.geometry import Polygon

from . import fit

ROUND = 0.06  # толкова може да се различават двата размера на изгледа
TEETH = (8, 100)  # повечето са build.MOST_POINTS / 4
ANGLES = 2880  # посоки, по които се търси броят
STEPS = 48  # посоки на един зъб при налагането
RINGS = 160  # разстояния от средата между дъното и върха на зъбите
DEEP = 0.012  # от размера: по-плитките вълни са шум
SAME = 0.6  # дял от зъбите, които трябва да са като общия
OFF = 0.22  # толкова от площта на зъб може да се различава от общия
MIRROR = 0.12  # и толкова - от огледалния си, за да се приеме за симетричен
SHARP = 0.09  # и от трапеца, за да се приеме за трапец
STEEP = 0.4  # височината на зъба към стъпката: при истинско зъбно колело е около 0,7
FLAT = 0.9  # при по-ниски зъби върхът трябва да е плосък, а не гребен на вълна (ръкохватка)


def radii(ring: np.ndarray, c: np.ndarray, n: int) -> np.ndarray:
    """Разстоянието от c до затворената линия ring в n посоки (най-далечното)."""
    closed = np.r_[ring, ring[:1]]
    p = fit.resample(closed, np.hypot(*np.diff(closed, axis=0).T).sum() / (4 * n)) - c
    k = np.round(np.arctan2(p[:, 1], p[:, 0]) / (2 * np.pi) * n).astype(int) % n
    r = np.full(n, np.nan)
    np.fmax.at(r, k, np.hypot(p[:, 0], p[:, 1]))
    ok = ~np.isnan(r)
    return np.interp(np.arange(n), np.flatnonzero(ok), r[ok], period=n) if ok.sum() > n / 4 else np.full(n, np.nan)


def middle(ring: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Средата: около нея върховете на зъбите са на едно разстояние."""
    a = np.arange(ANGLES) / ANGLES * 2 * np.pi
    for _ in range(6):
        r = radii(ring, c, ANGLES)
        if np.isnan(r).any():
            return c
        tips = r >= np.quantile(r, 0.7)
        A = np.c_[np.cos(a[tips]), np.sin(a[tips]), np.ones(tips.sum())]
        c = c + np.linalg.lstsq(A, r[tips], rcond=None)[0][:2]
    return c


def folded(poly: Polygon, c: np.ndarray, n: int, lo: float, hi: float) -> np.ndarray:
    """(зъби, посоки, разстояния): къде има материал."""
    a = (np.arange(n * STEPS) + 0.5) / (n * STEPS) * 2 * np.pi
    r = lo + (np.arange(RINGS) + 0.5) / RINGS * (hi - lo)
    x, y = c[0] + np.cos(a)[:, None] * r, c[1] + np.sin(a)[:, None] * r
    return contains_xy(poly, x, y).reshape(n, STEPS, RINGS)


def tooth_count(r: np.ndarray, c: np.ndarray, poly: Polygon, lo: float, hi: float) -> tuple[int, np.ndarray] | None:
    """(брой, налаганията) за най-силното повторение, при което зъбите наистина са еднакви."""
    power = np.abs(np.fft.rfft(r - r.mean()))[: TEETH[1] + 1]
    power[: TEETH[0]] = 0
    best = None
    for n in np.argsort(-power)[:4]:
        if power[n] < 0.3 * power.max():
            break
        each = folded(poly, c, int(n), lo, hi)
        common = each.mean(0) > 0.5
        tooth = common.sum()
        gap = common.size - tooth
        if min(tooth, gap) < 0.1 * common.size:
            continue
        off = (each != common).sum((1, 2)) / min(tooth, gap)
        same = float((off <= OFF).mean())
        if same >= SAME and (best is None or same > best[0] + 0.05):
            best = same, int(n), each
    return best and best[1:]


def trapezoid(edge: np.ndarray, span: float, steep: float) -> list[tuple[float, float]] | None:
    """Четирите точки (дял от зъба, височина 0..1) на трапеца, който повтаря профила edge (височина по посоки, зъбът е
    в средата), или None. span: височината 1 в проценти от размера на детайла; steep: и към стъпката на зъбите."""
    n = len(edge)
    at = (np.arange(n) + 0.5) / n
    up = edge > 0.5
    if not 2 <= up.sum() <= n - 2:
        return None
    first, last = np.flatnonzero(up)[[0, -1]]
    bottom = float(np.median(edge[edge < 0.25])) if (edge < 0.25).any() else 0.0
    top = float(np.median(edge[edge > 0.75])) if (edge > 0.75).any() else 1.0

    def crossing(k: range, level: float) -> float:
        """Къде профилът минава височината level между посоките k."""
        for i, j in zip(k, k[1:]):
            if (edge[i] - level) * (edge[j] - level) <= 0 and edge[i] != edge[j]:
                return float(at[i] + (level - edge[i]) / (edge[j] - edge[i]) * (at[j] - at[i]))
        return float(at[k[len(k) // 2]])

    lo, hi = bottom + 0.25 * (top - bottom), bottom + 0.75 * (top - bottom)
    rise, fall = range(0, (first + last) // 2 + 1), range(n - 1, (first + last) // 2 - 1, -1)
    points = []
    for side in (rise, fall):
        a, b = crossing(side, lo), crossing(side, hi)
        points.append((a - (b - a) / 2, b + (b - a) / 2))  # правата през двете, до дъното и до върха
    (a, b), (e, d) = points
    if not (0 <= a <= b < d <= e <= 1):
        return None
    made = np.interp(at, [0, a, b, d, e, 1], [bottom, bottom, top, top, bottom, bottom])
    area = max(float(np.minimum(edge - bottom, top - bottom).clip(0).sum()), 1e-9)
    if np.abs(made - edge).sum() > SHARP * area * max(1.0, 4 / span):
        return None
    tip = (edge >= edge.min() + 0.95 * np.ptp(edge)).mean()
    if steep * (top - bottom) < STEEP and tip < FLAT * (d - b):
        return None
    return [(a, bottom), (b, top), (d, top), (e, bottom)]


def teeth(outer: np.ndarray, U: float, V: float) -> tuple[list[tuple[float, float]], bool] | None:
    """Очертанието с еднакви зъби (u, v в мм, обратно на часовника) и дали точките са ъглите му (зъбите са трапеци) или
    просто гъсти точки по него; None, ако не е зъбно колело."""
    size = max(U, V)
    if abs(U - V) > ROUND * size or len(outer) < 4 * TEETH[0]:
        return None
    poly = fit.largest_poly(Polygon(np.asarray(outer, float)).buffer(0))
    if poly.is_empty:
        return None
    ring = fit.ccw(np.asarray(poly.exterior.coords)[:-1])
    c = middle(ring, np.array([U / 2, V / 2]))
    r = radii(ring, c, ANGLES)
    if np.isnan(r).any():
        return None
    lo, hi = np.quantile(r, 0.02), np.quantile(r, 0.98)
    if hi - lo < DEEP * size or lo < 0.25 * size:
        return None
    lo, hi = lo - 0.1 * (hi - lo), hi + 0.1 * (hi - lo)
    poly = Polygon(ring).buffer(0)
    prepare(poly)
    found = tooth_count(r, c, poly, lo, hi)
    if found is None:
        return None
    n, each = found
    edge = np.median(each.sum(2), 0) / RINGS  # докъде стига материалът по всяка посока
    turn = int(np.round(np.angle((edge * np.exp(2j * np.pi * np.arange(STEPS) / STEPS)).sum()) / (2 * np.pi) * STEPS))
    edge = np.roll(edge, STEPS // 2 - turn)  # зъбът - в средата
    flip = min((np.roll(edge[::-1], k) for k in range(-3, 4)), key=lambda q: np.abs(q - edge).sum())
    if np.abs(flip - edge).sum() <= MIRROR * edge.sum():
        edge = (edge + flip) / 2
    shape = trapezoid(edge, (hi - lo) / size * 100, (hi - lo) * n / (np.pi * (lo + hi)))
    sharp = shape is not None
    if not sharp:
        shape = [((k + 0.5) / STEPS, float(e)) for k, e in enumerate(edge)]
    a = [(k + s + (turn - STEPS // 2) / STEPS) / n * 2 * np.pi for k in range(n) for s, _ in shape]
    h = [lo + e * (hi - lo) for _ in range(n) for _, e in shape]
    q = np.c_[np.cos(a) * h, np.sin(a) * h]
    low, high = q.min(0), q.max(0)
    q = (q - low) / (high - low) * (U, V)
    return [(float(u), float(v)) for u, v in q], sharp
