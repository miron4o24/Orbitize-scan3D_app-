"""Дълбочината на джоб или отвор от перспективата: стените му са отвесни, затова на снимката дъното му е със същото
очертание като ръба, но по-малко и изместено към мястото точно под телефона. С колко е изместено, казва колко е дълбоко,
а ръбът на дъното се вижда до част от пиксела. Мрежата (levels.py) познава дълбочината само горе-долу, особено на дълбок
джоб с гладко дъно."""

import math

import numpy as np
from scipy import ndimage
from shapely import affinity, contains_xy
from shapely.geometry import Polygon

from . import rounds as RO

APART = 4.0  # пиксела: по-близо до ръба на джоба дъното не се различава от самия ръб
FEW = 24  # точки по стените, които трябва да се виждат
STEP = 0.5  # пиксела между две проверени дълбочини
REACH = 4.0  # на толкова пиксела встрани се търси точното място на ръба
SIDEWAYS = 0.15  # мм: с толкова дъното може да е встрани от мястото си, ако камерата не е съвсем точна
TOGETHER = 15  # толкова съседни точки по една стена грешат заедно (с около пиксел)
LEAN = 0.05  # окото обикновено е встрани от средата на снимката до толкова от височината си (3 градуса)
MANY = 5  # толкова дълбочини се пробват
SEEN = 0.45  # дъното е намерено, ако личи поне толкова
CLEARLY = 1.25  # и толкова пъти повече от всяко друго
APART_MM = 1.2  # на повече от толкова мм от него
TOO_FAR = 2.5  # пъти обичайната грешка на мрежата: ръб толкова далеч от нейното дъно е на нещо друго
COARSE = 2.5  # мм за пиксел: по-грубо перспективата не мери по-добре от мрежата
THIN = (0.6, 1.5, 0.6)  # тънка стена: толкова от ръба ѝ личи; на толкова пиксела (и дял от дебелината) от края е
RIM = (0.85, 0.6)  # толкова от силата на най-близкия ръб има и горният ръб на джоба (личи, колко е рязък)


def edge(e: RO.Edges, at: np.ndarray, way: np.ndarray, exact: bool = False) -> np.ndarray:
    """Колко рязко се сменя цветът напряко на посоката way в точките at (пиксели на снимката); 0, ако ръбът там върви на
    друга страна."""
    p = (at - e.at - 0.5) * e.k
    nx, ny = -way[..., 1], way[..., 0]
    xx, xy, yy = (ndimage.map_coordinates(a, [p[..., 1], p[..., 0]], order=1, cval=0.0) for a in (e.exact if exact else (e.xx, e.xy, e.yy)))
    own = np.maximum(xx * nx * nx + 2 * xy * nx * ny + yy * ny * ny, 0)
    return np.where(own > RO.ALONG * (xx + yy), np.sqrt(own), 0.0)


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


class Wall:
    """Стените под едно очертание: точките по ръба, накъде върви там и колко е висока стената."""

    def __init__(self, poly: Polygon, near: np.ndarray, size: tuple[float, float], up: bool = False, spacing: float = 0.35):
        """near[u, v]: височината на повърхността (мм) според формата досега; up: издатина (основата ѝ е отвън)."""
        ring = np.asarray(poly.exterior.coords)[:, :2]
        ring = ring if poly.exterior.is_ccw else ring[::-1]
        along = np.r_[0.0, np.cumsum(np.hypot(*np.diff(ring, axis=0).T))]
        n = int(np.clip(along[-1] / spacing, 48, 400))
        t = (np.arange(n) + 0.5) / n * along[-1]
        i = np.searchsorted(along, t, side="right") - 1
        self.way = unit(np.diff(ring, axis=0)[i])
        self.at = np.c_[np.interp(t, along, ring[:, 0]), np.interp(t, along, ring[:, 1])]
        self.out = np.c_[self.way[:, 1], -self.way[:, 0]]  # навън от очертанието
        self.poly, self.up = poly, up
        cell = np.array(size) / near.shape
        k = np.floor((self.at + (-self.out if up else self.out) * 2.0 * cell.max()) / cell).astype(int)  # горе до ръба
        inside = ((k >= 0) & (k < near.shape)).all(1)
        k = np.clip(k, 0, np.array(near.shape) - 1)
        self.high = np.where(inside, near[k[:, 0], k[:, 1]], 0.0)
        k = np.floor((self.at + self.out * 2.0 * cell.max()) / cell).astype(int)
        inside = ((k >= 0) & (k < near.shape)).all(1)
        k = np.clip(k, 0, np.array(near.shape) - 1)
        self.beside = np.where(inside, near[k[:, 0], k[:, 1]], 0.0)  # височината отвън: при издатина там е основата ѝ

    def seen(self, sight, low: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """За всяка точка [n] и всяка височина на дъното low [k]: (вижда ли се основата на стената, къде е на снимката,
        накъде върви ръбът там, с колко пиксела е напряко от горния ръб)."""
        eye, zc = sight.p[:2], sight.p[2]
        n, m = len(self.at), len(low)
        q = eye + (self.at - eye)[:, None] * ((zc - np.maximum(self.high[:, None], low + 0.1)) / (zc - low))[..., None]
        free = contains_xy(self.poly, q[..., 0], q[..., 1]) != self.up  # лъчът към основата минава покрай горния ръб
        at = np.repeat(self.at, m, 0)
        down = np.tile(low, n)
        base = sight.pixels(np.c_[at, down])[0].reshape(n, m, 2)
        way = unit(sight.pixels(np.c_[at + np.repeat(self.way, m, 0) * 0.2, down])[0].reshape(n, m, 2) - base)
        top = sight.pixels(np.c_[self.at, self.high])[0][:, None]
        off = np.abs((base - top)[..., 0] * way[..., 1] - (base - top)[..., 1] * way[..., 0])
        return free & (self.high[:, None] > low + 0.4), base, way, off


def on_rim(e: RO.Edges, sight, poly: Polygon, near: np.ndarray, size: tuple[float, float], up: bool = False,
           ring: bool = False) -> tuple[Polygon, float]:
    """(очертанието, наместено (преместено и разтегнато по двете оси; ring: кръгът остава кръг) върху самия ръб на
    снимката, по колко от него има ръб): десета от милиметъра встрани на горния ръб е милиметър в дълбочината."""
    share = 0.0
    for reach in (7.0, 4.0, 2.5):
        w = Wall(poly, near, size, up)
        at = np.c_[w.at, w.high]
        base = sight.pixels(at)[0]
        none = np.zeros(len(at))
        way = unit(sight.pixels(at + np.c_[w.way * 0.2, none])[0] - base)
        step = (sight.pixels(at + np.c_[w.out * 0.2, none])[0] - base) / 0.2 * e.k  # пиксели за мм навън
        nx = np.c_[way[:, 1], -way[:, 0]]
        nx *= np.sign((nx * step).sum(1, keepdims=True))
        gain = np.maximum((nx * step).sum(1), 1e-6)
        s, sure = places(e, base, way, nx, reach, True)
        if (sure > 0).sum() < 0.3 * len(s):
            return poly, 0.0
        c, big = np.array(poly.centroid.coords[0]), np.maximum(np.ptp(w.at, axis=0), 1e-6)
        grow = w.out * (w.at - c)
        J = np.c_[w.out, grow.sum(1)] if ring else np.c_[w.out, grow]
        hold = np.diag(np.r_[1, 1, [big.max() ** 2 / 2] if ring else big**2 / 4] * 0.02 * sure.sum())
        x = np.zeros(J.shape[1])
        for _ in range(5):
            left = J @ x * gain - s
            u = sure / (1 + left**2)
            x = np.linalg.solve((J * u[:, None]).T @ J + hold, (J * u[:, None]).T @ (s / gain))
        share = float(((sure > 0) & (np.abs(J @ x * gain - s) < 1.0)).mean())
        poly = affinity.translate(affinity.scale(poly, 1 + x[2], 1 + x[-1], origin=tuple(c)), x[0], x[1])
    return poly, share


def straight(e: RO.Edges, place, bounds: tuple, reach: float, free: tuple = ()) -> tuple[tuple, np.ndarray]:
    """(правоъгълникът (u0, v0, u1, v1), чиито страни са прави ръбове на снимката, каква част от всяка личи). bounds:
    откъде се започва, reach: на колко мм встрани се търси; place: точки в мм -> пиксели; free: страни по края на детайла
    (0-3), които остават. По тях се познава, че размазаното петно на картата е квадратен джоб, а не отвор."""
    b, seen = np.array(bounds, float), np.ones(4)
    for wide in (reach, 0.5 * reach):
        for i in range(4):
            if i in free:
                continue
            a = i % 2
            lo, hi = b[1 - a], b[3 - a]
            at = np.empty((48, 2))
            at[:, a], at[:, 1 - a] = b[i], lo + (hi - lo) * np.linspace(0.14, 0.86, 48)  # без заоблените ъгли
            base = place(at)
            per = (place(at + 0.2 * np.eye(2)[a]) - base) / 0.2
            way = unit(place(at + 0.2 * np.eye(2)[1 - a]) - base)
            fine = float(np.median(np.abs(per[:, 0] * way[:, 1] - per[:, 1] * way[:, 0]))) * e.k
            s = np.arange(-wide, wide + 1e-9, 0.5 / max(fine, 0.2))
            spots, go = base[:, None] + per[:, None] * s[:, None], np.repeat(way[:, None], len(s), 1)
            rough = edge(e, spots, go)
            line, strong = np.minimum(rough / (2 * e.least), 1).mean(0), rough.mean(0)
            k = int(np.argmax(line * np.exp(-0.5 * (s / (0.7 * wide)) ** 2)))
            # Когато стената на джоба се вижда, ръбовете са два и този на дъното винаги е по-навътре.
            top = (line >= RIM[0] * line[k]) & (strong >= RIM[1] * strong[k]) & (line == ndimage.maximum_filter1d(line, 5))
            k = int(np.flatnonzero(top)[-1 if i > 1 else 0]) if top.any() else k
            near = slice(max(k - 3, 0), k + 4)
            sharp = np.where(rough[:, near] > e.least, edge(e, spots[:, near], go[:, near], True), 0.0).sum(0)
            w = np.maximum(sharp - 0.5 * sharp.max(), 0)
            b[i] += float((w * s[near]).sum() / w.sum()) if w.sum() > 0 else float(s[k])
            seen[i] = line[k]
    return tuple(b.tolist()), seen


def thin(e: RO.Edges, place, i: int, at: float, inward: int, span: tuple[float, float], most: float) -> float | None:
    """Колко мм е дебела стената между джоб и края на детайла (правата u или v = at по оста i, навътре е inward): вътрешният
    ѝ ръб е права, успоредна на края и отделена от него, по цялата дължина на джоба (span). None: такава няма и джобът
    стига до края. place: точки в мм -> пиксели; most: по-дебела стена вече личи на картата."""
    pts = np.empty((64, 2))
    pts[:, i], pts[:, 1 - i] = at, span[0] + (span[1] - span[0]) * np.linspace(0.14, 0.86, 64)
    base = place(pts)
    per = (place(pts + 0.2 * inward * np.eye(2)[i]) - base) / 0.2
    way = np.repeat(unit(base[-1:] - base[:1]), len(pts), 0)
    fine = float(np.median(np.abs(per[:, 0] * way[:, 1] - per[:, 1] * way[:, 0]))) * e.k
    s = np.arange(0.0, most, 0.5 / max(fine, 0.2))
    spots = base[:, None] + per[:, None] * s[:, None]
    q = (spots - e.at - 0.5) * e.k
    room = ndimage.map_coordinates(e.room, [q[..., 1], q[..., 0]], order=1, cval=0.0)
    inside = (room > np.maximum(RO.RIM + THIN[1], THIN[2] * s * fine)).mean(0) >= 0.7  # краят на детайла наистина е при at
    rough = edge(e, spots, np.repeat(way[:, None], len(s), 1))
    line = np.where(inside, np.minimum(rough / (2 * e.least), 1).mean(0), 0.0)
    strong = np.where(inside, rough.mean(0), 0.0)
    peak = (line >= max(THIN[0], RIM[0] * line.max())) & (strong >= RIM[1] * strong.max()) & (strong == ndimage.maximum_filter1d(strong, 5))
    if not peak.any():
        return None
    k = int(np.flatnonzero(peak)[0])  # най-външният: по-навътре е основата на стената
    near = slice(max(k - 3, 0), k + 4)
    sharp = edge(e, spots[:, near], np.repeat(way[:, None], len(s[near]), 1), True).mean(0)
    w = np.maximum(sharp - 0.5 * sharp.max(), 0)
    return float((w * s[near]).sum() / w.sum()) if w.sum() > 0 else float(s[k])


def places(e: RO.Edges, at: np.ndarray, way: np.ndarray, nx: np.ndarray, reach: float, long: bool) -> tuple[np.ndarray, np.ndarray]:
    """(на колко пиксела по nx от всяка точка е ръбът, колко е сигурно). long: точките са подред по затворена линия и
    съседните си помагат."""
    s = np.arange(-reach, reach + 0.01, 0.5)
    q = at[:, None] + nx[:, None] * (s / e.k)[:, None]
    go = np.repeat(way[:, None], len(s), 1)
    clear = np.where(edge(e, q, go) > e.least, edge(e, q, go, True), 0.0)
    if long:
        clear = ndimage.uniform_filter1d(clear, 7, axis=0, mode="wrap")
    look = clear * np.exp(-0.5 * (s / reach) ** 2)
    i = look.argmax(1)
    row = np.arange(len(i))
    a, b, c = (clear[row, np.clip(i + k, 0, len(s) - 1)] for k in (-1, 0, 1))
    bend = np.where((i > 0) & (i < len(s) - 1), 0.5 * (a - c) / np.minimum(a - 2 * b + c, -1e-9), 0.0)
    sure = np.where((b > 0) & (i > 0) & (i < len(s) - 1), np.minimum(b / max(float(np.percentile(b, 75)), 1e-9), 1.0), 0.0)
    return s[i] + np.clip(bend, -0.5, 0.5) * 0.5, sure


def depth(e: RO.Edges, sight, walls: list[Wall], least: float = 0.0) -> list[dict]:
    """Височините, на които може да е дъното под тези стени, най-ясната първо: [{"low", "seen": колко личи (0-1),
    "points": колко точки се виждат, "fine": на колко мм отговаря пиксел}]."""
    high = max((float(np.percentile(w.high, 90)) for w in walls), default=0.0)
    if high <= least + 0.5:
        return []
    far = max(float(np.percentile(np.abs(((w.at - sight.p[:2]) * w.out).sum(1)), 90)) for w in walls)
    fine = sight.fpx * far / (sight.p[2] - high) ** 2 * e.k  # толкова пиксела е милиметър в дълбочината, където личи най-добре
    lows = np.arange(least, high, float(np.clip(STEP / max(fine, 1e-6), 0.05, 1.0)))
    score, many = np.zeros(len(lows)), np.zeros(len(lows))
    for w in walls:
        free, at, way, off = w.seen(sight, lows)
        free &= off * e.k > APART
        size = np.where(free, edge(e, at, way), 0.0)
        top = size.max(1, keepdims=True)  # всяка точка показва най-рязкото място по пътя си
        score += (size / np.maximum(top, 1e-9) * np.minimum(top / (2 * e.least), 1)).sum(0)
        many += free.sum(0)
    score = np.where(many >= FEW, score / np.maximum(many, 1), 0.0)
    out, left, wide = [], score.copy(), max(2, int(round(2.0 / STEP)))
    while left.max() > 0 and len(out) < MANY:
        i = int(np.argmax(left))
        left[max(i - wide, 0) : i + wide + 1] = 0
        low, per = placed(e, sight, walls, float(lows[i]))
        out.append({"low": low, "seen": float(score[i]), "points": int(many[i]), "fine": 1 / max(per, 1e-6)})
    return out


def rows_of(e: RO.Edges, sight, w: Wall, low: float, reach: float) -> np.ndarray | None:
    """За всяка видима точка от основата на стената при дъно на височина low: колко пиксела се мести ръбът напряко, ако
    дъното е с 1 мм по-високо; ако е с 1 мм встрани по u и по v; колко встрани е на снимката всъщност; колко е сигурно."""
    free, at, way, off = w.seen(sight, np.array([low - 0.2, low, low + 0.2]))
    ok = free[:, 1] & (off[:, 1] * e.k > APART)
    if not ok.any():
        return None
    a, go = at[ok, 1], way[ok, 1]
    nx = np.c_[go[:, 1], -go[:, 0]]
    up = ((at[ok, 2] - at[ok, 0]) * nx).sum(1) / 0.4 * e.k
    side = ((sight.pixels(np.c_[w.at[ok] + w.out[ok] * 0.2, np.full(ok.sum(), low)])[0] - a) / 0.2 * e.k * nx).sum(1)
    s, sure = places(e, a, go, nx, reach, False)
    return np.c_[up, w.out[ok] * side[:, None], s, sure]


def solved(J: np.ndarray, s: np.ndarray, sure: np.ndarray, hold: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Най-малките квадрати с точки, които може и да са на друг ръб: (решението, тежестите)."""
    x, u = np.zeros(J.shape[1]), sure
    for _ in range(6):
        u = sure / (1 + (J @ x - s) ** 2) ** 2
        x = np.linalg.solve((J * u[:, None]).T @ J + hold, (J * u[:, None]).T @ s)
    return x, u


def placed(e: RO.Edges, sight, walls: list[Wall], low: float) -> tuple[float, float]:
    """(точната височина на дъното около low, пиксели за мм)."""
    per = 0.0
    for reach in (REACH, REACH / 2):
        rows = [r for w in walls for r in [rows_of(e, sight, w, low, reach)] if r is not None]
        if not rows:
            return low, per
        up, su, sv, s, sure = np.concatenate(rows).T
        if (sure > 0).sum() < FEW:
            return low, per
        hold = np.diag([1e-6, 1 / SIDEWAYS**2, 1 / SIDEWAYS**2]) * 0.05 * len(s)
        x, u = solved(np.c_[up, su, sv], s, sure, hold)
        per = float(np.sqrt((u * up**2).sum() / max(u.sum(), 1e-9)))
        low = low + float(np.clip(x[0], -reach / max(per, 0.05), reach / max(per, 0.05)))
    return low, per


def lean(e: RO.Edges, sight, groups: list[tuple[list[Wall], float, float]]) -> tuple[np.ndarray, np.ndarray]:
    """(с колко мм да се премести окото по u и v, за да са стените отвесни; с колко може да греши това). Телефонът никога не
    е съвсем успореден на масата, а очертанието на тънка плоча почти не издава наклона; тогава всичко високо излиза встрани.
    groups: [(стени с общо дъно, височината му, с колко мм може да греши)]."""
    unknown = np.zeros(2), np.full(2, LEAN * sight.p[2])
    zc, rows = sight.p[2], []
    for i, (walls, low, off) in enumerate(groups):
        for w in walls:
            r = rows_of(e, sight, w, low, REACH)
            if r is None:
                continue
            deep = float(np.median(w.high)) - low
            k = deep / max(zc - low - deep, 1.0)  # окото с 1 мм встрани: дъното спрямо ръба си се мести с толкова
            own = np.zeros((len(r), len(groups)))
            own[:, i] = r[:, 0]
            rows.append(np.c_[k * r[:, 1:3], own, r[:, 3:]])
    if not rows:
        return unknown
    q = np.concatenate(rows)
    J, s, sure = q[:, :-2], q[:, -2], q[:, -1]
    if (sure > 0).sum() < FEW:
        return unknown
    hold = np.diag(1 / np.r_[LEAN * zc, LEAN * zc, [max(off, 0.05) for _, _, off in groups]] ** 2) * TOGETHER
    x, u = solved(J, s, sure, hold)
    return x[:2], np.sqrt(np.diag(np.linalg.inv((J * u[:, None]).T @ J + hold))[:2] * TOGETHER)


def likely(found: list[dict], guess: float, off: float) -> float | None:
    """Височината на дъното, ако една от намерените (depth) е явно най-вероятната: личи добре и е близо до тази от
    мрежата (guess, която обикновено греши с off)."""
    rows = []
    for f in found:
        if f["fine"] <= COARSE and abs(f["low"] - guess) < TOO_FAR * off:
            near = math.exp(-0.5 * ((f["low"] - guess) / off) ** 2)
            rows.append((f["seen"] * near, f["low"], f["seen"]))
    if not rows:
        return None
    best = max(rows)
    others = [r[0] for r in rows if abs(r[1] - best[1]) > APART_MM]
    return best[1] if best[2] >= SEEN and best[0] >= CLEARLY * max(others, default=0.0) else None
