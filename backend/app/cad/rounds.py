"""Кръглите ръбове по стената на детайла: отвори, зенкери, втулки. Маската изпуска отвора, през който се вижда масата (той
не е тъмен), а тъмното петно в него не е целият отвор. Тук кръгът се търси по самия му ръб: всяка точка от ръб гласува
за средите на кръговете, които минават през нея (накъдето се сменя цветът), а намереният кръг се мери по лъчи от
средата му. Снимано е право срещу стената, затова отворът в нея е кръг, а не елипса."""

import math

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

SIDE = 1100  # дългата страна на детайла, най-много толкова пиксела
SOFT = 1.2  # заглаждане преди производната (пиксели)
DARKEST = 12.0  # цветът е в логаритъм от (яркост + толкова): отвор в сянка личи колкото отвор на светло
EDGE = 0.012  # ръб: цветът се сменя поне толкова (в логаритъм, на пиксел)
OVER_NOISE = 3.0  # и толкова пъти повече от обичайното по детайла
SMALLEST = 5.0  # пиксела радиус
LARGEST = 0.47  # дял от по-късата страна на детайла
OCTAVE = 8  # радиуса на всяко удвояване
SHARE = 0.22  # кандидат: толкова от обиколката гласува за средата му
MANY = 160  # най-много толкова кандидати се мерят
RAYS = 96
SPAN = (0.25, 0.12, 0.07, 0.05)  # докъде от очаквания радиус се търси ръбът при всяко мерене (дял от него)
NEAR = (1.3, 0.02)  # точка от кръга: до толкова (пиксели; дял от радиуса) от него
FULL = 0.62  # кръг: поне толкова от обиколката му е ръб
GAP = 0.3  # и празното на едно място е най-много толкова
OVAL = 0.08  # дял от радиуса: повече е елипса, а не кръг пред камерата
SAME = (0.12, 0.08)  # един и същ кръг: средите (дял от радиуса) и радиусите се разминават до толкова
RIM = 2.0  # пиксела: дотук стига самият край на детайла
ALONG = 0.75  # ръбът върви по линията, ако толкова от смяната на цвета е напряко на нея
CLEAR = 0.85  # само кръгове, от чиято обиколка личи поне толкова: шумът и буквите рядко стигат дотам
DARK = 0.45  # толкова от яркостта на стената е тъмно: дълбок отвор
APART = 0.06  # цветовете на детайла и масата се различават поне толкова (в логаритъм, без яркостта)
FAR_RIM = 0.7  # по-малък кръг в по-голям, поне толкова от него, с тъмното между тях: далечният ръб на същия отвор


class Edges:
    """Ръбовете на снимката около детайла. k: пиксели тук за пиксел на снимката, at: горният ляв ъгъл на изрязаното."""

    def __init__(self, im: Image.Image, outer: np.ndarray):
        outer = np.asarray(outer, float)
        lo = np.maximum(np.floor(outer.min(0)) - 12, 0).astype(int)
        hi = np.minimum(np.ceil(outer.max(0)) + 12, im.size).astype(int)
        self.at, self.k = lo, min(1.0, SIDE / (hi - lo).max())
        size = tuple(np.maximum(np.round((hi - lo) * self.k), 8).astype(int).tolist())
        crop = im.crop((*lo.tolist(), *hi.tolist())).convert("RGB")
        self.rgb = np.asarray(crop.resize(size, Image.LANCZOS) if self.k < 1 else crop, np.float32)
        flat = Image.new("1", (self.rgb.shape[1], self.rgb.shape[0]))
        ImageDraw.Draw(flat).polygon([tuple(q) for q in (outer - lo) * self.k], fill=1)
        self.part = np.asarray(flat)
        self.room = ndimage.distance_transform_edt(self.part)  # до края на детайла
        self.table = ndimage.distance_transform_edt(~self.part) > 2
        self.xx, self.xy, self.yy = self.changes(np.log(self.rgb + DARKEST))
        self.exact = self.changes(self.rgb)  # в логаритъм ръбът е изместен към тъмното: мястото му се мери тук
        half = (self.xx + self.yy) / 2
        self.size = np.sqrt(half + np.sqrt((self.xx - self.yy) ** 2 / 4 + self.xy**2))
        self.angle = 0.5 * np.arctan2(2 * self.xy, self.xx - self.yy)
        inner = self.room > 4
        self.least = max(EDGE, OVER_NOISE * float(np.median(self.size[inner]))) if inner.any() else EDGE

    @staticmethod
    def changes(rgb: np.ndarray) -> tuple:
        """Смяната на трите цвята заедно: ръб между два цвята с еднаква яркост също е ръб."""
        gx = np.stack([ndimage.gaussian_filter(rgb[..., c], SOFT, order=(0, 1)) for c in range(3)])
        gy = np.stack([ndimage.gaussian_filter(rgb[..., c], SOFT, order=(1, 0)) for c in range(3)])
        return (gx * gx).sum(0), (gx * gy).sum(0), (gy * gy).sum(0)

    def points(self) -> tuple[np.ndarray, np.ndarray]:
        """(точките по ръбовете вътре в детайла, накъде се сменя цветът в тях)."""
        y, x = np.nonzero((self.size > self.least) & (self.room > 1.5))
        t = self.angle[y, x]
        way = np.c_[np.cos(t), np.sin(t)]
        here = self.size[y, x]
        for s in (-1, 1):  # само най-рязкото място напряко на ръба
            q = np.c_[x, y] + s * way
            here = np.where(ndimage.map_coordinates(self.size, [q[:, 1], q[:, 0]], order=1) > self.size[y, x], 0, here)
        return np.c_[x, y][here > 0].astype(float), way[here > 0]

    def along(self, c: np.ndarray, t: np.ndarray, r: np.ndarray, exact: bool = False) -> np.ndarray:
        """Колко рязко се сменя цветът навън от c, на разстояние r[лъч, проба] по лъчите t."""
        dx, dy = np.cos(t)[:, None], np.sin(t)[:, None]
        at = [(c[1] + dy * r).ravel(), (c[0] + dx * r).ravel()]
        xx, xy, yy = (ndimage.map_coordinates(a, at, order=1, mode="nearest").reshape(r.shape) for a in (self.exact if exact else (self.xx, self.xy, self.yy)))
        return np.sqrt(np.maximum(xx * dx * dx + 2 * xy * dx * dy + yy * dy * dy, 0))


def shows(e: Edges, line: np.ndarray, reach: float = 3.0) -> np.ndarray:
    """По затворената линия line (пиксели на снимката), на всеки пиксел и половина: има ли там ръб, който върви по нея,
    до reach пиксела встрани. Без местата по края на детайла: там ръб има винаги."""
    q = (np.asarray(line, float) - e.at - 0.5) * e.k
    q = np.r_[q, q[:1]]
    along = np.r_[0.0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
    n = max(int(along[-1] / 1.5), 8)
    t = (np.arange(n) + 0.5) / n * along[-1]
    p = np.c_[np.interp(t, along, q[:, 0]), np.interp(t, along, q[:, 1])]
    way = np.c_[np.interp(t + 1, along, q[:, 0]), np.interp(t + 1, along, q[:, 1])] - p
    way /= np.maximum(np.linalg.norm(way, axis=1, keepdims=True), 1e-9)
    nx, ny = way[:, 1][:, None], -way[:, 0][:, None]
    s = np.linspace(-reach, reach, 2 * int(np.ceil(reach / 0.7)) + 1)
    at = [(p[:, 1:] + ny * s).ravel(), (p[:, :1] + nx * s).ravel()]
    xx, xy, yy = (ndimage.map_coordinates(a, at, order=1, mode="nearest").reshape(n, -1) for a in (e.xx, e.xy, e.yy))
    own = np.maximum(xx * nx * nx + 2 * xy * nx * ny + yy * ny * ny, 0)
    inner = ndimage.map_coordinates(e.room, [p[:, 1], p[:, 0]], order=0, cval=0.0) > reach + RIM
    return ((np.sqrt(own) > e.least) & (own > ALONG * (xx + yy))).any(1)[inner]


def centres(e: Edges) -> list[tuple[float, float, float, float]]:
    """Къде може да има кръг: [(дял от обиколката, x, y, радиус)], най-пълните първо."""
    pts, way = e.points()
    if len(pts) < 12:
        return []
    h, w = e.part.shape
    most = LARGEST * min(np.ptp(np.nonzero(e.part), axis=1) + 1)
    found = []
    level = 0
    while True:
        cell = 2**level  # по-големите кръгове се търсят на по-едра мрежа: средата им е толкова по-размита
        first = SMALLEST if level == 0 else 10.0
        radii = first * 2 ** (np.arange(OCTAVE * (2 if level == 0 else 1)) / OCTAVE)
        if first * cell > most:
            break
        gh, gw = h // cell + 2, w // cell + 2
        for r in radii[radii * cell <= most]:
            votes = np.zeros(gh * gw, np.float32)
            for s in (-1, 1):
                q = np.round((pts + s * r * cell * way) / cell).astype(int)
                ok = (q >= 0).all(1) & (q[:, 0] < gw) & (q[:, 1] < gh)
                votes += np.bincount(q[ok, 1] * gw + q[ok, 0], minlength=gh * gw).astype(np.float32)
            soft = 0.06 * r + 0.5
            acc = ndimage.gaussian_filter(votes.reshape(gh, gw), soft) * (2 * math.pi * soft**2) / (2 * math.pi * r * cell)
            top = (acc > SHARE) & (acc == ndimage.maximum_filter(acc, size=2 * int(0.5 * r) + 1))
            for y, x in zip(*np.nonzero(top)):
                found.append((float(acc[y, x]), float(x * cell), float(y * cell), float(r * cell)))
        level += 1
    found.sort(reverse=True)
    kept = []
    for share, x, y, r in found:
        if all(math.hypot(x - a, y - b) > 0.3 * r or abs(math.log(r / q)) > 0.16 for _, a, b, q in kept):
            kept.append((share, x, y, r))
            if len(kept) == MANY:
                break
    return kept


def measured(e: Edges, x: float, y: float, r: float) -> dict | None:
    """Кръгът около (x, y), измерен по лъчи: {"c", "r", "oval": (по cos 2t, по sin 2t), "full"} или None."""
    t = np.arange(RAYS) * 2 * math.pi / RAYS
    A = np.c_[np.ones(RAYS), np.cos(t), np.sin(t), np.cos(2 * t), np.sin(2 * t)]
    c, k = np.array([x, y]), np.array([r, 0, 0, 0, 0], float)  # радиусът по посоки: r + среда + сплеснатост
    for step, span in enumerate(SPAN):
        reach = max(span * k[0], 2.0)
        s = np.linspace(-reach, reach, 2 * int(np.ceil(reach / 0.7)) + 1)
        curve = A @ k
        g = e.along(c, t, np.maximum(curve[:, None] + s, 0.5))
        rows = np.arange(RAYS)
        clear = g.max(1) > e.least
        if step >= 2:
            g = e.along(c, t, np.maximum(curve[:, None] + s, 0.5), exact=True)
        best = np.argmax(g * (1 - 0.35 * np.abs(s) / reach), 1)
        b0, b1, b2 = g[rows, np.maximum(best - 1, 0)], g[rows, best], g[rows, np.minimum(best + 1, len(s) - 1)]
        bend = b0 - 2 * b1 + b2
        off = np.where((best > 0) & (best < len(s) - 1) & (bend < 0), 0.5 * (b0 - b2) / np.minimum(bend, -1e-9), 0)
        rho = curve + s[best] + np.clip(off, -0.5, 0.5) * (s[1] - s[0])
        if clear.mean() < 0.4:
            return None
        use = A[:, :3] if step == 0 else A
        w = clear.astype(float)
        for _ in range(8):
            H = use.T @ (use * w[:, None]) + 1e-9 * np.eye(use.shape[1])
            fit = np.linalg.solve(H, use.T @ (w * rho))
            d = rho - use @ fit
            loose = max(NEAR[0], NEAR[1] * abs(fit[0]), 1.2 * float(np.median(np.abs(d[clear]))))
            w = clear / (1 + (d / loose) ** 2) ** 2
        fit = np.r_[fit, np.zeros(5 - len(fit))]
        c = c + fit[1:3]
        k = np.r_[fit[0], 0, 0, fit[3:]]
        if not SMALLEST * 0.8 <= k[0] <= 1.4 * r or np.hypot(*(c - [x, y])) > 0.35 * r:
            return None
    good = clear & (np.abs(d) < max(NEAR[0], NEAR[1] * k[0]))
    empty = np.flatnonzero(np.r_[good, good])
    gap = float(np.diff(empty).max() - 1) / RAYS if len(empty) > 1 else 1.0
    if good.mean() < FULL or gap > GAP or np.hypot(k[3], k[4]) > OVAL * k[0]:
        return None
    ix, iy = np.clip(np.round(c).astype(int), 0, [e.part.shape[1] - 1, e.part.shape[0] - 1])
    if e.room[iy, ix] < 0.98 * k[0]:
        return None  # стига до края на детайла: заобленият му край, а не отвор
    return {"c": c, "r": float(k[0]), "oval": (float(k[3]), float(k[4])), "full": float(good.mean())}


def ring(got: dict, n: int = 72, grow: float = 0.0) -> np.ndarray:
    t = np.arange(n) * 2 * math.pi / n
    r = got["r"] + grow + got["oval"][0] * np.cos(2 * t) + got["oval"][1] * np.sin(2 * t)
    return got["c"] + np.c_[np.cos(t), np.sin(t)] * r[:, None]


def tint(rgb) -> np.ndarray:
    """Цветът без яркостта: еднакъв на светло и на сянка."""
    v = np.asarray(rgb, float) + DARKEST
    return np.log(v[..., [0, 2]] / v[..., [1]])


def seen(e: Edges, c: np.ndarray, r0: float, r1: float) -> np.ndarray:
    """Пикселите между двата кръга около c, които са на детайла."""
    x0, y0 = np.maximum(np.floor(c - r1), 0).astype(int)
    x1, y1 = np.minimum(np.ceil(c + r1) + 1, e.part.shape[::-1]).astype(int)
    y, x = np.mgrid[y0:y1, x0:x1]
    far = np.hypot(x - c[0], y - c[1])
    return e.rgb[y0:y1, x0:x1][(far >= r0) & (far <= r1) & (e.room[y0:y1, x0:x1] > 1.5)]


def look(e: Edges, got: dict, r0: float, r1: float) -> dict:
    """Какво се вижда между r0 и r1 (дялове от радиуса): "table" (дял, който прилича на масата), "dark" (дял тъмно),
    "part" (дял с цвета на стената около кръга), "light" (яркостта спрямо нея)."""
    return compared(e, seen(e, got["c"], r0 * got["r"], r1 * got["r"]), seen(e, got["c"], 1.12 * got["r"], 1.6 * got["r"] + 3))


def within(e: Edges, line: np.ndarray) -> dict:
    """Същото за затворена линия (пиксели на снимката), която не е кръг."""
    q = (np.asarray(line, float) - e.at - 0.5) * e.k
    big = float(np.ptp(q, axis=0).max())
    lo = np.maximum(np.floor(q.min(0) - 0.4 * big - 4), 0).astype(int)
    hi = np.minimum(np.ceil(q.max(0) + 0.4 * big + 5), e.part.shape[::-1]).astype(int)
    if (hi - lo < 4).any():
        return compared(e, np.zeros((0, 3)), np.zeros((0, 3)))
    flat = Image.new("1", tuple((hi - lo).tolist()))
    ImageDraw.Draw(flat).polygon([tuple(p) for p in q - lo], fill=1)
    flat, box = np.asarray(flat), np.s_[lo[1]:hi[1], lo[0]:hi[0]]
    deep, away, on = ndimage.distance_transform_edt(flat), ndimage.distance_transform_edt(~flat), e.room[box] > 1.5
    r = float(deep.max())
    return compared(e, e.rgb[box][on & (deep > 0.14 * r)], e.rgb[box][on & (away > 0.12 * r) & (away < 0.6 * r + 3)])


def corners(e: Edges, square: np.ndarray, shapes: list[np.ndarray]) -> tuple[list[float], float]:
    """(за всяка форма: каква част от ъглите на правоъгълника square я потвърждава: вън от нея е стената, вътре - не;
    каква част от средата изглежда като стената: тогава по цвета нищо не се познава). Линиите са в пиксели на снимката,
    последната форма е най-кръглата."""
    lines = [(np.asarray(q, float) - e.at - 0.5) * e.k for q in (square, *shapes)]
    big = float(np.ptp(lines[0], axis=0).max())
    lo = np.maximum(np.floor(lines[0].min(0) - 0.3 * big - 4), 0).astype(int)
    hi = np.minimum(np.ceil(lines[0].max(0) + 0.3 * big + 5), e.part.shape[::-1]).astype(int)
    none = [0.0] * len(shapes), 1.0
    if (hi - lo < 4).any():
        return none
    masks = []
    for q in lines:
        flat = Image.new("1", tuple((hi - lo).tolist()))
        ImageDraw.Draw(flat).polygon([tuple(p) for p in q - lo], fill=1)
        masks.append(np.asarray(flat))
    box = np.s_[lo[1]:hi[1], lo[0]:hi[0]]
    whole, away = masks[0], ndimage.distance_transform_edt(~masks[0])
    on = e.room[box] > 1.5
    around = e.rgb[box][on & (away > 2) & (away < 0.25 * big + 3)]
    if len(around) < 8 or not whole.any():
        return none
    wall = np.median(around, 0)
    light = e.rgb[box].mean(2) / max(float(wall.mean()), 1.0)
    like = (light > 0.7) & (light < 1.4) & (np.linalg.norm(tint(e.rgb[box]) - tint(wall), axis=2) < APART)
    spots = whole & ~masks[-1] & on & (ndimage.distance_transform_edt(whole) > 1.5)
    if spots.sum() < 12:
        return none
    return [float((like != q)[spots].mean()) for q in masks[1:]], float(like[whole & on].mean())


def compared(e: Edges, core: np.ndarray, around: np.ndarray) -> dict:
    if len(core) < 8 or len(around) < 8:
        return {"table": 0.0, "dark": 0.0, "part": 1.0, "light": 1.0}
    wall = np.median(around, 0)
    own, light = tint(wall), core.mean(1) / max(float(wall.mean()), 1.0)
    dark = light < DARK
    to_part = np.linalg.norm(tint(core) - own, axis=1)
    part = ~dark & (light > 0.7) & (to_part < APART)
    table = np.zeros(len(core), bool)
    if e.table.sum() > 50:
        other = np.median(tint(e.rgb[e.table]), 0)
        apart = float(np.linalg.norm(own - other))
        if apart > APART:  # иначе по цвета не личи кое е масата
            to_table = np.linalg.norm(tint(core) - other, axis=1)
            table = ~dark & (to_table < 0.5 * apart) & (core.mean(1) < 1.15 * np.percentile(e.rgb[e.table].mean(1), 90))
            part &= to_part < to_table
    return {"table": round(float(table.mean()), 3), "dark": round(float(dark.mean()), 3),
            "part": round(float(part.mean()), 3), "light": round(float(np.median(light)), 3)}  # fmt: skip


def find(im: Image.Image, outer: np.ndarray) -> list[dict]:
    """Кръговете по стената на детайла, най-големите първо: {"pts": точките на ръба (пиксели на снимката), "full": дял
    от обиколката, който личи, "table", "dark", "part", "light": какво се вижда вътре (look)}."""
    e = Edges(im, outer)
    kept: list[dict] = []
    for _, x, y, r in centres(e):
        got = measured(e, x, y, r)
        if got is None or got["full"] < CLEAR:
            continue
        twin = next((i for i, q in enumerate(kept) if np.hypot(*(q["c"] - got["c"])) < SAME[0] * got["r"]
                     and abs(math.log(q["r"] / got["r"])) < SAME[1]), None)  # fmt: skip
        if twin is None:
            kept.append(got)
        elif got["full"] > kept[twin]["full"]:
            kept[twin] = got
    kept.sort(key=lambda g: -g["r"])
    out = []
    for g in kept:
        if not any(FAR_RIM * q["r"] < g["r"] and np.hypot(*(q["c"] - g["c"])) < q["r"] - g["r"] + 0.1 * q["r"]
                   and look(e, q, min(g["r"] / q["r"] + 0.05, 0.93), 0.97)["part"] < 0.4 for q in out):  # fmt: skip
            out.append(g)
    return [{"pts": np.round(ring(g) / e.k + e.at + 0.5, 2).tolist(), "full": round(g["full"], 3)} | look(e, g, 0, 0.86) for g in out]
