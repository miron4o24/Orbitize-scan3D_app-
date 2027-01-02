"""Нивата по стените на сложен детайл: джобове, стъпала, издатини, ребра, зенкеровани отвори.

Трите очертания (отгоре, отпред, отстрани) не показват какво има вътре в тях: кутия с дъно на 3 мм излизаше плътна
тухла, а кръгла издатина върху плоча - квадратна (сечението на две ивици). AI дълбочината (app/depth.py) вижда всяко
стъпало с рязък ръб, но височините ѝ са само приблизителни. Затова от нея се взима КЪДЕ са нивата и кое е по-високо,
а колко е високо - от очертанията отстрани, където се вижда, и накрая от шублера.

1. ortho: всеки пиксел на снимката се връща на мястото си в мм с височината си (перспективата изчезва: стената, която
   се вижда отстрани, става линия). Резултатът е карта на височините по изгледа; по-високото закрива по-ниското.
2. regions: картата се разделя по резките стъпала на области; всяка е равна (ниво) или наклонена/крива (оставя се на
   очертанията отстрани).
3. tree: областите се подреждат една в друга: в джоба има крачета, в крачето - отвор.
4. apply: всяко ниво става елемент на описанието (design.py): "layer" (цялата стена е по-ниска, освен издатините),
   джоб или отвор с дълбочина, издатина ("keep": около нея се маха материалът). Стените се гледат една след друга и се
   добавя само това, което още го няма във формата (Model): така едно стъпало не се брои два пъти.
5. Очертание отстрани, което вече следва от елементите, става правоъгълник: без излишни мерки."""

import copy
import gc
import itertools
import json
import logging
import math
import re
import threading
import warnings
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from shapely import affinity, contains_xy, minimum_bounding_circle
from shapely.geometry import LineString, Point, Polygon, box as shp_box
from shapely.ops import unary_union

from .. import guard
from . import design as D
from . import fit
from . import mirror
from . import photos as P
from . import planes as PL
from . import proof, trace
from . import walls as WA

log = logging.getLogger("uvicorn.error")

GRID = 460  # клетки по по-дългата страна на картата
PAD = 0.15  # поле около детайла за мрежата: вижда и масата (височина 0)
STEEP = 1.7  # наклон (мм на мм), от който нататък е стена, а не повърхност (60 градуса)
STEP = 0.045  # най-малкото стъпало: дял от височината
STEP_MM = 0.7
SAME = 0.035  # нива, по-близки от толкова (дял от височината), са едно
LEAST = 0.0011  # най-малката област: дял от лицето на изгледа
LEAST_MM = 1.6  # и поне квадрат с такава страна
TILT = 0.22  # равна област: наклонът ѝ от край до край е най-много толкова от височината (мрежата леко накланя дъното)
ROUGH = 0.045  # и отклонението от равнината е до толкова
FLUSH = 0.06  # до толкова (дял от височината) под най-високото е на нивото на стената
EXACT = 0.95  # а когато ръбът ѝ е от самата снимка - толкова
LIKE = 0.93  # форма (кръг, правоъгълник, канал) съвпада с областта поне толкова
TOUCH = 0.035  # страна на област до толкова от ръба на изгледа е на него
MODEL_CELLS = 190  # кубчета по най-дългата страна на формата за сравнение
FACE = {("z", 1): "top", ("z", -1): "bottom", ("y", -1): "front", ("y", 1): "back", ("x", 1): "right",
        ("x", -1): "left"}  # fmt: skip
AXIS = {"top": "z", "side": "y", "end": "x"}
ORDER = ("top", "bottom", "front", "back", "right", "left")


# --- Дълбочината ------------------------------------------------------------------------------------------------------


def disparity(job: Path, name: str, path: Path, shot: dict, load) -> tuple[np.ndarray, tuple]:
    """Относителната близост (по-голямо: по-близо) в изрязване около детайла, запазена на диска за снимката."""
    from .. import depth as DP
    from .vision import load as open_photo

    st = path.stat()
    cache = job / "cad" / "levels" / f"{name}-{st.st_mtime_ns}-{st.st_size}-{DP.MODEL.stem}.npz"
    pts = np.asarray(shot["outer"], float)
    (x0, y0), (x1, y1) = pts.min(0), pts.max(0)
    pad = PAD * max(x1 - x0, y1 - y0)
    w, h = shot["size"]
    crop = (int(max(0, x0 - pad)), int(max(0, y0 - pad)), int(min(w, x1 + pad)), int(min(h, y1 + pad)))
    with _net_lock:  # предварителното четене (warm) може още да върви: изчаква се снимката, а не се смята втори път
        if cache.exists():
            z = np.load(cache)
            if tuple(int(v) for v in z["box"]) == crop:
                return z["disp"].astype(np.float32), crop
        disp = np.asarray(seen_by(load, open_photo(path).crop(crop)), np.float32)
        k = max(1, math.ceil(max(disp.shape) / 1000))
        disp = disp[::k, ::k]
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, disp=disp, box=np.array(crop))
        return disp, crop


def drawn(shape: tuple[int, int], polys: list) -> np.ndarray:
    im = Image.new("L", (shape[1], shape[0]), 0)
    draw = ImageDraw.Draw(im)
    for p in polys:
        if len(p) >= 3:
            draw.polygon([(float(x), float(y)) for x, y in p], fill=1)
    return np.asarray(im, bool)


# --- Картата на височините ----------------------------------------------------------------------------------------------


def ortho(disp: np.ndarray, crop: tuple, shot: dict, eu, ev, U: float, V: float, T: float, skip=(), curve=None,
          ends: tuple | None = None) -> dict:  # fmt: skip
    """Картата на височините над масата (мм) по изгледа: {"Z" [u, v], "M" (къде има детайл), "step", "outer" (самото
    очертание без перспективата)}. T: размерът на детайла към телефона. skip: отворите (пиксели), през които се вижда
    масата. curve: поправката на височините (anchor). ends: докъде стига детайлът на всяка височина (reaches). Височината 0 е
    масата около детайла, T - най-близкото от него; разстоянието до телефона - от мярката."""
    eu, ev = np.asarray(eu, float), np.asarray(ev, float)
    span = np.ptp(np.asarray(shot["outer"], float), axis=0) * [disp.shape[1] / (crop[2] - crop[0]), disp.shape[0] / (crop[3] - crop[1])]
    if span.max() < 1.4 * GRID:  # малка снимка: иначе повечето клетки остават без пиксел
        disp = ndimage.zoom(disp, 1.4 * GRID / span.max(), order=1, mode="nearest", grid_mode=True)
    n_y, n_x = disp.shape
    kx, ky = (crop[2] - crop[0]) / n_x, (crop[3] - crop[1]) / n_y
    local = lambda pts: (np.asarray(pts, float) - [crop[0], crop[1]]) / [kx, ky]  # noqa: E731
    outer = np.asarray(shot["outer"], float)
    inside = drawn(disp.shape, [local(outer)])
    gone = drawn(disp.shape, [local(h) for h in skip]) if len(skip) else np.zeros_like(inside)
    edge = max(2, round(0.008 * max(disp.shape)))
    dist = ndimage.distance_transform_edt(inside)
    core = dist > edge
    if core.sum() < 200:
        core = inside
    ring = ~ndimage.binary_dilation(inside, iterations=3 * edge)
    table = float(np.median(disp[ring])) if ring.sum() > 200 else float(np.percentile(disp, 2))
    high = float(np.percentile(disp[core & ~gone], 98.5))
    if high <= table:
        raise ValueError("flat depth")
    if "shade" in shot:
        outer = without_shadow(outer, inside, disp, table, high, (crop, kx, ky), shot["shade"], shot.setdefault("memo", {}))
    found = outer
    inside = drawn(disp.shape, [local(outer)])
    core = ndimage.distance_transform_edt(inside) > edge
    core = core if core.sum() >= 200 else inside
    # По самия ръб мрежата смесва детайла с масата: височината е тази малко по-навътре.
    iy, ix = ndimage.distance_transform_edt(~core, return_distances=False, return_indices=True)
    d = disp[iy, ix]
    w, h_img = shot["size"]
    fpx = (shot.get("f35") or P.F35_DEFAULT) * math.hypot(w, h_img) / 43.27
    c = np.array([w / 2, -h_img / 2])
    ys, xs = np.nonzero(inside & ~gone)
    q = np.c_[crop[0] + (xs + 0.5) * kx, -(crop[1] + (ys + 0.5) * ky)] - c
    dq = d[ys, xs]
    oq = np.c_[outer[:, 0], -outer[:, 1]] - c
    lo = np.clip(local(outer).astype(int), 0, [n_x - 1, n_y - 1])
    do = ndimage.gaussian_filter1d(d[lo[:, 1], lo[:, 0]], max(1.0, len(lo) / 700), mode="wrap")
    do = table + (high - table) * steady((do - table) / (high - table), outer)
    zc = fpx * math.sqrt(U * V / max(np.ptp(oq @ eu) * np.ptp(oq @ ev), 1e-9)) + T

    def raw(v):  # и над T, без поправката
        k = (1 / (zc - T) - 1 / zc) / (high - table)
        return np.maximum(zc - 1 / np.maximum(1 / zc + k * (v - table), 1e-9), 0)

    def height(v):
        h = np.minimum(raw(v), T)
        return h if curve is None else np.interp(h, *curve)

    for _ in range(6):
        r = (zc - height(do)) / fpx
        a, b = (oq @ eu) * r, (oq @ ev) * r
        (a0, a1), (b0, b1) = np.percentile(a, [0.4, 99.6]), np.percentile(b, [0.4, 99.6])
        zc = max(zc * math.sqrt(U * V / max((a1 - a0) * (b1 - b0), 1e-9)), 1.2 * T)
    r = (zc - height(do)) / fpx
    a, b = (oq @ eu) * r, (oq @ ev) * r
    (a0, a1), (b0, b1) = np.percentile(a, [0.4, 99.6]), np.percentile(b, [0.4, 99.6])
    su, sv = U / (a1 - a0), V / (b1 - b0)
    if "shade" in shot:  # проба (trimmed): само пропорциите
        return {"ratio": su / sv, "found": found}
    flat = np.c_[np.clip((a - a0) * su, 0, U), np.clip((b - b0) * sv, 0, V)]
    # По ръба мрежата показва по-ниско, отколкото е: в мярката по самото очертание тази грешка се губи, затова то остава с
    # нея, а всичко по стената е от истинското място на телефона.
    if ends is not None and (got := framed(np.c_[oq @ eu, oq @ ev] / fpx, (zc, a0, b0, su, sv), ends, T)) is not None:
        zc, a0, b0, su, sv = got
    hq = height(dq)
    r = (zc - hq) / fpx
    u, v = ((q @ eu) * r - a0) * su, ((q @ ev) * r - b0) * sv
    step = max(U, V) / GRID
    nu, nv = max(4, round(U / step)), max(4, round(V / step))
    iu, iv = np.floor(u / U * nu).astype(int), np.floor(v / V * nv).astype(int)
    ok = (iu >= 0) & (iv >= 0) & (iu < nu) & (iv < nv)
    order = np.argsort(hq[ok], kind="stable")
    Z = np.full((nu, nv), np.nan, np.float32)
    over = Z.copy()
    Z[iu[ok][order], iv[ok][order]] = hq[ok][order]  # по-високото накрая: то закрива по-ниското
    over[iu[ok][order], iv[ok][order]] = raw(dq)[ok][order]
    Z, M = filled(Z, T)
    cam = {"fpx": fpx, "zc": zc, "a0": a0, "b0": b0, "su": su, "sv": sv, "table": table, "high": high, "curve": curve}
    return {"Z": Z, "M": M, "over": over, "step": (U / nu, V / nv), "outer": flat, "ratio": su / sv, "cam": cam, "T": T,
            "U": U, "V": V}  # fmt: skip


ENDS = 64  # на толкова нива се мери докъде стига детайлът
ENDS_FULL = 0.012  # до толкова (дял от размера) от края му очертанието е неточно: детайлът стига до там
ENDS_RATIO = 0.045  # повече разлика в мащаба по двете оси: очертанията отстрани не са верни (сянка, друга страна)
ENDS_FAR = 0.2  # и телефонът не може да е с повече от толкова по-близо или по-далеч


def reaches(views: dict, axis: str, size: dict) -> tuple | None:
    """Докъде стига детайлът на всяка височина по axis (ENDS нива от началото на оста) според очертанията на другите две
    снимки: (най-малкото u, най-голямото u, най-малкото v, най-голямото v) в мм; None без тях."""
    out, z = [], (np.arange(ENDS) + 0.5) / ENDS * size[axis]
    known = [v for v in ("top", "side", "end") if AXIS[v] != axis and v in views]
    if not known:
        return None
    for a in D.plane_axes(axis):
        view = next((v for v in known if a in D.plane_axes(AXIS[v])), None)
        if view is None:
            out += [np.zeros(ENDS), np.full(ENDS, size[a])]
            continue
        x = (np.arange(500) + 0.5) / 500 * size[a]
        X, Zz = np.meshgrid(x, z, indexing="ij")
        first = D.plane_axes(AXIS[view])[0] == a
        inside = contains_xy(Polygon(views[view]["outer"]).buffer(0), *((X, Zz) if first else (Zz, X)))
        any_, near = inside.any(0), ENDS_FULL * max(size.values())
        lo = np.where(any_, x[inside.argmax(0)] - x[0], np.nan)
        hi = np.where(any_, x[499 - inside[::-1].argmax(0)] + x[0], np.nan)
        out += [np.where(lo < near, 0.0, lo), np.where(hi > size[a] - near, size[a], hi)]
    return tuple(out) if all(np.isfinite(q).any() for q in out) else None


def framed(q: np.ndarray, cam: tuple, ends: tuple, T: float) -> tuple | None:
    """Откъде е снимано (zc, a0, b0, su, sv), така че краищата на очертанието q (лъчите му по u и v) да са там, докъдето
    стига детайлът (ends: височините над далечната стена и reaches за тях). Очертанието не е винаги на най-близката стена, а
    тя не е винаги с общия размер: долната половина на кутия с праг е с 3 мм по-тясна, закрива по-широката зад себе си и
    всичко по нея излизаше с 3% по-голямо. None: не се връзва."""
    h, *sides = ends
    zc, cs = cam[0], [-cam[1] * cam[3], -cam[2] * cam[4]]
    rays = [np.percentile(q[:, i], [0.4, 99.6]) for i in (0, 1)]
    for _ in range(40):
        rows, far = [], []
        for (s0, s1), lo, hi, c in zip(rays, sides[::2], sides[1::2], cs):
            k0, k1 = int(np.nanargmin((lo - c) / (zc - h))), int(np.nanargmax((hi - c) / (zc - h)))  # крайното по лъчите
            rows.append((lo[k0], h[k0], hi[k1], h[k1]))
            far.append((hi[k1] - lo[k0] + s1 * h[k1] - s0 * h[k0]) / (s1 - s0))
        if min(far) <= T:
            return None
        zc = 0.5 * (zc + math.sqrt(far[0] * far[1]))
        cs = [0.5 * c + 0.25 * (x1 - s1 * (zc - h1) + x0 - s0 * (zc - h0)) for c, (s0, s1), (x0, h0, x1, h1) in zip(cs, rays, rows)]
    out = []
    for (s0, s1), (x0, h0, x1, h1) in zip(rays, rows):
        k = (x1 - x0) / (s1 * (zc - h1) - s0 * (zc - h0))
        out.append((s0 * (zc - h0) - x0 / k, k))
    (a0, su), (b0, sv) = out
    ok = su > 0 and sv > 0 and abs(math.log(su / sv)) <= ENDS_RATIO and abs(math.log(zc / cam[0])) <= ENDS_FAR
    return (zc, a0, b0, su, sv) if ok else None


def reframed(maps: dict, views: dict) -> dict:
    """Картите наново, с мястото на телефона според очертанията отстрани (framed)."""
    out = {}
    for name, m in maps.items():
        i, j = D.plane_axes(m["axis"])
        ends = reaches(views, m["axis"], {i: m["U"], j: m["V"], m["axis"]: m["T"]})
        out[name] = m if ends is None else remade(m | {"ends": ends})
    return out


SHADOW = {0.09: 0.0, 0.05: 0.006, 0.14: 0.01, None: 0.03}  # {праг: с колко по-добре трябва да пасне мярката}
# до толкова (дял от височината) над масата точно до това място: сянката, влязла в очертанието
SHADOW_MOST = 0.35  # повече от толкова от детайла не е сянка, а тънка основа


STEADY = 240  # на толкова места по очертанието може да се сменя височината
STEADY_NOISE = 0.05  # шумът на картата по ръба (дял от височината)
STEADY_PIECE = {"flat": 0.35, "slope": 0.6}  # колко струва още едно парче на една височина или по наклон
STEADY_SAME = 0.07  # парчета на почти една височина са на същата стена


def steady(h: np.ndarray, ring: np.ndarray) -> np.ndarray:
    """Височината по очертанието (дял от детайла) без шума на мрежата: малко парчета, всяко на една височина (ръбът на
    стена) или по прав наклон. Очертанието се мести според височината си, та шумът ѝ правеше правите ръбове криви и с
    до 1% встрани, а самата снимка е точна до 0,2%."""
    gap = np.hypot(*(np.roll(ring, -1, 0) - ring).T)
    along = np.r_[0.0, np.cumsum(gap)]
    total = along[-1]
    if total <= 0 or len(h) < 16:
        return h
    n = STEADY
    t = (np.arange(n) + 0.5) / n
    y = np.interp(t * total, along, np.r_[h, h[:1]])
    start = int(np.argmax(np.abs(y - np.roll(y, 1))))  # най-големият скок: сигурно е граница
    y = np.roll(y, -start)
    x = np.arange(n) / n

    def sums(v):
        return np.r_[0.0, np.cumsum(v)]

    i, j = np.arange(n)[:, None], np.arange(1, n + 1)[None, :]
    k = np.maximum(j - i, 1)
    mean = {key: (s[j] - s[i]) / k for key, s in (("x", sums(x)), ("y", sums(y)), ("xx", sums(x * x)),
                                                    ("yy", sums(y * y)), ("xy", sums(x * y)))}  # fmt: skip
    vx, vy = mean["xx"] - mean["x"] ** 2, np.maximum(mean["yy"] - mean["y"] ** 2, 0)
    cov = mean["xy"] - mean["x"] * mean["y"]
    slope = np.where(vx > 1e-12, cov / np.maximum(vx, 1e-12), 0.0)
    left = {"flat": vy, "slope": np.where(k >= 8, np.maximum(vy - cov * slope, 0), np.inf)}
    cost = {key: np.where(j > i, STEADY_PIECE[key] + k / n * v / STEADY_NOISE**2, np.inf) for key, v in left.items()}
    least = np.minimum(cost["flat"], cost["slope"])
    best, back = np.full(n + 1, np.inf), np.zeros(n + 1, int)
    best[0] = 0.0
    for b in range(1, n + 1):
        ways = best[:b] + least[:b, b - 1]
        back[b] = int(np.argmin(ways))
        best[b] = ways[back[b]]
    flat, out, b = [], np.empty(n), n
    while b > 0:
        a = back[b]
        if cost["flat"][a, b - 1] <= cost["slope"][a, b - 1]:
            flat.append((float(np.median(y[a:b])), a, b))
        else:
            out[a:b] = mean["y"][a, b - 1] + slope[a, b - 1] * (x[a:b] - mean["x"][a, b - 1])
        b = a
    group: list[tuple[float, int, int]] = []
    for piece in [*sorted(flat), (np.inf, 0, 0)]:
        if group and piece[0] - group[-1][0] > STEADY_SAME:
            level = float(np.average([g[0] for g in group], weights=[g[2] - g[1] for g in group]))
            for _, a, b in group:
                out[a:b] = level
            group = []
        group.append(piece)
    out = np.roll(out, start)
    return out[np.minimum((along[:-1] / total * n).astype(int), n - 1)]


def beside_it(inside, d, table, high) -> tuple | None:
    """За without_shadow: (изпуснатото от очертанието, ръбът му, масата точно до всяко място, височината спрямо
    най-високото наблизо)."""
    size = max(inside.shape)
    near = ndimage.maximum_filter(d, 2 * max(3, round(0.012 * size)) + 1)
    tall = d > table + 0.6 * (high - table)  # тъмна част, изпусната от очертанието, а на картата е висока
    more = ndimage.binary_opening(tall & ~inside, iterations=max(3, round(0.004 * size)))
    more = ndimage.binary_propagation(more, mask=tall & ~inside) & ndimage.binary_dilation(inside, iterations=round(0.12 * size))
    parts, n = ndimage.label(more)
    if n:
        beside = np.unique(parts[ndimage.binary_dilation(inside, iterations=2) & more])
        more = np.isin(parts, beside[beside > 0])
    more = more if more.sum() < SHADOW_MOST * inside.sum() else np.zeros_like(more)
    rim = inside & ~ndimage.binary_erosion(inside, iterations=3, border_value=0)
    # Масата точно до всяко място: тя не е съвсем равна на картата, а сянката преминава в нея без стъпало.
    out = ~ndimage.binary_dilation(inside, iterations=max(6, round(0.02 * size)))
    if out.sum() < 200:
        return None
    wide = 0.025 * size
    k = 4 if wide >= 12 else 1  # широкото размиване се смята на по-едра мрежа
    few = out[::k, ::k].astype(np.float64)
    soft = ndimage.gaussian_filter(np.where(out, d, 0.0)[::k, ::k].astype(np.float64), wide / k) / np.maximum(ndimage.gaussian_filter(few, wide / k), 1e-6)
    soft = np.repeat(np.repeat(soft, k, 0), k, 1)[: d.shape[0], : d.shape[1]]
    iy, ix = ndimage.distance_transform_edt(~out, return_distances=False, return_indices=True)
    beside = soft[iy, ix]
    rise = (d - table) / np.maximum(np.clip(near, table, high) - table, 1e-9)
    return more, rim, beside, rise


def without_shadow(outer, inside, d, table, high, place, most, memo: dict | None = None) -> np.ndarray:
    """Очертанието без сянката до детайла (тя е на масата, а детайлът - над нея) и с тъмните части, изпуснати от него.
    most: сянка е по-ниското от толкова; None: само изпуснатото. memo: общото за всички прагове на една снимка."""
    from skimage import measure

    crop, kx, ky = place
    size = max(inside.shape)
    memo = {} if memo is None else memo
    if "got" not in memo:
        memo["got"] = beside_it(inside, d, table, high)
    if memo["got"] is None:
        return outer
    more, rim, beside, rise = memo["got"]

    def shade(most: float) -> np.ndarray:
        low = inside & (d < beside + most * (high - table))
        parts, _ = ndimage.label(low)
        ids = np.unique(parts[rim & low])
        ids = ids[ids > 0]
        if not len(ids):
            return np.zeros_like(low)
        # По-тънкото е размазаният ръб на мрежата; тесен език навън обаче е сянка.
        wide = np.asarray(ndimage.maximum(ndimage.distance_transform_edt(np.pad(low, 1))[1:-1, 1:-1], parts, ids))
        out = np.asarray(ndimage.maximum(ndimage.distance_transform_edt(~(inside & ~low)), parts, ids))
        low = np.isin(parts, ids[(wide >= max(2.5, 0.003 * size)) | (out >= max(5.0, 0.007 * size))])
        if low.any():  # и размазаният ѝ край
            by = ndimage.binary_dilation(low, iterations=max(3, round(0.01 * size)))
            low = ndimage.binary_propagation(low, mask=(inside & (rise < 0.5) & by) | low)
        return low

    open_ = max(1, round(0.011 * size))
    low = shade(most) if most else np.zeros_like(inside)
    if not low.any() and not more.any() or low.sum() > SHADOW_MOST * inside.sum():
        return outer
    left = ndimage.binary_closing(np.pad((inside & ~low) | more, 4), iterations=2)[4:-4, 4:-4] & ~low
    by = ndimage.binary_dilation(low, iterations=2 * open_)  # остатъците се махат само до сянката
    left = np.where(by, ndimage.binary_opening(left, iterations=open_), left)
    parts, n = ndimage.label(left)
    if not n:
        return outer
    left = parts == 1 + int(np.argmax(np.bincount(parts.ravel())[1:]))
    if left.sum() < 0.6 * inside.sum():
        return outer
    f = ndimage.gaussian_filter(np.pad(left.astype(float), 3), 1.0)
    ring = max(measure.find_contours(f, 0.5), key=len) - 3 + 0.5
    return np.c_[crop[0] + ring[:, 1] * kx, crop[1] + ring[:, 0] * ky]


def filled(Z: np.ndarray, T: float) -> tuple[np.ndarray, np.ndarray]:
    """Празните клетки: единичните между пикселите - от съседите, а закритото зад по-висока част - по-ниското до
    него (стената е отвесна: закрито е дъното, не върхът)."""
    seen = ~np.isnan(Z)
    M = ndimage.binary_closing(np.pad(seen, 12), iterations=8)[12:-12, 12:-12] | seen
    M = ndimage.binary_fill_holes(M)
    M = ndimage.binary_opening(np.pad(M, 3), iterations=2)[3:-3, 3:-3] if M.any() else M
    parts, n = ndimage.label(M)
    if n > 1:  # трохи от сянката
        size = np.bincount(parts.ravel())
        size[0] = 0
        M = np.isin(parts, np.flatnonzero(size > 0.01 * size.max()))
    small = np.where(seen, Z, -1.0)
    near = ndimage.maximum_filter(small, 3)
    count = ndimage.uniform_filter(seen.astype(np.float32), 3)
    fix = ~seen & (count >= 0.5) & (near >= 0)
    out = np.where(fix, near, Z)
    seen = seen | fix
    gaps, n = ndimage.label(M & ~seen)
    for i, s in enumerate(ndimage.find_objects(gaps), start=1):
        s = tuple(slice(max(0, a.start - 2), a.stop + 2) for a in s)
        g = gaps[s] == i
        rim = ndimage.binary_dilation(g, iterations=2) & seen[s]
        if not rim.any():
            continue
        vals = out[s][rim]
        low = float(np.percentile(vals, 12)) + 0.12 * T
        src = rim & (np.nan_to_num(out[s], nan=1e9) <= low)
        jy, jx = ndimage.distance_transform_edt(~src, return_distances=False, return_indices=True)
        part = out[s]
        part[g] = part[jy, jx][g]
        out[s] = part
    out = np.where(np.isnan(out), 0.0, out)
    return ndimage.median_filter(out, 3).astype(np.float32), M


# --- Областите ----------------------------------------------------------------------------------------------------------


def regions(m: dict) -> tuple[np.ndarray, dict]:
    """(номерата на областите по картата, {номер: {"level", "flat", "area" (клетки)}})."""
    from skimage.segmentation import watershed

    Z, M, T = m["Z"], m["M"], m["T"]
    du, dv = m["step"]
    S = ndimage.gaussian_filter(np.where(M, Z, 0.0), 0.7)
    gu, gv = np.gradient(S, du, dv)
    slope = np.hypot(gu, gv)
    inner = ndimage.binary_erosion(M, iterations=2, border_value=0)
    least = least_cells(m)
    calm = inner & (slope < STEEP)
    marks, n = ndimage.label(ndimage.binary_opening(calm, iterations=1))
    size = np.bincount(marks.ravel(), minlength=n + 1)
    small = size < 0.6 * least
    small[0] = False
    marks[small[marks]] = 0
    # Малък отвор е купа без равно дъно: белег за него е самото вдлъбване спрямо околното.
    r = max(4, round(0.06 * max(Z.shape)))
    small = np.where(M, Z, T)[::2, ::2]
    dip = np.repeat(np.repeat(ndimage.grey_closing(small, size=(r + 1, r + 1)), 2, 0), 2, 1)[: Z.shape[0], : Z.shape[1]] - Z
    pits, k = ndimage.label(ndimage.binary_opening(inner & (dip > 0.1 * T), iterations=2))
    for i, box in enumerate(ndimage.find_objects(pits), start=1):
        C = pits[box] == i
        if C.sum() < least or (marks[box][C] > 0).sum() > 0.2 * C.sum() or (C & ~ndimage.binary_erosion(M, iterations=5)[box]).any():
            continue
        core = C & (dip[box] > 0.5 * np.percentile(dip[box][C], 90))
        marks[box][C] = 0
        n += 1
        marks[box][core] = n
    if not (marks > 0).any():
        return np.zeros(Z.shape, int), {}
    lab = watershed(slope, marks, mask=M)
    lab = merged(lab, Z, m)
    info = {}
    for k in np.unique(lab[lab > 0]):
        cells = lab == k
        deep = ndimage.binary_erosion(cells, iterations=3)
        use = deep if deep.sum() >= 0.25 * cells.sum() and deep.sum() > 12 else ndimage.binary_erosion(cells)
        use = use if use.any() else cells
        iu, iv = np.nonzero(use)
        z = Z[iu, iv]
        level, flat, sag, bows = float(np.median(z)), True, 0.0, [0.0, 0.0]
        if len(z) >= 30:
            A = np.c_[iu * du, iv * dv, np.ones(len(iu))]
            coef, *_ = np.linalg.lstsq(A, z, rcond=None)
            plane = A @ coef
            rms = float(np.sqrt(np.mean((z - plane) ** 2)))
            flat = np.ptp(np.percentile(plane, [2, 98])) <= TILT * T and rms <= ROUGH * T
            sag = 0.0
            for i, x in enumerate((iu * du, iv * dv)):
                wide = float(np.ptp(x))
                if wide > 0.08 * max(m["U"], m["V"]) and (b := bow(x, z)) <= 0.6 * wide:  # по тясно ребро размазването
                    bows[i] = b  # на ръбовете изглежда като дъга
            sag = max(bows)
            flat = flat and sag <= BOW * T
        if not flat:
            level = float(np.percentile(z, 97))
        info[int(k)] = {"sag": round(sag, 2), "bows": bows, "level": level, "flat": bool(flat), "area": int(cells.sum()), "mid": float(np.median(z)),
                        "low": float(np.percentile(z, 15))}  # fmt: skip
    return lab, info


BOW = 0.09  # средата е над краищата с повече от толкова (дял от височината): цилиндър, а не равнина


def bow(x: np.ndarray, z: np.ndarray) -> float:
    """Колко средата на ивиците по x е над краищата им."""
    half = np.ptp(x) / 2
    if half <= 0:
        return 0.0
    t = (x - x.min()) / half - 1
    c = np.polyfit(t, z, 2)
    return float(max(0.0, -c[0]))


def least_cells(m: dict) -> float:
    du, dv = m["step"]
    return max(LEAST * m["U"] * m["V"], LEAST_MM**2) / (du * dv)


def merged(lab: np.ndarray, Z: np.ndarray, m: dict) -> np.ndarray:
    """Съседни области без истинско стъпало по общата си граница са една."""
    tol = max(SAME * m["T"], 0.5 * STEP_MM)
    while True:
        pairs: dict[tuple, list] = {}
        for ax in (0, 1):
            for gap in (1,):
                a = lab[gap:, :] if ax == 0 else lab[:, gap:]
                b = lab[:-gap, :] if ax == 0 else lab[:, :-gap]
                on = (a != b) & (a > 0) & (b > 0)
                far = 4
                ia, ib = np.nonzero(on)
                for i, j in zip(ia, ib):
                    p, q = ((i + 1, j), (i, j)) if ax == 0 else ((i, j + 1), (i, j))
                    step = (far, 0) if ax == 0 else (0, far)
                    p2 = (min(p[0] + step[0], lab.shape[0] - 1), min(p[1] + step[1], lab.shape[1] - 1))
                    q2 = (max(q[0] - step[0], 0), max(q[1] - step[1], 0))
                    za = Z[p2] if lab[p2] == lab[p] else Z[p]
                    zb = Z[q2] if lab[q2] == lab[q] else Z[q]
                    ka, kb = int(lab[p]), int(lab[q])
                    pairs.setdefault((min(ka, kb), max(ka, kb)), []).append(abs(float(za - zb)))
        same = [(float(np.median(v)), k) for k, v in pairs.items() if len(v) >= 3 and np.median(v) < tol]
        if not same:
            return lab
        taken: set[int] = set()
        for _, (a, b) in sorted(same):
            if a in taken or b in taken:
                continue
            taken |= {a, b}
            lab = np.where(lab == b, a, lab)


# --- Височините от очертанията отстрани -----------------------------------------------------------------------------------


def envelope(outer: np.ndarray, along: int, sign: int, size: float, total: float, n: int) -> np.ndarray:
    """Докъде стига очертанието отстрани на всяко от n места по другата си ос: height над обратната стена."""
    pts = np.asarray(outer, float)
    big = 800
    k = big / max(size, total)
    xy = np.c_[pts[:, 1 - along], pts[:, along]] * k
    mask = drawn((round(total * k) + 1, round(size * k) + 1), [xy])  # [височина, място]
    at = np.clip(((np.arange(n) + 0.5) / n * size * k).astype(int), 0, mask.shape[1] - 1)
    col = mask[:, at]
    has = col.any(0)
    top = mask.shape[0] - np.argmax(col[::-1], 0)
    low = np.argmax(col, 0)
    out = top / k if sign > 0 else total - low / k
    return np.where(has, np.clip(out, 0, total), np.nan)


OTHER = {"z": (("side", 1), ("end", 1)), "y": (("top", 1), ("end", 0)), "x": (("top", 0), ("side", 0))}
# за стена по ос: (изгледът с първата ѝ ос u, коя негова координата е по оста), (изгледът с втората ѝ ос v, ...)


SPIKED = (0.03, 0.15)  # връхното ниво е отстрани с толкова (дял от височината) под измерената височина


def spiked(m: dict, lab: np.ndarray, info: dict, seen: dict[int, float]) -> float:
    """По колко да се умножат височините seen, видени отстрани. Най-високото на детайла е на измерената височина. Когато
    картата вижда най-горе едно ниво, а отстрани то е малко под мярката, и на картата няма нищо над него, очертанието
    отстрани има шип от перспективата, който е взел мярката (ребра на радиатор)."""
    T, over = m["T"], m["over"]
    high = {k: float(np.nanmedian(over[lab == k])) for k, r in info.items() if r["flat"] and (~np.isnan(over[lab == k])).any()}
    if not high or not seen:
        return 1.0
    most = max(high.values())
    top = [k for k in seen if high.get(k, 0) >= most - 2 * max(STEP * T, STEP_MM)]
    if not top:
        return 1.0
    area = np.array([info[k]["area"] for k in top], float)
    order = np.argsort([seen[k] for k in top])
    at = seen[top[order[int(np.searchsorted(np.cumsum(area[order]), 0.5 * area.sum()))]]]
    if not (SPIKED[0] < 1 - at / T < SPIKED[1]):
        return 1.0
    level = float(np.average([high[k] for k in top], weights=area))
    above = ndimage.binary_opening(np.nan_to_num(over) > level + 0.7 * (T - at), iterations=1) & m["M"]
    return 1.0 if above.sum() > 0.2 * least_cells(m) else T / at


def lowest(found: list[tuple[float, float]], tol: float, leaning: bool) -> float:
    """Височината на ниво от [(колко е неравно там, височината)] по двете очертания: по-равното. leaning: над нивото стърчат
    наклонени лица (клавишите на ключ). Краят на такова скрива рамката зад себе си и също личи като равно, затова при
    разлика там е вярно по-ниското."""
    low = min(z for _, z in found)
    return min(q for q in found if not leaning or q[1] <= low + tol)[1]


def leans(m: dict, img: np.ndarray, level: float) -> bool:
    """Стърчат ли над нивото level съседни лица, наклонени на различни страни. img: нивото на всяка клетка."""
    parts, n = ndimage.label(m["M"] & (img > level + 0.5 * STEP * m["T"]))
    for k, at in enumerate(ndimage.find_objects(parts, n), 1):
        mask = parts == k
        if mask.sum() < least_cells(m):
            continue
        box = [(s.start * d, s.stop * d) for s, d in zip(at, m["step"])]
        if any(tilted(m, mask, box, along) for along in (0, 1)):
            return True
    return False


def anchor(m: dict, lab: np.ndarray, info: dict, views: dict, axis: str, sign: int) -> tuple:
    """Нивата, които се виждат и отстрани, взимат височината си от очертанието там (тя е от мярката), а тези между
    тях се разтягат според съседните: дъното на джоб мрежата дава с до 20% по-плитко. Връща поправката (от, към)."""
    T = m["T"]
    img = np.zeros(lab.shape, np.float32)
    for k, r in info.items():
        img[lab == k] = r["level"]
    found: dict[int, list] = {}
    sure: dict[int, set] = {}  # по кои оси отстрани се вижда права линия по голяма част от изгледа
    loose = set()  # отстрани височината се мени: наклонена или крива
    for ax, (view, along) in enumerate(OTHER[axis]):
        v = views.get(view)
        if v is None:
            continue
        n = lab.shape[ax]
        env = envelope(v["outer"], along, sign, m["U"] if ax == 0 else m["V"], T, n)
        top = img.max(1 - ax)
        here = {}
        for k, r in info.items():
            share = (lab == k).any(1 - ax)
            on = share & (top <= r["level"] + 1e-3)
            on = ndimage.binary_erosion(on, iterations=3)
            got = env[on & ~np.isnan(env)]
            if len(got) < max(4, 0.03 * n):
                continue
            z = float(np.median(got))
            spread = float(np.median(np.abs(got - z)))
            wave = float(np.ptp(np.percentile(got, [10, 90])))
            if not r["flat"] and wave > 0.08 * T:
                loose.add(k)
            # Границата на областта може да влиза малко в съседната по-висока част: стига повечето да е на една височина.
            level = wave < 0.08 * T or (r["flat"] and np.mean(np.abs(got - z) < 0.03 * T) > 0.7)
            if spread < 0.02 * T and level and abs(z - r["mid"]) < 0.3 * T:
                if len(got) > 0.2 * n:
                    sure.setdefault(k, set()).add(ax)
                here[k] = (spread - 0.02 * T * min(1.0, len(got) / n), z)
        grow = m.setdefault("grow", {})  # решава се веднъж: картата после се прави наново с поправените височини
        if here and ax not in grow:
            grow[ax] = spiked(m, lab, info, {k: z for k, (_, z) in here.items()})
        for k, (much, z) in here.items():
            found.setdefault(k, []).append((much, min(T, z * grow[ax])))
    for k in list(found):
        if not info[k]["flat"]:
            # Извита по ос, по която отстрани не се вижда права: цилиндър (прав е само по другата си ос).
            if k in loose or any(b > BOW * T and i not in sure.get(k, ()) for i, b in enumerate(info[k]["bows"])):
                del found[k]
            else:
                info[k]["flat"], info[k]["level"] = True, info[k]["mid"]
    seen = {}
    for k, v in found.items():
        apart = np.ptp([z for _, z in v]) > STEP * T
        seen[k] = lowest(v, STEP * T, bool(apart) and leans(m, img, info[k]["level"]))
    known = sorted((info[k]["level"], z) for k, z in seen.items())
    xs, zs = [0.0], [0.0]
    for x, z in known:
        if x > xs[-1] + 1e-3 and z >= zs[-1] - 0.02 * T and x < T:
            xs.append(x)
            zs.append(max(z, zs[-1]))
    if xs[-1] < T:
        xs.append(T)
        zs.append(T)
    for k, r in info.items():
        r["ai"] = r["level"]
        r["level"] = seen[k] if k in seen else float(np.interp(r["level"], xs, zs))
        r["seen"] = k in found
        r["mid"], r["low"] = (float(np.interp(r[q], xs, zs)) for q in ("mid", "low"))
    return xs, zs


# --- Наклонените лица -------------------------------------------------------------------------------------------------------


SLANT = (0.02, 0.1, 0.8)  # лице: от край до край се вдига поне толкова от височината; широко е поне толкова; заедно - толкова
SLANT_LINE = (0.2, 0.012, 0.5)  # правата му отстрани: дял от дължината, който се вижда; грешка (от височината); наклон
#                                 поне толкова от видения отгоре (мрежата го показва по-полегат, не по-стръмен)


def tilted(m: dict, mask: np.ndarray, box: list, along: int) -> list[tuple] | None:
    """Съседните лица в правоъгълника box, наклонени на различни страни по оста along: [(откъде, докъде по другата ос, колко
    се вдига)]. По непоправените височини: поправката по очертанията отстрани изравнява двете лица, защото там се вижда
    само по-високото."""
    Z = np.where(m["M"] & mask, m["over"], np.nan)
    Z = Z if along == 0 else Z.T
    (x0, x1), (y0, y1) = box[along], box[1 - along]
    dx, dy = m["step"][along], m["step"][1 - along]
    gap = SLIVER * max(m["U"], m["V"])
    i0, i1, j0, j1 = int((x0 + gap) / dx), int((x1 - gap) / dx), max(int(y0 / dy), 0), min(int(y1 / dy), Z.shape[1])
    if i1 - i0 < 12 or j1 - j0 < 12:
        return None
    part = Z[i0:i1, j0:j1]
    x = (np.arange(i0, i1) + 0.5) * dx
    rise = np.full(part.shape[1], np.nan)
    for j in range(part.shape[1]):
        on = np.isfinite(part[:, j])
        if on.mean() > 0.7:
            rise[j] = np.polyfit(x[on], part[on, j], 1)[0] * (x1 - x0)
    rise = ndimage.median_filter(np.nan_to_num(rise), 5)
    way = np.where(np.abs(rise) > SLANT[0] * m["T"], np.sign(rise), 0).astype(int)
    runs, j = [], 0
    while j < len(way):
        e = j
        while e < len(way) and way[e] == way[j]:
            e += 1
        if way[j] and (e - j) * dy > SLANT[1] * (y1 - y0):
            if runs and runs[-1][2] == way[j]:
                runs[-1][1] = e
            else:
                runs.append([j, e, way[j]])
        j = e
    if len(runs) < 2 or sum(e - j for j, e, _ in runs) < SLANT[2] * len(way):
        return None
    cuts = [y0, *(y0 + (a[1] + b[0]) / 2 * dy for a, b in zip(runs, runs[1:])), y1]
    even = np.linspace(y0, y1, len(runs) + 1)
    if np.abs(np.array(cuts) - even).max() < SLANT[1] * (y1 - y0):  # еднакви клавиши
        cuts = even.tolist()
    return [(float(a), float(b), float(np.median(rise[j:e]))) for a, b, (j, e, _) in zip(cuts, cuts[1:], runs)]


def slants(m: dict, faces: list[tuple], v: dict, up: int, sign: int, span: tuple, along: int) -> list[tuple] | None:
    """Височините на двата края на всяко от лицата faces (tilted) според очертанието отстрани v."""
    T, (x0, x1), n = m["T"], span, 240
    size = m["U"] if along == 0 else m["V"]
    x = (np.arange(n) + 0.5) / n * size
    env = envelope(v["outer"], up, sign, size, T, n)
    t = (x - x0) / (x1 - x0)
    guess = [r * (t - 0.5) for _, _, r in faces]
    out = []
    for i, (_, _, r) in enumerate(faces):
        others = [g for k, g in enumerate(guess) if np.sign(faces[k][2]) != np.sign(r)]
        on = (t > 0.04) & (t < 0.96) & np.isfinite(env) & (guess[i] > np.max(others, 0) + 0.1 * abs(r))
        if on.sum() < SLANT_LINE[0] * (x1 - x0) / size * n:
            return None
        for _ in range(3):  # без края и фаската
            k, c = np.polyfit(x[on], env[on], 1)
            off = np.abs(env - k * x - c)
            on = on & (off < max(3 * float(np.median(off[on])), 0.004 * T))
        if on.sum() < 0.7 * SLANT_LINE[0] * (x1 - x0) / size * n or off[on].max() > SLANT_LINE[1] * T or k * (x1 - x0) / r < SLANT_LINE[2]:
            return None
        out.append(tuple(float(np.clip(k * q + c, 0, T)) for q in (x0, x1)))
    return out


# --- Дървото на нивата ------------------------------------------------------------------------------------------------------


def tree(m: dict, lab: np.ndarray, info: dict) -> dict | None:
    """Областите една в друга: {"mask", "level", "flat", "base" (клетките на самото ниво), "kids"}. Издатина от
    няколко височини (ребро, опряно във втулка) е най-ниската от тях, а по-високите са върху нея; при джобовете -
    обратно."""
    T, Z = m["T"], m["Z"]
    least = least_cells(m)
    tol = max(STEP * T, STEP_MM)
    levels = np.zeros(max(info) + 1)
    for k, r in info.items():
        levels[k] = r["level"]

    def first(C: np.ndarray, B: np.ndarray, up: bool) -> int | None:
        """Нивото на C, което е най-близо до основата B и я допира, без прехода около по-високото."""
        near = ndimage.binary_dilation(B, iterations=4)
        best = None
        for k in np.unique(lab[C]):
            if k == 0:
                continue
            part = C & (lab == k)
            if part.sum() < 0.5 * least or not (part & near).sum() >= 4:
                continue
            others = C & ~part
            if others.sum() > part.sum() and along_wall(part, ~others, m):
                continue
            if best is None or (levels[k] < levels[best]) == up:
                best = int(k)
        return best

    def sharp(whole: np.ndarray, R: np.ndarray, low: float, high: float, up: bool) -> np.ndarray:
        """Ръбът е на горното ниво: клетките със средна височина са стената под него (мрежата я размазва)."""
        cut = high - WALL * (high - low)
        if up:
            C = whole & ((Z >= cut) | ndimage.binary_erosion(whole, iterations=10))
        else:
            C = whole | (ndimage.binary_dilation(whole, iterations=5) & R & (Z < cut))
        C = ndimage.binary_opening(C, iterations=1)
        parts, n = ndimage.label(C)
        if n > 1:
            size = np.bincount(parts.ravel())
            size[0] = 0
            C = np.isin(parts, np.flatnonzero(size > 0.05 * size.max()))
        return C if C.sum() > 0.5 * whole.sum() else whole

    def dent(j: int, same: list, R: np.ndarray) -> float:
        """Плитък джоб насред стената: мрежата го вижда по-плитък от най-малкото стъпало, но пада по целия си ръб. С колко е
        по-нисък там, 0: не е такъв."""
        C = (lab == j) & R
        if C.sum() < least:
            return 0.0
        ring = ndimage.binary_dilation(C, iterations=5) & ~ndimage.binary_dilation(C, iterations=2)
        if not (ring <= R).all() or np.isin(lab[ring], [i for i in same if i != j]).mean() < 0.95:
            return 0.0
        inside = ndimage.binary_erosion(C, iterations=2)
        if inside.sum() < 0.4 * C.sum():
            return 0.0
        at = ndimage.distance_transform_edt(~inside, return_distances=False, return_indices=True)
        fall = Z[ring] - Z[at[0][ring], at[1][ring]]
        step = float(np.median(fall))
        return step if step > DENT[0] * T and (fall > DENT[1] * step).mean() > 0.9 else 0.0

    def grow(R: np.ndarray, k: int, depth: int, above: float | None = None) -> dict:
        level, flat = info[k]["level"], info[k]["flat"]
        if not flat and above is not None and info[k]["mid"] < above - tol and info[k]["sag"] <= BOW * T:  # отвор: мрежата го вижда като купа
            level, flat = info[k]["low"], True
        same = [j for j in info if j == k or (info[j]["flat"] == info[k]["flat"] and abs(info[j]["level"] - level) <= tol)]
        dents = {j: step for j in same if j != k and flat and (step := dent(j, same, R))}
        same = [j for j in same if j not in dents]
        B = R & np.isin(lab, same)
        node = {"mask": R, "level": level, "flat": flat, "base": B, "kids": [], "seen": info[k].get("seen")}
        if depth > 6:
            return node
        for j, step in dents.items():
            C = lab == j
            node["kids"].append({"mask": C, "level": level - step, "flat": True, "base": C, "kids": [], "seen": False, "up": False, "dent": step})
        width = 2 * float(ndimage.distance_transform_edt(np.pad(R, 1)).max()) * max(m["step"])
        pit = above is not None and level < above and width < NARROW * (above - level)
        rest = ndimage.binary_opening(R & ~B, iterations=1) & (lab > 0) & ~np.isin(lab, list(dents))
        found = []
        for up in (True, False):
            comps, n = ndimage.label(rest & ((levels[lab] > level) == up))
            for i in range(1, n + 1):
                C = comps == i
                if C.sum() < least:
                    continue
                if along_wall(C, R, m) or (pit and touches(C, R)):
                    node["base"] = node["base"] | C  # ивицата до стената и половината дъно на тесен отвор не са нива
                    continue
                found.append((ndimage.binary_fill_holes(ndimage.binary_dilation(C) & R & ~B) & R, C, up))
        found.sort(key=lambda t: -t[0].sum())
        taken = np.zeros(R.shape, bool)
        for whole, C, up in found:
            if (whole & taken).sum() > 0.5 * whole.sum():
                continue  # вътре в по-голям: ще се намери в него
            j = first(C, B, up)
            if j is None:
                j = int(np.argmax(np.bincount(lab[C])))
            taken |= whole
            if flat and info[j]["flat"]:
                low, high = sorted((level, info[j]["level"]))
                whole = sharp(whole, R, low, high, up)
            node["kids"].append(grow(whole, j, depth + 1, level) | {"up": up})
        return node

    R = m["M"] & (lab > 0)
    edge = R & ~ndimage.binary_erosion(R, border_value=0)
    if not edge.any():
        return None
    return grow(R, int(np.argmax(np.bincount(lab[edge]))), 0)


WALL = 0.3  # ръбът на стъпало е там, където височината е паднала с толкова от него
DENT = (0.02, 0.5)  # плитък джоб: пада с поне толкова от височината и по целия ръб с поне толкова от това
NARROW = 1.6  # отвор, по-тесен от толкова дълбочини: дъното му не се вижда цяло
REPEAT_SIZE = 0.1  # дъната на еднакви гнезда се различават по диаметър с до толкова
SLIVER = 0.04  # ивица, по-тясна от толкова (дял от размера), залепена за стената, е преходът на мрежата, а не стъпало


def long_(C: np.ndarray) -> bool:
    a, b = np.ptp(np.flatnonzero(C.any(1))) + 1, np.ptp(np.flatnonzero(C.any(0))) + 1
    return max(a, b) > 2.5 * min(a, b)


def touches(C: np.ndarray, R: np.ndarray) -> bool:
    rim = R & ~ndimage.binary_erosion(R, iterations=2, border_value=0)
    return int((C & rim).sum()) >= 4


def along_wall(C: np.ndarray, R: np.ndarray, m: dict) -> bool:
    wide = 2 * float(ndimage.distance_transform_edt(np.pad(C, 1)).max()) * max(m["step"])
    if wide >= SLIVER * max(m["U"], m["V"]):
        return False
    edge = C & ~ndimage.binary_erosion(C, border_value=0)
    rim = ~ndimage.binary_erosion(R, iterations=3, border_value=0)
    return bool((edge & rim).sum() >= 0.3 * edge.sum())


def walk(node: dict):
    yield node
    for k in node["kids"]:
        yield from walk(k)


def outline_of(mask: np.ndarray, m: dict) -> Polygon | None:
    """Очертанието на областта в мм."""
    from skimage import measure

    f = ndimage.gaussian_filter(np.pad(mask.astype(float), 6), 1.0)
    cs = measure.find_contours(f, 0.5)
    if not cs:
        return None
    du, dv = m["step"]
    p = (max(cs, key=len) - 6 + 0.5) * [du, dv]
    poly = Polygon(p).buffer(0)
    if poly.geom_type != "Polygon":
        poly = max(getattr(poly, "geoms", []), key=lambda g: g.area, default=None)
    return poly if poly is not None and poly.area > 0 else None


def iou(a, b) -> float:
    return a.intersection(b).area / max(a.union(b).area, 1e-9)


def rounded(x0, y0, x1, y1, r) -> Polygon:
    b = shp_box(x0, y0, x1, y1)
    return b if r <= 0 else b.buffer(-r).buffer(r, 16)


def primitive(poly: Polygon, U: float, V: float, cover=None, cell: float = 0.0, clip=None, exact=False) -> dict:
    """Формата, с която конструкторът би начертал областта: кръг, правоъгълник (със заоблени ъгли), канал или, ако
    никоя не пасва, самото очертание. cover: по-високото до нея (под него тя може да продължава: ребро до втулка).
    clip: очертанието на изгледа; извън него няма детайл и формата може да излиза. "touch": страните по ръба му.
    exact: областта е от самата снимка (точен ръб) и шпонков канал в голям отвор личи."""
    seen = poly if cover is None or cover.is_empty else poly.difference(cover)
    if seen.area < 0.1 * poly.area:
        seen, cover = poly, None
    pts = np.concatenate([np.asarray(g.exterior.coords) for g in getattr(seen, "geoms", [seen]) if g.area > 0])
    x0, y0, x1, y1 = seen.bounds
    tu, tv = TOUCH * U, TOUCH * V
    rim = clip.exterior if clip is not None and not clip.is_empty else None

    def beside(line, i: int, at: float, size: float) -> bool:
        """Страната на областта при `at` върви по line."""
        if line is None:
            return False
        near = pts[np.abs(pts[:, i] - at) < 0.1 * size]
        return len(near) > 3 and float(np.median([line.distance(Point(q)) for q in near[:: max(1, len(near) // 25)]])) < max(3 * cell, 0.01 * max(U, V))

    ends = (("u-", 0, x0, x1 - x0), ("u+", 0, x1, x1 - x0), ("v-", 1, y0, y1 - y0), ("v+", 1, y1, y1 - y0))
    lies = {"u-": x0 <= tu, "u+": x1 >= U - tu, "v-": y0 <= tv, "v+": y1 >= V - tv}
    touch = [k for k, i, at, size in ends if (lies[k] if rim is None else beside(rim, i, at, size))]
    hidden = [] if cover is None else [k for k, i, at, size in ends if k not in touch and beside(cover.boundary, i, at, size)]

    def like(shape) -> float:
        if clip is not None:
            shape = shape.intersection(clip)
        if cover is not None:
            shape = shape.difference(cover)
        return iou(seen, shape)

    cands = []
    need = LIKE - 0.6 * cell * seen.length / seen.area  # малкото е от малко клетки
    if len(touch) < 3:
        c, r = poly.centroid, math.sqrt(poly.area / math.pi)
        if seen is not poly:
            pts_ = np.concatenate([np.asarray(g.exterior.coords) for g in getattr(poly, "geoms", [poly])])
            from .fit import robust_circle

            got = robust_circle(pts_)
            if got is not None:
                c, r = Point(got[0], got[1]), got[2]
        small = max(x1 - x0, y1 - y0) < min(1.3 * min(x1 - x0, y1 - y0), 0.14 * max(U, V))
        cands.append((like(c.buffer(r, 32)) + (0.05 if small else 0.012), {"t": "hole", "u": c.x, "v": c.y, "d": 2 * r}))
    # Страните: медианата на точките около всяка (ъглите и единична издутина не ги местят).
    def side(i: int, at: float, size: float) -> float:
        near = pts[np.abs(pts[:, i] - at) < 0.12 * size][:, i]
        return float(np.median(near)) if len(near) > 3 else at

    w, h = x1 - x0, y1 - y0
    a0, a1, b0, b1 = side(0, x0, w), side(0, x1, w), side(1, y0, h), side(1, y1, h)
    if "u-" in touch:
        a0 = 0.0
    if "u+" in touch:
        a1 = U
    if "v-" in touch:
        b0 = 0.0
    if "v+" in touch:
        b1 = V
    more = 6 * cell  # под по-високото до нея
    a0, a1 = a0 - more * ("u-" in hidden), a1 + more * ("u+" in hidden)
    b0, b1 = b0 - more * ("v-" in hidden), b1 + more * ("v+" in hidden)
    ways = {(a0, a1, b0, b1), (min(a0, x0), max(a1, x1), min(b0, y0), max(b1, y1))}
    if cover is None and len(touch) == 3:  # стена по целия ръб: в краищата си картата я разширява, широчината ѝ е по средата
        i, last = next(((i, k) for i, axis in enumerate("uv") for k in (0, 1) if axis + "-+"[k] not in touch))
        size, at, lo, hi = (U, V)[i], (a0, a1, b0, b1)[2 * i + last], (y0, x0)[i], (y1, x1)[i]
        inner = np.abs(pts[:, 1 - i] - (lo + hi) / 2) < STRIP[1] * (hi - lo)
        near = pts[inner & (np.abs(pts[:, i] - (0.0, size)[1 - last]) > 0.5 * abs(at - (0.0, size)[1 - last]))][:, i]
        if abs(at - (0.0, size)[1 - last]) < STRIP[0] * size and len(near) > 3 and np.abs(near - np.median(near)).max() < cell:
            box_ = [a0, a1, b0, b1]
            box_[2 * i + last] = float(np.median(near))
            ways = {tuple(box_)}
    for a0, a1, b0, b1 in ways:
        w, h = a1 - a0, b1 - b0  # и по най-крайните точки: в заобления край медианата е навътре
        if min(w, h) <= 0:
            continue
        half = min(w, h) / 2
        fits = [(like(rounded(a0, b0, a1, b1, k * half * 0.999)), k) for k in np.linspace(0, 1, 11)]
        score, k = max(fits)
        if k < 0.12 or score - fits[0][0] < 0.004 or touch:
            score, k = fits[0]
        base = {"u": (a0 + a1) / 2, "v": (b0 + b1) / 2}
        long = max(w, h) > 1.12 * min(w, h)
        if long and not touch and k > 0.5:
            cands.append((fits[-1][0] + 0.03, base | {"t": "slot", "len": max(w, h), "w": min(w, h),
                                                      "angle": 0 if w >= h else 90}))  # fmt: skip
        cands.append((score + (0.008 if k == 0 else 0), base | {"t": "rect", "w": w, "h": h,
                                                                "r": 0.0 if k == 0 else k * half}))  # fmt: skip
    best = max(cands, key=lambda c: c[0]) if cands else (0, None)
    if exact and best[1] is not None and cover is None and not touch and min(x1 - x0, y1 - y0) > 0.14 * max(U, V):
        need = max(need, EXACT + (0.03 if best[1]["t"] == "slot" else 0.01))
    if best[0] >= need:
        return best[1] | {"touch": touch, "score": best[0]}
    if best[1] is not None and best[1]["t"] == "rect" and best[0] >= need - 0.12 and (touch or cover is not None):
        return best[1] | {"touch": touch, "score": best[0]}  # до ръба и до по-високото областта е назъбена
    if touch:  # по ръба на детайла формата излиза извън него: очертанието му я отрязва
        poly = spill(poly, U, V, touch)
    free = fit.shaped_hole(np.asarray(poly.exterior.coords)[:-1], max(U, V), MAP_NOISE)
    if free is None:
        return best[1] | {"touch": touch, "score": best[0]}
    return free | {"touch": touch, "score": best[0], "free": True}


MAP_NOISE = 2.0  # очертанията от картата на дълбочините са толкова пъти по-шумни от тези на снимката
WHOLE = 0.9  # от край до край: поне толкова от размера
STRIP = (0.15, 0.3)  # стена по целия ръб: по-тясна от толкова (дял от размера); гледа се толкова от дължината ѝ в двете посоки от средата
THIN_WALL = 0.4  # мм: по-тънка стена до края няма; джоб, който стига до края, вече е отбелязан ("touch")
WALL_MOST = 0.045  # стена, по-дебела от толкова (дял от размера), личи и на картата
OPEN_END = 0.03  # канал, който спира на по-малко от толкова (дял от размера) от ръба: има ли там стена, казва картата


def round_shape(ring: Polygon) -> dict:
    c = ring.centroid
    return {"t": "hole", "u": c.x, "v": c.y, "d": 2 * math.sqrt(ring.area / math.pi), "touch": []}


def opened(m: dict, level: float, s: dict) -> dict:
    """Канал, стигащ почти до ръба, без стена между края му и ръба: излиза навън (мрежата размазва самия край)."""
    if s["t"] != "rect" or s.get("shape") or s.get("r"):
        return s
    Z, M, size = m["Z"], m["M"], (m["U"], m["V"])
    ends = [[s["u"] - s["w"] / 2, s["u"] + s["w"] / 2], [s["v"] - s["h"] / 2, s["v"] + s["h"] / 2]]
    touch = list(s["touch"])
    for i, key in enumerate("uv"):
        n, other = Z.shape[i], 1 - i
        a, b = ends[other]
        k = Z.shape[other] / size[other]
        mid = slice(int((a + 0.25 * (b - a)) * k), max(int((a + 0.25 * (b - a)) * k) + 1, int((b - 0.25 * (b - a)) * k)))
        for j, side in enumerate("-+"):
            gap = ends[i][0] if j == 0 else size[i] - ends[i][1]
            if key + side in touch or not 0 <= gap <= OPEN_END * size[i] or ends[i][1] - ends[i][0] < 0.3 * size[i]:
                continue
            cells = max(1, math.ceil(gap / size[i] * n))
            strip = slice(0, cells) if j == 0 else slice(n - cells, n)
            z, seen = (Z[strip, mid], M[strip, mid]) if i == 0 else (Z[mid, strip].T, M[mid, strip].T)
            wall = (seen & (z > level + 0.5 * (m["T"] - level))).any(0).mean()  # редовете, в които има нещо високо
            if wall < 0.5:
                ends[i][j] = 0.0 if j == 0 else size[i]
                touch.append(key + side)
    if len(touch) == len(s["touch"]):
        return s
    (u0, u1), (v0, v1) = ends
    return s | {"u": (u0 + u1) / 2, "v": (v0 + v1) / 2, "w": u1 - u0, "h": v1 - v0, "touch": touch}


def spill(poly: Polygon, U: float, V: float, touch: list) -> Polygon:
    out = poly
    for s in touch:
        i, size = (0, U) if s[0] == "u" else (1, V)
        far = s[1] == "+"
        t = 2.0 * TOUCH * size
        strip = shp_box(*((size - t, -1e4, 1e4, 1e4) if far else (-1e4, -1e4, t, 1e4)) if i == 0 else
                        ((-1e4, size - t, 1e4, 1e4) if far else (-1e4, -1e4, 1e4, t)))  # fmt: skip
        near = out.intersection(strip)
        if near.is_empty:
            continue
        origin = (size - t if far else t, 0) if i == 0 else (0, size - t if far else t)
        k = (t + max(1.0, 0.02 * size)) / t
        out = out.union(affinity.scale(near, k if i == 0 else 1, k if i == 1 else 1, origin=origin)).buffer(0)
    return P.largest(out)


def small_round(s: dict, size: float) -> bool:
    """Малко петно, широко почти колкото дълго, е отвор: картата не показва ъглите му, а малките отвори са кръгли. Ако на
    снимката е квадратно, то вече е сигурно (Reader.square)."""
    if s["t"] not in ("slot", "rect") or s["touch"] or s.get("sure"):
        return False
    a, b = (s["len"], s["w"]) if s["t"] == "slot" else (max(s["w"], s["h"]), min(s["w"], s["h"]))
    return a < SMALL_ROUND[0] * size and a < SMALL_ROUND[1] * b


def polygon_of(s: dict) -> Polygon:
    if s["t"] == "hole":
        return Point(s["u"], s["v"]).buffer(s["d"] / 2, 32)
    if s.get("shape"):
        return Polygon([(s["u"] + (a - 0.5) * s["w"], s["v"] + (b - 0.5) * s["h"]) for a, b in s["shape"]]).buffer(0)
    if s["t"] == "slot":
        w, h = (s["len"], s["w"]) if s["angle"] == 0 else (s["w"], s["len"])
        r = s["w"] / 2 * 0.999
    else:
        w, h, r = s["w"], s["h"], s.get("r", 0.0)
    return rounded(s["u"] - w / 2, s["v"] - h / 2, s["u"] + w / 2, s["v"] + h / 2, r)


# --- Формата с кубчета -------------------------------------------------------------------------------------------------------


class Model:
    """Формата досега: какво вече следва от описанието. occ[x, y, z]."""

    def __init__(self, L: float, W: float, H: float):
        self.size = {"x": L, "y": W, "z": H}
        self.h = max(L, W, H) / MODEL_CELLS
        self.n = {a: max(3, round(s / self.h)) for a, s in self.size.items()}
        self.occ = np.ones(tuple(self.n[a] for a in "xyz"), bool)
        self.steps: list | None = []  # всяка стъпка се помни: може да се види формата без някоя от тях
        self.whose: list[str | None] = []  # от кой елемент е стъпката
        self.without: set[int] = set()

    def rebuilt(self, without: set[int]) -> None:
        """Формата наново без тези стъпки."""
        self.without = set(without)
        steps, self.steps = self.steps, None
        self.occ = np.ones_like(self.occ)
        for i, (what, args) in enumerate(steps):
            if i not in self.without:
                getattr(self, what)(*args)
        self.steps = steps

    def replay(self, skip: int | None) -> None:
        """Формата наново без стъпка skip (и тя остава махната); None: връща последно махнатата."""
        if skip is None:
            self.rebuilt(self.without - {self.last})
        else:
            self.last = skip
            self.rebuilt(self.without | {skip})

    def raster(self, axis: str, polys: list, fine: int = 0) -> np.ndarray:
        """Многоъгълниците върху мрежата на кубчетата, или върху толкова пъти по-ситна (fine)."""
        a, b = D.plane_axes(axis)
        s = fine or 3
        ka, kb = s * self.n[a] / self.size[a], s * self.n[b] / self.size[b]
        big = np.zeros((self.n[a] * s, self.n[b] * s), bool)
        for p in polys:
            big |= proof.fill(np.asarray(p, float)[:, :2] * (ka, kb), *big.shape)
        return big if fine else big.reshape(self.n[a], 3, self.n[b], 3).mean((1, 3)) >= 0.5

    def view(self, axis: str) -> np.ndarray:
        return np.moveaxis(self.occ, "xyz".index(axis), 2)

    def keep(self, axis: str, mask: np.ndarray) -> None:
        if self.steps is not None:
            self.steps.append(("keep", (axis, mask)))
            self.whose.append(None)
        self.view(axis)[~mask] = False

    def turn(self, axis: str, c: list, profile: list) -> None:
        """Кръгло тяло (turn.py): на тези височини само кръгът около оста."""
        from . import turn as TN

        if self.steps is not None:
            self.steps.append(("turn", (axis, c, profile)))
            self.whose.append(None)
        a, b = D.plane_axes(axis)
        x, y = ((np.arange(self.n[k]) + 0.5) / self.n[k] * self.size[k] - q * self.size[k] for k, q in zip((a, b), c))
        far = np.hypot(x[:, None], y[None])
        at = (np.arange(self.n[axis]) + 0.5) / self.n[axis]
        for part in profile:
            r = TN.radius(part, (self.size[a] + self.size[b]) / 2, at)
            self.view(axis)[(far[..., None] > r) & (r > 0)] = False

    def cut(self, axis: str, sign: int, mask: np.ndarray, depth: float | None, f: dict | None = None) -> None:
        if self.steps is not None:
            self.steps.append(("cut", (axis, sign, mask.copy(), depth)))
            self.whose.append(f and f["id"])
        n = self.n[axis]
        k = n if depth is None else int(round(depth / self.size[axis] * n))
        if k <= 0:
            return
        part = np.s_[n - k:] if sign > 0 else np.s_[:k]
        v = self.view(axis)
        v[..., part] &= ~mask[..., None]

    def slope(self, axis: str, sign: int, mask: np.ndarray, along: int, ends: tuple[float, float], lo: float, hi: float, f: dict | None = None) -> None:
        """Наклонена повърхност в mask: по оста along на стената от lo мм под нея (при ends[0]) до hi (при ends[1])."""
        if self.steps is not None:
            self.steps.append(("slope", (axis, sign, mask.copy(), along, ends, lo, hi)))
            self.whose.append(f and f["id"])
        n, v = self.n[axis], self.view(axis)
        a = D.plane_axes(axis)[along]
        at = (np.arange(self.n[a]) + 0.5) / self.n[a] * self.size[a]
        k = np.clip(np.round((lo + (at - ends[0]) / (ends[1] - ends[0]) * (hi - lo)) / self.size[axis] * n), 0, n).astype(int)
        under = np.arange(n)[::-1] if sign > 0 else np.arange(n)
        gone = under[None] < k[:, None]  # [място по along, височина]
        v &= ~(mask[..., None] & (gone[:, None] if along == 0 else gone[None]))

    def near(self, axis: str, sign: int) -> np.ndarray:
        """Височината на най-близкото до телефона при снимка на стената (над обратната ѝ стена)."""
        v = self.view(axis)
        v = v if sign > 0 else v[..., ::-1]
        n = v.shape[2]
        has = v.any(2)
        return np.where(has, (n - np.argmax(v[..., ::-1], 2)) / n * self.size[axis], 0.0)

    def wall(self, axis: str, sign: int, mask: np.ndarray) -> tuple[float, float] | None:
        """(дебелината на стената под mask, колко е празното зад нея); None: зад нея няма празно."""
        v = self.view(axis)[mask]
        v = v[:, ::-1] if sign > 0 else v
        if not len(v):
            return None
        first = np.argmax(v, 1)
        after = np.array([np.argmax(~row[f:]) + f if (~row[f:]).any() else -1 for row, f in zip(v, first)])
        good = after > 0
        if good.sum() <= 0.5 * len(after):
            return None
        ends = [np.argmax(row[a:]) if row[a:].any() else len(row) - a for row, a in zip(v[good], after[good])]
        k = self.size[axis] / v.shape[1]
        return float(np.median(after[good])) * k, float(np.median(ends)) * k

    def shadow(self, axis: str) -> np.ndarray:
        return self.view(axis).any(2)


def resized(a: np.ndarray, shape: tuple, order: int = 0) -> np.ndarray:
    iu = np.minimum(((np.arange(shape[0]) + 0.5) / shape[0] * a.shape[0]).astype(int), a.shape[0] - 1)
    iv = np.minimum(((np.arange(shape[1]) + 0.5) / shape[1] * a.shape[1]).astype(int), a.shape[1] - 1)
    return a[iu[:, None], iv[None]]


# --- Четене на снимките --------------------------------------------------------------------------------------------------------


SMALLER = 518  # когато паметта не стига: размерът, с който моделът е обучен, иска три пъти по-малко


def seen_by(load, im: Image.Image) -> np.ndarray:
    """Дълбочината на изрязаното; ако паметта не стигне - още веднъж, с по-малко изображение и нова мрежа."""
    from .. import parallel as PAR

    try:
        return load()(im)
    except Exception as e:  # noqa: BLE001
        if not PAR.out_of_memory(e):
            raise
        log.warning("дълбочината не се събра в паметта (%.1f GB свободни): по-малко изображение", guard.free_gb())
    release()  # извън except: дотук грешката държеше мрежата
    return load()(im, SMALLER)


def available() -> bool:
    from .. import depth as DP

    return DP.MODEL.exists()


_net = None
_net_lock = threading.RLock()  # една мрежа (1,3 GB) и едно смятане наведнъж


def release() -> None:
    global _net
    with _net_lock:
        _net = None
    gc.collect()


def network():
    """Мрежата за дълбочина за едно четене (около 3 GB): освобождава се след него (read). Преди нея се освобождават
    моделите за очертанията (4 GB): снимките вече са прочетени, а заедно не се събираха и нивата тихо се губеха."""
    global _net
    from .. import depth as DP
    from . import locate

    if _net is None:
        locate.release()
        _net = DP.session()
    return lambda im, size=DP.SIZE: DP.disparity(_net, im, size)


def warm(job: Path, sh: dict, paths: dict) -> None:
    """Дълбочината на всички снимки, запазена на диска, докато човекът мери общите размери."""
    try:
        for name in ORDER:
            if name in sh and paths.get(name):
                disparity(job, name, paths[name], sh[name], network)
    finally:
        release()


def read(job: Path, sh: dict, lay: dict, paths: dict, L: float, W: float, H: float, loose: float = 0.0) -> dict:
    """{снимка: картата ѝ с "axis", "sign", "face", "view"} за снимките, които пасват на мерките. loose: приема се и такова
    разминаване в пропорциите (за извитата повърхност, sculpt.py: тя не реже направо по една снимка)."""
    T = {"top": H, "side": W, "end": L}
    out, raw = {}, {}
    try:
        for name in ORDER:
            if name not in sh or name not in lay["orient"] or not paths.get(name):
                continue
            raw[name] = disparity(job, name, paths[name], sh[name], network)
    finally:
        release()
    for name, (disp, crop) in raw.items():
        o = lay["orient"][name]
        U, V = P.view_sizes(o["view"], L, W, H)
        try:
            first, shot = trimmed(disp, crop, sh[name], o["eu"], o["ev"], U, V, T[o["view"]])
        except (ValueError, ZeroDivisionError, IndexError):
            continue
        most = max(loose, P.RATIO_WARN)
        if not 1 / most <= first["ratio"] <= most:
            continue  # друга страна или част от детайла: височините от нея биха изрязали здраво място
        out[name] = placed(first, o, shot, disp, crop) | {"name": name, "photo": paths[name]}
    return out


def trimmed(disp, crop, shot: dict, eu, ev, U: float, V: float, T: float) -> tuple[dict, dict]:
    """(картата, снимката с поправеното очертание): кое ниско до ръба е сянка и кое дъно на детайла решава мярката -
    без сянката отношението на страните е това на измерения детайл."""
    best, memo = None, {}
    for most, worse in SHADOW.items():
        m = ortho(disp, crop, dict(shot, shade=most, memo=memo), eu, ev, U, V, T)
        cost = abs(math.log(m["ratio"])) + worse
        if best is None or cost < best[0]:
            best = (cost, m)
        if cost < 0.012:
            break
    shot = dict(shot, outer=best[1]["found"])
    return ortho(disp, crop, shot, eu, ev, U, V, T), shot


def toward(view: str, eu, ev) -> int:
    """Накъде по оста на изгледа гледа стената на снимката с тези посоки на u и v: 1 или -1."""
    return P.NEAR[view][1] * (-1 if eu[0] * ev[1] - eu[1] * ev[0] < 0 else 1)


def placed(m: dict, o: dict, shot: dict, disp, crop) -> dict:
    eu, ev = np.asarray(o["eu"], float), np.asarray(o["ev"], float)
    axis, sign = AXIS[o["view"]], toward(o["view"], eu, ev)
    return m | {"view": o["view"], "axis": axis, "sign": sign, "face": FACE[(axis, sign)], "eu": eu, "ev": ev,
                "shot": shot, "disp": disp, "crop": crop}  # fmt: skip


def remade(m: dict, eu=None, ev=None, skip=None, curve=None) -> dict:
    """Картата на същата снимка наново: с други оси, без пикселите през отворите skip или с поправени височини."""
    o = {"view": m["view"], "eu": m["eu"] if eu is None else eu, "ev": m["ev"] if ev is None else ev}
    skip, ends = m.get("skip", ()) if skip is None else skip, None
    if m.get("ends") is not None:  # височините са над далечната стена, а тя е според посоките
        up = toward(o["view"], o["eu"], o["ev"]) > 0
        ends = ((np.arange(ENDS) + 0.5) / ENDS * m["T"], *(q if up else q[::-1] for q in m["ends"]))
    got = ortho(m["disp"], m["crop"], m["shot"], o["eu"], o["ev"], m["U"], m["V"], m["T"], skip, curve, ends)
    return placed(got, o, m["shot"], m["disp"], m["crop"]) | {"skip": skip, "ends": m.get("ends"), "name": m["name"],
                                                              "photo": m.get("photo")}  # fmt: skip


def turned(m: dict, fu: bool, fv: bool) -> dict:
    """Същата снимка, прочетена с обърнати посоки по u и/или по v (едно обръщане: това е срещуположната стена)."""
    return remade(m, -m["eu"] if fu else m["eu"], -m["ev"] if fv else m["ev"])


# --- Нивата в описанието ------------------------------------------------------------------------------------------------------


def hole_mm(m: dict, pts, beside: float = 4.0) -> Polygon:
    """Отвор от снимката (пиксели) в мм на изгледа, на височината на ръба му: тя е на толкова (beside) от него навън,
    а на издатина - навътре."""
    return at_height(m, pts, rim_height(m, pts, beside))


def at_height(m: dict, pts, h: float) -> Polygon:
    cam, (w, h_img), pts = m["cam"], m["shot"]["size"], np.asarray(pts, float)
    q = np.c_[pts[:, 0] - w / 2, h_img / 2 - pts[:, 1]] * (cam["zc"] - h) / cam["fpx"]
    return Polygon(np.c_[(q @ m["eu"] - cam["a0"]) * cam["su"], (q @ m["ev"] - cam["b0"]) * cam["sv"]]).buffer(0)


def to_photo(m: dict, pts, h: float) -> np.ndarray:
    """Обратното на at_height: точките (мм на изгледа, на височина h) в пиксели на снимката."""
    cam, (w, h_img), pts = m["cam"], m["shot"]["size"], np.asarray(pts, float)
    q = np.outer(pts[:, 0] / cam["su"] + cam["a0"], m["eu"]) + np.outer(pts[:, 1] / cam["sv"] + cam["b0"], m["ev"])
    q = q * cam["fpx"] / (cam["zc"] - h)
    return np.c_[q[:, 0] + w / 2, h_img / 2 - q[:, 1]]


def rim_height(m: dict, pts, beside: float = 4.0) -> float:
    pts = np.asarray(pts, float)
    cam, T = m["cam"], m["T"]
    disp, crop = m["disp"], m["crop"]
    k = np.array([disp.shape[1] / (crop[2] - crop[0]), disp.shape[0] / (crop[3] - crop[1])])
    c = pts.mean(0)
    far = np.linalg.norm(pts - c, axis=1, keepdims=True)
    rim = ((c + (pts - c) * np.maximum(1 + beside / k.mean() / np.maximum(far, 1e-6), 0.3) - crop[:2]) * k).astype(int)
    rim = np.clip(rim, 0, [disp.shape[1] - 1, disp.shape[0] - 1])
    v = float(np.percentile(disp[rim[:, 1], rim[:, 0]], 60))
    zc = cam["zc"]
    slope = (1 / (zc - T) - 1 / zc) / (cam["high"] - cam["table"])
    h = float(np.clip(zc - 1 / max(1 / zc + slope * (v - cam["table"]), 1e-9), 0, T))
    return h if cam["curve"] is None else float(np.interp(h, *cam["curve"]))


def depth_at(m: dict, poly: Polygon) -> tuple[float, float]:
    """(височината в средата на poly, височината около него) по картата."""
    nu, nv = m["Z"].shape
    pts = np.asarray(poly.exterior.coords) / [m["U"], m["V"]] * [nu, nv]
    im = Image.new("L", (nu, nv), 0)
    ImageDraw.Draw(im).polygon([tuple(p) for p in pts], fill=1)
    mask = np.asarray(im, bool).T & m["M"]
    core = ndimage.binary_erosion(mask, iterations=2)
    core = core if core.any() else mask
    around = ndimage.binary_dilation(mask, iterations=9) & ~ndimage.binary_dilation(mask, iterations=4) & m["M"]
    if not core.any() or not around.any():
        return 0.0, 0.0
    return float(np.median(m["Z"][core])), float(np.percentile(m["Z"][around], 60))


def facing(maps: dict, m: dict) -> dict | None:
    return next((o for o in maps.values() if o["axis"] == m["axis"] and o["sign"] == -m["sign"]), None)


SQUARE = (0.6, 0.6, 0.45)  # толкова от всяка страна и от очертанието личи; толкова от ъглите не са стената (и до сигурен)
SQUARE_ROUND = (0.0, 0.15, 0.3, 0.5)  # заоблянията, които се пробват (дял от половината страна)
SQUARE_SIDES = (0.9, 0.1)  # черен отвор в черна стена: толкова от всяка страна личи, а кръглият край - с толкова по-малко
SQUARE_RING = 0.9  # толкова от обиколката на кръга
SQUARE_LEAST = 0.05  # по-малък от толкова (дял от размера): кръг и квадрат не се различават
RING_LIKE = 0.5  # кръг от снимката и област от картата са едно, ако си приличат поне толкова
RING_OFF = (0.012, 0.04)  # и никъде не се разминават с повече от толкова (дял от размера; и от диаметъра): там има ребро
RING_NEAR = (0.012, 0.03)  # на срещуположната снимка отворът е на същото място до толкова (дял от размера): най-малко и
# най-много; между двете - до половината от диаметъра му, докато двата ръба се застъпват
KEYWAY = (0.72, 0.12, 0.5)  # отвор за вал с шпонков канал: кръгът е поне толкова от областта; каналът е толкова от диаметъра
RIM_NEAR = 0.008  # ръбът на елемент се търси на снимката до толкова (дял от размера) от мястото му
SMALL_ROUND = (0.08, 1.25)  # до толкова (дял от размера) и до толкова пъти по-дълго, отколкото широко
RIM_SEEN = 0.6  # личи ли толкова от очертанието му, елементът е истински
RIM_NONE = 0.3  # а под толкова го няма
RIM_MORE = 0.1  # между двете: трябва да личи с толкова повече, отколкото същото очертание, преместено встрани
FLOOR_PART = 0.5  # толкова от вътрешността е с цвета и яркостта на стената: вижда се дъно
NESTED = 0.75  # отвор в друг отвор: площта му е най-много толкова от площта на другия
BLIND = (0.8, 0.1)  # глух отвор само от снимката: поне толкова от кръга е тъмно и най-много толкова - с цвета на стената
BLIND_SMALL = 0.1  # по-широк от толкова (дял от размера): картата щеше да го покаже, ако беше отвор, а не черен бутон
BLIND_DEEP = (2.5, 0.6)  # предложената му дълбочина (мери се): толкова диаметъра, но най-много толкова от материала под него
RING_TOP = 0.03  # кръг до толкова (дял от височината) от най-високото: мястото му не зависи от картата
TUNNEL = 5.0  # отвор отстрани, по-дълъг от толкова пъти ширината си, е проходен само ако през него се вижда масата
TOPPED = 0.35  # над нивото на стената остава най-много толкова от нея: копче, щифт, а не самата стена
IDLE = 0.002  # елементът маха поне толкова (дял от най-голямата стена, с дебелина едно кубче)
WEAK = 0.72  # формата обяснява толкова от областта: иначе е грешка на картата
ADRIFT = (0.12, 0.6)  # около отвор отстрани стената е на една дълбочина (до толкова от размера) поне по толкова
SKIRT = (0.02, 0.1)  # заоблянето (дял от размера) и височината (дял от нея) на прибраното тяло са поне толкова
LIES = 0.5  # неравна област с клеми по нея: поне толкова от нея е на едно ниво
LIES_STRIP = (4.0, 0.08)  # ивица, дълга поне толкова пъти ширината си и по-тясна от толкова (дял от размера), е стената на самото тяло, видяна под ъгъл, а не празно до нея
SUNK = 0.18  # отвор, широк поне толкова (дял от размера): дъното на по-тесните е работа на blind и bottoms
SUNK_ROUND = (0.9, 0.85)  # парче от кръгъл отвор: обвивката му е кръг поне толкова, а то самото я пълни най-много толкова
SUNK_RING = (0.5, 0.75)  # дъга около нещо в средата: пълни обвивката си най-много толкова, а тя - описания си кръг поне толкова
SUNK_RIM = 0.85  # издатина, която пълни поне толкова от отвора: двата кръга са един и същ ръб
SUNK_POST = 0.5  # канал около издатина, която е поне толкова от кръга му, не е отвор
SUNK_PART = 0.6  # вътре прилича на стената най-много толкова: дъното не личи и картата не го е измерила
SUNK_DEEP = (2.0, 1.5)  # докато не го измерят: толкова пъти по-дълбок от ръба си, отколкото го показва картата, но до толкова пъти широчината си
UNSURE = {"dark": "Дъното не се вижда на снимките, затова числото от снимката е несигурно.",
          "inside": "Вътре има нещо и дъното не личи добре на снимките, затова числото от снимката е несигурно."}  # fmt: skip
UNSURE_MOST = 2  # толкова такива въпроса на детайл, първо за най-широките отвори
SUNK_LEFT = (0.06, 2.0)  # под него остават поне толкова (дял от размера, мм)
LIES_DEEP = 0.2  # и е по-ниско от очертанието поне с толкова (от височината): с по-малко картата греши и сама (кръгла ос)
WALL_LEFT = 0.012  # стената между джоб и края на тялото е поне толкова (дял от размера)
TABLE = 0.1  # област до ръба, по-ниска от толкова (дял от височината): масата до детайла
SIDE_STEP = 0.06  # отвор насред страничната стена е дълбок поне толкова от размера натам
DEEP = 0.22  # дъно под толкова от височината: може да е проходен (решава другата снимка)
NO_BOTTOM = 0.12  # без снимка отдолу: проходен е, ако дъното е под толкова
THROUGH_RIM = 0.10  # дъното е поне толкова (дял от размера) под ръба: там има отвор или джоб
WIDE_PIT = 0.35  # отвор, широк поне толкова от дълбочината: мрежата вижда дъното му и се вярва, че не е проходен
AI_FLOOR = 0.3  # там дъното е по-високо от толкова: не е масата


INSIDE_OUT = (0.12, 0.4)  # картата показва нещо по-високо от възможното с толкова (дял от височината) на толкова от лицето


class Reader:
    """Нивата от картите -> елементи на описанието `d`, стена след стена."""

    def __init__(self, d: dict, maps: dict, views: dict):
        self.d, self.maps, self.views = d, dict(maps), views
        self.model = Model(*(D.value(d, k) for k in ("L", "W", "H")))
        self.report: list[str] = []
        self.depths: dict[tuple, list] = {}
        self.new: list[dict] = []
        self.through: dict[str, list] = {"x": [], "y": [], "z": []}
        self.deep: list[tuple] = []
        self.hosts: list[dict] = []  # заоблените тела под или над устна (skirts)
        self.corners: dict[str, tuple] = {}  # очертание -> (ъглите му от снимката, размерите му)
        self.round: list[tuple] = []
        self.where = "z"
        self.spots: dict[tuple, tuple] = {}
        self.eyes: dict[str, tuple] = {}
        self.false: dict[str, dict] = {}  # картите, които противоречат на кръглото тяло (believable)
        self.sure: set[str] = set()  # снимките, за които вече се знае как са обърнати
        self.known: set[str] = set()  # дълбочините, измерени по снимка, а не само познати от мрежата
        self.guessed: dict[str, float] = {}  # дълбочините, както ги позна мрежата
        self.unsure: dict[str, tuple] = {}  # отворите, чието дъно не личи: (защо, лицето им); дълбочината им се пита
        self.told: list[tuple] = []  # (дълбочината, според мрежата, според перспективата)
        self.moved: dict[str, tuple] = {}  # (с колко се промени размер по ръбовете на снимките, на колко места)
        self.leaned: dict[str, tuple] = {}  # (с колко се мести окото според отвесните стени, колко точки го показват)

    # Отворите, намерени по цвят на снимката.

    def check_through(self) -> None:
        """Отворите от снимката отгоре се намират наново с нивата (кръг вместо свободна форма, зенкерът отделно), а
        ненамерените се връщат накрая. Отстрани остават тези, които картата не опровергава."""
        d, keep = self.d, []
        self.flat = []
        for f in d["features"]:
            if f["t"] not in ("hole", "rect", "slot") or f.get("depth") or f.get("open"):
                m = next((m for m in self.maps.values() if m["face"] == f.get("face")), None) if f.get("depth") else None
                poly = None if m is None else feature_polygon(d, f)
                if poly is None or not self.invented(m, poly):
                    keep.append(f)
                continue
            poly = feature_polygon(d, f)
            maps = [m for m in self.maps.values() if m["axis"] == f["axis"]]
            if poly is None:
                continue
            if maps:
                self.flat.append((f, poly))
                continue
            keep.append(f)
            self.through[f["axis"]].append(poly)
        d["features"] = keep

    def missed(self, z: bool) -> None:
        """Отвор, видян по цвят, а не от дълбочината (малък): остава, ако картите не показват там плоска стена.
        Отстрани, където петната са повече от отворите, трябва и да го показват."""
        for f, poly in self.flat:
            axis = f["axis"]
            if (axis == "z") != z:
                continue
            mask = self.model.raster(axis, [poly.exterior.coords])
            if not mask.any() or self.model.view(axis)[mask].any(1).mean() < 0.5:
                continue  # вече е проходен
            if any(overlap(poly, t) > 0.3 for t in self.through[axis]):
                continue
            maps = [m for m in self.maps.values() if m["axis"] == axis]
            if any(self.solid(m, poly) for m in maps):
                continue
            here = [feature_polygon(self.d, g) for g in self.new if g["axis"] == axis and g["t"] != "layer"
                    and not g.get("keep")]  # fmt: skip
            if any(q is not None and overlap(poly, q) > 0.3 for q in here):
                continue
            if not z and not all(m["root"] is not None and m["root"]["flat"] for m in maps if "root" in m):
                continue
            ring = next(((m, q) for m in maps for q in [self.ring(m, poly)] if q is not None), None)
            if ring is not None:  # с точния си кръг, без перспективата
                poly = ring[1]
                self.add(ring[0], round_shape(poly), None)
                mask = self.model.raster(axis, [poly.exterior.coords])
            else:
                taken = {g["id"] for g in self.d["features"]}
                self.d["features"].append(dict(f, id=D.new_feature_id(self.d, f["t"])) if f["id"] in taken else f)
            self.model.cut(axis, 1, mask, None)
            self.through[axis].append(poly)

    def solid(self, m: dict, poly: Polygon) -> bool:
        inside, around = depth_at(m, poly)
        T = m["T"]
        if around <= 0:
            return False
        wide = 2 * math.sqrt(poly.area / math.pi) >= WIDE_PIT * T
        if wide and inside > max(AI_FLOOR * T, 2.0):
            return True
        return inside > around - max(0.5 * THROUGH_RIM * T, 0.5)

    # Стена.

    def trees(self, m: dict) -> dict | None:
        """Дървото на нивата; височините се поправят по очертанията отстрани и картата се прави наново с тях."""
        for k in range(3):
            lab, info = regions(m)
            if not info:
                return None
            curve = anchor(m, lab, info, self.views, m["axis"], m["sign"])
            old = m["cam"]["curve"]
            if k == 2 or (len(curve[0]) <= 2 and old is None):
                break
            if old is not None:  # поправка върху поправката
                xs = sorted(set(old[0]) | {float(np.interp(x, old[1], old[0])) for x in curve[0]})
                curve = (xs, [float(np.interp(np.interp(x, *old), *curve)) for x in xs])
            m.update(remade(m, curve=curve))
        m["lab"], m["info"] = lab, info
        return tree(m, lab, info)

    def face(self, m: dict) -> None:
        root = m["root"] if "root" in m else self.trees(m)
        m["root"] = root
        if root is None:
            return
        self.tol = max(STEP * m["T"], STEP_MM)
        self.root = root
        self.near = resized(self.model.near(m["axis"], m["sign"]), m["Z"].shape)
        self.twins(m, root)
        self.repeats(m, root)
        self.alike(m, root)
        self.as_long(m, root)
        self.visit(m, root, None)

    def twins(self, m: dict, root: dict) -> None:
        """Отвори със стъпало (за глава на винт), на които картата е разпознала само едното ниво: където около средата
        им е хлътнало колкото при вече разпознатия, са като него."""
        size = max(m["U"], m["V"])
        X, Y = np.meshgrid((np.arange(m["Z"].shape[0]) + 0.5) * m["step"][0], (np.arange(m["Z"].shape[1]) + 0.5) * m["step"][1], indexing="ij")

        def disc(node: dict) -> tuple | None:
            """(u, v, диаметър) на малък, горе-долу кръгъл отвор."""
            if node.get("up"):
                return None
            got = self.shapes(m, node)
            if len(got) != 1 or got[0]["touch"]:
                return None
            poly = polygon_of(got[0])
            x0, y0, x1, y1 = poly.bounds
            if max(x1 - x0, y1 - y0) > min(0.2 * size, 1.5 * min(x1 - x0, y1 - y0)):
                return None
            return poly.centroid.x, poly.centroid.y, 2 * math.sqrt(poly.area / math.pi)

        def drop(u: float, v: float, small: float, wide: float, level: float) -> float:
            """С колко пръстенът между двата отвора е под повърхността около тях."""
            far = np.hypot(X - u, Y - v) * 2
            on = m["M"] & (far > small + 0.15 * (wide - small)) & (far < small + 0.75 * (wide - small))
            return level - float(np.median(m["Z"][on])) if on.sum() >= 12 else 0.0

        for parent in list(walk(root)):
            pairs, alone = [], []
            for k in parent["kids"]:
                out = disc(k)
                if out is None:
                    continue
                if not k["kids"]:
                    alone.append((k, out))
                elif len(k["kids"]) == 1 and k["shapes"][0]["t"] == "hole":
                    small = disc(k["kids"][0])
                    if small and k["kids"][0]["shapes"][0]["t"] == "hole" and math.hypot(out[0] - small[0], out[1] - small[1]) < 0.2 * out[2]:
                        pairs.append((k, out[2], small[2], drop(*out[:2], small[2], out[2], parent["level"])))
            for k, (u, v, d) in alone:
                same = [p for p in pairs if 0.7 * p[2] < d < 1.3 * p[1] and drop(u, v, p[2], p[1], parent["level"]) > max(0.5 * p[3], self.tol)]
                if not same:
                    continue
                like, wide, small, _ = min(same, key=lambda p: math.hypot(p[0]["shape"]["u"] - u, p[0]["shape"]["v"] - v))
                far = np.hypot(X - u, Y - v) * 2
                hole = like["kids"][0]
                k["kids"] = [dict(hole, mask=far < small, base=far < small, shapes=[dict(hole["shapes"][0], u=u, v=v)], kids=[])]
                k.update(mask=far < wide, base=(far < wide) & (far >= small), level=like["level"], flat=True, score=like["score"],
                         shapes=[dict(like["shapes"][0], u=u, v=v)])  # fmt: skip
                k["shape"] = k["shapes"][0]

    def repeats(self, m: dict, root: dict) -> None:
        """Еднаквите кръгли гнезда на една стена (фасунгите на цокъл), които картата е разделила на различни области: щом
        височините им от средата навън са същите, всички са с кръговете и дълбочините, които най-добре отговарят на тях."""
        Z, M, cell = m["Z"], m["M"], max(m["step"])
        X, Y = np.meshgrid((np.arange(Z.shape[0]) + 0.5) * m["step"][0], (np.arange(Z.shape[1]) + 0.5) * m["step"][1], indexing="ij")

        def circle(n: dict) -> dict | None:
            got = self.shapes(m, n)
            return got[0] if len(got) == 1 and got[0]["t"] == "hole" and not got[0]["touch"] else None

        def heart(k: dict) -> dict | None:
            """Дъното: най-големият кръг на най-ниското ниво, който наистина е равен."""
            fit = [n for n in walk(k) if not n.get("up") and n["flat"] and circle(n) and n["score"] > 0.85
                   and n["base"].sum() > 0.7 * n["mask"].sum() and n["mask"].sum() > 0.2 * k["mask"].sum()]  # fmt: skip
            low = min((n["level"] for n in fit), default=0.0)
            return max((n for n in fit if n["level"] <= low + self.tol), key=lambda n: n["mask"].sum(), default=None)

        def rings(k: dict, above: float) -> list[tuple] | None:
            """[(диаметър, ниво)] отвън навътре; None: навътре някъде се качва."""
            got: list[tuple] = []
            for n in walk(k):
                if (s := circle(n)) is None or n["score"] <= 0.85:
                    continue
                got = [q for q in got if q[0] > 1.05 * s["d"]] + [(s["d"], n["level"])]
            for (_, a), (_, b) in zip([(0.0, above), *got], got):
                if b > a - self.tol:
                    return None
            return got

        def heights(u: float, v: float, wide: float) -> np.ndarray:
            """Средната височина на всяко разстояние от средата, през една клетка."""
            far = np.hypot(X - u, Y - v)
            on = M & (far < wide)
            at, z = (far[on] / cell).astype(int), Z[on]
            return np.array([np.median(z[at == i]) if (at == i).any() else np.nan for i in range(int(wide / cell))])

        def same(a: np.ndarray, b: np.ndarray) -> bool:
            n, by = min(len(a), len(b)), 3  # ръбът може да е изместен с клетка-две
            wide = np.pad(b[:n], by, mode="edge")
            off = np.nanmin([np.abs(a[:n] - wide[i : i + n]) for i in range(2 * by + 1)], 0)
            off = off[~np.isnan(off)]
            return len(off) > 6 and float(np.median(off)) < 0.4 * self.tol and float(np.percentile(off, 90)) < self.tol

        def fits(chain: list[tuple], z: np.ndarray, above: float) -> float:
            r = (np.arange(len(z)) + 0.5) * cell
            g = np.full(len(z), above)
            for d, level in chain:
                g[r < d / 2] = level
            on = ~np.isnan(z)
            return float(np.average(np.abs(g - z)[on], weights=r[on]))

        for parent in list(walk(root)):
            spots = [(k, h, circle(h)) for k in parent["kids"] if not k.get("up") and (h := heart(k)) is not None]
            if len(spots) < 2:
                continue
            most = max(2 * math.sqrt(k["mask"].sum() * m["step"][0] * m["step"][1] / math.pi) for k, _, _ in spots)
            seen = []
            for i, (k, h, s) in enumerate(spots):
                near = min(math.hypot(s["u"] - q["u"], s["v"] - q["v"]) for j, (_, _, q) in enumerate(spots) if j != i)
                seen.append(heights(s["u"], s["v"], max(0.6 * s["d"], min(0.6 * most, near / 2))))
            left = list(range(len(spots)))
            while left:
                i = left[0]
                a = spots[i]
                group = [j for j in left if j == i or (abs(spots[j][2]["d"] / a[2]["d"] - 1) < REPEAT_SIZE
                         and abs(spots[j][1]["level"] - a[1]["level"]) < self.tol and same(seen[i], seen[j]))]  # fmt: skip
                left = [j for j in left if j not in group]
                chains = {j: rings(spots[j][0], parent["level"]) for j in group}
                known = [c for c in chains.values() if c]
                if len(group) < 2 or not known or all(c is not None and len(c) == len(known[0]) for c in chains.values()):
                    continue
                n = min(len(seen[j]) for j in group)
                z = np.nanmedian([seen[j][:n] for j in group], 0)
                best = min(known, key=lambda c: fits(c, z, parent["level"]))
                like = [[q for c in known for q in c if abs(q[0] / d - 1) < REPEAT_SIZE and abs(q[1] - level) < self.tol] for d, level in best]
                best = [tuple(float(x) for x in np.median(q, 0)) for q in like]
                for j in group:
                    k, h, s = spots[j]
                    far = np.hypot(X - s["u"], Y - s["v"]) * 2
                    inner = [q for q in h["kids"] if self.shapes(m, q) and not q["shape"].get("free") and q["score"] > 0.8]
                    for at in reversed(range(len(best))):
                        d, level = best[at]
                        shape = {"t": "hole", "u": s["u"], "v": s["v"], "d": d, "touch": [], "score": 1.0}
                        deeper = far < (best[at + 1][0] if at + 1 < len(best) else 0.0)
                        node = {"mask": far < d, "base": (far < d) & ~deeper, "level": level, "flat": True, "seen": False, "up": False,
                                "score": 1.0, "shapes": [shape], "shape": shape, "kids": inner}  # fmt: skip
                        inner = [node]
                    k.update(inner[0])

    def needed(self, m: dict, node: dict, parent: dict | None) -> bool:
        """Материал, който още е във формата, а на снимката го няма. Отгоре се вярва на дълбочината; отстрани
        детайлът е дълбок колкото дължината си и грешката ѝ е милиметри: там нивото трябва да личи и в другите
        очертания, или да е отвор насред стената."""
        extra = node["base"] & (self.near > node["level"] + self.tol)
        thin = 0.006 if m["axis"] == "z" else 0.018  # отстрани по-тясна ивица е размазаният ръб на ребро
        r = max(1, round(thin * max(extra.shape)))
        if not ndimage.binary_opening(extra, iterations=r).sum() >= least_cells(m):
            return False
        rim = m["M"] & ~ndimage.binary_erosion(m["M"], iterations=3, border_value=0)
        open_ = bool((node["mask"] & rim).sum() >= 4)
        if parent is not None and not node["seen"] and long_(node["mask"]) and parent["level"] - node["level"] < 0.08 * (m["T"] - node["level"]):
            return False  # на дъното на тесен канал мрежата вижда разлики, които ги няма
        if m["axis"] == "z":
            return parent is None or not (open_ and node["level"] < TABLE * m["T"])  # масата, видяна покрай ръба
        if parent is None:
            return bool(node["seen"] and node["flat"])
        if open_:  # до ръба: само ясна форма, за която и другите очертания казват същото
            sure = bool(node["seen"] and self.root["flat"]) and extra.sum() > 0.3 * node["base"].sum()
            return sure and bool(self.shapes(m, node)) and node["score"] > 0.85
        around = ndimage.binary_dilation(node["mask"], iterations=4) & ~node["mask"]
        known = float(np.median(self.near[around])) - float(np.median(self.near[node["base"]]))
        step = parent["level"] - node["level"]
        return step > max(SIDE_STEP * m["T"], 1.0) and known < 0.5 * step

    def shapes(self, m: dict, node: dict) -> list[dict]:
        """Формите на нивото: обикновено една; две ребра, свързани само през по-високата стена между тях, са две."""
        if "shapes" in node:
            return node["shapes"]
        node["shapes"] = out = []
        poly = outline_of(node["mask"], m)
        if poly is None:
            return out
        cell = max(m["step"])
        clip = outline_of(m["M"], m)
        ring, beside = self.ring(m, poly, node.get("up", False), node.get("in")), None
        if ring is None and not node["kids"] and not node.get("up"):
            ring, beside = self.keyway(m, poly) or (None, None)
        if ring is not None:  # кръглият ръб е измерен на самата снимка: картата е размазана около него
            out.append(round_shape(ring) | {"score": 1.0})
            if beside is not None:
                out.append(beside | {"score": 1.0})
                poly = ring  # каналът е отделно
            node["score"], node["shape"] = max(iou(poly, ring), 0.9), out[0]
            for k in node["kids"]:
                k["in"] = out[0]
            return out
        photo = self.by_colour(m, node, poly)
        if photo is not None:
            poly = photo
        beyond = [k for k in node["kids"] if (k["level"] > node["level"]) == node.get("up", False)
                  and touches(k["mask"], node["mask"])]  # fmt: skip
        cover = None
        if beyond:
            polys = [p for p in (outline_of(k["mask"], m) for k in beyond) if p is not None]
            cover = unary_union([p.buffer(2.5 * cell) for p in polys])
        one = primitive(poly, m["U"], m["V"], cover, cell, clip, exact=photo is not None)
        one = self.walled(m, node, poly, self.square(m, node, poly, one) or one)
        if not node["kids"] and not node.get("up") and small_round(one, max(m["U"], m["V"])):
            one = {"t": "hole", "u": one["u"], "v": one["v"], "d": 2 * math.sqrt(poly.area / math.pi), "touch": [], "score": one["score"]}
        parts = []
        if cover is not None and (one.get("free") or one["score"] < 0.85):
            left = poly.difference(cover).buffer(-1.5 * cell).buffer(1.5 * cell)
            parts = [g for g in getattr(left, "geoms", [left]) if g.area > least_cells(m) * cell * cell]
        if len(parts) > 1:
            out += [primitive(g.union(cover.intersection(g.buffer(3 * cell))), m["U"], m["V"], cover, cell, clip)
                    for g in parts]
        else:
            out.append(one)
        out[:] = [opened(m, node["level"], q) for q in out if polygon_of(q).area > 0]
        if not out:
            return out
        inside = node.get("in")
        if len(out) == 1 and inside is not None and not node.get("up") and out[0]["t"] in ("slot", "rect"):
            q = out[0]  # малък отвор в кръгъл зенкер е кръгъл: на дълбокото дъно се вижда само част от него
            a, b = (q["len"], q["w"]) if q["t"] == "slot" else (max(q["w"], q["h"]), min(q["w"], q["h"]))
            if a < min(1.4 * b, 0.14 * max(m["U"], m["V"])) and math.hypot(q["u"] - inside["u"], q["v"] - inside["v"]) < 0.2 * inside["d"]:
                out[0] = {"t": "hole", "u": inside["u"], "v": inside["v"], "d": math.sqrt(a * b * (4 / math.pi if q["t"] == "rect" else 1)),
                          "touch": [], "score": q["score"]}  # fmt: skip
        whole = unary_union([polygon_of(q) for q in out])
        whole = whole.intersection(clip) if clip is not None else whole
        seen = poly if cover is None else poly.difference(cover)
        node["score"] = iou(seen, whole if cover is None else whole.difference(cover))
        node["shape"] = out[0]
        for k in node["kids"]:
            if len(out) == 1 and out[0]["t"] == "hole":
                k["in"] = out[0]
        return out

    def square(self, m: dict, node: dict, poly: Polygon, s: dict, loose: bool = False, shrunk: bool = False) -> dict | None:
        """Правоъгълният джоб, който размазаната карта показва като кръгъл отвор или петно: на снимката личат и
        четирите му страни, а в ъглите му не е стената. loose: на същата стена има сигурен, почти същият. shrunk: poly
        е само най-ниската част от него."""
        from . import rounds as RO

        e = None if node.get("up") or node.get("in") or s["touch"] or s["t"] == "rect" and not s.get("shape") else self.photo(m)
        x0, y0, x1, y1 = poly.bounds
        small, high = min(x1 - x0, y1 - y0), depth_at(m, poly)[1]
        if e is None or high <= 0 or small < SQUARE_LEAST * max(m["U"], m["V"]):
            return None
        place = lambda q: to_photo(m, q, high)  # noqa: E731
        (u0, v0, u1, v1), sides = WA.straight(e, place, poly.bounds, max(1.5, 0.15 * small))
        if min(u1 - u0, v1 - v0) < 0.6 * small or sides.min() < SQUARE[0] \
                or iou(shp_box(u0, v0, u1, v1), poly) < (0.5 if shrunk and sides.min() >= SQUARE_SIDES[0] else 0.6):
            return None
        if any(r["full"] >= SQUARE_RING and overlap(r["hole"], poly) > 0.5
               and 0.92 * min(u1 - u0, v1 - v0) < 2 * math.sqrt(r["hole"].area / math.pi) < 1.4 * small for r in self.rings(m)):
            return None  # целият кръг личи на снимката; по-малък в квадрата е винтът в него
        half = 0.4999 * min(u1 - u0, v1 - v0)
        ways = [rounded(u0, v0, u1, v1, k * half) for k in (*SQUARE_ROUND, 1.0)]
        lines = [place(np.asarray(q.exterior.coords)[:-1]) for q in ways]
        yes, same = RO.corners(e, lines[0], lines)
        shown = [float(on.mean()) if len(on) else 0.0 for on in (RO.shows(e, q, 1.2) for q in lines)]
        if same > 0.5:  # дъното е като стената и ъглите по цвят нищо не казват: четирите страни личат от край до край
            if sides.min() < SQUARE_SIDES[0] or shown[0] < SQUARE_SIDES[0] or shown[0] - shown[-1] < SQUARE_SIDES[1]:
                return None
            return {"t": "rect", "u": (u0 + u1) / 2, "v": (v0 + v1) / 2, "w": u1 - u0, "h": v1 - v0, "r": 0.0, "touch": [], "score": 0.95, "sure": True}
        k = max(range(len(SQUARE_ROUND)), key=lambda i: shown[i] + yes[i])
        if yes[k] < SQUARE[2 if loose else 1] or yes[k] - yes[-1] < (0.0 if loose else 0.2) or shown[k] < SQUARE[0]:
            return None
        return {"t": "rect", "u": (u0 + u1) / 2, "v": (v0 + v1) / 2, "w": u1 - u0, "h": v1 - v0, "r": SQUARE_ROUND[k] * half,
                "touch": [], "score": 0.95, "sure": True}  # fmt: skip

    def walled(self, m: dict, node: dict, poly: Polygon, s: dict) -> dict:
        """Джобът без тънките стени, през които размазаната карта го е разляла до края на детайла: вътрешният им ръб
        личи на снимката."""
        e = self.photo(m) if s["touch"] and s["t"] == "rect" and not s.get("shape") and not node.get("up") else None
        if e is None:
            return s
        high = depth_at(m, poly)[1]
        high = high if high > node["level"] else m["T"]
        size = (m["U"], m["V"])
        ends = [[max(s[k] - s[w] / 2, 0.0), min(s[k] + s[w] / 2, size[i])] for i, (k, w) in enumerate((("u", "w"), ("v", "h")))]
        touch = []
        for side in s["touch"]:
            i, last = "uv".index(side[0]), side[1] == "+"
            wall = WA.thin(e, lambda q: to_photo(m, q, high), i, size[i] * last, -1 if last else 1, ends[1 - i], WALL_MOST * max(size))
            if wall is None or wall < THIN_WALL:
                touch.append(side)
            else:
                ends[i][last] = size[i] - wall if last else wall
        if len(touch) == len(s["touch"]):
            return s
        (u0, u1), (v0, v1) = ends
        return s | {"u": (u0 + u1) / 2, "v": (v0 + v1) / 2, "w": u1 - u0, "h": v1 - v0, "touch": touch}

    def alike(self, m: dict, root: dict) -> None:
        """Джобовете на една стена, почти еднакви по големина с този, който на снимката със сигурност е квадратен, също
        са такива, ако и техните страни личат: на някой от четирите сянката скрива ъглите."""
        found = [(k, self.shapes(m, k)) for k in walk(root) if not k.get("up") and k is not root]
        sure = [s[0] for _, s in found if len(s) == 1 and s[0].get("sure")]
        for k, s in found:
            if len(s) != 1 or s[0].get("score") == 1.0 or s[0]["t"] == "rect" and not s[0].get("shape") and not s[0]["touch"]:
                continue  # вече е правоъгълник или кръгът му е на снимката
            size = math.sqrt(polygon_of(s[0]).area)
            poly = outline_of(k["mask"], m)
            like = [q for q in sure if 0.75 < size / math.sqrt(q["w"] * q["h"]) < (1.35 if s[0]["touch"] else 1.2)]
            if poly is not None and like:
                got = self.square_at(m, poly, like[0]) if s[0]["touch"] else self.square(m, k, poly, s[0], loose=True)
                if got is not None:
                    s[0] = k["shape"] = got

    def square_at(self, m: dict, poly: Polygon, q: dict) -> dict | None:
        """Същият правоъгълен джоб q на друго място: там, където страните му личат най-добре около областта poly, която
        картата е разляла през тънката стена до края на детайла."""
        from . import rounds as RO

        e, high = self.photo(m), depth_at(m, poly)[1]
        if e is None or high <= 0:
            return None
        flat = np.asarray(rounded(-q["w"] / 2, -q["h"] / 2, q["w"] / 2, q["h"] / 2, q["r"]).exterior.coords)[:-1]

        def shown(at: tuple) -> float:
            on = RO.shows(e, to_photo(m, flat + at, high), 1.2)
            return float(on.mean()) if len(on) >= 8 else 0.0

        x0, y0, x1, y1 = poly.bounds
        slack = 0.15 * min(q["w"], q["h"])
        ways = [np.arange(min(a + d / 2, (a + b) / 2) - slack, max(b - d / 2, (a + b) / 2) + slack, 0.3)
                for a, b, d in ((x0, x1, q["w"]), (y0, y1, q["h"]))]  # fmt: skip
        best = max(itertools.product(*ways), key=shown)
        best = max(itertools.product(*(np.linspace(c - 0.3, c + 0.3, 7) for c in best)), key=shown)
        if shown(best) < SQUARE[0]:
            return None
        return dict(q, u=float(best[0]), v=float(best[1]))

    def as_long(self, m: dict, root: dict) -> None:
        """Успоредните и еднакво широки канали на една стена, от които поне два са от край до край: и този, чиито краища
        са почти до ръба, е такъв (там картата е размазана)."""
        found = [s for k in walk(root) if k is not root and not k.get("up") for s in self.shapes(m, k)
                 if s["t"] == "rect" and not s.get("shape")]  # fmt: skip
        for key, long, wide, total in (("u", "w", "h", m["U"]), ("v", "h", "w", m["V"])):
            ends = {f"{key}-", f"{key}+"}
            whole = [s for s in found if ends <= set(s["touch"])]
            for s in found:
                like = [q for q in whole if abs(q[wide] - s[wide]) < 0.15 * q[wide]]
                near = min(s[key] - s[long] / 2, total - s[key] - s[long] / 2) > -0.01 * total and s[long] > AS_LONG * total
                if near and s not in whole and len(like) > 1:
                    s.update({long: total, key: total / 2, "r": like[0]["r"], "touch": sorted({*s["touch"], *ends})})

    def rings(self, m: dict) -> list[dict]:
        """Кръговете по стената (rounds.py) в мм, всеки на височината на ръба си: "hole" - около отвор, "boss" - по
        върха на издатина; "high": височината на отвора."""
        if "rings" not in m:
            m["rings"] = out = []
            for r in m["shot"].get("rounds", []):
                if r["full"] < P.RING:
                    continue
                high = rim_height(m, r["pts"])
                hole, boss = P.largest(at_height(m, r["pts"], high)), P.largest(hole_mm(m, r["pts"], -4.0))
                if min(hole.area, boss.area) > 0 and 2 * math.sqrt(hole.area / math.pi) >= P.RING_SMALL * max(m["U"], m["V"]):
                    out.append(r | {"hole": hole, "boss": boss, "high": high})
        return m["rings"]

    def through_both(self, m: dict, a: dict, other: dict, b: dict) -> tuple[float, float, float] | None:
        """(u, v, диаметърът) на отвора, ако кръговете a и b от двете срещуположни снимки са двата му края. Картата греши
        височината на по-ниската стена и кръгът в нея изглежда изместен по лъча от камерата: двата трябва да се срещнат
        някъде по лъчите си. Мястото е от по-високия: неговата височина се знае."""
        size = max(m["U"], m["V"])
        fixed = [q["high"] > (1 - RING_TOP) * p["T"] for p, q in ((m, a), (other, b))]

        def options(p: dict, q: dict, still: bool) -> list[tuple]:
            out = []
            for h in [q["high"]] if still else np.linspace(max(q["high"] - 0.25 * p["T"], 0), min(q["high"] + 0.25 * p["T"], p["T"]), 26):
                g = at_height(p, q["pts"], h)
                out.append((g.centroid.x, g.centroid.y, 2 * math.sqrt(g.area / math.pi), abs(h - q["high"])))
            return out

        best = None
        for x in options(m, a, fixed[0]):
            for y in options(other, b, fixed[1]):
                gap = math.hypot(x[0] - y[0], x[1] - y[1])
                if gap < np.clip(0.5 * x[2], RING_NEAR[0] * size, RING_NEAR[1] * size) and 0.88 < x[2] / y[2] < 1.14:
                    cost = gap + 0.02 * (x[3] + y[3])
                    if best is None or cost < best[0]:
                        best = (cost, x, y)
        if best is None:
            return None
        _, x, y = best
        if fixed[0] != fixed[1]:
            return (x if fixed[0] else y)[:3]
        return tuple((p + q) / 2 for p, q in zip(x[:3], y[:3]))

    def ring(self, m: dict, poly: Polygon, up: bool = False, inside: dict | None = None) -> Polygon | None:
        """Кръгът от снимката, който е ръбът на областта poly от картата (inside: формата, в която е тя, е друг кръг)."""
        best, found = RING_LIKE, None
        for r in self.rings(m):
            q = r["boss" if up else "hole"]
            if inside is not None and inside["t"] == "hole" and 2 * math.sqrt(q.area / math.pi) > 0.93 * inside["d"]:
                continue
            loose = max(RING_OFF[0] * max(m["U"], m["V"]), RING_OFF[1] * 2 * math.sqrt(q.area / math.pi)) / 2
            like = iou(q, poly)
            if like > best and any(not s.difference(t).buffer(-loose).is_empty for s, t in ((q, poly), (poly, q))):
                continue  # ребро през втулката не е втулка
            if not up and r["part"] < P.RING_PART and poly.area > 0.25 * q.area and poly.intersection(q).area > 0.85 * poly.area:
                like = max(like, RING_LIKE + 0.01 * like)  # от малък отвор картата вижда само средата
            if like > best:
                best, found = like, q
        return found

    def keyway(self, m: dict, poly: Polygon) -> tuple[Polygon, dict] | None:
        """(кръгът, шпонковият канал) на отвор за вал: каналът е правоъгълник, който излиза от кръга на едно място."""
        cell = max(m["step"])
        for r in self.rings(m):
            q = r["hole"]
            if r["part"] >= P.RING_PART or iou(q, poly) < KEYWAY[0]:
                continue
            c, d = q.centroid, 2 * math.sqrt(q.area / math.pi)
            left = poly.difference(q.buffer(1.5 * cell)).buffer(-1.5 * cell).buffer(1.5 * cell)
            parts = [g for g in getattr(left, "geoms", [left]) if g.area > least_cells(m) * cell * cell]
            if len(parts) != 1:
                continue
            x0, y0, x1, y1 = parts[0].bounds
            ways = {"u+": x1 - c.x, "u-": c.x - x0, "v+": y1 - c.y, "v-": c.y - y0}
            way = max(ways, key=ways.get)
            wide, off = (y1 - y0, (y0 + y1) / 2 - c.y) if way[0] == "u" else (x1 - x0, (x0 + x1) / 2 - c.x)
            if not KEYWAY[1] * d < wide < KEYWAY[2] * d or abs(off) > 0.1 * d or ways[way] > 0.9 * d:
                continue
            long = ways[way] - 0.25 * d  # започва вътре в кръга
            at = 0.25 * d + long / 2
            s = {"t": "rect", "r": 0.0, "touch": [], "u": c.x, "v": c.y, "w": wide, "h": wide}
            s["w" if way[0] == "u" else "h"] = long
            s[way[0]] += at if way[1] == "+" else -at
            return q, s
        return None

    # Какво личи на самите снимки.

    def photo(self, m: dict | None):
        """Ръбовете на снимката (rounds.Edges); None: само картата е дадена."""
        if m is None or not m.get("photo"):
            return None
        from . import upright as UP

        return UP.edges(m)

    def shown(self, m: dict | None, poly: Polygon) -> float | None:
        """Каква част от очертанието poly (мм) личи като ръб на снимката; None: не може да се каже."""
        from . import rounds as RO

        e = self.photo(m)
        if e is None:
            return None
        _, around = depth_at(m, poly)
        if around <= 0:
            return None
        reach = max(3.0, RIM_NEAR * max(m["U"], m["V"]) * m["cam"]["fpx"] / (m["cam"]["zc"] - around) * e.k)
        on = RO.shows(e, to_photo(m, np.asarray(poly.exterior.coords)[:-1], around), reach)
        return float(on.mean()) if len(on) >= 12 else None

    def invented(self, m: dict, poly: Polygon) -> bool:
        """Джоб или отвор, който картата показва (или е било само тъмно петно), а на снимката ръбът му го няма."""
        own = self.shown(m, poly)
        if own is None or own >= RIM_SEEN:
            return False
        x0, y0, x1, y1 = poly.bounds  # по надписи и неравна повърхност ръбове има навсякъде: личи ли повече от съседното
        cell = max(m["step"])
        a, b = 0.5 * (x1 - x0) + 2 * cell, 0.5 * (y1 - y0) + 2 * cell
        near = [self.shown(m, affinity.translate(poly, i * a, j * b)) for i, j in ((1, 0), (-1, 0), (0, 1), (0, -1))]
        near = [q for q in near if q is not None]
        return own < RIM_NONE or bool(near) and own < float(np.median(near)) + RIM_MORE

    def shut(self, m: dict, poly: Polygon) -> bool:
        """Отворът не може да е проходен: на срещуположната снимка там няма нищо или в него се вижда материалът."""
        from . import rounds as RO

        other = facing(self.maps, m)
        across = [other]
        if other is not None and other["name"] not in self.sure:
            across.append(turned(other, True, True))
        own = [self.shown(q, poly) for q in across]
        if all(q is not None and q < RIM_NONE for q in own):
            return True
        for q in (m, other if len(across) == 1 else None):
            e = self.photo(q)
            if e is not None and depth_at(q, poly)[1] > 0:
                got = RO.within(e, to_photo(q, np.asarray(poly.exterior.coords)[:-1], depth_at(q, poly)[1]))
                if got["part"] > FLOOR_PART:
                    return True
        return False

    def unseen(self, m: dict) -> None:
        """Кръгъл отвор, който картата не показва (малък, или зад него е масата на същата дълбочина) или го е прочела като
        глух: проходен е, ако го има и на срещуположната снимка, а без такава - ако през него се вижда масата."""
        axis, sign = m["axis"], m["sign"]
        other = facing(self.maps, m)
        if other is not None and other["name"] not in self.sure:
            return  # когато дойде неин ред
        for r in self.rings(m):
            g = r["hole"]
            if r["part"] >= P.RING_PART or any(overlap(g, t) > 0.3 for t in self.through[axis]):
                continue
            wide = 2 * math.sqrt(g.area / math.pi)
            known = [f for f in self.new if f["axis"] == axis and f["t"] in ("hole", "rect", "slot") and f.get("depth")
                     and not f.get("keep") and not f.get("islands") for q in [feature_polygon(self.d, f)]
                     if q is not None and overlap(g, q) > 0.5 and 2 * math.sqrt(q.area / math.pi) < 1.25 * wide]  # fmt: skip
            mask = self.model.raster(axis, [g.exterior.coords])
            if not known and (not mask.any() or self.model.view(axis)[mask].any(1).mean() < 0.5):
                continue  # вече е проходен
            if other is None:
                if r["table"] < P.RING_TABLE:
                    continue
                u, v, d = g.centroid.x, g.centroid.y, wide
            else:
                ends = [self.through_both(m, r, other, q) for q in self.rings(other) if q["part"] < P.RING_PART
                        and g.centroid.distance(q["hole"].centroid) < 0.15 * max(m["U"], m["V"])]  # fmt: skip
                ends = [e for e in ends if e is not None]
                if not ends:
                    continue
                u, v, d = min(ends, key=lambda e: math.hypot(e[0] - g.centroid.x, e[1] - g.centroid.y))
            s = {"t": "hole", "u": u, "v": v, "d": d, "touch": []}
            for f in known:
                self.new.remove(f)
                self.d["features"].remove(f)
            f = self.add(m, s, None)
            self.model.cut(axis, sign, self.model.raster(axis, [polygon_of(s).exterior.coords]), None, f)
            self.through[axis].append(polygon_of(s))

    def even(self) -> None:
        """Еднаквите издатини на една стена са и еднакво високи: четирите стойки за платка имат една височина."""
        d, model = self.d, self.model
        rest = [f for f in self.new if f.get("keep") and f.get("depth")]
        while rest:
            f, axis = rest[0], rest[0]["axis"]
            sizes = [k for k in ("d", "w", "h", "len") if isinstance(f.get(k), str)]
            like = lambda g: (g["t"], g["face"]) == (f["t"], f["face"]) and all(  # noqa: E731, B023
                isinstance(g.get(k), str) and abs(D.value(d, g[k]) - D.value(d, f[k])) <= max(SAME_SIZE * D.value(d, f[k]), 0.5)
                for k in sizes)  # fmt: skip
            row = [g for g in rest if like(g)]
            rest = [g for g in rest if not any(g is q for q in row)]
            deep = [D.value(d, g["depth"]) for g in row]
            if len(row) < 2 or len({g["depth"] for g in row}) < 2 or max(deep) - min(deep) > max(0.04 * model.size[axis], 1.0):
                continue
            mean = float(np.mean(deep))
            for dim, was in {g["depth"]: v for g, v in zip(row, deep)}.items():
                self.deeper(dim, axis, D.FACES[f["face"]][1], was, mean)
            for g in row:
                g["depth"] = f["depth"]
            model.rebuilt(model.without)

    def nested(self) -> None:
        """Проходен отвор, на чието място срещуположната снимка показва друг, не е проходен: ако беше, и там щеше да се
        вижда той. Това е гнездо за глава на винт или джоб в ъгъла на кутия, а до другата страна стига само другият."""
        from . import rounds as RO

        d, cut = self.d, []
        holes = [(f, feature_polygon(d, f)) for f in self.new if f["t"] in ("hole", "rect", "slot") and f.get("face") in D.FACES
                 and not f.get("depth") and not f.get("keep")]  # fmt: skip
        for f, poly in holes:
            m = next((m for m in self.maps.values() if m["face"] == f["face"]), None)
            others = [q for g, q in holes if g is not f and g["axis"] == f["axis"] and poly is not None and q is not None
                      and q.area < poly.area and overlap(q, poly) > 0.5]  # fmt: skip
            if m is None or not others:
                continue
            beyond, e, line = facing(self.maps, m), self.photo(m), np.asarray(poly.exterior.coords)[:-1]
            wide, small = self.rim_seen(beyond, poly), max(self.rim_seen(beyond, q) for q in others)
            table = 1.0 if e is None else RO.within(e, to_photo(m, line, m["T"]))["table"]
            inside = any(q.area < NESTED * poly.area and overlap(q, poly) > 0.9 for q in others)
            if table > 0.5 or not (inside if beyond is None else small >= RIM_SEEN and small > wide + 0.2):
                continue  # през него се вижда масата, или и от другата страна е същият
            a, b = poly.bounds[2] - poly.bounds[0], poly.bounds[3] - poly.bounds[1]
            deep = min(BLIND_DEEP[0] * min(a, b), BLIND_DEEP[1] * m["T"])
            f["depth"] = self.depth_dim(m["face"], f, deep, False)
            self.through[f["axis"]] = [t for t in self.through[f["axis"]] if iou(t, poly) < 0.9]
            cut.append((f, m, D.value(d, f["depth"])))
        for f, m, deep in cut:
            for k, (what, a) in enumerate(self.model.steps):
                if what == "cut" and self.model.whose[k] == f["id"]:
                    self.model.steps[k] = (what, (a[0], m["sign"], a[2], deep))
        if cut:
            self.model.rebuilt(self.model.without)

    def blind(self) -> None:
        """Тъмен кръг на снимката, който картата не показва, а на срещуположната снимка го няма: глух отвор (за винт в
        стойка на платка, кернер). Колко е дълбок, не се вижда: мери се."""
        for name, m in self.maps.items():
            axis, sign, T = m["axis"], m["sign"], self.model.size[m["axis"]]
            for r in self.rings(m):
                g = r["hole"]
                if r["dark"] < BLIND[0] or r["part"] > BLIND[1] or any(overlap(g, t) > 0.1 for t in self.through[axis]):
                    continue
                cuts = [feature_polygon(self.d, f) for f in self.new if f["axis"] == axis and f["t"] != "layer"
                        and not f.get("keep") and f.get("face") == m["face"]]  # fmt: skip
                if any(q is not None and q.area < 2 * g.area and overlap(g, q) > 0.1 for q in cuts):
                    continue
                s = round_shape(g)
                if s["d"] > BLIND_SMALL * max(m["U"], m["V"]) and self.solid(m, g):
                    continue
                self.where = "z" if axis == "z" else name
                self.centre({}, s)
                mask = self.model.raster(axis, [polygon_of(s).exterior.coords])
                top = float(np.median(self.model.near(axis, sign)[mask])) if mask.any() else 0.0
                if top <= 0:
                    continue
                under = self.model.wall(axis, sign, mask)
                own = min(BLIND_DEEP[0] * s["d"], BLIND_DEEP[1] * (top if under is None else under[0]))
                f = self.add(m, s, T - top + own)
                self.model.cut(axis, sign, mask, T - top + own, f)

    def by_colour(self, m: dict, node: dict, poly) -> Polygon | None:
        """Същият отвор от самата снимка (ръбът му там е по-точен от картата)."""
        if poly is None or node["kids"]:
            return None
        for h in m["shot"].get("holes", []):
            q = hole_mm(m, h)
            if not q.is_empty and iou(q, poly) > 0.7:
                return P.largest(q)
        return None

    def visit(self, m: dict, node: dict, parent: dict | None) -> None:
        T = m["T"]
        lower = node["level"] < (T * (1 - FLUSH) if parent is None else parent["level"])
        if lower and node["flat"] and (self.dented(m, node) if node.get("dent") else self.needed(m, node, parent)):
            self.cut(m, node, parent is None)
        for k in node["kids"]:
            self.visit(m, k, node)

    def dented(self, m: dict, node: dict) -> bool:
        """Плиткият джоб е истински, ако е отгоре или отдолу, има ясна форма и ръбът му личи на снимката."""
        s = self.shapes(m, node) if m["axis"] == "z" else []
        if len(s) != 1 or s[0].get("free") or s[0]["touch"] or node["score"] < LIKE:
            return False
        shown = self.shown(m, polygon_of(s[0]))
        return shown is None or shown >= RIM_SEEN

    def islands(self, node: dict, level: float) -> list[dict]:
        """Всичко в node, което е по-високо от level (и върху него: втулката върху реброто)."""
        out = []
        for k in node["kids"]:
            if k.get("up") and k["level"] > level + 1e-6:  # джобът във втулката се реже отделно
                out += [k] + self.islands(k, level)
            elif not k.get("up"):  # втулка в канал (зъбно колело), по-висока и от стената около него
                out += self.islands(k, level)
        return out

    def keep(self, m: dict, k: dict) -> list[tuple]:
        """Издатината като елементи (веднъж), с по-високото върху нея: [(id, клетките ѝ)]."""
        if "ids" in k:
            return k["ids"]
        T, axis, sign = m["T"], m["axis"], m["sign"]
        k["ids"] = []
        if self.shapes(m, k) and k["flat"] and k["score"] < WEAK and k["kids"]:
            return k["ids"]  # преход без своя форма; по-високото в него се пази отделно
        if (tilts := self.tilts(m, k)) is not None:
            k["ids"] += tilts
            return k["ids"]
        flush = not k["flat"] or k["level"] >= T * (1 - FLUSH)
        above = [] if flush else [q for h in self.islands(k, k["level"]) for q in self.keep(m, h)]
        for ks in self.shapes(m, k):
            if ks["t"] == "hole":
                self.centre(k, ks)
            km = self.model.raster(axis, [polygon_of(ks).exterior.coords])
            g = self.add(m, ks, None if flush else T - k["level"], keep=True)
            k["ids"].append((g["id"], km))
            if not flush:
                mask = km.copy()
                for _, r in above:
                    mask &= ~r
                if above:
                    g["islands"] = [i for i, _ in above]
                self.model.cut(axis, sign, mask, T - k["level"], g)
        return k["ids"]

    def tilts(self, m: dict, k: dict) -> list[tuple] | None:
        """Издатина от няколко съседни лица с различен наклон (клавишите на двоен ключ): всяко е отделна наклонена
        повърхност. Отстрани всяко се вижда само там, където е по-високо от другото, но правата му личи и от това."""
        s = self.shapes(m, k)
        if len(s) != 1 or s[0]["t"] != "rect" or s[0].get("free") or k["score"] < LIKE - 0.1:
            return None
        s, T, axis, sign = s[0], m["T"], m["axis"], m["sign"]
        box = [(s["u"] - s["w"] / 2, s["u"] + s["w"] / 2), (s["v"] - s["h"] / 2, s["v"] + s["h"] / 2)]
        best = None
        for along in (0, 1):
            got = tilted(m, k["mask"], box, along)
            if got is None or (best is not None and got[0][2] <= best[1][0][2]):
                continue
            view = OTHER[axis][along]
            lines = self.views.get(view[0]) and slants(m, got, self.views[view[0]], view[1], sign, box[along], along)
            if lines:
                best = (along, got, lines)
        if best is None:
            return None
        along, got, lines = best
        d, (x0, x1), out, dims = self.d, box[along], [], []

        def end(f: dict, under: float) -> str | None:
            if under < max(0.01 * T, 0.3):
                return None
            for value, dim in dims:  # еднаквите краища се мерят веднъж
                if abs(value - under) < self.tol:
                    return dim
            dim = D.add_dim(d, "t", under, "Краят на наклонената повърхност е по-ниско с",
                            f"Измерете колко по-ниско е този край на наклонената повърхност от най-високото място откъм {D.face_name(d, m['face'])}",
                            "С дълбокомера на шублера, до самия край.", show={"feature": f["id"]})  # fmt: skip
            dims.append((under, dim))
            return dim

        for (a, b, _), (lo, hi) in zip(got, lines):
            q = dict(s, r=0.0)
            q["v" if along == 0 else "u"], q["h" if along == 0 else "w"] = (a + b) / 2, b - a
            f = self.add(m, q, None, keep=True)
            f["tilt"] = {"along": "uv"[along], "lo": end(f, T - lo), "hi": end(f, T - hi)}
            mask = self.model.raster(axis, [polygon_of(q).exterior.coords])
            low, high = D.tilt_of(d, f)
            self.model.slope(axis, sign, mask, along, (x0, x1), low, high, f)
            out.append((f["id"], mask))
        return out

    def topped(self, m: dict, node: dict) -> bool:
        """Нивото на цялата стена е по-ниско от измерения размер, значи нещо стига дотам. Това е най-високото, което
        картата показва, а ако не показва нищо (копче, щифт) - тясното по двете очертания отстрани: те го изрязват точно, а
        нивото щеше да го отреже и детайлът да стане по-къс от измереното. Връща дали нивото да се реже."""
        T, axis = m["T"], m["axis"]
        ups = self.islands(node, node["level"])
        if ups:
            high = max(k["level"] for k in ups)
            if high < T * (1 - FLUSH):
                for k in ups:
                    if k["level"] > high - self.tol:
                        k["level"] = T
            return True
        share = 1.0
        for view, i in OTHER[axis]:
            v = self.views.get(view)
            if v is None:
                return True
            at = (node["level"] + T) / 2
            line = [(-1e4, at), (1e4, at)] if i else [(at, -1e4), (at, 1e4)]
            if m["sign"] < 0:
                line = [tuple(T - c if k == i else c for k, c in enumerate(p)) for p in line]
            across = Polygon(v["outer"]).buffer(0).intersection(LineString(line)).length
            share *= across / (v["U"] if i else v["V"])
        return not 0 < share < TOPPED

    def cut(self, m: dict, node: dict, whole: bool) -> None:
        if whole and not self.topped(m, node):
            return
        if not whole and self.shapes(m, node) and node["shape"]["touch"]:
            wide = 2 * float(ndimage.distance_transform_edt(np.pad(node["mask"], 1)).max()) * max(m["step"])
            if node["score"] < WEAK or (not node["seen"] and wide < 0.06 * max(m["U"], m["V"])):
                return  # назъбеният ръб на очертанието, а не стъпало
        for s in [None] if whole else self.shapes(m, node):
            if s is None or not self.invented(m, polygon_of(s)):
                self.cut_one(m, node, s)

    def cut_one(self, m: dict, node: dict, s: dict | None) -> None:
        T, axis, sign = m["T"], m["axis"], m["sign"]
        depth = T - node["level"]
        if s is not None and s["t"] == "hole":
            self.centre(node, s)
        if s is not None and not node["kids"]:
            small = polygon_of(s)
            for t in self.through[axis]:
                if overlap(small, t) > 0.3 and not (small.area > 1.5 * t.area and small.contains(t.centroid)):
                    return  # отворът вече е проходен от другата страна
            mask = self.model.raster(axis, [small.exterior.coords])
            if axis != "z":
                other = facing(self.maps, m) if not s["touch"] else None
                photo = any(f["axis"] == axis and overlap(small, q) > 0.5 for f, q in self.flat)  # вижда се масата
                a, b = small.bounds[2] - small.bounds[0], small.bounds[3] - small.bounds[1]
                if not photo and T > TUNNEL * min(a, b):  # два джоба един срещу друг, а не тунел
                    other = None
                if not s["touch"] and (photo or other is not None and self.pit(other, small)) and not self.shut(m, small):
                    f = self.add(m, s, None)  # и от другата страна е отвор
                    self.model.cut(axis, sign, mask, None, f)
                    self.through[axis].append(small)
                    return
                wall = self.model.wall(axis, sign, mask)
                if wall is not None and wall[0] < 0.45 * T and not s["touch"]:  # прозорец в стената на кутия: само през нея
                    self.window(m, s, mask, wall)
                    return
            elif not s["touch"]:
                f = self.add(m, s, depth)
                self.deep.append((f, m, s, node["level"], mask, len(self.model.steps)))
                self.model.cut(axis, sign, mask, None if node["level"] < DEEP * T else depth, f)
                return
        f = self.add(m, s, depth)
        n = self.model.n
        mask = np.ones(tuple(n[a] for a in D.plane_axes(axis)), bool) if s is None \
            else self.model.raster(axis, [polygon_of(s).exterior.coords])
        ids = []
        for k in self.islands(node, node["level"]):
            for i, km in self.keep(m, k):
                ids.append(i)
                mask = mask & ~km
        if ids:
            f["islands"] = ids
        self.model.cut(axis, sign, mask, depth, f)

    def centre(self, node: dict, s: dict) -> None:
        """Отвор в зенкер или в кръгла издатина е на оста ѝ."""
        for c, r, u, v in self.round:
            if math.hypot(s["u"] - u, s["v"] - v) < min(0.12 * 2 * r, 1.5) and s["d"] < 2 * r and c == self.where:
                s["u"], s["v"] = u, v
                return
        self.round.append((self.where, s["d"] / 2, s["u"], s["v"]))

    def settle(self) -> None:
        """Отворите отгоре: проходни, ако и отдолу там е отвор. По-малък отдолу: горният е зенкер (или джоб), а
        проходен е по-малкият. Другите остават с дъното си."""
        under = self.maps.get("bottom")
        pits = []
        if under is not None and under.get("root"):
            for node in walk(under["root"]):
                if node is under["root"] or node["kids"] or node["level"] >= under["T"] * (1 - FLUSH):
                    continue
                pits += [q for q in self.shapes(under, node) if not q["touch"]]
        for f, m, s, level, mask, step in self.deep:
            poly = polygon_of(s)
            same = next((q for q in pits if overlap(polygon_of(q), poly) > 0.5), None)
            size = 1.0 if same is None else math.sqrt(poly.area / polygon_of(same).area)
            if same is not None and size > 1.25 and not self.as_wide(under, poly, polygon_of(same)):
                self.model.without.add(step)
                self.model.cut("z", m["sign"], mask, m["T"] - level, f)
                inner = polygon_of(same)
                near = math.hypot(s["u"] - same["u"], s["v"] - same["v"]) < 0.3 * math.sqrt(poly.area)
                spot = dict(same, u=s["u"], v=s["v"]) if near and s["t"] == same["t"] == "hole" else same
                g = self.add(m, spot, None)
                self.model.cut("z", 1, self.model.raster("z", [inner.exterior.coords]), None, g)
                self.through["z"].append(polygon_of(spot))
                continue
            through = same is not None if under is not None else level < NO_BOTTOM * m["T"]
            if (through or (level < DEEP * m["T"] and under is not None and self.pit(under, poly))) and not self.shut(m, poly):
                f.pop("depth", None)
                self.model.cut("z", 1, mask, None, f)
                self.through["z"].append(poly)
                continue
            self.model.without.add(step)
            self.model.cut("z", m["sign"], mask, m["T"] - level, f)
        if self.deep:
            self.model.rebuilt(self.model.without)
        self.deep = []

    def rim_seen(self, m: dict | None, poly: Polygon, beside: Polygon | None = None) -> float:
        """Каква част от очертанието poly личи като ръб на снимката m. Височината му е тази около него (около beside)."""
        from . import rounds as RO

        e = None if m is None else self.photo(m)
        high = 0.0 if e is None else depth_at(m, beside or poly)[1]
        if high <= 0:
            return 0.0
        on = RO.shows(e, to_photo(m, np.asarray(poly.exterior.coords)[:-1], high), 1.5)
        return float(on.mean()) if len(on) >= 8 else 0.0

    def as_wide(self, m: dict, poly: Polygon, less: Polygon) -> bool:
        """И на тази снимка отворът е широк колкото poly, а не колкото less: на малък отвор картата показва само тъмното
        дъно, а ръбът му се вижда на снимката."""
        wide, small = self.rim_seen(m, poly), self.rim_seen(m, less, poly)
        return wide >= RIM_SEEN and wide >= small

    def pit(self, m: dict, poly: Polygon) -> bool:
        if any(overlap(hole_mm(m, h), poly) > 0.3 for h in m["shot"].get("holes", [])):
            return True
        inside, around = depth_at(m, poly)
        return around > 0 and inside < around - max(0.5 * THROUGH_RIM * m["T"], 0.5)

    def add(self, m: dict, s: dict | None, depth: float | None, keep: bool = False) -> dict:
        """Елемент на описанието с размери за мерене; еднаква дълбочина на една стена е един размер."""
        from . import assemble as AS

        d, face, axis = self.d, m["face"], m["axis"]
        view = m["view"]
        if s is None:
            f = {"id": D.new_feature_id(d, "layer"), "t": "layer", "axis": axis, "side": D.FACES[face][1],
                 "view": view, "face": face}  # fmt: skip
            d["features"].append(f)
        else:
            AS.add_hole(d, None, axis, view, max(m["U"], m["V"]), blind=face, shape={k: v for k, v in s.items()
                                                                                     if k not in ("touch", "score", "sure")}, tol=THIN_WALL)
            f = d["features"][-1]
            f.pop("depth", None)
            if s["t"] == "hole":  # на една ос: общо положение
                spot = (axis, round(s["u"], 3), round(s["v"], 3))
                if spot in self.spots:
                    f["u"], f["v"] = (dict(p) for p in self.spots[spot])
                self.spots.setdefault(spot, (f["u"], f["v"]))
            if s["touch"] and s["t"] == "rect":
                f["over"] = list(s["touch"])
                a, b = D.plane_axes(axis)
                for key, ax, dim in (("u", a, "w"), ("v", b, "h")):
                    whole = s[dim] > WHOLE * (m["U"] if key == "u" else m["V"])  # свободна форма може и да не стига
                    if whole and {f"{key}-", f"{key}+"} <= set(s["touch"]):  # от край до край: размерът е общият
                        f[dim] = D.AXIS_TOTAL[ax]
                        f[key] = {"lvl": f"{ax}c", "anchor": "center"}
        if keep:
            f["keep"] = True
        if depth is not None:
            f["depth"] = self.depth_dim(face, f, depth, keep)
        rename(d, f, "keep" if keep else ("layer" if s is None else ("hole" if s["t"] == "hole" else "pocket")))
        self.new.append(f)
        return f

    def depth_dim(self, face: str, f: dict, depth: float, keep: bool) -> str:
        d = self.d
        T = D.total(d, f["axis"])
        same = self.depths.setdefault((face, "keep" if keep else f["t"] == "layer"), [])
        for value, dim in same:
            if abs(value - depth) <= max(SAME * T, 0.4):
                return dim
        what = "върха на издатината" if keep else ("по-ниската част" if f["t"] == "layer" else "дъното")
        dim = D.add_dim(d, "t", max(depth, 0.2), "Дълбочина" if not keep else "Върхът на издатината е по-ниско с",
                        f"Измерете колко по-ниско е {what} от най-високото място откъм {D.face_name(d, face)}",
                        "С дълбокомера на шублера.", show={"feature": f["id"]})  # fmt: skip
        same.append((depth, dim))
        return dim

    def beside(self) -> None:
        """Дълбочините - от повърхността до самия елемент, както ги показва дълбокомерът: джобът в плочата от плочата, а
        не от върха на втулката до него; издатината - колко стърчи; стъпалото - колко е дебела плочата под него."""
        d = self.d
        here = {f["id"] for f in d["features"]}
        made: dict[tuple, str] = {}

        def put(f: dict, own: float, on: str | None, how: str, name: str, ask: str, hint: str) -> None:
            key = (f["depth"], on, how)
            if key not in made:
                was = d["dims"][f["depth"]]
                made[key] = D.add_dim(d, "t", max(own, 0.2), name, ask, hint, show={"feature": f["id"]})
                d["dims"][made[key]]["optional"] = was["optional"]
            f["depth"] = made[key]
            if on:
                f["on"] = on
            if how:
                f[how] = True

        for face, (axis, side) in D.FACES.items():
            fs = [f for f in d["features"] if f.get("face") == face and f["id"] in here and f in self.new]
            T, sign = D.total(d, axis), 1 if side == "+" else -1
            near = max(SAME * T, 0.4)
            deep = {f["id"]: D.value(d, f["depth"]) if f.get("depth") else 0.0 for f in fs}  # досега: от стената
            hidden = {f["id"] for f in fs if f.get("depth") and d["dims"][f["depth"]].get("hidden")}
            polys = {f["id"]: feature_polygon(d, f) for f in fs if f["t"] != "layer"}
            layer = next((f for f in fs if f["t"] == "layer"), None)
            posts = sorted((f for f in fs if f.get("keep") and polys[f["id"]] is not None), key=lambda f: polys[f["id"]].area)

            def land(f: dict):
                """Най-малката издатина, върху която е елементът, или стъпалото."""
                p = polys[f["id"]]
                for g in posts:
                    q = polys[g["id"]]
                    if p is not None and g is not f and g["id"] not in (f.get("islands") or []) and q.area > 1.05 * p.area \
                            and overlap(p, q) > 0.8:  # fmt: skip
                        return g
                return layer

            word = {"hole": "отвора", "slot": "канала", "rect": "джоба"}
            where = "" if face == "top" else f" (откъм {D.face_name(d, face)})"
            pits = [f for f in fs if not f.get("keep") and f["t"] != "layer"]
            for f in posts:
                holder = min((g for g in fs if f["id"] in (g.get("islands") or [])), default=None,
                             key=lambda g: 1e18 if g["t"] == "layer" else polys[g["id"]].area)  # fmt: skip
                if holder is None or f["id"] in hidden or not f.get("depth"):
                    continue
                on = holder if holder is layer or holder.get("keep") else land(holder)
                up = (deep[on["id"]] if on else 0.0) - deep[f["id"]]
                if on and abs(up) <= near and holder is not on:  # издатина в джоб, наравно с повърхността около него
                    f.pop("depth")
                    f["on"] = on["id"]
                elif up > 0:
                    put(f, up, on["id"], "up", "Колко стърчи издатината",
                        f"Измерете колко стърчи издатината над повърхността до нея{where}",
                        "С дълбокомера: рамото е върху издатината, пръчката - до повърхността до нея.")  # fmt: skip
                else:
                    put(f, -up, on["id"] if on else None, "", "Върхът на издатината е по-ниско с",
                        f"Измерете колко по-ниско е върхът на издатината от повърхността около джоба{where}",
                        "С дълбокомера: рамото е върху ръба на джоба, пръчката - до издатината.")  # fmt: skip
            for f in pits:
                on = land(f)
                own = deep[f["id"]] - (deep[on["id"]] if on else 0.0)
                if on and f["id"] not in hidden and (not f.get("depth") or own > 0):
                    f["on"] = on["id"]
                if f["id"] in hidden or not f.get("depth"):
                    if f["id"] in hidden:
                        f.pop("on", None)
                    continue
                if own <= 0:
                    on, own = None, deep[f["id"]]
                p = polys[f["id"]]
                wider = p is not None and any(g is not f and g.get("depth") and polys[g["id"]] is not None
                                              and polys[g["id"]].area > 1.2 * p.area and overlap(p, polys[g["id"]]) > 0.8
                                              and deep[g["id"]] < deep[f["id"]] - near for g in pits)  # fmt: skip
                put(f, own, on["id"] if on else None, "", "Дълбочина",
                    (f"Измерете колко по-ниско е дъното на {word[f['t']]} от повърхността извън по-широкия изрез, в който "
                     f"е{where}" if wider else f"Измерете дълбочината на {word[f['t']]} от повърхността до него{where}"),
                    "С дълбокомера: рамото е върху повърхността, пръчката - до дъното.")  # fmt: skip
            if layer is not None and layer["id"] not in hidden:
                on = self.model.near(axis, sign)
                low = (on > 0) & (np.abs(on - (T - deep[layer["id"]])) < near)  # горе е стъпалото
                flat = self.model.near(axis, -sign) >= T - max(FLUSH * T, 0.4)  # а отдолу е самата стена
                if low.any() and (low & flat).sum() > 0.6 * low.sum():
                    thick, was = T - deep[layer["id"]], layer["depth"]
                    put(layer, thick, None, "thick", "Дебелина на по-ниската част",
                        f"Измерете колко е дебела по-ниската част{where}",
                        "С външните челюсти на шублера, в края на детайла.")  # fmt: skip
                    used = {i for v in d["views"].values() if v and not v.get("off") for p in v["pts"] for i in p[:2]}
                    same = [s["dim"] for i, s in d["levels"].items() if i in used and s["axis"] == axis
                            and s["from"] == ("start" if sign > 0 else "end")
                            and abs(D.value(d, s["dim"]) - thick) <= near]  # fmt: skip
                    if same:  # същото стъпало вече е ниво в очертанието отстрани: един размер
                        layer["depth"] = min(same, key=lambda i: abs(D.value(d, i) - thick))
                    for q in d["levels"].values():  # стената на очертанието, която е същото стъпало: и тя от другия край
                        if q["dim"] == was:
                            q["dim"], q["from"] = layer["depth"], "end" if q["from"] == "start" else "start"

    # Всичко.

    def run(self) -> dict:
        d, model, views = self.d, self.model, self.views
        self.check_through()
        if "top" in views:
            model.keep("z", model.raster("z", [views["top"]["outer"]]))
        for f in d["features"]:
            if f["t"] == "turn":
                model.turn(f["axis"], f["c"], f["profile"])
        for axis, polys in self.through.items():
            for p in polys:
                model.cut(axis, 1, model.raster(axis, [p.exterior.coords]), None)
        flat = sorted((n for n, m in self.maps.items() if m["axis"] == "z"), key=lambda n: n != "top")
        for name in list(flat):
            if not self.believable(self.maps[name]):  # отдолу: вече е ясно как е обърната (turned_under)
                flat.remove(name)
                self.false[name] = self.maps.pop(name)
                self.sure.discard(name)
                continue
            self.face(self.maps[name])
            if name == "top":
                if "bottom" in self.maps:
                    under = self.maps["bottom"] = self.turned_under(self.maps["bottom"])
                    under["root"] = self.trees(under)
                self.sure |= set(flat)
                self.settle()
        self.settle()
        self.missed(True)
        if "top" in self.maps:
            self.fourth(self.maps["top"])
            self.unseen(self.maps["top"])
        self.gaps, self.left = {}, {}
        kept = {}
        for view, axis in (("side", "y"), ("end", "x")):
            if view in views and not self.explained(axis, view):
                kept[axis] = len(model.steps)
                model.keep(axis, self.with_edges(axis, model.raster(axis, [views[view]["outer"]])))
        sides = [n for n, m in self.maps.items() if m["axis"] != "z"]
        for name in sides:
            self.maps[name] = self.best_turn(self.maps[name])
        for name in [n for n in sides if not self.believable(self.maps[n])]:
            sides.remove(name)
            self.false[name] = self.maps.pop(name)
        for name in sides:
            self.where = name
            if name != sides[0]:  # отворите от предишните стени вече са във формата: по тях личи кое е горе
                self.maps[name] = self.best_turn(self.maps[name])
            self.face(self.maps[name])
            self.fourth(self.maps[name])
            self.windows(self.maps[name])
            self.sure.add(name)
            self.unseen(self.maps[name])
        self.missed(False)
        self.even()
        self.nested()
        self.blind()
        mirror.missing(self)
        self.floors()
        self.exact()
        self.bottoms()
        if self.plumb():
            self.exact()
            self.bottoms()
        if mirror.equal(self):
            self.exact()
            self.bottoms()
        self.skirts()
        for view, axis in (("side", "y"), ("end", "x")):
            if axis in kept:  # самото очертание е рязало: излишно е само ако и без него формата е същата
                model.replay(kept[axis])
            if view not in views:
                continue
            cs = None if self.explained(axis, view) else self.leftover(axis, view)
            if cs is None:
                a, b = D.VIEW_AXES[view]
                d["views"][view] = {"pts": D.box(a, b)}
                continue
            self.drawn(view, cs, views[view]["U"], views[view]["V"])
            if axis in kept:
                model.steps[kept[axis]] = ("keep", (axis, model.raster(axis, [trace.ring(cs)])))
                model.replay(None)
        self.plain_top()
        if self.lined(kept):
            self.exact()
            self.bottoms()
        if mirror.equal(self):  # стъпалата вече са на височината си: близнак на ниска стена досега изглеждаше изместен
            self.exact()
            self.bottoms()
        for name in flat:
            self.sunken(self.maps[name])
            self.spare(self.maps[name])
        self.walled_in()
        self.idle(set(kept.values()))
        self.adrift()
        self.complete()
        self.beside()
        share(d, self.new)
        grouped(d)
        self.sound()
        D.unused_cleanup(d)
        self.doubts()
        return d

    def doubts(self) -> None:
        """Дълбочините, които снимките не показват: питат се с главните мерки и до въпроса пише защо. Най-големите няколко."""
        d, left = self.d, UNSURE_MOST
        fs = [f for f in d["features"] if f["id"] in self.unsure and f.get("depth")]
        for f in sorted(fs, key=lambda f: -self.unsure[f["id"]][1]):
            dim = d["dims"][f["depth"]]
            if dim.get("unsure") or dim.get("hidden") or dim.get("noask"):
                continue  # еднаквите отвори имат общ размер
            if left == 0:
                break
            left -= 1
            dim["unsure"] = True
            dim["hint"] = f"{UNSURE[self.unsure[f['id']][0]]} {dim['hint']}".strip()

    def believable(self, m: dict) -> bool:
        """Дали картата не противоречи на кръглото тяло около нейната ос: мрежата понякога вижда стърчащата дръжка като
        дупка и слага ръба около нея на върха, а според очертанията там няма нищо."""
        if not any(f["t"] == "turn" and f["axis"] == m["axis"] for f in self.d["features"]):
            return True
        near = resized(self.model.near(m["axis"], m["sign"]), m["Z"].shape)
        on = m["M"] & (near > 0)
        over = float(np.mean(np.nan_to_num(m["Z"])[on] > near[on] + INSIDE_OUT[0] * m["T"])) if on.any() else 0.0
        if over > INSIDE_OUT[1]:
            log.info("картата %s противоречи на очертанията (%.2f)", m.get("name"), over)
        return over <= INSIDE_OUT[1]

    def sound(self) -> None:
        """Общ размер, уточнен след очертанието, може да го пресече само в себе си. Тогава само то става по ъглите си от
        снимката, без размери: заради него не бива да се губят всички джобове и издатини."""
        from . import assemble as AS

        d = self.d
        for view in list(d["views"]):
            if d["views"][view] is None or not D.view_problem(d, view):
                continue
            a, b = D.VIEW_AXES[view]
            cs, U, V = self.corners.get(view) or ([], 0.0, 0.0)
            for share in (1.0, 0.0) if cs else ():  # със заоблените ъгли, а ако и те пречат - без тях
                d["views"][view] = AS.fine_levels(d, [(*c[:2], share * c[2], c[3]) for c in cs], a, b, U, V, view, [], (), 0)
                if not D.view_problem(d, view):
                    break
            else:
                d["views"][view] = {"pts": D.box(a, b)}

    def skirts(self) -> None:
        """Тялото под устната на кутия (и капакът над нея) е прибрано от всички страни. Двете очертания отстрани го правят
        правоъгълно с остри ъгли, а то е заоблено като самата кутия: това е стъпало около заоблен правоъгълник."""
        d, model, spec = self.d, self.model, self.d["views"].get("top")
        if not spec or spec.get("curve") or spec.get("round") or len(spec["pts"]) != 4 or not all(p[2] for p in spec["pts"]) \
                or not {"side", "end"} <= set(self.views):  # fmt: skip
            return
        most, T, h = float(np.median([D.value(d, p[2]) for p in spec["pts"]])), model.size["z"], model.h
        for face, sign in (("bottom", -1), ("top", 1)):
            m = next((m for m in self.maps.values() if m["face"] == face), None)
            if m is None or most < SKIRT[0] * max(m["U"], m["V"]):
                continue
            occ = model.occ if sign < 0 else model.occ[..., ::-1]
            deep = 0
            while deep < occ.shape[2]:  # докъде е прибрано
                on = [occ[..., deep].any(1 - i) for i in (0, 1)]
                if on[0].any() and any(min(np.argmax(q), np.argmax(q[::-1])) < 2 for q in on):
                    break
                deep += 1
            depth = deep * T / occ.shape[2]
            if not SKIRT[1] * T < depth < 0.9 * T:
                continue
            z = (0.15 * depth, 0.85 * depth) if sign < 0 else (T - 0.85 * depth, T - 0.15 * depth)
            b = np.zeros(4)
            for i, view in enumerate(("side", "end")):
                v = self.views[view]
                part = Polygon(v["outer"]).buffer(0).intersection(shp_box(-1, z[0], v["U"] + 1, z[1]))
                b[i], b[i + 2] = (part.bounds[0], part.bounds[2]) if not part.is_empty else (0, 0)
            size, less = b[2:] - b[:2], min(b[0], b[1], m["U"] - b[2], m["V"] - b[3])
            if less < 0.5 * h or size.min() < 0.3 * max(m["U"], m["V"]):
                continue
            r = self.bend(m, b, T, max(most - less, 0.0))
            if r < SKIRT[0] * max(m["U"], m["V"]):
                continue
            layer = next((f for f in self.new if f["t"] == "layer" and f["face"] == face), None)
            if layer is None:
                s = {"t": "rect", "u": (b[0] + b[2]) / 2, "v": (b[1] + b[3]) / 2, "w": size[0], "h": size[1], "r": r, "touch": [], "score": 1.0}
                layer, f = self.add(m, None, depth), self.add(m, s, None, keep=True)
                layer["islands"] = [f["id"]]
                self.hosts.append(f)
            else:
                by = {f["id"]: f for f in self.new}
                f = next((by[i] for i in layer.get("islands") or [] if i in by and by[i]["t"] == "rect" and not by[i].get("tilt")
                          and iou(feature_polygon(d, by[i]), shp_box(*b)) > 0.9), None)  # fmt: skip
                if f is None or f.get("shape") or f.get("r"):
                    continue
                f["r"] = D.add_dim(d, "r", r, "Радиус в ъглите", "Радиус в ъглите на издатината", "Ако не можете да го измерите, оставете оценката.",
                                   "radius", optional=True, show={"feature": f["id"]})  # fmt: skip
                if f.get("over") and f["w"] not in D.OVERALL and f["h"] not in D.OVERALL:  # от всички страни е навътре
                    f.pop("over")
                    self.sized(f, b, {})
                self.hosts.append(f)
            steps = [k for k, who in enumerate(model.whose) if who == layer["id"]]
            mask = model.raster("z", [polygon_of({"t": "rect", "u": (b[0] + b[2]) / 2, "v": (b[1] + b[3]) / 2, "w": size[0], "h": size[1], "r": r}).exterior.coords])
            if steps:
                what, a = model.steps[steps[0]]
                model.steps[steps[0]] = (what, (*a[:2], a[2] | ~mask, *a[3:]))
                model.rebuilt(model.without)
            else:
                model.cut("z", sign, ~mask, depth, layer)

    def bend(self, m: dict, b: np.ndarray, high: float, usual: float) -> float:
        """Радиусът в ъглите на правоъгълника b на височина high според снимката m: по самото очертание, ако то е неговият
        край, иначе по ръба, който личи вътре. usual: колкото е, ако е успореден на външния."""
        from . import rounds as RO

        box, out = shp_box(*b), P.largest(at_height(m, m["shot"]["outer"], high))
        half = 0.4999 * float(min(b[2:] - b[:2]))
        if iou(box, out) > 0.95:
            x0, y0, x1, y1 = out.bounds
            r = math.sqrt(max((x1 - x0) * (y1 - y0) - out.area, 0.0) / (4 - math.pi))
            return min(r, half) if abs(r - usual) < 0.7 * max(usual, 1e-6) else usual
        e = self.photo(m)
        if e is None or usual <= 0:
            return usual
        tries = [q for q in (0.0, 0.5 * usual, 0.75 * usual, usual, 1.25 * usual, 1.5 * usual) if q <= half]
        seen = [RO.shows(e, to_photo(m, np.asarray(rounded(*b, q).exterior.coords)[:-1], high), 1.5) for q in tries]
        share = [float(on.mean()) if len(on) >= 24 else 0.0 for on in seen]
        k = int(np.argmax(share))
        return tries[k] if share[k] > max(share[tries.index(usual)] + 0.03, 0.5) else usual

    def spare(self, m: dict) -> None:
        """Очертанието отстрани се изтегля по цялата дължина и няколко клеми до тялото стават една греда. Където отгоре или
        отдолу се вижда, че между тях няма нищо, материалът се маха; никога не се добавя."""
        for node in [n for n in walk(m["root"]) if not n["flat"]] if m.get("root") else ():  # неравна заради клемите по нея
            on = node["base"] & m["M"]
            if not on.any():
                continue
            mid, tol = float(np.median(m["Z"][on])), max(STEP * m["T"], STEP_MM)
            low = on & (np.abs(m["Z"] - mid) < tol)
            if low.sum() < LIES * on.sum():
                continue
            near = resized(self.model.near(m["axis"], m["sign"]), m["Z"].shape)
            parts, n = ndimage.label(ndimage.binary_opening(low & (near > mid + 2 * tol), iterations=3))
            for i in range(1, n + 1):
                C = parts == i
                if C.sum() < 4 * least_cells(m) or np.median(near[C]) - mid < LIES_DEEP * m["T"]:
                    continue
                wide = 2 * float(ndimage.distance_transform_edt(np.pad(C, 1)).max())
                if C.sum() > LIES_STRIP[0] * wide**2 and wide * max(m["step"]) < LIES_STRIP[1] * max(m["U"], m["V"]):
                    continue
                for s in self.shapes(m, {"mask": C, "base": C, "level": mid, "flat": True, "kids": [], "seen": True}):
                    f = self.add(m, s, m["T"] - mid)
                    self.model.cut(m["axis"], m["sign"], self.model.raster(m["axis"], [polygon_of(s).exterior.coords]), m["T"] - mid, f)

    def sunken(self, m: dict) -> None:
        """Широк отвор с нещо вътре (контактите на фасунга): картата вижда само парче от него и дъното ѝ излиза много по-плитко.
        Парчето става целият кръг, а където дъното не личи на снимката, дълбочината е предположение и се пита за нея."""
        from . import rounds as RO

        d, model, axis, sign, T = self.d, self.model, m["axis"], m["sign"], m["T"]
        size, e = max(m["U"], m["V"]), self.photo(m)
        seen = self.known | {dim for dim, _, now in self.told if now is not None}
        pits = [(f, q) for f in self.new if f.get("face") == m["face"] and f["t"] in ("hole", "rect", "slot") and f.get("depth")
                and not any(f.get(k) for k in ("keep", "over")) for q in [feature_polygon(d, f)] if q is not None]  # fmt: skip
        posts = [(D.value(d, f["depth"]) if f.get("depth") else 0.0, q) for f in self.new if f.get("face") == m["face"] and f.get("keep")
                 for q in [feature_polygon(d, f)] if q is not None]  # fmt: skip
        for f, q in list(pits):  # кръгът на снимката е ръбът на самата издатина: "отворът" би изрязал точно нея
            if f["t"] == "hole" and not f.get("islands") and any(SUNK_RIM * q.area < p.area <= q.area and overlap(p, q) > 0.9 and high < D.value(d, f["depth"]) for high, p in posts):
                model.without |= {i for i, who in enumerate(model.whose) if who == f["id"]}
                self.new.remove(f)
                d["features"].remove(f)
                pits.remove((f, q))
        for f, q in pits:
            if f["t"] == "rect" and f.get("shape") and not f.get("islands"):
                hull = q.convex_hull
                disc = hull.centroid.buffer(math.sqrt(hull.area / math.pi), 64)
                piece = iou(hull, disc) >= SUNK_ROUND[0] and q.area < SUNK_ROUND[1] * hull.area
                around = minimum_bounding_circle(hull)
                if not piece and q.area < SUNK_RING[0] * hull.area and hull.area > SUNK_RING[1] * around.area:
                    piece, disc = True, around
                if any(SUNK_POST * disc.area < p.area <= disc.area and overlap(p, disc) > 0.8 for _, p in posts):
                    continue  # канал около издатина (гърлото на фасунга): тя остава
                if piece and 2 * math.sqrt(hull.area / math.pi) >= SUNK * size:
                    s = round_shape(disc)
                    self.where = "z"
                    self.centre({}, s)
                    g = self.add(m, s, D.value(d, f["depth"]))
                    g["depth"] = f["depth"]
                    model.without |= {i for i, who in enumerate(model.whose) if who == f["id"]}
                    self.new.remove(f)
                    d["features"].remove(f)
                    model.cut(axis, sign, model.raster(axis, [polygon_of(s).exterior.coords]), D.value(d, f["depth"]), g)
                    f, q = g, polygon_of(s)
            deep = D.value(d, f["depth"])
            if f["depth"] in seen or d["dims"][f["depth"]].get("hidden") or 2 * math.sqrt(q.area / math.pi) < SUNK * size:
                continue
            if any(g is not f and p.area > 0.25 * q.area and overlap(p, q) > 0.8 and D.value(d, g["depth"]) > deep for g, p in pits if g in self.new):
                continue  # дъното е на отвора в него
            around = depth_at(m, q)[1]
            dark = e is not None and around > 0 and RO.within(e, to_photo(m, np.asarray(q.exterior.coords)[:-1], around))["part"] <= SUNK_PART
            if not dark and not f.get("islands"):
                continue
            mask = model.raster(axis, [q.exterior.coords])
            ring = model.raster(axis, [q.buffer(0.06 * size).exterior.coords]) & ~model.raster(axis, [q.buffer(0.01 * size).exterior.coords])
            beside = model.near(axis, sign)[ring]
            low = T - float(np.median(beside[beside > 0])) if (beside > 0).any() else 0.0
            if low > deep + max(SAME * T, 0.4):
                continue  # около него е по-ниско: дъно на издатина, а не отвор
            self.unsure[f["id"]] = ("inside" if f.get("islands") else "dark", q.area)
            if f.get("islands"):
                continue
            rim = max((D.value(d, g["depth"]) for g, p in pits if g in self.new and g is not f and p.area > q.area and overlap(p, q) > 0.8
                       and D.value(d, g["depth"]) < deep), default=low if low < deep else 0.0)  # fmt: skip
            under = model.near(axis, -sign)[mask]
            left = float(np.median(under[under > 0])) if (under > 0).any() else 0.0
            guess = max(deep, min(rim + SUNK_DEEP[0] * (deep - rim), rim + SUNK_DEEP[1] * 2 * math.sqrt(q.area / math.pi)))
            now = min(guess, left - max(SUNK_LEFT[0] * T, SUNK_LEFT[1]))
            if now <= max(rim, 0.0) or abs(now - deep) < 0.01:
                continue
            f["depth"] = D.add_dim(d, "t", deep, **{k: d["dims"][f["depth"]][k] for k in ("name", "ask", "hint")}, show={"feature": f["id"]})
            self.deeper(f["depth"], axis, "+" if sign > 0 else "-", deep, now)
        model.rebuilt(model.without)

    def walled_in(self) -> None:
        """Отворите в заобленото тяло под устната остават в него: ръбът на тялото до тях личи силно и стената им лесно отива
        на него. Първо по-малък радиус в ъгъла, ако пречи той; после по-къс джоб."""
        d, moved, done = self.d, False, {}
        for host in [f for f in self.hosts if f in self.new and f.get("r")]:
            poly = feature_polygon(d, host)
            b, gap = np.array(poly.bounds), WALL_LEFT * max(self.model.size["x"], self.model.size["y"])
            into = shp_box(*b)
            pits = [(f, q) for f in self.new if f["axis"] == "z" and f["t"] in ("hole", "rect", "slot") and not f.get("keep") and not f.get("over")
                    and not f.get("shape") for q in [feature_polygon(d, f)] if q is not None and q.intersection(into).area > 0.8 * q.area]  # fmt: skip
            free = [(q, min(gap, 0.9 * q.distance(into.exterior))) for _, q in pits if into.contains(q)]  # до страната може да е и по-тънко
            r = high = D.value(d, host["r"])
            while r > 0.05 * high and not all(rounded(*b, r).buffer(-g).contains(q) for q, g in free):
                r -= 0.05 * high
            if r < high:
                d["dims"][host["r"]]["v"] = d["dims"][host["r"]]["est"] = round(max(r, 0.1), 2)
                moved = True
            for f, q in pits:
                c = np.array(q.bounds)
                to = np.r_[np.maximum(c[:2], b[:2] + gap), np.minimum(c[2:], b[2:] - gap)]
                if f["t"] == "rect" and np.abs(to - c).max() > 1e-6 and (to[2:] - to[:2]).min() > 0.5 * (c[2:] - c[:2]).min():
                    self.sized(f, to, done)
                    moved = True
        if moved:
            self.redraw()

    def idle(self, views: set[int]) -> None:
        """Елемент, без който формата е същата (джоб там, където другите вече са махнали материала), само пита излишно.
        views: стъпките на очертанията отстрани; те повтарят каналите до края и не ги правят излишни."""
        model, d = self.model, self.d
        kept = set(model.without)
        model.rebuilt(kept | views)
        inside = {i for f in d["features"] for i in f.get("islands", [])}
        for f in [f for f in self.new if f["t"] != "layer" and not f.get("keep") and not f.get("islands") and f["id"] not in inside]:
            steps = {i for i, who in enumerate(model.whose) if who == f["id"]} - model.without
            if not steps:
                continue
            was, without = model.occ.copy(), set(model.without)
            model.rebuilt(without | steps)
            if (model.occ ^ was).sum() * model.h**3 < IDLE * max(model.size.values()) ** 2 * model.h:
                self.new.remove(f)
                d["features"].remove(f)
                kept |= steps
            else:
                model.rebuilt(without)
        model.rebuilt(kept)

    def adrift(self) -> None:
        """Малък отвор отстрани, който е наполовина във въздуха: на ръба на плоча, над който се вижда нещо далечно. Около
        истинския стената е на една дълбочина."""
        model = self.model
        for f in [f for f in self.new if f["t"] == "hole" and f["axis"] != "z" and not f.get("keep") and f.get("face") in D.FACES]:
            poly = feature_polygon(self.d, f)
            own = {k for k, who in enumerate(model.whose) if who == f["id"]} - model.without
            if poly is None or not own:
                continue
            kept, sign = set(model.without), 1 if D.FACES[f["face"]][1] == "+" else -1
            model.rebuilt(kept | own)
            near = model.near(f["axis"], sign)
            around = model.raster(f["axis"], [poly.buffer(max(2 * model.h, 0.25 * math.sqrt(poly.area))).exterior.coords])
            z = near[around]
            if len(z) and np.mean(np.abs(z - z.max()) < ADRIFT[0] * model.size[f["axis"]]) < ADRIFT[1]:
                self.new.remove(f)  # формата вече е без него
                self.d["features"].remove(f)
            else:
                model.rebuilt(kept)

    def complete(self) -> None:
        """Група еднакви отвори, повечето със зенкер: и останалите го имат (на един от шест мрежата го пропусна)."""
        d = self.d
        holes = [f for f in self.new if f["t"] == "hole" and not f.get("keep") and f["axis"] == "z"]
        at = lambda f: (f["u"]["lvl"], f["v"]["lvl"])  # noqa: E731
        through = [f for f in holes if not f.get("depth")]
        sunk = {at(f): f for f in holes if f.get("depth")}
        for face in ("top", "bottom"):
            pairs = [(f, sunk[at(f)]) for f in through if at(f) in sunk and sunk[at(f)]["face"] == face]
            if len(pairs) < 2:
                continue
            size = float(np.median([D.value(d, f["d"]) for f, _ in pairs]))
            wide = float(np.median([D.value(d, g["d"]) for _, g in pairs]))
            alone = [f for f in through if at(f) not in sunk and abs(D.value(d, f["d"]) - size) < 0.25 * size]
            if len(alone) > 0.7 * len(pairs):
                continue
            like = min((g for _, g in pairs), key=lambda g: abs(D.value(d, g["d"]) - wide))
            twin = min((f for f, _ in pairs), key=lambda f: abs(D.value(d, f["d"]) - size))
            for f in alone:
                f["d"] = twin["d"]
                g = dict(like, id=D.new_feature_id(d, "hole"), u=dict(f["u"]), v=dict(f["v"]))
                d["features"].append(g)
                self.new.append(g)

    def fourth(self, m: dict) -> None:
        """Три еднакви отвора в ъглите на правоъгълник: и четвъртият е там, ако картата показва вдлъбване (сам е твърде
        малък, за да се познае)."""
        axis, d = m["axis"], self.d
        holes = [f for f in self.new if f["t"] == "hole" and f["axis"] == axis and not f.get("keep")
                 and (f["face"] == m["face"] or not f.get("depth"))]  # fmt: skip
        spots = [(f, D.feature_place(d, f), D.value(d, f["d"])) for f in holes]
        near = lambda p, q, r: math.hypot(p["u"] - q[0], p["v"] - q[1]) < max(0.3 * r, 0.02 * max(m["U"], m["V"]))  # noqa: E731
        for (fa, a, ra), (fb, b, rb), (fc, c, rc) in itertools.permutations(spots, 3):
            if max(ra, rb, rc) > 1.2 * min(ra, rb, rc) or max(ra, rb, rc) > 0.15 * max(m["U"], m["V"]):
                continue
            tol = 0.02 * max(m["U"], m["V"])
            if abs(a["v"] - b["v"]) > tol or abs(a["u"] - c["u"]) > tol or min(abs(a["u"] - b["u"]), abs(a["v"] - c["v"])) < 1.5 * ra:
                continue  # a е ъгълът: b е на същата височина, c - над или под него
            at = (b["u"], c["v"])
            if any(near(p, at, r) for _, p, r in spots):
                continue
            disc = Point(at).buffer(ra / 2, 24)
            inside, around = depth_at(m, disc)
            if around <= 0 or inside > around - 0.01 * m["T"]:
                continue
            f = dict(fa, id=D.new_feature_id(d, "hole"), u=dict(fb["u"]), v=dict(fc["v"]))
            d["features"].append(f)
            self.new.append(f)
            deep = D.value(d, f["depth"]) if f.get("depth") else None
            self.model.cut(axis, m["sign"], self.model.raster(axis, [disc.exterior.coords]), deep, f)
            if deep is None:
                self.through[axis].append(disc)
            return

    def window(self, m: dict, s: dict, mask: np.ndarray, wall: tuple[float, float]) -> None:
        """Отвор през стената до празното зад нея. Дълбочина не се пита (дъно няма): до средата на празното, за да е
        отвор и ако стената се окаже по-дебела."""
        depth = wall[0] + min(0.5 * wall[1], max(wall[0], 2.0))
        f = self.add(m, s, None)
        f["depth"] = D.add_dim(self.d, "t", depth, "Отвор през стената", "Отворът минава през цялата стена", "",
                               show={"feature": f["id"]})  # fmt: skip
        self.d["dims"][f["depth"]] |= {"hidden": True, "optional": True}
        self.model.cut(m["axis"], m["sign"], mask, depth, f)

    def windows(self, m: dict) -> None:
        """Прозорец в стената на кутия: през него мрежата вижда съвсем малко по-далеч (стъпало от 1-2%), но с рязък
        ръб, а зад стената формата е празна."""
        root = m.get("root")
        if root is None or not root["flat"] or m["axis"] == "z":
            return
        T, axis, sign = m["T"], m["axis"], m["sign"]
        Z = np.where(m["M"], m["Z"], np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # празен ред по края
            rows = np.nanmedian(Z, 0)[None] + np.nanmedian(Z, 1)[:, None] - np.nanmedian(Z)
        low = root["base"] & (np.nan_to_num(rows - Z) > WINDOW * T)
        low = ndimage.binary_opening(low, iterations=2)
        parts, n = ndimage.label(low)
        rim = ~ndimage.binary_erosion(m["M"], iterations=6, border_value=0)
        for i in range(1, n + 1):
            C = ndimage.binary_fill_holes(parts == i)
            if C.sum() < 2 * least_cells(m) or (C & rim).any():
                continue
            poly = outline_of(C, m)
            if poly is None:
                continue
            ring = self.ring(m, poly)
            s = primitive(poly, m["U"], m["V"], None, max(m["step"])) if ring is None else round_shape(ring)
            if ring is None:
                s = self.square(m, {}, poly, s, shrunk=True) or s
            if s.get("free") or self.invented(m, polygon_of(s)) or any(overlap(polygon_of(s), t) > 0.1 for t in self.through[axis]):
                continue
            mask = self.model.raster(axis, [polygon_of(s).exterior.coords])
            wall = self.model.wall(axis, sign, mask)
            if wall is None or wall[0] > 0.25 * T:
                continue
            self.window(m, s, mask, wall)

    def with_edges(self, axis: str, mask: np.ndarray) -> np.ndarray:
        """Очертанието отстрани с тънките ивици по края, които то би отрязало, а отгоре там се вижда материал точно до
        тази височина: по-далечната част (ребро зад стена) на снимката отстрани изглежда по-тясна. Под нещо по-високо
        (устната на кутия) отгоре не се вижда дали има материал: там вярно е очертанието."""
        top = self.maps.get("top")
        if top is None or axis == "z":
            return mask
        n, high = mask.shape
        heights = resized(np.where(top["M"], top["Z"], 0), (self.model.n["x"], self.model.n["y"]))
        heights = heights if axis == "y" else heights.T  # [мястото по общата ос, навътре]
        parts, k = ndimage.label(self.model.shadow(axis) & ~mask)
        out = mask.copy()
        for i, box in enumerate(ndimage.find_objects(parts), start=1):
            a, z = box
            if a.stop - a.start > EDGE_STRIP * n or (a.start > 0 and a.stop < n):
                continue
            seen = np.percentile(heights[a], 98, axis=1) / top["T"] * high  # най-високото отгоре на всяко място
            if abs(np.median(seen) - z.stop) <= 0.06 * high:
                out |= parts == i
        return out

    def explained(self, axis: str, view: str) -> bool:
        """Очертанието отстрани вече следва от другите: разликата е само по ръба. Свободната крива е по-неточна от
        нивата, а и почти слепените ѝ повърхности провалят строенето: там разликата може да е двойна."""
        slack = 2.0 if self.d["views"].get(view, {}).get("curve") else 1.0
        # Очертанието само маха: сянката, влязла в него между ребрата, не е причина да остане. На всяка от двете
        # срещуположни снимки по-далечното е по-малко (издатина зад по-висока): брои се това, което го няма на никоя.
        # Това, което и двете снимки, както са, покриват, също го има: тънък изрез само в поправените с височините
        # очертания е от грешна височина (крачета под плоска плоча), а истинската устна личи и на снимките.
        # Мрежата е по-ситна от кубчетата: устна от 2 мм на детайл от 110 мм е три кубчета и ту се виждаше, ту не.
        fine = lambda a: np.repeat(np.repeat(a, FINE, 0), FINE, 1)  # noqa: E731
        diff = fine(self.model.shadow(axis))
        for outer in (self.views[view]["outer"], *self.views[view].get("seen", [])):
            rough = self.model.raster(axis, [outer])
            diff = diff & ~self.model.raster(axis, [outer], FINE) & ~fine(self.with_edges(axis, rough) & ~rough)
        raw = [self.model.raster(axis, [q], FINE) for q in self.views[view].get("raw", [])]
        if raw:
            diff = diff & ~np.logical_and.reduce(raw)
        self.left[axis] = diff
        gap = self.thick(diff)
        self.gaps[axis] = round(gap, 2)
        return gap <= slack * self.thin()

    def sights(self, axis: str) -> list:
        """Снимките по оста с камери, наместени по формата досега (proof.py)."""
        out = []
        for name, m in self.maps.items():
            if m["axis"] != axis:
                continue
            if self.eyes.get(name, (None,))[0] is not m:
                self.eyes[name] = (m, proof.Sight(m))
            s = self.eyes[name][1]
            s.fit(self.model.occ)
            out.append(s)
        return out

    def floors(self) -> None:
        """Стъпало или издатина, чийто край личи в силуета на друга снимка, е високо колкото там: силуетът е точен до
        десети от милиметъра, а дълбочината от мрежата - до милиметър."""
        d, model = self.d, self.model
        for first in (True, False):
            own: dict[str, list] = {}  # размерът -> елементите с него, които стигат до края на детайла или стърчат
            for f in self.new:
                if f.get("depth") and not d["dims"][f["depth"]].get("hidden") and (f["t"] == "layer" or f.get("keep") or f.get("over")):
                    own.setdefault(f["depth"], []).append(f)
            dims = {i: D.FACES[fs[0]["face"]] for i, fs in own.items()}
            if first:
                self.ledges(dims)
                own = {i: [f for f in fs if f in self.new] for i, fs in own.items()}
            found: dict[str, list] = {i: [] for i in dims}  # [(къде е дъното според една стена на една снимка, дължината ѝ)]
            for along in "xyz":
                shape, plane = model.shadow(along), D.plane_axes(along)
                size = [model.size[a] for a in plane]
                lines, who = [], []
                for i, (axis, side) in dims.items():
                    if axis == along:
                        continue
                    n, sign = model.n[axis], 1 if side == "+" else -1
                    k = int(round(D.value(d, i) / model.size[axis] * n))
                    k = n - k if sign > 0 else k
                    near = max(1, round(FLOOR_NEAR * MODEL_CELLS))
                    for at in range(max(k - near, 1), min(k + near, n - 1) + 1):  # очертанието може да е срязало и до него
                        here = [w for w in sides(shape, plane.index(axis), at, sign, size, 0.02) if self.ends_at(own[i], w, axis, along)]
                        lines += [(*w, False) for w in here]
                        who += [(i, model.size[axis] - at / n * model.size[axis] if sign > 0 else at / n * model.size[axis])] * len(here)
                if not lines:
                    continue
                rim = [(*w, True) for i in (0, 1) for w in sides(shape, i, 0, -1, size) + sides(shape, i, shape.shape[i], 1, size)]
                for s in self.sights(along):
                    for (i, deep), w, go in zip(who, lines, s.walls(model.occ, shape, lines + rim)):
                        if not np.isnan(go):
                            found[i].append((deep - go, float(np.hypot(*(w[1] - w[0])))))
            moved = {}
            for i, (axis, _) in dims.items():
                if sum(w for _, w in found[i]) < FLOOR_SEEN * max(model.size.values()):
                    continue
                at, long = np.array(sorted(found[i])).T
                now = float(np.interp(0.5 * long.sum(), np.cumsum(long) - 0.5 * long, at))  # средното по дължина
                if 0.3 < now < model.size[axis] - 0.3:
                    moved[i] = (D.value(d, i), now)
            for face in set(dims.values()):  # нивата на една стена не си сменят реда
                on = sorted((i for i in dims if dims[i] == face), key=lambda i: D.value(d, i))
                now = [moved.get(i, (0, D.value(d, i)))[1] for i in on]
                if any(b <= a for a, b in zip(now, now[1:])):
                    moved = {i: q for i, q in moved.items() if i not in on}
            for i, (was, now) in moved.items():
                self.deeper(i, *dims[i], was, now)
            self.known |= set(moved)
            if all(abs(a - b) < model.h for a, b in moved.values()):
                break
            model.rebuilt(model.without)

    def strips(self, axis: str, side: str, floor: float) -> list[float]:
        """Докъде по axis (мм) стига материалът на снимките отстрани там, където силуетът на формата свършва на floor: по
        едно число от всяка снимка за всяка такава ивица."""
        model, out = self.model, []
        full, even = model.size[axis], LEDGE_EVEN * max(model.size.values())
        for along in "xyz":
            if along == axis:
                continue
            k = D.plane_axes(along).index(axis)

            def tops(on: np.ndarray, k: int = k) -> np.ndarray:  # докъде стига материалът на всяко място, мм
                on = on.T if k == 0 else on
                on = on if side == "+" else on[:, ::-1]
                return np.where(on.any(1), 1 - np.argmax(on[:, ::-1], 1) / on.shape[1], np.nan) * full

            here = np.abs(tops(model.shadow(along)) - floor) < 1.5 * model.h
            ends = np.flatnonzero(np.diff(np.r_[False, here, False].astype(int))) * FINE
            runs = [(a, b) for a, b in zip(ends[::2], ends[1::2]) if b - a >= LEDGE_CELLS * FINE]
            for s in self.sights(along) if runs else []:
                high = tops(model.raster(along, [s.flat(model.occ)], FINE))
                for a, b in runs:
                    q = high[a + (b - a) // 4 : b - (b - a) // 4]
                    if not np.isnan(q).any() and np.ptp(np.percentile(q, [20, 80])) < even:
                        out.append(float(np.median(q)))
        return out

    def ledges(self, dims: dict[str, tuple[str, str]]) -> None:
        """Тесен ръб около нещо по-високо (фланец под капак): в картата височината му е размазана с тази на масата и може
        да е съвсем друга, но очертанията отстрани показват докъде стига. Дъно с няколко ивици е на най-ниската от тях.
        А изрез от край до край, над който на снимките отстрани има материал до горе, го няма: картата е наклонена."""
        d, model = self.d, self.model
        big = max(model.size.values())
        for f in [f for f in self.new if f["t"] == "rect" and f.get("over") and f.get("depth") and not f.get("keep")]:
            if not f.get("islands") and self.denied(f):
                self.dropped(f)
        steps = {f["depth"] for f in self.new if f["t"] == "layer" and f.get("depth")}  # върхът на издатина не е дъно
        for i, (axis, side) in ((i, way) for i, way in dims.items() if i in steps):
            full = model.size[axis]
            floor = full - D.value(d, i)
            seen = self.strips(axis, side, floor)
            low = [q for q in seen if q < min(seen) + LEDGE_EVEN * big]
            now = full - float(np.median(low)) if len(low) > 1 else None
            if now is not None and 0.02 * big < now < full - 0.3 and abs(now - (full - floor)) > FLOOR_NEAR * big:
                self.deeper(i, axis, side, full - floor, now)
                model.rebuilt(model.without)

    def denied(self, f: dict) -> bool:
        """През този изрез на снимките отстрани би се виждало, а там има материал. Тесен канал встрани от средата на
        снимката не се вижда през него и нищо не казва."""
        model = self.model
        kept, own = set(model.without), {i for i, who in enumerate(model.whose) if who == f["id"]}
        sights = [s for along in "xyz" if along != f["axis"] for s in self.sights(along)]
        open_ = model.occ.copy()
        model.rebuilt(kept | own)
        shut = model.occ.copy()
        model.rebuilt(kept)
        full = []
        for s in sights:
            gap = ndimage.binary_opening(s.made(shut)[0] & ~s.made(open_)[0], iterations=2)
            i = "xyz".index(s.axis)
            whole = (shut.any(i) & ~open_.any(i)).sum() * model.h**2  # целият отвор, мм2
            if gap.any() and gap.sum() * (s.big / proof.CELLS) ** 2 >= SEEN_GAP * whole:
                full.append(float((gap & s.seen()).sum() / gap.sum()))
        return bool(full) and float(np.median(full)) > 1 - NO_CUT

    def dropped(self, f: dict) -> None:
        """Без този елемент: в описанието и във формата."""
        self.new.remove(f)
        self.d["features"].remove(f)
        self.model.rebuilt(self.model.without | {i for i, who in enumerate(self.model.whose) if who == f["id"]})

    def deeper(self, dim: str, axis: str, side: str, was: float, now: float) -> None:
        """Друга дълбочина: в описанието и в стъпките на формата (без да я прави наново)."""
        model = self.model
        near = max(SAME * model.size[axis], 0.4)
        own = {f["id"] for f in self.new if f.get("depth") == dim}
        for k, (what, a) in enumerate(model.steps):
            if what != "cut" or a[3] is None or a[0] != axis or (a[1] > 0) != (side == "+"):
                continue
            if model.whose[k] in own if model.whose[k] else abs(a[3] - was) <= near:
                model.steps[k] = (what, (*a[:3], now))
        self.d["dims"][dim]["v"] = self.d["dims"][dim]["est"] = round(now, 2)

    def on_photo(self, face: str) -> tuple | None:
        """(картата, снимката, камерата ѝ, височините според формата) за стената."""
        m = next((m for m in self.maps.values() if m["face"] == face), None)
        e = None if m is None else self.photo(m)
        if e is None:
            return None
        sight = next(s for s in self.sights(m["axis"]) if s.name == m["name"])
        return m, e, sight, self.model.near(m["axis"], m["sign"])

    def exact(self) -> None:
        """Размерите и местата на джобовете, отворите и издатините - по самия им ръб на снимката: по картата са с
        точност до кубче, а ръбът се вижда до част от пиксела."""
        d, done = self.d, {}
        fs = [f for f in self.new if f["t"] in ("hole", "rect", "slot") and f.get("face") in D.FACES and not f.get("polar")]
        seen = {face: self.on_photo(face) for face in {f["face"] for f in fs}}
        for f in sorted(fs, key=lambda f: bool(f.get("depth"))):  # на една ос: мястото е по ръба на външния, той е последен
            on, poly = seen[f["face"]], feature_polygon(d, f)
            if on is None or poly is None:
                continue
            m, e, sight, near = on
            now, share = WA.on_rim(e, sight, poly, near, (m["U"], m["V"]), bool(f.get("keep")), f["t"] == "hole")
            a, b = np.array(poly.bounds), np.array(now.bounds)
            if share < ON_RIM or np.abs(a - b).max() > max(RIM_MOVED * max(m["U"], m["V"]), 1.0):
                continue
            self.sized(f, b, done, share)
        self.redraw()

    def sized(self, f: dict, b: np.ndarray, done: dict[str, list], share: float = 1.0) -> None:
        """Размерите и мястото на елемента стават по рамката b (u0, v0, u1, v1), от която личи толкова (share). done: досега
        прочетеното за всеки размер: еднаквите елементи имат общ и той е по тези, чийто ръб личи най-добре."""
        d, size = self.d, b[2:] - b[:2]
        sizes = {"d": size.mean()} if f["t"] == "hole" else dict(zip(("w", "h") if f["t"] == "rect" else (("len", "w") if f.get("angle", 0) == 0 else ("w", "len")), size))
        for key, v in sizes.items():
            if f.get(key) in d["dims"] and f[key] not in D.OVERALL:
                read = done.setdefault(f[key], [])
                read.append((share, float(v)))
                clear = [x for s, x in read if s > max(read)[0] - mirror.CLEARER]
                d["dims"][f[key]]["v"] = d["dims"][f[key]]["est"] = round(float(np.median(clear)), 2)
        for i, key in enumerate(("u", "v")):
            spec = d["levels"].get(f[key]["lvl"])
            if spec is None or spec["from"] not in ("start", "end"):
                continue
            anchor = f[key].get("anchor")
            c = b[i] if anchor == "min" else b[i + 2] if anchor == "max" else (b[i] + b[i + 2]) / 2
            v = c if spec["from"] == "start" else D.total(d, spec["axis"]) - c
            d["dims"][spec["dim"]]["v"] = d["dims"][spec["dim"]]["est"] = round(max(float(v), 0.0), 2)

    def redraw(self) -> None:
        """Формата с кубчета по сегашните очертания на елементите. Първо те са от картата, а после центърът им отива на
        средата на детайла, размерите стават по ръба на снимката и като на близнаците им."""
        model, by, cells = self.model, {f["id"]: f for f in self.new}, {}

        def own(f: dict) -> np.ndarray | None:
            if f["id"] not in cells:
                q = feature_polygon(self.d, f)
                cells[f["id"]] = None if q is None else model.raster(f["axis"], [q.exterior.coords])
            return cells[f["id"]]

        for k, (what, a) in enumerate(model.steps):
            f = by.get(model.whose[k]) if what in ("cut", "slope") else None
            now = None if f is None or a[0] != f["axis"] else np.ones(a[2].shape, bool) if f["t"] == "layer" else own(f)
            if now is None:
                continue
            for i in f.get("islands") or []:  # около издатината се реже до сегашния ѝ край
                isle = own(by[i]) if i in by else None
                now = now if isle is None else now & ~isle
            if (now & a[2]).sum() > REDRAWN * (now | a[2]).sum():
                model.steps[k] = (what, (*a[:2], now, *a[3:]))
        model.rebuilt(model.without)

    def lined(self, kept: dict[str, int]) -> bool:
        """Стените на очертанията, дъната на стъпалата и върховете на издатините - по ръбовете им на снимките, които ги
        виждат отблизо (planes.py). kept: стъпките на очертанията отстрани. True: нещо се е преместило."""
        d, model = self.d, self.model
        looks: dict[str, list] = {}
        for name in self.sure:
            on = self.on_photo(self.maps[name]["face"])
            if on is not None:
                looks.setdefault(on[0]["axis"], []).append(PL.Lines(model, *on[:3]))
        found: dict = {}  # размерът, или (изгледът, нивото) за точка без размер -> [(с колко расте, с колко може да греши)]
        own: dict = {}

        def ask(key, grows: int, off: float, axis: str, value: float, across: str, coord: float, lo: float, hi: float, inner: int = 0):
            own[key] = max(own.get(key, 0.0), off)
            for q in looks.get(across, []):
                r = q.find("xyz".index(axis), value, coord, lo, hi, inner)
                if r is not None:
                    found.setdefault(key, []).append((grows * r[0], r[1]))

        for view, ab in (("top", "xy"), ("side", "xz"), ("end", "yz")):
            spec = d["views"].get(view)
            if not spec or spec.get("round") or spec.get("curve") or len(spec["pts"]) <= 4:
                continue
            third = next(a for a in "xyz" if a not in ab)
            for p in spec["pts"]:
                at = [D.coord(d, i) for i in p[:2]]
                for i in (0, 1):
                    lvl = d["levels"].get(p[i])
                    if lvl is None and "~" not in p[i] or lvl is not None and lvl["from"] not in ("start", "end"):
                        continue
                    key = (view, p[i]) if lvl is None else lvl["dim"]
                    if key in self.known:
                        continue
                    grows = -1 if lvl is not None and lvl["from"] == "end" else 1
                    ask(key, grows, PL.AS_IS[0] + PL.AS_IS[1] * model.size[third], ab[i], at[i], ab[1 - i], at[1 - i], 0, model.size[third])
        for f in self.new:
            if not f.get("depth") or not (f["t"] == "layer" or f.get("over") or f.get("keep") and f["t"] == "rect"):
                continue
            axis, side = D.FACES[f["face"]]
            v = D.value(d, f["depth"])
            value, others = model.size[axis] - v if side == "+" else v, [a for a in "xyz" if a != axis]
            poly = feature_polygon(d, f) if f.get("keep") else None
            for i, across in enumerate(others):
                third = others[1 - i]
                ends = (0.0, model.size[across]) if poly is None else (poly.bounds[i], poly.bounds[i + 2])
                lo, hi = (0.0, model.size[third]) if poly is None else (poly.bounds[1 - i], poly.bounds[3 - i])
                for coord in ends:
                    ask(f["depth"], -1 if side == "+" else 1, 0.4 if f["depth"] in self.known else DEPTH_OFF[0], axis, value, across, coord, lo, hi)
        frames = {}
        for f in self.new:
            poly = feature_polygon(d, f) if f["t"] == "rect" and f.get("face") in D.FACES and not any(f.get(k) for k in ("shape", "polar", "tilt")) else None
            if poly is None:
                continue
            (axis, side), b = D.FACES[f["face"]], poly.bounds
            low, top = self.span(f, poly, axis, side)
            ends, over = D.plane_axes(axis), f.get("over") or []
            frames[f["id"]] = (f, poly)
            for i, name in enumerate(("u-", "v-", "u+", "v+")):
                j = i % 2
                if name in over or min(b[i], model.size[ends[j]] - b[i]) < 0.01 * model.size[ends[j]]:
                    continue  # по края на детайла: там е общият размер
                off = PL.AS_IS[0] + PL.AS_IS[1] * model.size[axis] + PL.SIDE_OFF * max(model.size[a] for a in ends)
                lo, hi = b[1 - j], b[3 - j]
                if f.get("keep"):  # ребро: върхът и краят му може да са наклонени
                    inner = 1 if i < 2 else -1
                    ask((f["id"], i), 1, off, ends[j], b[i], axis, top, lo, hi, inner)
                    ask((f["id"], i), 1, off, ends[j], b[i], ends[1 - j], lo, min(low, top), max(low, top), inner)
                    continue
                ask((f["id"], i), 1, off, ends[j], b[i], axis, top, lo, hi)
                for coord in (lo, hi):
                    ask((f["id"], i), 1, off, ends[j], b[i], ends[1 - j], coord, low, top)
        moves = {key: go for key, rows in found.items() for go in [PL.together(rows, own[key])] if go is not None and abs(go) > 0.03}
        sides = {key: moves.pop(key) for key in list(moves) if isinstance(key, tuple) and isinstance(key[1], int)}
        self.moved = {str(k): (round(v, 2), len(found[k])) for k, v in (moves | sides).items()}
        done, redrawn = {}, False
        for f, poly in frames.values():
            b = np.array(poly.bounds) + [sides.get((f["id"], i), 0.0) for i in range(4)]
            if any((f["id"], i) in sides for i in range(4)) and min(b[2:] - b[:2]) > 0.5:
                self.sized(f, b, done)
                redrawn = True
        if redrawn:
            self.redraw()
        if not moves:
            return redrawn
        was = {view: copy.deepcopy(spec) for view, spec in d["views"].items()}
        before = {i: D.value(d, i) for i in moves if not isinstance(i, tuple)}
        for key, go in moves.items():
            if isinstance(key, tuple):
                view, lvl = key
                now = D.frac_level(lvl[0], D.coord(d, lvl) + go, D.total(d, lvl[0]))
                for p in d["views"][view]["pts"]:
                    p[:2] = [now if x == lvl else x for x in p[:2]]
            else:
                d["dims"][key]["v"] = d["dims"][key]["est"] = round(max(before[key] + go, 0.05), 2)
        shapes = {view: D.outline(d, view) for view in ("top", "side", "end") if d["views"].get(view) and not d["views"][view].get("curve")}
        if not all(Polygon([p[:2] for p in pts]).is_valid for pts in shapes.values() if len(pts) >= 3):
            d["views"] = was
            for i, v in before.items():
                d["dims"][i]["v"] = d["dims"][i]["est"] = v
            self.moved = {}
            return False
        for f in self.new:
            if f.get("depth") in before:
                self.deeper(f["depth"], *D.FACES[f["face"]], before[f["depth"]], D.value(d, f["depth"]))
        for view, axis in (("side", "y"), ("end", "x")):
            if axis in kept and kept[axis] not in model.without and view in shapes and len(shapes[view]) > 4:
                model.steps[kept[axis]] = ("keep", (axis, model.raster(axis, [fit.rounded(shapes[view])])))
        model.rebuilt(model.without)
        return True

    def span(self, f: dict, poly: Polygon, axis: str, side: str) -> tuple[float, float]:
        """(основата, горният край) на стените на елемента по оста му, в мм от началото ѝ, според формата досега."""
        m = {"axis": axis, "sign": 1 if side == "+" else -1}
        near, T = self.model.near(axis, m["sign"]), self.model.size[axis]
        w = WA.Wall(poly, near, tuple(self.model.size[a] for a in D.plane_axes(axis)), bool(f.get("keep")))
        top = float(np.median(w.high))
        low = float(np.median(w.beside)) if f.get("keep") else T - (D.value(self.d, f["depth"]) if f.get("depth") else T)
        return (low, top) if side == "+" else (T - low, T - top)

    def bottoms(self) -> None:
        """Дълбочината на джобовете и глухите отвори по перспективата (walls.py): мрежата я познава само горе-долу."""
        d, model, groups = self.d, self.model, {}
        self.told = []
        for f in self.new:
            if f.get("depth") and f["depth"] not in self.known and f["t"] in ("hole", "rect", "slot") and not f.get("keep"):
                groups.setdefault(f["depth"], []).append(f)
        seen = {face: self.on_photo(face) for face in {fs[0]["face"] for fs in groups.values()}}
        for dim, fs in sorted(groups.items(), key=lambda g: D.value(d, g[0])):  # дъното на външния е ръбът на вътрешния
            on = seen[fs[0]["face"]]
            polys = [p for p in (feature_polygon(d, f) for f in fs) if p is not None]
            if on is None or not polys:
                continue
            m, e, sight, _ = on
            near = model.near(m["axis"], m["sign"])
            walls = [WA.Wall(p, near, (m["U"], m["V"])) for p in polys]
            was, T = D.value(d, dim), m["T"]
            guess = self.guessed.setdefault(dim, was)  # според мрежата
            now = WA.likely(WA.depth(e, sight, walls), T - guess, max(DEPTH_OFF[0], DEPTH_OFF[1] * guess))
            self.told.append((dim, guess, None if now is None else T - now))
            if now is None or not 0.5 < T - now < T - 0.3:
                continue
            self.deeper(dim, *D.FACES[fs[0]["face"]], was, T - now)
            model.rebuilt(model.without)

    def plumb(self) -> bool:
        """Откъде наистина е снимано: стените на джобовете и издатините са отвесни, затова ръбът и основата им показват
        къде точно под телефона е мястото, в което той сочи надолу. True: някоя камера се премести."""
        d, moved = self.d, False
        for name, m in self.maps.items():
            on = self.on_photo(m["face"]) if name in self.sure else None
            if on is None:
                continue
            _, e, sight, near = on
            groups: dict = {}
            for f in self.new:
                if f["t"] not in ("hole", "rect", "slot") or f.get("face") != m["face"]:
                    continue
                poly = feature_polygon(d, f)
                if poly is None or not (f.get("keep") or f.get("depth")):
                    continue
                w = WA.Wall(poly, near, (m["U"], m["V"]), bool(f.get("keep")))
                if not f.get("keep"):
                    low = m["T"] - D.value(d, f["depth"])
                    groups.setdefault((f["depth"],), ([], low, PLUMB_OFF[0 if f["depth"] in self.known else 1]))[0].append(w)
                    continue
                low = float(np.median(w.beside))
                w.high = np.where(np.abs(w.beside - low) < 0.6, w.high, 0.0)  # стената стига до същата основа
                groups.setdefault((round(low, 1), f.get("depth")), ([], low, PLUMB_OFF[0]))[0].append(w)
            way, off = WA.lean(e, sight, list(groups.values()))
            self.leaned[name] = (way.round(1).tolist(), off.round(1).tolist())
            way = np.where((off < PLUMB_SURE * sight.p[2]) & (np.abs(way) > PLUMB_CLEAR * off), way, 0.0)
            if not 0 < np.abs(way).max() < PLUMB_MOST * sight.p[2]:
                continue
            sight.p[:2] += way
            sight.start = sight.p[:3].copy()
            sight.held = moved = True
        return moved

    def ends_at(self, features: list[dict], wall: tuple, axis: str, along: str) -> bool:
        """Дали стената на силуета по оста along може да е краят на някой от елементите по оста axis."""
        other = next(a for a in "xyz" if a not in (axis, along))
        i = D.plane_axes(along).index(other)
        lo, hi = sorted((wall[0][i], wall[1][i]))
        for f in features:
            poly = None if f["t"] == "layer" else feature_polygon(self.d, f)
            if poly is None:
                return True
            j = D.plane_axes(axis).index(other)
            a, b = poly.bounds[j], poly.bounds[j + 2]
            if min(hi, b) - max(lo, a) > 0.6 * (hi - lo):
                return True
        return False

    def planes(self, view: str) -> tuple[dict, list]:
        """Дъната на стъпалата и джобовете откъм другите стени, които са прави линии в изгледа: ({новите нива}, [(ос,
        координата, ниво)] за всички). Стена на очертанието там е същата и има същия размер."""
        d, levels = self.d, {}
        for f in d["features"]:
            if f.get("axis") not in D.VIEW_AXES[view] or not f.get("depth") or f.get("on") or f.get("up") or f.get("face") not in D.FACES:
                continue
            if f["axis"] != "z" and f["t"] != "layer" and not f.get("over"):
                continue
            far = (D.FACES[f["face"]][1] == "+") != bool(f.get("thick"))
            levels[f"L{f['depth']}"] = {"axis": f["axis"], "dim": f["depth"], "from": "end" if far else "start", "tag": "own"}
        new = {i: s for i, s in levels.items() if i not in d["levels"]}
        d["levels"].update(new)
        return new, [(s["axis"], D.coord(d, i), i) for i, s in levels.items()]

    def drawn(self, view: str, cs: list, U: float, V: float) -> None:
        """Ъглите cs стават изгледът view: стена до дъното на стъпало или джоб от друга стена има неговия размер."""
        from . import assemble as AS

        d = self.d
        self.corners[view] = (cs, U, V)
        levels, planes = self.planes(view)
        d["views"][view] = AS.fine_view(d, cs, *D.VIEW_AXES[view], U, V, view, [], planes)
        for i in levels:
            if not any(i in p[:2] for p in d["views"][view]["pts"]):
                del d["levels"][i]

    def judged(self, axis: str, cs: list, sights: list, less: list = ()) -> tuple[float, list]:
        """(цената на очертанието cs (trace.tagged), то самото). Стените му първо отиват там, където ги показват
        снимките: сравняват се видовете очертания, а не грешките от половин милиметър. Цената е колко е сложно и колко
        встрани от снимките би изглеждала формата с него. less: каналите, които са отделни елементи."""
        def mask(cs):
            on = self.model.raster(axis, [trace.ring(cs)], FINE)
            return on & ~self.model.raster(axis, less, FINE) if less else on

        U, V = sights[0].size[:2]
        lines = trace.walls(cs, U, V)
        if not all(w[3] for w in lines.values()):
            on = mask(cs)
            by = np.array([s.walls(self.model.occ, on, list(lines.values())) for s in sights])
            seen = ~np.isnan(by)
            by = np.where(seen, by, 0).sum(0) / np.maximum(seen.sum(0), 1)
            moves = {k: float(go) for k, go, ok in zip(lines, by, seen.any(0)) if ok}
            cs = trace.shifted(cs, moves | self.rims(axis, cs, lines, on, sights), U, V)
        on = mask(cs)
        return PLAIN * trace.count(cs) + float(np.mean([s.miss(self.model.occ, on) for s in sights])), cs

    def rims(self, axis: str, cs: list, lines: dict, on: np.ndarray, sights: list) -> dict[int, float]:
        """Стените на каналите (срещу тях има друга стена) по горния им ръб на снимките: {стена: с колко мм е по-навън}.
        Дъното на тесен канал е в сянка, която очертанието взима за детайл: там каналът излиза по-тесен."""
        model, (a, b) = self.model, D.plane_axes(axis)
        ring, far, walls = Polygon(trace.ring(cs)).buffer(0), 2 * max(model.size.values()), {}
        for k, (p, q, n, frame) in lines.items():
            i, mid = int(np.argmax(np.abs(n))), (p + q) / 2
            if not frame and abs(n[i]) > 0.999 and ring.intersects(LineString([mid + 1e-3 * far * n, mid + far * n])):
                walls[k] = (i, p, q, float(np.sign(n[i])))
        photos = [(s, self.maps[s.name], self.photo(self.maps[s.name])) for s in sights if s.name in self.sure] if walls else []
        if not any(e is not None for *_, e in photos):
            return {}
        fine = on.reshape(model.n[a], -1, model.n[b], on.shape[1] // model.n[b]).mean((1, 3)) >= 0.5
        shape = SimpleNamespace(occ=model.occ & np.expand_dims(fine, "xyz".index(axis)), h=model.h, size=model.size)
        looks, out = [PL.Lines(shape, m, e, s) for s, m, e in photos if e is not None], {}
        for k, (i, p, q, way) in walls.items():
            lo, hi = sorted((p[1 - i], q[1 - i]))
            found = [r for x in looks if (r := x.find("xyz".index((a, b)[i]), p[i], 0.0, lo, hi, -int(way))) is not None]
            go = PL.together(found, RIM_OFF[0] + RIM_OFF[1] * model.size[axis])
            if go is not None:
                out[k] = way * go
        return out

    def sharp(self, axis: str, cs: list, sights: list) -> list:
        """Очертанието cs без заоблянията, които са сянката във вътрешен ъгъл: там двете стени имат ръб на снимката чак до
        върха му, а при истинско заобляне в него е самият детайл."""
        q, h, out = np.array([c[:2] for c in cs], float), self.model.h, list(cs)
        turn = np.sign((q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1]).sum())
        photos = [(s, e, self.model.near(axis, s.sign)) for s in sights if (e := self.photo(self.maps[s.name])) is not None]
        for k, (u, v, r, tag) in enumerate(cs):
            a, b = WA.unit(q[k - 1] - q[k]), WA.unit(q[(k + 1) % len(q)] - q[k])
            if r <= 0 or tag or turn * (a[0] * b[1] - a[1] * b[0]) <= 0:  # остър или външен
                continue
            for s, e, near in photos:
                clear = []
                for along, across in ((a, b), (b, a)):
                    at = q[k] + np.linspace(*INNER, 14)[:, None] * r * along
                    cell = np.clip(((at - 2 * h * across) / s.size[:2] * near.shape).astype(int), 0, np.array(near.shape) - 1)
                    high = near[cell[:, 0], cell[:, 1]]
                    spot = s.pixels(np.c_[at, high])[0]
                    way = WA.unit(s.pixels(np.c_[at + 0.2 * along, high])[0] - spot)
                    beside = np.stack([-way[:, 1], way[:, 0]], 1)[:, None] * (np.arange(-3, 4) * 0.7 / e.k)[None, :, None]
                    clear.append((WA.edge(e, spot[:, None] + beside, np.repeat(way[:, None], 7, 1)) > e.least).any(1).mean())
                if min(clear) >= CORNER:
                    out[k] = (u, v, 0.0, tag)
                    break
        return out

    def flats(self, sights: list, U: float, V: float) -> list[np.ndarray]:
        """Очертанията на снимките без перспектива, върнати на място с височините от формата досега (proof.flat): те са
        по-точни от тези на мрежата."""
        out = []
        for s in sights:
            q = without_spikes(Polygon(s.flat(self.model.occ)).buffer(0), max(U, V))
            if not q.is_empty:
                out.append(trace.even(stretched(q, U, V), U, V))
        return out

    def plain_top(self) -> None:
        """Очертанието отгоре е първото, по което се гради формата; накрая, когато е ясно какво има под него, се вижда кои
        от малките му чупки ги има и на снимките и кои са от перспективата."""
        d, v = self.d, self.views.get("top")
        spec = d["views"].get("top")
        if v is None or not spec or spec.get("round") or len(spec["pts"]) <= 4 or not self.model.steps:
            return
        outer, cuts = fit.notches(np.asarray(v["outer"], float), v["U"], v["V"], v.get("each", []))
        ways = outlines(outer, v["U"], v["V"])
        sights = self.sights("z")  # с камери, наместени по цялата форма
        if sights:
            for q in self.flats(sights, v["U"], v["V"]):
                ways += outlines(fit.notches(q, v["U"], v["V"], [])[0] if cuts else q, v["U"], v["V"], FEWER)
            ways = [cs for cs in ways if trace.fills(cs, v["U"], v["V"], self.thin())]
        self.model.replay(0)  # без самото очертание
        if sights and len(ways) > 1:
            less = [[(c["u0"], c["v0"]), (c["u1"], c["v0"]), (c["u1"], c["v1"]), (c["u0"], c["v1"])] for c in cuts]
            judged = [self.judged("z", cs, sights, less) for cs in ways]
            cs = self.sharp("z", min(judged, key=lambda j: j[0])[1], sights)
            self.drawn("top", cs, v["U"], v["V"])
            mask = self.model.raster("z", [trace.ring(cs)])
            self.model.steps[0] = ("keep", ("z", mask & ~self.model.raster("z", less) if less else mask))
        self.model.replay(None)

    def thick(self, diff: np.ndarray) -> float:
        """Дебелината (мм) на най-дебелото място на разликата."""
        return 2 * float(ndimage.distance_transform_edt(np.pad(diff, 1)).max()) * self.model.h / FINE

    def thin(self) -> float:
        return max(EXPLAINED * max(self.model.size.values()), EXPLAINED_MM)

    def leftover(self, axis: str, view: str) -> list | None:
        """Ъглите на изгледа отстрани (trace.tagged) само с изрезите, които другите елементи още не са направили: иначе
        едно стъпало се пита два пъти, а двете му почти съвпадащи стени оставят тънък процеп. Изрез, без който формата
        изглежда на снимките също толкова добре, го няма. None: стига правоъгълникът. Преди това: explained."""
        v = self.views[view]
        U, V = v["U"], v["V"]
        diff = self.left[axis]
        sights = self.sights(axis)
        ways = []
        for cs in outlines(v["outer"], U, V) + [cs for q in self.flats(sights, U, V) for cs in outlines(q, U, V, FEWER)]:
            cuts: list[Polygon] = []

            def wide(poly: Polygon, cuts: list = cuts) -> bool | None:
                if self.thick(diff & self.model.raster(axis, [poly.exterior.coords], FINE)) <= self.thin():
                    return None
                cuts.append(poly)
                return True

            less = trace.round_box(cs, U, V, wide)
            if trace.fills(less, U, V, 0.004 * max(U, V)):
                ways.append((less, cs, cuts))
        if not ways:
            return None
        if not sights:
            return ways[0][0]

        frame = [(0.0, 0.0, 0.0, ""), (U, 0.0, 0.0, ""), (U, V, 0.0, ""), (0.0, V, 0.0, "")]
        best = (self.judged(axis, frame, sights)[0], None, None, [])
        for cs, whole, cuts in ways:
            if not cuts:
                continue
            c, cs = self.judged(axis, cs, sights)
            if c < best[0]:
                best = (c, cs, whole, cuts)
        c, cs, whole, cuts = best
        every = cuts

        def only(less: list):
            """needed за round_box: от всички изрези само less; тънките заобляния остават, каквито са."""
            has = lambda polys, poly: any(poly.equals(q) for q in polys)  # noqa: E731
            return lambda poly: has(less, poly) or (False if has(every, poly) else None)

        for q in sorted(cuts, key=lambda q: q.area):  # всеки изрез поотделно: има ли го наистина
            less = [x for x in cuts if x is not q]
            one, some = self.judged(axis, trace.round_box(whole, U, V, only(less)), sights)
            if one < c:
                c, cs, cuts = one, some, less
        return self.sharp(axis, cs, sights) if cuts else None

    def fit_cost(self, t: dict, near: np.ndarray) -> float:
        on = t["M"] | (near > 0)
        return float(np.abs(np.where(t["M"], t["Z"], 0) - near)[on].mean()) / t["T"]

    def turned_under(self, m: dict) -> dict:
        """Снимката отдолу, завъртяна както пасва на формата отгоре: при правоъгълник по дългата или по късата ѝ
        страна, при кръг - на всякакъв ъгъл (отворите решават)."""
        if m["sign"] > 0:
            m = turned(m, True, False)
        U, V = m["U"], m["V"]
        near = resized(self.model.near("z", -1), (120, max(8, round(120 * V / U))))
        base = {"M": resized(m["M"], near.shape), "Z": resized(m["Z"], near.shape), "T": m["T"]}
        square = abs(U / V - 1) < 0.06
        outer = Polygon(self.views["top"]["outer"]).buffer(0) if "top" in self.views else None
        disc = square and outer is not None and iou(outer, Point(U / 2, V / 2).buffer((U + V) / 4, 48)) > 0.93
        angles = range(0, 360, 3) if disc else ((0, 90, 180, 270) if square else (0, 180))

        def spun(a):
            if not a:
                return base
            q = {k: ndimage.rotate(base[k].astype(np.float32), a, reshape=False, order=1) for k in ("M", "Z")}
            return {"M": q["M"] > 0.5, "Z": q["Z"], "T": base["T"]}

        costs = {a: self.fit_cost(spun(a), near) + (0.002 if a else 0) for a in angles}
        best = min(costs, key=costs.get)
        if disc:
            fine = {a % 360: self.fit_cost(spun(a), near) for a in range(best - 3, best + 4)}
            best = min(fine, key=fine.get)
        if not best:
            return m
        t = math.radians(best)  # ndimage.rotate върти масива [u, v]: новото u' = u cos - v sin
        eu = math.cos(t) * m["eu"] - math.sin(t) * m["ev"]
        ev = math.sin(t) * m["eu"] + math.cos(t) * m["ev"]
        other = remade(m, math.cos(t) * m["eu"] + math.sin(t) * m["ev"], -math.sin(t) * m["eu"] + math.cos(t) * m["ev"])
        t = remade(m, eu, ev)
        full = resized(self.model.near("z", -1), t["Z"].shape)
        return min((t, other), key=lambda x: self.fit_cost(x, full))

    def best_turn(self, m: dict) -> dict:
        """Снимката отстрани може да е обърната (симетричен предмет, друга страна нагоре): както пасва най-добре на
        формата досега; при равни - стената, за която е поискана."""
        best = None
        for fu, fv in ((False, False), (True, False), (False, True), (True, True)):
            t = turned(m, fu, fv) if fu or fv else m
            err = self.fit_cost(t, resized(self.model.near(t["axis"], t["sign"]), t["Z"].shape))
            err += (0.02 if t["face"] != m["name"] else 0) + (0.015 if fv else 0)
            if best is None or err < best[0]:
                best = (err, t)
        return best[1]


EDGE_STRIP = 0.07  # ивица по края, по-тясна от толкова (дял от размера): перспективата отстрани, ако отгоре е материал
WINDOW = 0.012
EXPLAINED = 0.013  # разликата е по-тънка от толкова (дял от най-големия размер): две кубчета
EXPLAINED_MM = 0.8
ON_RIM = 0.5  # размерът на джоб е по ръба на снимката, ако личи поне по толкова от него
RIM_MOVED = 0.02  # и не е мръднал с повече от толкова (дял от размера на детайла; или 1 мм)
DEPTH_OFF = (2.0, 0.3)  # с толкова обикновено греши дълбочината от мрежата: мм; дял от нея
PLUMB_OFF = (0.3, 1.0)  # мм: с толкова може да греши височина от силует; дълбочина от перспективата
PLUMB_SURE = 0.012  # окото се мести по отвесните стени, ако мястото му се знае поне до толкова (дял от височината му)
PLUMB_CLEAR = 1.5  # и поправката е толкова пъти по-голяма от грешката ѝ
PLUMB_MOST = 0.12  # по-голяма е грешка


WORDS = {
    "keep": (("на отвора", "на издатината"), ("на канала", "на издатината"), ("Отвор", "Издатина"),
             ("отвора", "издатината"), ("канала", "издатината"), ("С горните (вътрешните) челюсти", "С външните челюсти"),
             ("вътрешните челюсти", "външните челюсти")),
    "pocket": (("на отвора", "на джоба"), ("отвора", "джоба"), ("канала", "джоба")),
    "hole": (), "layer": (),
}  # fmt: skip


def rename(d: dict, f: dict, word: str) -> None:
    if f["t"] == "rect":  # "ширина" и "височина" на джоб, гледан отгоре, подвеждат: по коя посока се мери
        for k, ax in zip(("w", "h"), D.plane_axes(f["axis"])):
            if f.get(k) and f[k] not in D.OVERALL:
                d["dims"][f[k]]["name"] = f"Размер на отвора по {D.axis_word(ax)}"
    keys = [f[k] for k in ("d", "w", "h", "len", "r") if f.get(k)]
    keys += [d["levels"][p["lvl"]]["dim"] for p in (f.get("u"), f.get("v")) if p and p["lvl"] in d["levels"]]
    for i in keys:
        if i in D.OVERALL:
            continue
        d["dims"][i]["optional"] = d["dims"][i]["est"] is not None
        for a, b in WORDS[word]:
            for field in ("name", "ask", "hint"):
                d["dims"][i][field] = d["dims"][i][field].replace(a, b)


def overlap(a: Polygon, b: Polygon) -> float:
    return a.intersection(b).area / max(min(a.area, b.area), 1e-9)


def feature_polygon(d: dict, f: dict) -> Polygon | None:
    from . import render as R

    view = {"z": "top", "y": "side", "x": "end"}[f["axis"]]
    for g, pts in R.features_in(d, view):
        if g is f and len(pts) >= 3:
            return P.largest(Polygon(pts).buffer(0))
    return None


SAME_SIZE = 0.07  # размери на еднакви елементи, различни до толкова (или 0,5 мм), са един
ROW_SIZE = 0.6
SAME_DEEP = 0.12  # и дълбочините (или височините) им, различни до толкова (или 1 мм)
SAME_PLACE = 0.02  # и разстояния до ръба (дял от размера, или 0,6 мм): четирите отвора са на еднакво от краищата


def same_dim(d: dict, fs: list[dict], field: str, g: list[tuple[str, float]], mean: float) -> None:
    """Размерите g на елементите fs стават един, със средната стойност."""
    first, ids = g[0][0], {k for k, _ in g}
    d["dims"][first]["v"] = d["dims"][first]["est"] = round(mean, 2)
    name = re.sub(r" \(\d+ бр\.\)$", "", d["dims"][first]["name"])
    d["dims"][first]["name"] = f"{name} ({sum(f[field] in ids for f in fs)} бр.)"
    for f in fs:
        if f[field] in ids:
            f[field] = first


def share(d: dict, new: list[dict]) -> None:
    """Еднаквите крачета, отвори и ребра имат един размер и едно разстояние до ръба, както ги е чертал конструкторът:
    по-малко мерене и точна симетрия."""

    def merge(items: list[tuple[str, float]], tol, put) -> None:
        groups: list[list] = []
        for key, v in sorted(items, key=lambda t: t[1]):
            if groups and v - groups[-1][0][1] <= tol(v):
                groups[-1].append((key, v))
            else:
                groups.append([(key, v)])
        for g in groups:
            if len({k for k, _ in g}) > 1:
                put(g, float(np.mean([v for _, v in g])))

    for t, field in (("hole", "d"), ("rect", "w"), ("rect", "h"), ("slot", "len"), ("slot", "w"), ("rect", "r")):
        for keep in (True, False):
            fs = [f for f in new if f["t"] == t and f.get(field) and f[field] not in D.OVERALL and not f.get("shape")
                  and bool(f.get("keep")) == keep]  # fmt: skip
            put = partial(same_dim, d, fs, field)
            other = {"w": "h", "h": "w"}.get(field)
            rows: dict = {}
            for f in fs:  # ребра и канали в редица (еднакви по дължина) са еднакви и по дебелина
                rows.setdefault(f.get(other) if t == "rect" and other else None, []).append(f)
            for key, row in rows.items():
                near = ROW_SIZE if key in D.OVERALL and len(row) >= 3 else SAME_SIZE
                merge([(f[field], D.value(d, f[field])) for f in row], lambda v, near=near: max(near * v, 0.5), put)
    alike: dict = {}  # еднакви са и по дълбочина: четирите стойки, четирите отвора в тях
    for f in new:
        if f.get("depth") in d["dims"] and f["t"] != "layer" and not d["dims"][f["depth"]].get("hidden"):
            kind = f["t"], f.get("face"), *(bool(f.get(k)) for k in ("keep", "up", "on")), *(f.get(k) for k in ("d", "w", "h", "len"))
            alike.setdefault(kind, []).append(f)
    for fs in alike.values():
        merge([(f["depth"], D.value(d, f["depth"])) for f in fs], lambda v: max(SAME_DEEP * v, 1.0), partial(same_dim, d, fs, "depth"))
    for axis in "xyz":
        lvls = {p["lvl"] for f in new for p in (f.get("u"), f.get("v")) if p and p["lvl"] in d["levels"]
                and d["levels"][p["lvl"]]["axis"] == axis}  # fmt: skip
        size = D.total(d, axis)

        def put(g, mean):
            first = d["levels"][g[0][0]]["dim"]
            d["dims"][first]["v"] = d["dims"][first]["est"] = round(mean, 2)
            for lid, _ in g:
                d["levels"][lid]["dim"] = first

        for centre in (True, False):
            own = {p["lvl"] for f in new for p in (f.get("u"), f.get("v")) if p and p["lvl"] in lvls
                   and (p["anchor"] == "center") == centre}  # fmt: skip
            merge([(i, D.value(d, d["levels"][i]["dim"])) for i in own], lambda v: max(SAME_PLACE * size, 0.6), put)


def grouped(d: dict) -> None:
    from . import assemble as AS

    keep = [f for f in d["features"] if not f.get("keep")]
    AS.group_holes({"features": keep, "dims": d["dims"]})


FINE = 4  # ивиците по края на изгледите са на мрежа, толкова пъти по-ситна от кубчетата
UNLIKE = 0.012  # поправените очертания на двете срещуположни снимки, различни с толкова: по-сложното е сгрешено
ALIKE = 0.004  # две очертания, средно на до толкова (дял от размера) едно от друго, са еднакви
AWAY = 2500  # а нататък всеки 0,1% е колкото две прави и половина (по 42 изгледа с известна форма)


INNER = (0.1, 0.55)  # тук (дял от радиуса) по стените до вътрешен ъгъл истинското заобляне вече е встрани от тях
CORNER = 0.6  # и ъгълът е остър, ако толкова от точките там са ръб
REDRAWN = 0.3  # кубчетата на елемента се рисуват наново, ако съвпадат с досегашните поне толкова (иначе са нарочно други)
RIM_OFF = (0.3, 0.03)  # с толкова греши стена на канал, премерена по очертанието: мм; дял от дълбочината му
PLAIN = 1e-4  # още един ъгъл на очертанието трябва да приближи силуета до снимките средно с толкова (дял от размера)
ROUGHER = (1.0, 1.5, 2.2, 3.2)  # очертанието се опростява, все едно шумът му е толкова пъти по-голям
FEWER = (1.0, 2.2)


FLOOR_NEAR = 0.02  # стена на силуета до толкова (дял от най-големия размер) от дъното на стъпало е самото то
LEDGE_CELLS = 3  # най-тясната ивица (кубчета), чиято височина се чете от очертанието отстрани
AS_LONG = 0.85  # канал, дълъг поне толкова от стената, може да е от край до край като другите до него (as_long)
NO_CUT = 0.35  # изрез, от чийто отвор на снимките отстрани е празно под толкова, го няма (denied)
SEEN_GAP = 0.4  # и каква част от отвора му трябва да се вижда през него от камерата, за да казва снимката нещо
LEDGE_EVEN = 0.012  # и докъде (дял от най-големия размер) се разминават измерванията ѝ
FLOOR_SEEN = 0.06  # ръбът на стъпалото трябва да личи на снимките поне толкова дълъг (дял от най-големия размер)


def sides(shape: np.ndarray, i: int, k: int, sign: int, size: list, least: float = 0.04) -> list[tuple]:
    """Правите парчета от края на маската по линия k на оста i, навън към sign: [(начало, край, нормалата)] в мм. least:
    най-късото (дял от другата страна на маската)."""
    m = shape if i == 0 else shape.T
    n = len(m)
    inside, beyond = (k - 1, k) if sign > 0 else (k, k - 1)
    if not 0 <= inside < n:
        return []
    on = m[inside] & ~(m[beyond] if 0 <= beyond < n else np.zeros(m.shape[1], bool))
    ends = np.flatnonzero(np.diff(np.r_[False, on, False].astype(int)))
    out = []
    for a, b in zip(ends[::2], ends[1::2]):
        if b - a < max(LEDGE_CELLS, least * len(on)):
            continue
        q = [np.array([k / n * size[i], j / len(on) * size[1 - i]])[:: 1 if i == 0 else -1] for j in (a, b)]
        out.append((*q, np.array([sign, 0.0])[:: 1 if i == 0 else -1]))
    return out


def outlines(outer: np.ndarray, U: float, V: float, rougher: tuple = ROUGHER) -> list[list]:
    """Очертанието като ъгли (trace.tagged) с все по-малко подробности: първо най-точното."""
    out = []
    for rough in rougher:
        cs = trace.tagged(trace.lined(outer, U, V, rough))
        if cs and all(len(cs) != len(q) for q in out):
            out.append(cs)
    cs = fit.corners(np.asarray(outer, float), U, V, raw=True)
    if cs is not None:
        out.append([(*c, "") for c in fit.same_radii(fit.symmetric_round(cs, U, V))])
    return out


def better_views(views: dict, maps: dict) -> dict:
    """За всеки изглед най-простото (най-малко прави и дъги) от очертанията на снимките, както са, и върнати на мястото
    си с височината на всяка точка (без перспектива). При кутия снимката е по-точна, при стъпаловиден детайл отблизо -
    поправената: грешната перспектива личи по чупките и наклоните."""
    seen: dict[str, list] = {}
    for m in maps.values():
        q = without_spikes(Polygon(m["outer"]).buffer(0), max(m["U"], m["V"]))
        off = {n["name"]: abs(math.log(n["ratio"])) for n in maps.values() if n["view"] == m["view"]}
        if not q.is_empty and (off[m["name"]] < 0.1 or off[m["name"]] == min(off.values())):
            seen.setdefault(m["view"], []).append(P.largest(Polygon(stretched(q, m["U"], m["V"])).buffer(0)))

    out = {k: dict(v) for k, v in views.items()}
    for view, v in out.items():
        U, V, fixed = v["U"], v["V"], seen.get(view, [])
        cands = [P.largest(Polygon(q).buffer(0)) for q in (v["outer"], *v.get("each", []))] + fixed
        if len(fixed) > 1:  # по-далечното е скрито зад по-близкото: вярното е обединението на двете срещуположни
            cands.append(P.largest(unary_union(fixed)))

        size = max(U, V)
        apart = lambda q, s: q.symmetric_difference(s).area / max(s.length * size, 1e-9)  # noqa: E731
        plain = lambda q, U=U, V=V: trace.cost(np.asarray(q.exterior.coords), U, V)  # noqa: E731
        right = fixed
        if len(fixed) == 2 and max(apart(*fixed), apart(*fixed[::-1])) > UNLIKE:
            right = [min(fixed, key=plain)]

        def cost(q: Polygon) -> float:
            """Колко е сложно и колко е встрани от очертанията без перспектива (до ALIKE е шумът на картата)."""
            return plain(q) + AWAY * max(0.0, max((apart(q, s) for s in right), default=0.0) - ALIKE)  # noqa: B023

        cands = [q for k, q in enumerate(cands) if not q.is_empty and (k == 0 or iou(q, cands[0]) >= 0.4)]
        if fixed and cands:
            best = min(range(len(cands)), key=lambda k: cost(cands[k]))
            if best:
                v["outer"] = np.asarray(cands[best].exterior.coords)[:-1]
        v["raw"] = [np.asarray(q, float) for q in v.get("each", [])]
        v["outer"] = trace.even(np.asarray(v["outer"], float), U, V)
        if fixed:
            v["each"] = [v["outer"]]
        v["blind"] = []
        v["seen"] = [np.asarray(q.exterior.coords)[:-1] for q in fixed]
    return out


def without_spikes(poly: Polygon, size: float) -> Polygon:
    """Без тънките шипове и цепки, които остават, където височината по очертанието прескача (те местят и рамката му),
    и без малките зъбци във вътрешните ъгли от същото."""
    for w, most in ((SPIKE * size, None), (DENT[0] * size, DENT[1] * size)):
        out = poly.buffer(-w, join_style="mitre").buffer(2 * w, join_style="mitre").buffer(-w, join_style="mitre")
        if out.is_empty:
            break
        if most is None:
            poly = out
            continue
        bits = poly.symmetric_difference(out).buffer(-1e-6 * size).buffer(2e-6 * size)  # без нишките от закръглянето
        for bit in getattr(bits, "geoms", [bits]):  # само един зъбец е Polygon, а не MultiPolygon
            if bit.is_empty:
                continue
            x0, y0, x1, y1 = bit.bounds
            if max(x1 - x0, y1 - y0) <= most:
                poly = poly.difference(bit) if bit.representative_point().within(poly) else poly.union(bit)
    return P.largest(poly.buffer(0))


SPIKE = 0.004  # шип, по-тънък от два пъти толкова от размера
DENT = (0.011, 0.045)  # зъбец, по-тънък от два пъти първото и не по-дълъг от второто


def stretched(poly: Polygon, U: float, V: float) -> np.ndarray:
    """Очертанието точно в рамката U x V на изгледа."""
    x0, y0, x1, y1 = poly.bounds
    got = affinity.scale(affinity.translate(poly, -x0, -y0), U / (x1 - x0), V / (y1 - y0), origin=(0, 0))
    return np.asarray(got.exterior.coords)[:-1]


def apply(d: dict, maps: dict, views: dict) -> dict:
    """Описанието с нивата от картите; при грешка - без тях."""
    return Reader(d, maps, views).run()


def cameras(maps: dict) -> dict:
    """Коя стена е на всяка снимка и откъде е снимана, след като apply ги е разчел: за проверката по снимките (check.py)."""
    keys = ("fpx", "zc", "a0", "b0", "su", "sv")
    return {name: {"view": m["view"], "eu": [float(x) for x in m["eu"]], "ev": [float(x) for x in m["ev"]],
                   "cam": {k: float(m["cam"][k]) for k in keys}} for name, m in maps.items()}  # fmt: skip


def edges(maps: dict) -> list[float]:
    """Местата по X, на които има стъпало (стена, преграда, джоб): линия там не е граница между две части."""
    out = []
    for m in maps.values():
        if m["axis"] != "z" or not m.get("root"):
            continue
        for node in walk(m["root"]):
            if node is m["root"]:
                continue
            iu = np.flatnonzero(node["mask"].any(1))
            out += [iu.min() * m["step"][0], (iu.max() + 1) * m["step"][0]]
    return out


PRINT_SIZE = 0.12  # петно, по-голямо от толкова (дял от стената), би се видяло и на картата, ако беше отвор


def printed(maps: dict, name: str, poly: Polygon) -> bool:
    """Голямо тъмно петно, което на картата е наравно със стената: печат (QR код, лого), а не порт."""
    m = maps.get(name) or next((q for q in maps.values() if q["axis"] == ("z" if name in ("top", "bottom") else q["axis"])), None)
    if m is None or poly.is_empty:
        return False
    x0, y0, x1, y1 = poly.bounds
    if min(x1 - x0, y1 - y0) < PRINT_SIZE * max(m["U"], m["V"]):
        return False
    if name not in maps:  # снимката не пасва на мерките: няма как да се потвърди
        return True
    inside, around = depth_at(m, poly)
    return around > 0 and inside > around - max(0.04 * m["T"], 0.8)


def covered(maps: dict, name: str, poly: Polygon) -> bool:
    """Петно от снимката `name` на мястото на стъпало, джоб или отвор, вече прочетен от картата."""
    m = maps.get(name)
    if m is None or not m.get("root"):
        return False
    for node in walk(m["root"]):
        q = outline_of(node["mask"], m) if node is not m["root"] else None
        if q is not None and q.buffer(1.0).intersection(poly).area > 0.3 * poly.area:
            return True
    return not m["root"]["flat"]
