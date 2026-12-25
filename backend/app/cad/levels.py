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

import itertools
import json
import logging
import math
import threading
import warnings
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from shapely import affinity
from shapely.geometry import Point, Polygon, box as shp_box
from shapely.ops import unary_union

from . import design as D
from . import photos as P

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
        disp = np.asarray(load()(open_photo(path).crop(crop)), np.float32)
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


def ortho(disp: np.ndarray, crop: tuple, shot: dict, eu, ev, U: float, V: float, T: float, skip=(), curve=None) -> dict:
    """Картата на височините над масата (мм) по изгледа: {"Z" [u, v], "M" (къде има детайл), "step", "outer" (самото
    очертание без перспективата)}. T: размерът на детайла към телефона. skip: отворите (пиксели), през които се вижда
    масата. curve: поправката на височините (anchor). Височината 0 е масата около детайла, T - най-близкото от него; разстоянието до телефона - от мярката."""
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
    zc = fpx * math.sqrt(U * V / max(np.ptp(oq @ eu) * np.ptp(oq @ ev), 1e-9)) + T

    def height(v):
        k = (1 / (zc - T) - 1 / zc) / (high - table)
        h = np.clip(zc - 1 / np.maximum(1 / zc + k * (v - table), 1e-9), 0, T)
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
    hq = height(dq)
    r = (zc - hq) / fpx
    u, v = ((q @ eu) * r - a0) * su, ((q @ ev) * r - b0) * sv
    step = max(U, V) / GRID
    nu, nv = max(4, round(U / step)), max(4, round(V / step))
    iu, iv = np.floor(u / U * nu).astype(int), np.floor(v / V * nv).astype(int)
    ok = (iu >= 0) & (iv >= 0) & (iu < nu) & (iv < nv)
    order = np.argsort(hq[ok], kind="stable")
    Z = np.full((nu, nv), np.nan, np.float32)
    Z[iu[ok][order], iv[ok][order]] = hq[ok][order]  # по-високото накрая: то закрива по-ниското
    Z, M = filled(Z, T)
    cam = {"fpx": fpx, "zc": zc, "a0": a0, "b0": b0, "su": su, "sv": sv, "table": table, "high": high, "curve": curve}
    return {"Z": Z, "M": M, "step": (U / nu, V / nv), "outer": flat, "ratio": su / sv, "cam": cam, "T": T, "U": U,
            "V": V}  # fmt: skip


SHADOW = {0.09: 0.0, 0.05: 0.006, 0.14: 0.01, None: 0.03}  # {праг: с колко по-добре трябва да пасне мярката}
# до толкова (дял от височината) над масата точно до това място: сянката, влязла в очертанието
SHADOW_MOST = 0.35  # повече от толкова от детайла не е сянка, а тънка основа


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
                found.setdefault(k, []).append((spread - 0.02 * T * min(1.0, len(got) / n), z))
    for k in list(found):
        if not info[k]["flat"]:
            # Извита по ос, по която отстрани не се вижда права: цилиндър (прав е само по другата си ос).
            if k in loose or any(b > BOW * T and i not in sure.get(k, ()) for i, b in enumerate(info[k]["bows"])):
                del found[k]
            else:
                info[k]["flat"], info[k]["level"] = True, info[k]["mid"]
    known = sorted((info[k]["level"], min(v)[1]) for k, v in found.items())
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
        r["level"] = min(found[k])[1] if k in found else float(np.interp(r["level"], xs, zs))
        r["seen"] = k in found
        r["mid"], r["low"] = (float(np.interp(r[q], xs, zs)) for q in ("mid", "low"))
    return xs, zs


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

    def grow(R: np.ndarray, k: int, depth: int, above: float | None = None) -> dict:
        level, flat = info[k]["level"], info[k]["flat"]
        if not flat and above is not None and info[k]["mid"] < above - tol and info[k]["sag"] <= BOW * T:  # отвор: мрежата го вижда като купа
            level, flat = info[k]["low"], True
        same = [j for j in info if j == k or (info[j]["flat"] == info[k]["flat"] and abs(info[j]["level"] - level) <= tol)]
        B = R & np.isin(lab, same)
        node = {"mask": R, "level": level, "flat": flat, "base": B, "kids": [], "seen": info[k].get("seen")}
        if depth > 6:
            return node
        width = 2 * float(ndimage.distance_transform_edt(np.pad(R, 1)).max()) * max(m["step"])
        pit = above is not None and level < above and width < NARROW * (above - level)
        rest = ndimage.binary_opening(R & ~B, iterations=1) & (lab > 0)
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
NARROW = 1.6  # отвор, по-тесен от толкова дълбочини: дъното му не се вижда цяло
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
    for a0, a1, b0, b1 in {(a0, a1, b0, b1), (min(a0, x0), max(a1, x1), min(b0, y0), max(b1, y1))}:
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
    from . import fit

    if best[1] is not None and best[1]["t"] == "rect" and best[0] >= need - 0.12 and (touch or cover is not None):
        return best[1] | {"touch": touch, "score": best[0]}  # до ръба и до по-високото областта е назъбена
    if touch:  # по ръба на детайла формата излиза извън него: очертанието му я отрязва
        poly = spill(poly, U, V, touch)
    free = fit.shaped_hole(np.asarray(poly.exterior.coords)[:-1])
    if free is None:
        return best[1] | {"touch": touch, "score": best[0]}
    return free | {"touch": touch, "score": best[0], "free": True}


OPEN_END = 0.03  # канал, който спира на по-малко от толкова (дял от размера) от ръба: има ли там стена, казва картата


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
        self.steps: list | None = None

    def start(self) -> None:
        """Оттук нататък се помни всяка стъпка: може да се види формата без някоя от тях."""
        self.steps, self.first, self.without = [], self.occ.copy(), set()

    def replay(self, skip: int | None) -> None:
        """Формата наново без стъпка skip (и тя остава махната); None: връща последно махнатата."""
        if skip is None:
            self.without.discard(self.last)
        else:
            self.last = skip
            self.without.add(skip)
        steps, self.steps = self.steps, None
        self.occ = self.first.copy()
        for i, (what, args) in enumerate(steps):
            if i not in self.without:
                getattr(self, what)(*args)
        self.steps = steps

    def raster(self, axis: str, polys: list) -> np.ndarray:
        a, b = D.plane_axes(axis)
        ka, kb = self.n[a] / self.size[a], self.n[b] / self.size[b]
        im = Image.new("L", (self.n[a] * 3, self.n[b] * 3), 0)
        draw = ImageDraw.Draw(im)
        for p in polys:
            draw.polygon([(u * ka * 3, v * kb * 3) for u, v in p], fill=1)
        big = np.asarray(im, np.float32).T
        return big.reshape(self.n[a], 3, self.n[b], 3).mean((1, 3)) >= 0.5

    def view(self, axis: str) -> np.ndarray:
        return np.moveaxis(self.occ, "xyz".index(axis), 2)

    def keep(self, axis: str, mask: np.ndarray) -> None:
        if self.steps is not None:
            self.steps.append(("keep", (axis, mask)))
        self.view(axis)[~mask] = False

    def cut(self, axis: str, sign: int, mask: np.ndarray, depth: float | None) -> None:
        if self.steps is not None:
            self.steps.append(("cut", (axis, sign, mask.copy(), depth)))
        n = self.n[axis]
        k = n if depth is None else int(round(depth / self.size[axis] * n))
        if k <= 0:
            return
        part = np.s_[n - k:] if sign > 0 else np.s_[:k]
        v = self.view(axis)
        v[..., part] &= ~mask[..., None]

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


def available() -> bool:
    from .. import depth as DP

    return DP.MODEL.exists()


_net = None
_net_lock = threading.RLock()  # една мрежа (1,3 GB) и едно смятане наведнъж


def release() -> None:
    global _net
    with _net_lock:
        _net = None


def network():
    """Мрежата за дълбочина за едно четене (1,3 GB): освобождава се след него (read)."""
    global _net
    from .. import depth as DP

    if _net is None:
        _net = DP.session()
    return lambda im: DP.disparity(_net, im)


def warm(job: Path, sh: dict, paths: dict) -> None:
    """Дълбочината на всички снимки, запазена на диска, докато човекът мери общите размери."""
    try:
        for name in ORDER:
            if name in sh and paths.get(name):
                disparity(job, name, paths[name], sh[name], network)
    finally:
        release()


def read(job: Path, sh: dict, lay: dict, paths: dict, L: float, W: float, H: float) -> dict:
    """{снимка: картата ѝ с "axis", "sign", "face", "view"} за снимките, които пасват на мерките."""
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
        if not 1 / P.RATIO_WARN <= first["ratio"] <= P.RATIO_WARN:
            continue  # друга страна или част от детайла: височините от нея биха изрязали здраво място
        out[name] = placed(first, o, shot, disp, crop) | {"name": name}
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


def placed(m: dict, o: dict, shot: dict, disp, crop) -> dict:
    eu, ev = np.asarray(o["eu"], float), np.asarray(o["ev"], float)
    axis = AXIS[o["view"]]
    sign = P.NEAR[o["view"]][1] * (-1 if eu[0] * ev[1] - eu[1] * ev[0] < 0 else 1)
    return m | {"view": o["view"], "axis": axis, "sign": sign, "face": FACE[(axis, sign)], "eu": eu, "ev": ev,
                "shot": shot, "disp": disp, "crop": crop}  # fmt: skip


def remade(m: dict, eu=None, ev=None, skip=None, curve=None) -> dict:
    """Картата на същата снимка наново: с други оси, без пикселите през отворите skip или с поправени височини."""
    o = {"view": m["view"], "eu": m["eu"] if eu is None else eu, "ev": m["ev"] if ev is None else ev}
    skip = m.get("skip", ()) if skip is None else skip
    got = ortho(m["disp"], m["crop"], m["shot"], o["eu"], o["ev"], m["U"], m["V"], m["T"], skip, curve)
    return placed(got, o, m["shot"], m["disp"], m["crop"]) | {"skip": skip, "name": m["name"]}


def turned(m: dict, fu: bool, fv: bool) -> dict:
    """Същата снимка, прочетена с обърнати посоки по u и/или по v (едно обръщане: това е срещуположната стена)."""
    return remade(m, -m["eu"] if fu else m["eu"], -m["ev"] if fv else m["ev"])


# --- Нивата в описанието ------------------------------------------------------------------------------------------------------


def hole_mm(m: dict, pts) -> Polygon:
    """Отвор от снимката (пиксели) в мм на изгледа, на височината на ръба му."""
    pts = np.asarray(pts, float)
    cam, T = m["cam"], m["T"]
    w, h_img = m["shot"]["size"]
    disp, crop = m["disp"], m["crop"]
    k = np.array([disp.shape[1] / (crop[2] - crop[0]), disp.shape[0] / (crop[3] - crop[1])])
    c = pts.mean(0)
    far = np.linalg.norm(pts - c, axis=1, keepdims=True)
    rim = ((c + (pts - c) * (1 + 4 / k.mean() / np.maximum(far, 1e-6)) - crop[:2]) * k).astype(int)
    rim = np.clip(rim, 0, [disp.shape[1] - 1, disp.shape[0] - 1])
    v = float(np.percentile(disp[rim[:, 1], rim[:, 0]], 60))
    zc = cam["zc"]
    slope = (1 / (zc - T) - 1 / zc) / (cam["high"] - cam["table"])
    h = float(np.clip(zc - 1 / max(1 / zc + slope * (v - cam["table"]), 1e-9), 0, T))
    h = h if cam["curve"] is None else float(np.interp(h, *cam["curve"]))
    q = np.c_[pts[:, 0] - w / 2, h_img / 2 - pts[:, 1]] * (zc - h) / cam["fpx"]
    return Polygon(np.c_[(q @ m["eu"] - cam["a0"]) * cam["su"], (q @ m["ev"] - cam["b0"]) * cam["sv"]]).buffer(0)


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


WEAK = 0.72  # формата обяснява толкова от областта: иначе е грешка на картата
TABLE = 0.1  # област до ръба, по-ниска от толкова (дял от височината): масата до детайла
SIDE_STEP = 0.06  # отвор насред страничната стена е дълбок поне толкова от размера натам
DEEP = 0.22  # дъно под толкова от височината: може да е проходен (решава другата снимка)
NO_BOTTOM = 0.12  # без снимка отдолу: проходен е, ако дъното е под толкова
THROUGH_RIM = 0.10  # дъното е поне толкова (дял от размера) под ръба: там има отвор или джоб
WIDE_PIT = 0.35  # отвор, широк поне толкова от дълбочината: мрежата вижда дъното му и се вярва, че не е проходен
AI_FLOOR = 0.3  # там дъното е по-високо от толкова: не е масата


class Reader:
    """Нивата от картите -> елементи на описанието `d`, стена след стена."""

    def __init__(self, d: dict, maps: dict, views: dict):
        self.d, self.maps, self.views = d, maps, views
        self.model = Model(*(D.value(d, k) for k in ("L", "W", "H")))
        self.report: list[str] = []
        self.depths: dict[tuple, list] = {}
        self.new: list[dict] = []
        self.through: dict[str, list] = {"x": [], "y": [], "z": []}
        self.deep: list[tuple] = []
        self.round: list[tuple] = []
        self.where = "z"
        self.spots: dict[tuple, tuple] = {}

    # Отворите, намерени по цвят на снимката.

    def check_through(self) -> None:
        """Отворите от снимката отгоре се намират наново с нивата (кръг вместо свободна форма, зенкерът отделно), а
        ненамерените се връщат накрая. Отстрани остават тези, които картата не опровергава."""
        d, keep = self.d, []
        self.flat = []
        for f in d["features"]:
            if f["t"] not in ("hole", "rect", "slot") or f.get("depth") or f.get("open"):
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
        self.visit(m, root, None)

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
        if lower and node["flat"] and self.needed(m, node, parent):
            self.cut(m, node, parent is None)
        for k in node["kids"]:
            self.visit(m, k, node)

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
                self.model.cut(axis, sign, mask, T - k["level"])
        return k["ids"]

    def cut(self, m: dict, node: dict, whole: bool) -> None:
        if not whole and self.shapes(m, node) and node["shape"]["touch"]:
            wide = 2 * float(ndimage.distance_transform_edt(np.pad(node["mask"], 1)).max()) * max(m["step"])
            if node["score"] < WEAK or (not node["seen"] and wide < 0.06 * max(m["U"], m["V"])):
                return  # назъбеният ръб на очертанието, а не стъпало
        for s in [None] if whole else self.shapes(m, node):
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
                if not s["touch"] and (photo or other is not None and self.pit(other, small)):  # и от другата страна е отвор
                    self.add(m, s, None)
                    self.model.cut(axis, sign, mask, None)
                    self.through[axis].append(small)
                    return
                wall = self.model.wall(axis, sign, mask)
                if wall is not None and wall[0] < 0.45 * T and not s["touch"]:  # прозорец в стената на кутия: само през нея
                    self.window(m, s, mask, wall)
                    return
            elif not s["touch"]:
                f = self.add(m, s, depth)
                self.deep.append((f, m, s, node["level"], mask, self.model.view(axis)[mask].copy()))
                self.model.cut(axis, sign, mask, None if node["level"] < DEEP * T else depth)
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
        self.model.cut(axis, sign, mask, depth)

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
        for f, m, s, level, mask, was in self.deep:
            poly = polygon_of(s)
            same = next((q for q in pits if overlap(polygon_of(q), poly) > 0.5), None)
            size = 1.0 if same is None else math.sqrt(poly.area / polygon_of(same).area)
            if same is not None and size > 1.25:
                back = self.model.view("z")
                back[mask] = was
                self.model.cut("z", m["sign"], mask, m["T"] - level)
                inner = polygon_of(same)
                near = math.hypot(s["u"] - same["u"], s["v"] - same["v"]) < 0.3 * math.sqrt(poly.area)
                spot = dict(same, u=s["u"], v=s["v"]) if near and s["t"] == same["t"] == "hole" else same
                self.add(m, spot, None)
                self.model.cut("z", 1, self.model.raster("z", [inner.exterior.coords]), None)
                self.through["z"].append(polygon_of(spot))
                continue
            through = same is not None if under is not None else level < NO_BOTTOM * m["T"]
            if through or (level < DEEP * m["T"] and under is not None and self.pit(under, poly)):
                f.pop("depth", None)
                self.model.cut("z", 1, mask, None)
                self.through["z"].append(poly)
                continue
            back = self.model.view("z")
            back[mask] = was
            self.model.cut("z", m["sign"], mask, m["T"] - level)
        self.deep = []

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
                                                                                     if k not in ("touch", "score")})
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
                    if {f"{key}-", f"{key}+"} <= set(s["touch"]):  # от край до край: размерът е общият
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
                    thick = T - deep[layer["id"]]
                    put(layer, thick, None, "thick", "Дебелина на по-ниската част",
                        f"Измерете колко е дебела по-ниската част{where}",
                        "С външните челюсти на шублера, в края на детайла.")  # fmt: skip
                    used = {i for v in d["views"].values() if v and not v.get("off") for p in v["pts"] for i in p[:2]}
                    same = [s["dim"] for i, s in d["levels"].items() if i in used and s["axis"] == axis
                            and s["from"] == ("start" if sign > 0 else "end")
                            and abs(D.value(d, s["dim"]) - thick) <= near]  # fmt: skip
                    if same:  # същото стъпало вече е ниво в очертанието отстрани: един размер
                        layer["depth"] = min(same, key=lambda i: abs(D.value(d, i) - thick))

    # Всичко.

    def run(self) -> dict:
        d, model, views = self.d, self.model, self.views
        self.check_through()
        if "top" in views:
            model.keep("z", model.raster("z", [views["top"]["outer"]]))
        for axis, polys in self.through.items():
            for p in polys:
                model.cut(axis, 1, model.raster(axis, [p.exterior.coords]), None)
        flat = sorted((n for n, m in self.maps.items() if m["axis"] == "z"), key=lambda n: n != "top")
        for name in flat:
            self.face(self.maps[name])
            if name == "top":
                if "bottom" in self.maps:
                    under = self.maps["bottom"] = self.turned_under(self.maps["bottom"])
                    under["root"] = self.trees(under)
                self.settle()
        self.settle()
        self.missed(True)
        if "top" in self.maps:
            self.fourth(self.maps["top"])
        self.gaps = {}
        kept = {}
        model.start()
        for view, axis in (("side", "y"), ("end", "x")):
            if view in views and not self.explained(axis, view):
                kept[axis] = len(model.steps)
                model.keep(axis, self.with_edges(axis, model.raster(axis, [views[view]["outer"]])))
        sides = [n for n, m in self.maps.items() if m["axis"] != "z"]
        for name in sides:
            self.maps[name] = self.best_turn(self.maps[name])
        for name in sides:
            self.where = name
            if name != sides[0]:  # отворите от предишните стени вече са във формата: по тях личи кое е горе
                self.maps[name] = self.best_turn(self.maps[name])
            self.face(self.maps[name])
            self.fourth(self.maps[name])
            self.windows(self.maps[name])
        self.missed(False)
        for view, axis in (("side", "y"), ("end", "x")):
            if axis in kept:  # самото очертание е рязало: излишно е само ако и без него формата е същата
                model.replay(kept[axis])
            if view in views and self.explained(axis, view):
                a, b = D.VIEW_AXES[view]
                d["views"][view] = {"pts": D.box(a, b)}
                kept.pop(axis, None)
            elif axis in kept:
                model.replay(None)
        self.complete()
        self.beside()
        share(d, self.new)
        grouped(d)
        D.unused_cleanup(d)
        return d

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
            self.model.cut(axis, m["sign"], self.model.raster(axis, [disc.exterior.coords]), deep)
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
        self.model.cut(m["axis"], m["sign"], mask, depth)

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
            s = primitive(poly, m["U"], m["V"], None, max(m["step"]))
            if s.get("free") or any(overlap(polygon_of(s), t) > 0.1 for t in self.through[axis]):
                continue
            mask = self.model.raster(axis, [polygon_of(s).exterior.coords])
            wall = self.model.wall(axis, sign, mask)
            if wall is None or wall[0] > 0.25 * T:
                continue
            self.window(m, s, mask, wall)

    def with_edges(self, axis: str, mask: np.ndarray) -> np.ndarray:
        """Очертанието отстрани с тънките ивици по края, които то би отрязало, а отгоре там се вижда материал до същата
        височина: по-далечната част (ребро зад стена) на снимката отстрани изглежда по-тясна."""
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
            if np.median(seen) >= z.stop - 0.06 * high:
                out |= parts == i
        return out

    def explained(self, axis: str, view: str) -> bool:
        """Очертанието отстрани вече следва от другите: разликата е само по ръба. Свободната крива е по-неточна от
        нивата, а и почти слепените ѝ повърхности провалят строенето: там разликата може да е двойна."""
        outer = self.views[view]["outer"]
        slack = 2.0 if self.d["views"].get(view, {}).get("curve") else 1.0
        # Очертанието само маха: сянката, влязла в него между ребрата, не е причина да остане.
        diff = self.model.shadow(axis) & ~self.with_edges(axis, self.model.raster(axis, [outer]))
        gap = 2 * float(ndimage.distance_transform_edt(np.pad(diff, 1)).max()) * self.model.h
        self.gaps[axis] = round(gap, 2)
        return gap <= slack * max(EXPLAINED * max(self.model.size.values()), 1.0)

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
EXPLAINED = 0.022  # разликата е по-тънка от толкова (дял от най-големия размер)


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
SAME_PLACE = 0.02  # и разстояния до ръба (дял от размера, или 0,6 мм): четирите отвора са на еднакво от краищата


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

            def put(g, mean, fs=fs, field=field):
                first = g[0][0]
                d["dims"][first]["v"] = d["dims"][first]["est"] = round(mean, 2)
                ids = {k for k, _ in g}
                n = sum(f[field] in ids for f in fs)
                d["dims"][first]["name"] += f" ({n} бр.)"
                for f in fs:
                    if f[field] in ids:
                        f[field] = first

            other = {"w": "h", "h": "w"}.get(field)
            rows: dict = {}
            for f in fs:  # ребра и канали в редица (еднакви по дължина) са еднакви и по дебелина
                rows.setdefault(f.get(other) if t == "rect" and other else None, []).append(f)
            for key, row in rows.items():
                near = ROW_SIZE if key in D.OVERALL and len(row) >= 3 else SAME_SIZE
                merge([(f[field], D.value(d, f[field])) for f in row], lambda v, near=near: max(near * v, 0.5), put)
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


FREE = 60  # свободната форма е толкова ъгъла


def straight(poly: Polygon, U: float, V: float) -> np.ndarray | None:
    """Очертанието само от прави (профилът на скоба с ребро), ако то наистина е такова: малко ъгли, без дъги. Всяка
    права минава през средата на точките си, а почти хоризонталните и вертикалните са точно такива."""
    size = max(U, V)
    q = poly.simplify(0.014 * size)
    pts = np.asarray(q.exterior.coords)[:-1]
    if not 4 <= len(pts) <= 70:
        return None
    a = np.diff(np.r_[pts[-1:], pts, pts[:1]], axis=0)
    turn = np.degrees(np.arctan2(a[:-1, 0] * a[1:, 1] - a[:-1, 1] * a[1:, 0], (a[:-1] * a[1:]).sum(1)))
    for most, row in ((40, 2), (56, 3)):  # поредица от леки завои в една посока е дъга; два по 45 градуса са скосен ъгъл
        side = np.where((np.abs(turn) > 8) & (np.abs(turn) < most), np.sign(turn), 0)
        long = np.hypot(*a[1:].T) > 0.05 * size
        if any(all(np.roll(side, -i)[j] == side[j] != 0 and np.roll(long, -i)[j] for i in range(row)) for j in range(len(side))):
            return None
    ring = np.asarray(poly.segmentize(size / 400).exterior.coords)[:-1]
    n = len(pts)
    ends = np.roll(pts, -1, 0)
    way = ends - pts
    length = np.hypot(*way.T)
    rel = ring[:, None] - pts[None]
    t = np.clip((rel * way).sum(2) / np.maximum(length**2, 1e-9), 0, 1)
    far = np.linalg.norm(rel - t[..., None] * way, axis=2)
    mine = far.argmin(1)
    lines = []  # (точка, посока, дължина, по оста ли е)
    for i in range(n):
        on = ring[(mine == i) & (t[:, i] > 0.12) & (t[:, i] < 0.88)]
        on = on if len(on) >= 3 else np.array([pts[i], ends[i]])
        ax = int(np.argmax(np.abs(way[i])))
        slant = abs(way[i][1 - ax])  # късият ръб е наклонен само защото ъглите му са размазани
        flat = slant < 0.13 * abs(way[i][ax]) or (slant < 0.03 * size and slant < 0.4 * abs(way[i][ax]))
        d = np.eye(2)[ax] * np.sign(way[i][ax]) if flat else way[i] / length[i]
        if not flat and length[i] < 0.05 * size and n > 4:
            continue  # късата чупка в ъгъла е размазване
        lines.append((np.median(on, 0) if flat else on.mean(0), d, length[i], flat))
    i = 0
    while i < len(lines) and len(lines) > 3:  # съседни на една линия
        (p1, d1, l1, f1), (p2, d2, l2, f2) = lines[i - 1], lines[i]
        gap = abs(d1[0] * (p2 - p1)[1] - d1[1] * (p2 - p1)[0])
        if d1 @ d2 > 0.99 and gap < 0.014 * size:
            lines[i - 1] = ((p1 * l1 + p2 * l2) / (l1 + l2), d1 if l1 >= l2 else d2, l1 + l2, f1 and f2)
            lines.pop(i)
            i = 0
            continue
        i += 1
    out = []
    for (p1, d1, l1, _), (p2, d2, l2, _) in zip(lines, lines[1:] + lines[:1]):
        cross = d1[0] * d2[1] - d1[1] * d2[0]
        if abs(cross) > 0.1:
            r = p2 - p1
            out.append(p1 + d1 * (r[0] * d2[1] - r[1] * d2[0]) / cross)
        else:  # успоредни: стъпало между тях
            c = p1 + d1 * l1 / 2
            out += [c, p2 + d2 * float((c - p2) @ d2)]
    got = Polygon(out) if len(out) >= 3 else None
    if got is None or not got.is_valid or len(out) > 44 or iou(got, poly) < 0.94:
        return None
    if got.exterior.hausdorff_distance(poly.exterior) > 0.045 * size:
        return None
    return np.clip(np.array(out), 0, [U, V])


def better_views(views: dict, maps: dict) -> dict:
    """Очертанията, върнати на мястото си с височината на всяка точка (без перспектива), където са по-прости от
    намерените само от снимките отстрани."""
    from .fit import corners

    def cost(outer, U, V, view) -> float:
        """Колко е сложно и колко се различава от очертанията без перспектива на всички снимки на изгледа."""
        cs = corners(np.asarray(outer), U, V)
        poly = Polygon(outer).buffer(0)
        far = [1 - iou(poly, q) for q in seen.get(view, [])]
        return (FREE if cs is None else len(cs) + 0.1 * sum(1 for c in cs if c[2] > 0)) + 150 * float(np.mean(far or [0]))

    seen: dict[str, list] = {}
    for m in maps.values():
        q = outline_of(m["M"], m)
        off = {n["name"]: abs(math.log(n["ratio"])) for n in maps.values() if n["view"] == m["view"]}
        if q is not None and (off[m["name"]] < 0.1 or off[m["name"]] == min(off.values())):
            seen.setdefault(m["view"], []).append(q)

    out = {k: dict(v) for k, v in views.items()}
    for view, v in out.items():
        best = cost(v["outer"], v["U"], v["V"], view)
        for m in maps.values():
            if m["view"] != view:
                continue
            for own, got in ((True, Polygon(m["outer"]).buffer(0)), (False, outline_of(m["M"], m))):
                if got is None or got.is_empty:
                    continue
                got = P.largest(got)
                x0, y0, x1, y1 = got.bounds
                got = affinity.translate(got, -x0, -y0)
                got = affinity.scale(got, m["U"] / (x1 - x0), m["V"] / (y1 - y0), origin=(0, 0))
                ring = np.asarray(got.exterior.coords)[:-1]
                if len(ring) < 8 or iou(got, Polygon(v["outer"]).buffer(0)) < 0.4:
                    continue
                for ring in filter(None.__ne__, (ring, straight(got, m["U"], m["V"]))):
                    c = cost(ring, m["U"], m["V"], view)
                    if c < (best if own else min(best, FREE)):  # от картата - само права форма: ръбът ѝ е назъбен
                        best = c
                        v["outer"], v["each"] = ring, [ring]
        v["blind"] = []
    return out


def apply(d: dict, maps: dict, views: dict) -> dict:
    """Описанието с нивата от картите; при грешка - без тях."""
    return Reader(d, maps, views).run()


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
