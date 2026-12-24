"""Поставка за рафт (чекмедже) с гнезда за инструменти: една снимка отгоре на всички инструменти и мерките на рафта.
Всеки инструмент получава гнездо по очертанието си (с хлабина и два полукръгли изреза за пръстите, както в кутията,
app/box.py), дълбоко колкото е дебел той, така че лежи наравно с горната страна. Гнездата се подреждат сами в
поставка с размера на рафта (без хлабината SHELF_PLAY, за да влиза), а в приложението потребителят ги мести и върти
където иска (layout, check_layout); сървърът проверява, че не се застъпват и не излизат до ръба.

Инструментите на снимката: IS-Net намира открояващото се (както в инженерния режим), всяко отделно петно е един
инструмент и се изрязва наново отблизо, за точен ръб. Докосване поправя: върху очертание го маха (сянка, лист),
другаде изрязва пропуснатия инструмент под пръста (MobileSAM, както поправката в инженерния режим).

Мащабът: под инструментите може да има лист на квадратчета от GRID_MM. Тогава размерите се четат от квадратчетата
(grid), без мерене: посоката на линиите и стъпката им по участъци от снимката, така че и лек наклон на телефона (по-
едри квадратчета от едната страна) се поправя. Иначе приложението пита дължината и ширината на всеки инструмент и
очертанието се мащабира по тях, както в кутията. Дебелината на всеки се пита винаги: от нея е дълбочината на гнездото.

Пази се в задачата (shelf/tools.json, shelf/platform.stl) и като модела ѝ (model.ply, най-дълга страна 100;
истинският размер е real_mm), така че всичко за модел (STL, печат на части, AR, линк) работи и за нея."""

import io
import json
import math
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageDraw
from scipy import ndimage, signal
from skimage import measure
from shapely import affinity
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

from . import box as BX
from . import mesh as M

GRID_MM = 10.0  # страната на квадратчето на листа под инструментите
SHELF_PLAY = 1.0  # мм по-малка от рафта по дължина и ширина: влиза, без да се заклещва
EDGE = 4.0  # мм от гнездата и изрезите до външния ръб
GAP = 3.0  # мм: най-тясната стена между гнездата на два инструмента
GAP_MAX = 30.0  # мм: по-широко разстояние не се търси (празното остава отстрани)
GAP_STEPS = 6  # стъпки на търсенето на разстоянието (точност 0,4 мм)
FLOOR = 2.0  # мм под най-дълбокото гнездо
CELL = 1.0  # мм: растерът за подреждането
TURNS = (0, 90, 180, 270)  # инструментите се подреждат успоредно на страните на рафта
MIN_MM, MAX_MM = 20.0, 1000.0  # рафтът
MIN_TOOL, MAX_TOOL = 3.0, 1000.0  # дължина и ширина на инструмент
MIN_DEPTH, MAX_DEPTH = 0.5, 150.0  # дебелина на инструмент
MAX_TOOLS = 40
MIN_PART = 0.0015  # петно под толкова от снимката е шум (сянка, драскотина), не инструмент
SURFACE = 0.8  # петно, по-широко или по-високо от толкова от кадъра, е повърхността (листът), не инструмент
MARGIN = 0.3  # поле около инструмента при второто изрязване, в размери на инструмента
SAME = 0.5  # две изрязвания, които се припокриват толкова, са един инструмент
TOP_HALF = 0.5  # поправка на перспективата: очертанието е като на височина толкова от дебелината (виж grid_sizes)


class ShelfError(Exception):
    pass


# --- Инструментите на снимката -------------------------------------------------------------------------------------


def parts(soft: np.ndarray) -> list[np.ndarray]:
    """Отделните петна (маски) от картата на IS-Net, без шума и повърхността под инструментите."""
    hard = ndimage.binary_opening(soft > 127, iterations=1)
    lab, n = ndimage.label(hard)
    h, w = hard.shape
    out = []
    for k, sl in enumerate(ndimage.find_objects(lab), start=1):
        m = lab[sl] == k
        if m.sum() < MIN_PART * h * w:
            continue
        if (sl[1].stop - sl[1].start) > SURFACE * w or (sl[0].stop - sl[0].start) > SURFACE * h:
            continue
        full = np.zeros_like(hard)
        full[sl] = m
        out.append(full)
    return out


def outline_of(field_: np.ndarray, off) -> list[list[float]]:
    from .cad import vision as VI

    outer, _ = VI.contours(field_)
    return np.round(outer + np.asarray(off, float), 2).tolist()


def refine(sess, im: Image.Image, part: np.ndarray, k: int) -> list[list[float]] | None:
    """Инструментът от петното (маска при 1/k от снимката), изрязан наново отблизо: (очертание в пиксели) или None."""
    from . import segment as S
    from .cad import vision as VI

    W, H = im.size
    ys, xs = np.nonzero(part)
    x0, x1, y0, y1 = xs.min() * k, (xs.max() + 1) * k, ys.min() * k, (ys.max() + 1) * k
    pad = MARGIN * max(x1 - x0, y1 - y0)
    box = (max(0, int(x0 - pad)), max(0, int(y0 - pad)), min(W, int(x1 + pad)), min(H, int(y1 + pad)))
    crop = im.crop(box)
    dist = ndimage.distance_transform_edt(part)
    sy, sx = np.unravel_index(np.argmax(dist), dist.shape)  # най-навътре в петното, не средата (клещи, ключ)
    seed = (sx * k + k / 2 - box[0], sy * k + k / 2 - box[1])
    try:
        soft = S.predict(sess, crop, crop.size).astype(np.float32) / 255.0
        field_, _ = VI.finish(soft, crop, seed)
        outer = outline_of(field_, box[:2])
    except ValueError:
        return None
    poly = Polygon(outer).buffer(0)
    coarse = Polygon(np.c_[xs, ys] * k).convex_hull
    if poly.is_empty or not poly.intersects(coarse):  # отблизо е взело съседа
        return None
    return outer


def find(sess, im: Image.Image) -> list[list[list[float]]]:
    """Очертанията (пиксели) на всички инструменти на снимката."""
    from . import segment as S

    W, H = im.size
    k = 4
    found: list[list[list[float]]] = []
    seen = im
    for look in range(LOOKS):
        soft = S.predict(sess, seen, (max(1, W // k), max(1, H // k)))
        new = []
        for part in parts(soft):
            if look and covers(part, k, found):
                continue
            outer = refine(sess, seen, part, k)
            if outer is None:
                if look:  # при следващ поглед само ясните: иначе шарка от масата става инструмент
                    continue
                cs = [c[:, ::-1] * k for c in measure.find_contours(np.pad(part, 1).astype(float), 0.5)]
                if not cs:
                    continue
                outer = np.round(max(cs, key=len) - k, 2).tolist()  # грубото очертание стига
            if look and not clear(outer, part, k, W, H, found):
                continue
            new.append(outer)
        if not new:
            break
        found = unique(found + new)
        if look + 1 < LOOKS:
            seen = without(im, found)
    return found


LOOKS = 3  # колко пъти се гледа снимката: всеки следващ път без вече намерените (закрити с цвета около тях)
AGREE = 0.7  # при следващ поглед: очертанието отблизо и петното от цялата снимка съвпадат поне толкова (IoU)


def clear(outer: list, part: np.ndarray, k: int, W: int, H: int, found: list) -> bool:
    """Намереното при следващ поглед е инструмент: едно и също отдалеч и отблизо, цяло в кадъра и встрани от вече
    намерените. Когато няма какво друго да види, мрежата посочва закритите места: те изместваха истинските очертания."""
    from .cad import vision as VI

    if VI.touches(np.asarray(outer), (W, H)):
        return False
    shape = Polygon(outer).buffer(0)
    if any(shape.intersects(Polygon(o).buffer(0)) for o in found):
        return False
    near = Image.new("1", part.shape[::-1])
    ImageDraw.Draw(near).polygon([(x / k, y / k) for x, y in outer], fill=1)
    m = np.asarray(near)
    return (m & part).sum() >= AGREE * max(1, (m | part).sum())


def covers(part: np.ndarray, k: int, found: list) -> bool:
    """Петното е върху вече намерен инструмент (закритото му място)."""
    ys, xs = np.nonzero(part)
    box = Polygon([(xs.min() * k, ys.min() * k), (xs.max() * k + k, ys.min() * k), (xs.max() * k + k, ys.max() * k + k),
                   (xs.min() * k, ys.max() * k + k)])  # fmt: skip
    for o in found:
        p = Polygon(o).buffer(0)
        if not p.intersects(box):
            continue
        im = Image.new("1", part.shape[::-1])
        ImageDraw.Draw(im).polygon([(x / k, y / k) for x, y in o], fill=1)
        if (np.asarray(im) & part).any():
            return True
    return False


def without(im: Image.Image, found: list) -> Image.Image:
    """Снимката без намерените инструменти: мястото им е с цвета на повърхността около тях."""
    k = 8
    size = (max(1, im.width // k), max(1, im.height // k))
    small = np.asarray(im.resize(size, Image.BILINEAR), np.float32)
    cover, coarse = Image.new("L", im.size, 0), Image.new("L", size, 0)
    wide, thin = ImageDraw.Draw(cover), ImageDraw.Draw(coarse)
    pad = round(0.012 * max(im.size))  # и меката сянка около тях
    for o in found:
        grown = Polygon(o).buffer(0).buffer(pad)
        for g in getattr(grown, "geoms", [grown]):
            wide.polygon(list(g.exterior.coords), fill=255)
            thin.polygon([(x / k, y / k) for x, y in g.exterior.coords], fill=255, outline=255)
    _, (iy, ix) = ndimage.distance_transform_edt(np.asarray(coarse) > 0, return_indices=True)
    paint = ndimage.gaussian_filter(small[iy, ix], (4, 4, 0))
    return Image.composite(Image.fromarray(paint.astype(np.uint8)).resize(im.size, Image.BILINEAR), im, cover)


def unique(outlines: list) -> list:
    """Без повторенията (едно изрязване, хванало и съседа) и подредени като текст: по редове отгоре надолу, после
    отляво надясно, за да са номерата на снимката предвидими."""
    polys = [Polygon(o).buffer(0) for o in outlines]
    keep: list[int] = []
    for i in sorted(range(len(polys)), key=lambda i: -polys[i].area):
        p = polys[i]
        if p.is_empty or p.area <= 0:
            continue
        if any(p.intersection(polys[j]).area > SAME * min(p.area, polys[j].area) for j in keep):
            continue
        keep.append(i)
    return [outlines[i] for i in reading_order([polys[i] for i in keep], keep)]


def reading_order(polys: list[Polygon], ids: list[int]) -> list[int]:
    if not polys:
        return []
    cs = [(p.centroid.x, p.centroid.y, (p.bounds[3] - p.bounds[1])) for p in polys]
    row_h = float(np.median([c[2] for c in cs]))
    order = sorted(range(len(polys)), key=lambda i: (cs[i][1], cs[i][0]))
    rows: list[list[int]] = []
    for i in order:
        if rows and abs(cs[i][1] - np.mean([cs[j][1] for j in rows[-1]])) < row_h / 2:
            rows[-1].append(i)
        else:
            rows.append([i])
    return [ids[i] for row in rows for i in sorted(row, key=lambda i: cs[i][0])]


def tapped(models, im: Image.Image, x: float, y: float) -> list[list[float]]:
    """Инструментът под докоснатата точка (пиксели), изрязан с MobileSAM."""
    from .cad import vision as VI

    try:
        field_, _, box = VI.sam_cutout(models, im, [(x, y)])
        return outline_of(field_, box[:2])
    except ValueError as e:
        raise ShelfError("Там не се вижда инструмент: докоснете върху самия инструмент.") from e


# --- Квадратчетата под инструментите -------------------------------------------------------------------------------
# Листът е равнина, снимана под лек наклон: от него до снимката е хомография (перспектива), а не само мащаб. Затова
# по участъци се мерят двете стъпки на квадратчетата (вектори в пиксели, от автокорелацията на участъка) и към тях
# се напасва хомографията от пикселите на снимката до мм върху листа: очертанията стават мм направо, с правилния
# мащаб и в двете посоки навсякъде по снимката (с един мащаб за цялата снимка грешката стигаше 4% по краищата).

GRID_SIDE = 1600  # дългата страна на снимката при търсенето на квадратчетата
GRID_PATCHES = (8, 6, 11)  # участъци по всяка посока: около 6 квадратчета в участък; по-големи размазват (линиите
# се въртят от перспективата), по-малките не стигат за стъпката. Опитват се няколко, остава най-точното.
GRID_MIN_PX = 6.0  # по-ситни квадратчета от това (пиксели) не се различават
GRID_STRONG = 0.25  # повторяемост (автокорелация) на квадратчетата поне толкова
GRID_FIRST = 0.85  # най-малката стъпка с поне толкова от най-силната: 10 мм, а не 20 мм (и не 1 мм на милиметровата)
GRID_PATCH_MIN = 4  # толкова участъка с ясни квадратчета, иначе няма лист
GRID_ASPECT = 1.6  # квадратчетата не изглеждат по-сплескани от това и при наклонен телефон
GRID_WINDOW = 0.3  # върхът при кратното на стъпката се търси в толкова от нея около очакваното
GRID_BLUR = (0.8, 2.5)  # пиксели: размазване преди посоката на линиите; силното скрива милиметровите линии на
# милиметровата хартия (иначе посоката скача), но изтрива и тънките линии на обикновения лист: опитват се и двете
GRID_GOOD = 0.015  # толкова точно напасване стига, без да се опитва още
GRID_TURN = 12.0  # градуса: в участък линиите са до толкова завъртени спрямо цялата снимка (перспектива)
GRID_RMS = 0.03  # хомографията обяснява стъпките на участъците поне с тази точност, иначе листът не е равен/ясен


def line_angle(g: np.ndarray, bg: np.ndarray) -> float | None:
    """Посоката на линиите (градуси, 0..90): най-честата посока на ръбовете извън инструментите."""
    gx, gy = ndimage.sobel(g, 1), ndimage.sobel(g, 0)
    mag = np.hypot(gx, gy)
    sel = bg & (mag > np.percentile(mag[bg], 80)) if bg.sum() > 1000 else None
    if sel is None or sel.sum() < 500:
        return None
    ang = np.degrees(np.arctan2(gy[sel], gx[sel])) % 90.0
    hist, _ = np.histogram(ang, bins=180, range=(0, 90), weights=mag[sel])
    hist = ndimage.gaussian_filter1d(hist.astype(float), 1.5, mode="wrap")
    i = int(np.argmax(hist))
    a, b, c = hist[i - 1], hist[i], hist[(i + 1) % 180]
    shift = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else 0.0
    if hist[i] < 3 * np.median(hist):  # без ясна посока: няма линии
        return None
    return ((i + 0.5 + shift) * 0.5) % 90.0


def period(profile: np.ndarray, valid: np.ndarray) -> float | None:
    """Стъпката (пиксели, с точност под пиксел) на повтарящото се в профила; None без ясно повторение. Първо най-
    малката силна стъпка, после върхът при най-далечното ѝ кратно в профила (n пъти по-точно)."""
    if valid.sum() < 0.6 * len(valid):
        return None
    p = np.where(valid, profile, np.nan)
    trend = ndimage.uniform_filter1d(np.nan_to_num(p, nan=float(np.nanmean(p))), max(9, len(p) // 8))
    x = np.where(valid, profile - trend, 0.0)
    n = len(x)
    full = signal.fftconvolve(x, x[::-1], mode="full")[n - 1:]
    cnt = signal.fftconvolve(valid.astype(float), valid[::-1].astype(float), mode="full")[n - 1:]
    ac = np.where(cnt > 0.4 * n, full / np.maximum(cnt, 1), 0.0)
    if ac[0] <= 0:
        return None
    ac = ac / ac[0]
    lo, hi = int(math.ceil(GRID_MIN_PX)), n // 3
    peaks = [i for i in range(lo, hi) if ac[i] >= ac[i - 1] and ac[i] >= ac[i + 1] and ac[i] > 0]
    if not peaks or max(ac[i] for i in peaks) < GRID_STRONG:
        return None
    best = max(ac[i] for i in peaks)
    p0 = float(next(i for i in peaks if ac[i] >= GRID_FIRST * best))
    m = max(1, int(hi / p0))
    r = max(1, int(GRID_WINDOW * p0))
    c = int(round(m * p0))
    i = c - r + int(np.argmax(ac[c - r:c + r + 1]))
    if not 0 < i < n - 1 or i in (c - r, c + r):
        return p0
    a, b, d = ac[i - 1], ac[i], ac[i + 1]
    shift = 0.5 * (a - d) / (a - 2 * b + d) if (a - 2 * b + d) < 0 else 0.0
    return (i + shift) / m


def angle_near(g: np.ndarray, ok: np.ndarray, deg: float) -> float | None:
    """Посоката на ръбовете (градуси, нормалата на линиите, 0..180) близо до deg: в участъка линиите леко се
    въртят от перспективата."""
    gx, gy = ndimage.sobel(g, 1), ndimage.sobel(g, 0)
    mag = np.hypot(gx, gy)
    sel = ok & (mag > np.percentile(mag[ok], 70)) if ok.sum() > 500 else None
    if sel is None or sel.sum() < 200:
        return None
    ang = (np.degrees(np.arctan2(gy[sel], gx[sel])) - deg + 90.0) % 180.0 - 90.0  # -90..90 около deg
    near = np.abs(ang) < GRID_TURN
    if near.sum() < 100:
        return None
    hist, edges = np.histogram(ang[near], bins=int(4 * 2 * GRID_TURN), range=(-GRID_TURN, GRID_TURN), weights=mag[sel][near])
    hist = ndimage.gaussian_filter1d(hist.astype(float), 1.0)
    i = int(np.argmax(hist))
    if 0 < i < len(hist) - 1:
        a, b, c = hist[i - 1], hist[i], hist[i + 1]
        shift = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) < 0 else 0.0
    else:
        shift = 0.0
    return deg + (edges[i] + edges[i + 1]) / 2 + shift * (edges[1] - edges[0])


def profile_along(g: np.ndarray, ok: np.ndarray, deg: float) -> tuple[np.ndarray, np.ndarray]:
    """Средната яркост по права, перпендикулярна на посоката deg (по колоните на завъртяния участък)."""
    t = math.radians(deg)
    e1, e2 = np.array([math.cos(t), math.sin(t)]), np.array([-math.sin(t), math.cos(t)])
    H, W = g.shape
    cx, cy = W / 2, H / 2
    vv, uu = np.mgrid[0:H, 0:W].astype(np.float32)
    sx = cx + e1[0] * (uu - cx) + e2[0] * (vv - cy)
    sy = cy + e1[1] * (uu - cx) + e2[1] * (vv - cy)
    rg = ndimage.map_coordinates(g, [sy, sx], order=1, mode="nearest")
    good = ((sx >= 0) & (sx <= W - 1) & (sy >= 0) & (sy <= H - 1)
            & (ndimage.map_coordinates(ok.astype(np.float32), [sy, sx], order=0) > 0.5))  # fmt: skip
    cnt = good.sum(0)
    return np.where(cnt > 0, (rg * good).sum(0) / np.maximum(cnt, 1), 0.0), cnt > 0.3 * H


def homography(centres: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, float]:
    """Хомографията G (нормирани пиксели -> мм), чиято производна във всеки участък е измерената там (по ред за x
    и y в мм: нормалата на линиите, разделена на стъпката им). G(p) = A p / (1 + w p): отместването в мм няма
    значение (трябват само размерите)."""
    from scipy.optimize import least_squares

    def jac(q, p):
        A, w = q[:4].reshape(2, 2), q[4:]
        den = 1.0 + p @ w
        return (A * den - np.outer(A @ p, w)) / den**2

    def res(q):
        return np.concatenate([((jac(q, p) - J) / np.linalg.norm(J, axis=1, keepdims=True)).ravel() for p, J in zip(centres, rows)])

    fit = least_squares(res, np.r_[np.mean(rows, 0).ravel(), 0.0, 0.0])
    rms = float(np.sqrt(np.mean(fit.fun**2)))
    A, w = fit.x[:4].reshape(2, 2), fit.x[4:]
    return np.block([[A, np.zeros((2, 1))], [w[None], np.ones((1, 1))]]), rms


def grid(im: Image.Image, tools: list) -> dict | None:
    """Листът на квадратчета под инструментите: {"H": хомографията пиксели на снимката -> мм върху листа, "patches",
    "rms"}; None, ако няма лист (или не е ясен)."""
    k = GRID_SIDE / max(im.size)
    small = im.convert("L").resize((round(im.size[0] * k), round(im.size[1] * k)), Image.BILINEAR)
    g = np.asarray(small, np.float32)
    H, W = g.shape
    mask = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(mask)
    for o in tools:
        d.polygon([(x * k, y * k) for x, y in o], fill=255)
    bg = ~ndimage.binary_dilation(np.asarray(mask) > 0, iterations=max(3, round(0.01 * GRID_SIDE)))
    base = line_angle(ndimage.gaussian_filter(g, 0.8), bg)
    if base is None:
        return None
    best = None
    for blur in GRID_BLUR:
        for n in GRID_PATCHES:
            got = fit_grid(g, bg, base, n, blur, k, im.size)
            if got is not None and (best is None or got["rms"] < best["rms"]):
                best = got
            if best is not None and best["rms"] <= GRID_GOOD:
                return best
    return best


def fit_grid(g: np.ndarray, bg: np.ndarray, base: float, n: int, blur: float, k: float, size) -> dict | None:
    H, W = g.shape
    ph, pw = H // n, W // n
    centres, rows = [], []
    for i in range(n):
        for j in range(n):
            sl = (slice(i * ph, (i + 1) * ph), slice(j * pw, (j + 1) * pw))
            pg, po = g[sl], bg[sl]
            if po.mean() < 0.4:
                continue
            J = []
            for deg in (base, base + 90.0):
                a = angle_near(ndimage.gaussian_filter(pg, blur), po, deg)
                step_ = period(*profile_along(pg, po, a)) if a is not None else None
                if step_ is None:
                    break
                t = math.radians(a)
                J.append(np.array([math.cos(t), math.sin(t)]) * GRID_MM / (step_ / k))  # мм на пиксел на снимката
            if len(J) == 2:
                centres.append([(j + 0.5) * pw / k, (i + 0.5) * ph / k])
                rows.append(np.array(J))
    if len(centres) < GRID_PATCH_MIN:
        return None
    steps = np.array([[1 / np.linalg.norm(r) for r in J] for J in rows])
    if (steps.max(1) / steps.min(1)).max() > GRID_ASPECT:
        return None
    s = float(max(size))
    c = np.array(size, float) / 2
    G, rms = homography((np.array(centres) - c) / s, np.array(rows) * s)
    if rms > GRID_RMS:
        return None
    Nrm = np.array([[1 / s, 0, -c[0] / s], [0, 1 / s, -c[1] / s], [0, 0, 1]])
    return {"H": (G @ Nrm).tolist(), "patches": len(centres), "rms": round(rms, 4)}


def to_mm(gr: dict, pts) -> np.ndarray:
    p = np.asarray(pts, float)
    q = np.asarray(gr["H"]) @ np.c_[p, np.ones(len(p))].T
    return (q[:2] / q[2]).T


def grid_outline(gr: dict, outer_px) -> Polygon:
    """Очертанието в мм върху листа."""
    return Polygon(to_mm(gr, outer_px)).buffer(0)


def sides(poly: Polygon) -> tuple[float, float]:
    """Дългата и късата страна на най-малкия завъртян правоъгълник около очертанието."""
    c = np.asarray(poly.minimum_rotated_rectangle.exterior.coords)[:4]
    a, b = np.linalg.norm(c[1] - c[0]), np.linalg.norm(c[2] - c[1])
    return float(max(a, b)), float(min(a, b))


def camera_mm(gr: dict, f35: float | None, size) -> float:
    """Височината на камерата над листа (мм): фокусното разстояние в пиксели по мм на пиксел в средата на снимката."""
    from .cad.photos import F35_DEFAULT

    fpx = (f35 or F35_DEFAULT) * math.hypot(*size) / 43.27
    c = np.array(size, float) / 2
    o, x, y = to_mm(gr, [c, c + [1, 0], c + [0, 1]])
    dx, dy = x - o, y - o
    return fpx * math.sqrt(abs(dx[0] * dy[1] - dx[1] * dy[0]))


def grid_sizes(gr: dict, outer_px, camera: float, depth: float = 0.0) -> tuple[float, float]:
    """Дължината и ширината на инструмента по квадратчетата. Горната му страна е по-близо до камерата и излиза по-
    едра от истинската (с 5% при 2 см дебелина от 40 см); очертанието е като на половината дебелина (TOP_HALF): за
    плосък инструмент е точно, а за висок остава малко по-голямо, т.е. гнездото е по-хлабаво, никога тясно."""
    L, W = sides(grid_outline(gr, outer_px))
    k = max(0.5, 1.0 - TOP_HALF * depth / camera) if camera > 0 else 1.0
    return L * k, W * k


# --- Задачата: прочитане и поправки ------------------------------------------------------------------------------


def photo(job: Path) -> Path:
    from .cad import service as CAD

    path = CAD.photo_path(job, "top")
    if not path:
        raise ShelfError("Липсва снимката отгоре.")
    return path


def store(job: Path) -> Path:
    out = job / "shelf"
    out.mkdir(exist_ok=True)
    return out / "tools.json"


def key(path: Path) -> list:
    return [path.name, path.stat().st_mtime, path.stat().st_size]


def summary(d: dict) -> dict:
    """За приложението: инструментите (с размерите по квадратчетата, ако има лист) и дали има лист."""
    gr = d.get("grid")
    tools = []
    for i, o in enumerate(d["tools"]):
        t = {"i": i}
        if gr:
            L, W = grid_sizes(gr, o, d.get("camera_mm", 0.0))
            t |= {"L": round(L, 1), "W": round(W, 1)}
        tools.append(t)
    return {"tools": tools, "grid": bool(gr), "stamp": d.get("stamp", 0)}


def read(job: Path) -> dict:
    """Инструментите и квадратчетата на снимката, прочетени веднъж (до нова снимка)."""
    from .cad import service as CAD
    from .cad import vision as VI

    path = photo(job)
    cache = store(job)
    with CAD.lock(job):
        d = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
        if d.get("key") != key(path):
            im = VI.load(path)
            with CAD._busy:
                tools = find(CAD.session(), im)
            if not tools:
                raise ShelfError("На снимката не се виждат инструменти. Снимайте отново: инструментите на светла "
                                 "повърхност, с място между тях.")  # fmt: skip
            touching = [i + 1 for i, o in enumerate(tools) if VI.touches(np.asarray(o), im.size)]
            if touching:
                raise ShelfError("Инструмент стига до ръба на снимката. Снимайте отново от по-високо, така че всички да "
                                 "се виждат целите.")  # fmt: skip
            gr = grid(im, tools)
            d = {"key": key(path), "size": list(im.size), "tools": tools, "grid": gr, "stamp": 0,
                 "camera_mm": camera_mm(gr, VI.focal35(path), im.size) if gr else 0.0}  # fmt: skip
            CAD.write_json(cache, d)
        return d


def tap(job: Path, x: float, y: float) -> dict:
    """Докосване върху снимката (x, y от 0 до 1): върху очертание - махане на инструмента; другаде - изрязване на
    пропуснатия инструмент под пръста."""
    from .cad import service as CAD
    from .cad import vision as VI

    d = read(job)
    W, H = d["size"]
    p = Point(x * W, y * H)
    hit = [i for i, o in enumerate(d["tools"]) if Polygon(o).buffer(0).buffer(0.01 * max(W, H)).contains(p)]
    if hit:
        best = min(hit, key=lambda i: Polygon(d["tools"][i]).buffer(0).area)
        tools = [o for i, o in enumerate(d["tools"]) if i != best]
    else:
        if len(d["tools"]) >= MAX_TOOLS:
            raise ShelfError(f"Най-много {MAX_TOOLS} инструмента на една поставка.")
        models = VI.sam()
        if models is None:
            raise ShelfError("Поправката с докосване още не е налична на сървъра: снимайте отново.")
        im = VI.load(photo(job))
        with CAD._busy:
            outer = tapped(models, im, p.x, p.y)
        if VI.touches(np.asarray(outer), im.size):
            raise ShelfError("Така очертанието стига до ръба на снимката: докоснете самия инструмент, не повърхността.")
        tools = merged(d["tools"], outer, max(W, H))
    with CAD.lock(job):
        d["tools"] = unique(tools)
        d["stamp"] = d.get("stamp", 0) + 1
        CAD.write_json(store(job), d)
    return d


def merged(tools: list, outer: list, side: float) -> list:
    """Изрязаното при докосване, слято с очертанията, които докосва: пропусната част (тънкото жило на отвертката)
    става едно с вече намерената дръжка, а не отделен инструмент."""
    near = 0.004 * side
    new = Polygon(outer).buffer(0)
    touching = [o for o in tools if Polygon(o).buffer(0).distance(new) <= near]
    if not touching:
        return tools + [outer]
    whole = unary_union([new, *(Polygon(o).buffer(0) for o in touching)]).buffer(near).buffer(-near)
    if whole.geom_type != "Polygon":
        whole = max(whole.geoms, key=lambda g: g.area)
    rest = [o for o in tools if not any(o is t for t in touching)]
    return rest + [np.round(np.asarray(whole.exterior.coords)[:-1], 2).tolist()]


OUTLINE_SIDE = 1400


def outline_jpg(job: Path, tool: int | None = None) -> bytes:
    """Снимката с номерираните очертания; с tool - само около този инструмент, другите избледнели."""
    from .cad import render as R
    from .cad import vision as VI

    d = read(job)
    im = VI.load(photo(job))
    box = (0, 0, *im.size)
    if tool is not None:
        if not 0 <= tool < len(d["tools"]):
            raise ShelfError("Няма такъв инструмент.")
        x0, y0, x1, y1 = Polygon(d["tools"][tool]).bounds
        pad = 0.25 * max(x1 - x0, y1 - y0)
        box = (max(0, int(x0 - pad)), max(0, int(y0 - pad)), min(im.size[0], int(x1 + pad)), min(im.size[1], int(y1 + pad)))
        im = im.crop(box)
    k = OUTLINE_SIDE / max(im.size)
    im = im.resize((round(im.size[0] * k), round(im.size[1] * k)))
    dr = ImageDraw.Draw(im)
    w = max(3, round(max(im.size) / 300))
    from PIL import ImageFont

    font = ImageFont.load_default(size=max(18, round(max(im.size) / 28)))
    for i, o in enumerate(d["tools"]):
        if tool is not None and i != tool:
            continue
        xy = [((x - box[0]) * k, (y - box[1]) * k) for x, y in o]
        dr.line(xy + [xy[0]], fill=(20, 20, 20), width=w + 4, joint="curve")
        dr.line(xy + [xy[0]], fill=R.ACCENT, width=w, joint="curve")
        if tool is None:
            c = Polygon(xy).buffer(0).representative_point()
            r = font.size * 0.8
            dr.ellipse((c.x - r, c.y - r, c.x + r, c.y + r), fill=R.ACCENT, outline=(20, 20, 20), width=2)
            dr.text((c.x, c.y), str(i + 1), fill=(20, 20, 20), font=font, anchor="mm")
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=85)
    return buf.getvalue()


# --- Поставката ------------------------------------------------------------------------------------------------------


def pocket_of(item: Polygon) -> tuple[Polygon, list[Polygon]]:
    """Гнездото (с хлабината) и двата изреза за пръсти, както в кутията; item е с дългата страна по x."""
    pocket = item.buffer(BX.CLEARANCE, quad_segs=8)
    fingers = [Point(p).buffer(BX.FINGER, quad_segs=16) for p in BX.finger_spots(pocket)]
    return pocket, fingers


def raster(poly: Polygon) -> tuple[np.ndarray, float, float]:
    """Многоъгълникът в клетки CELL (с част от клетка в повече: подреждането е от сигурната страна) и мм на ъгъла
    на растера."""
    x0, y0, x1, y1 = poly.bounds
    x0, y0 = math.floor(x0 / CELL) * CELL, math.floor(y0 / CELL) * CELL
    w, h = int(math.ceil((x1 - x0) / CELL)) + 1, int(math.ceil((y1 - y0) / CELL)) + 1
    im = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(im)
    for g in getattr(poly, "geoms", [poly]):
        d.polygon([((x - x0) / CELL, (y - y0) / CELL) for x, y in g.exterior.coords], fill=1, outline=1)
    return np.asarray(im, bool), x0, y0


def arrange(shapes: list[Polygon], L: float, W: float, gap: float = GAP) -> list[tuple[float, float, float]]:
    """Къде отива всеки инструмент (завъртане в градуси, dx, dy) в поставка L x W (мм, ъгълът в 0, 0): най-
    големите първо, всеки възможно най-ниско, после най-вляво (на ред), с gap между тях и поне EDGE до ръба;
    накрая всички заедно в средата."""
    m = EDGE - gap / 2  # гнездата с половината стена около тях стигат до толкова от ръба
    gw, gh = int(math.ceil(L / CELL)), int(math.ceil(W / CELL))
    if L - 2 * m <= CELL or W - 2 * m <= CELL:
        raise ShelfError("Рафтът е твърде малък.")
    cols, rows = np.arange(gw) * CELL, np.arange(gh) * CELL
    occ = ~(((rows[:, None] >= m) & (rows[:, None] + CELL <= W - m)) & ((cols[None] >= m) & (cols[None] + CELL <= L - m)))
    placed: dict[int, tuple[float, float, float]] = {}
    for n in sorted(range(len(shapes)), key=lambda n: -shapes[n].area):
        best = None
        for turn in TURNS:
            fp = affinity.rotate(shapes[n], turn, origin=(0, 0)).buffer(gap / 2, quad_segs=8)
            ker, kx, ky = raster(fp)
            kh, kw = ker.shape
            if kh > gh or kw > gw:
                continue
            hits = signal.fftconvolve(occ.astype(np.float32), ker[::-1, ::-1].astype(np.float32), mode="valid")
            ys, xs = np.nonzero(hits < 0.5)
            if not len(ys):
                continue
            score = (ys + kh) * (gw + 1) + xs
            m = int(np.argmin(score))
            if best is None or score[m] < best[0]:
                best = (score[m], turn, int(ys[m]), int(xs[m]), ker, kx, ky)
        if best is None:
            raise ShelfError(f"Инструмент {n + 1} не се побира в рафт {L + SHELF_PLAY:g} x {W + SHELF_PLAY:g} мм. "
                             "Махнете някой инструмент или въведете по-голям рафт.")  # fmt: skip
        _, turn, i, j, ker, kx, ky = best
        occ[i:i + ker.shape[0], j:j + ker.shape[1]] |= ker
        placed[n] = (turn, j * CELL - kx, i * CELL - ky)
    # Всички заедно в средата на поставката.
    moved = [affinity.translate(affinity.rotate(shapes[n], t, origin=(0, 0)), dx, dy) for n, (t, dx, dy) in placed.items()]
    x0, y0, x1, y1 = unary_union(moved).bounds
    sx, sy = (L - x1 - x0) / 2, (W - y1 - y0) / 2
    return [(placed[n][0], placed[n][1] + sx, placed[n][2] + sy) for n in range(len(shapes))]


def spread(shapes: list[Polygon], L: float, W: float) -> list[tuple[float, float, float]]:
    """Подредбата с възможно най-широките еднакви разстояния между инструментите (до GAP_MAX): плътно един до друг
    в средата на голям рафт изглежда като грешка, а мястото е празно."""
    spots = arrange(shapes, L, W, GAP)  # без място и с най-тесните стени: грешка за потребителя
    lo, hi = GAP, GAP_MAX
    for _ in range(GAP_STEPS):
        mid = (lo + hi) / 2
        try:
            spots, lo = arrange(shapes, L, W, mid), mid
        except ShelfError:
            hi = mid
    return spots


def check(L: float, W: float, tools: list[dict]) -> None:
    for v in (L, W):
        if not MIN_MM <= v <= MAX_MM:
            raise ShelfError(f"Рафтът трябва да е от {MIN_MM:g} до {MAX_MM:g} мм.")
    if not tools:
        raise ShelfError("Няма инструменти.")
    if len(tools) > MAX_TOOLS:
        raise ShelfError(f"Най-много {MAX_TOOLS} инструмента на една поставка.")
    for n, t in enumerate(tools, start=1):
        if not MIN_DEPTH <= t["H"] <= MAX_DEPTH:
            raise ShelfError(f"Дебелината на инструмент {n} трябва да е от {MIN_DEPTH:g} до {MAX_DEPTH:g} мм.")
        for v in (t["L"], t["W"]):
            if not MIN_TOOL <= v <= MAX_TOOL:
                raise ShelfError(f"Размерите на инструмент {n} трябва да са от {MIN_TOOL:g} до {MAX_TOOL:g} мм.")


def footprints(outlines: list, tools: list[dict]) -> list[tuple[Polygon, list[Polygon], Polygon]]:
    """(гнездо, изрези за пръсти, двете заедно) за всеки инструмент, в мм, с дългата страна по x."""
    out = []
    for o, t in zip(outlines, tools):
        try:
            item = BX.outline_mm(o, max(t["L"], t["W"]), min(t["L"], t["W"]))
        except BX.BoxError as e:
            raise ShelfError(str(e)) from e
        pocket, fingers = pocket_of(item)
        out.append((pocket, fingers, unary_union([pocket, *fingers])))
    return out


def placed(shape: Polygon, spot) -> Polygon:
    """Формата на мястото ѝ в поставката: завъртяна около началото си с turn градуса и преместена с x, y (мм от
    долния ляв ъгъл на поставката)."""
    turn, x, y = spot
    return affinity.translate(affinity.rotate(shape, turn, origin=(0, 0)), x, y)


SLACK = 0.05  # мм: закръгляването на числата от приложението не е застъпване


def clashes(shapes: list[Polygon], spots: list, PL: float, PW: float) -> list[int]:
    """Кои инструменти (индекси) са по-близо от GAP до друг или от EDGE до ръба на поставката."""
    inner = rect_mm(PL, PW).buffer(-EDGE + SLACK, join_style=2)
    moved = [placed(s, p) for s, p in zip(shapes, spots)]
    bad = {i for i, m in enumerate(moved) if not inner.contains(m)}
    for i, a in enumerate(moved):
        for j in range(i + 1, len(moved)):
            if a.distance(moved[j]) < GAP - SLACK:
                bad |= {i, j}
    return sorted(bad)


def rect_mm(L: float, W: float) -> Polygon:
    return Polygon([(0, 0), (L, 0), (L, W), (0, W)])


def build(outlines: list, tools: list[dict], L: float, W: float, spots: list | None = None) -> dict:
    """Поставката (мм, z нагоре, на плочата). outlines: очертанията в пиксели; tools: {"L", "W", "H"} за всеки;
    spots: (завъртане, x, y) на всеки, както ги е наредил потребителят (без тях - сами, spread)."""
    check(L, W, tools)
    PL, PW = L - SHELF_PLAY, W - SHELF_PLAY
    items = footprints(outlines, tools)
    shapes = [fp for _, _, fp in items]
    if spots is None:
        spots = spread(shapes, PL, PW)
    else:
        if len(spots) != len(items):
            raise ShelfError("Подредбата не е за тези инструменти. Подредете ги отново.")
        if bad := clashes(shapes, spots, PL, PW):
            raise ShelfError(f"Инструмент {', '.join(str(i + 1) for i in bad)} се застъпва с друг или излиза до ръба. "
                             "Преместете го.")  # fmt: skip
    deepest = max(t["H"] for t in tools)
    height = FLOOR + deepest
    cuts = []
    for (pocket, fingers, _), t, spot in zip(items, tools, spots):
        cut = affinity.translate(placed(unary_union([pocket, *fingers]), spot), -PL / 2, -PW / 2)
        for g in getattr(cut, "geoms", [cut]):
            cuts.append(BX.prism(g, height - t["H"], height + 1))
    plate = BX.prism(BX.rounded(-PL / 2, -PW / 2, PL / 2, PW / 2, BX.CORNER), 0, height)
    body = plate.difference(trimesh.boolean.union(cuts) if len(cuts) > 1 else cuts[0])
    if not body.is_watertight:
        raise ShelfError("Поставката не се построи. Проверете мерките.")
    return {"platform": body, "size_mm": [round(PL, 1), round(PW, 1), round(height, 1)],
            "tools": [{"L": round(max(t["L"], t["W"]), 1), "W": round(min(t["L"], t["W"]), 1), "H": round(t["H"], 1)}
                      for t in tools]}  # fmt: skip


def sizes(d: dict, given: list[dict]) -> list[dict]:
    """Мерките на всеки инструмент: въведените, иначе по квадратчетата (с поправката за дебелината)."""
    if len(given) != len(d["tools"]):
        raise ShelfError("Инструментите на снимката се смениха. Проверете ги отново.")
    tools = []
    for n, (o, t) in enumerate(zip(d["tools"], given), start=1):
        if t.get("L") and t.get("W"):
            tools.append({"L": t["L"], "W": t["W"], "H": t["H"]})
        elif d.get("grid"):
            Lg, Wg = grid_sizes(d["grid"], o, d.get("camera_mm", 0.0), t["H"])
            tools.append({"L": Lg, "W": Wg, "H": t["H"]})
        else:
            raise ShelfError(f"Липсват дължината и ширината на инструмент {n}.")
    return tools


LAYOUT_SIMPLIFY = 0.3  # мм: формите за подреждането в приложението (рисуват се, не се печатат)


def layout(job: Path, L: float, W: float, given: list[dict]) -> dict:
    """Подредбата за приложението: размерът на поставката, формата на всеки инструмент (гнездото с изрезите, мм,
    около началото ѝ) и мястото, където го слага автоматичната подредба. Потребителят ги мести и върти оттам."""
    d = read(job)
    tools = sizes(d, given)
    check(L, W, tools)
    PL, PW = L - SHELF_PLAY, W - SHELF_PLAY
    shapes = [fp for _, _, fp in footprints(d["tools"], tools)]
    spots = spread(shapes, PL, PW)
    return {"size": [round(PL, 1), round(PW, 1)], "edge": EDGE, "gap": GAP,
            "tools": [{"shape": np.round(np.asarray(s.simplify(LAYOUT_SIMPLIFY).exterior.coords)[:-1], 1).tolist(),
                       "turn": t, "x": round(x, 1), "y": round(y, 1)} for s, (t, x, y) in zip(shapes, spots)]}  # fmt: skip


def check_layout(job: Path, L: float, W: float, given: list[dict], spots: list) -> dict:
    """Кои инструменти от подредбата на потребителя се застъпват или излизат до ръба (за червеното в приложението)."""
    d = read(job)
    tools = sizes(d, given)
    shapes = [fp for _, _, fp in footprints(d["tools"], tools)]
    if len(spots) != len(shapes):
        raise ShelfError("Подредбата не е за тези инструменти. Подредете ги отново.")
    return {"bad": clashes(shapes, spots, L - SHELF_PLAY, W - SHELF_PLAY)}


def make(job: Path, L: float, W: float, given: list[dict], spots: list | None = None) -> dict:
    """Строи поставката от прочетените инструменти и мерките (на рафта и на всеки инструмент: H винаги, L и W без
    лист на квадратчета) и подредбата на потребителя, записва я и модела на задачата. Връща отчета ѝ."""
    d = read(job)
    parts_ = build(d["tools"], sizes(d, given), L, W, spots)
    out = job / "shelf"
    body = parts_["platform"]
    body.export(out / "platform.stl")
    shown = body.copy()
    shown.apply_translation(-shown.bounds.mean(0) * [1, 1, 0])
    real = float(shown.extents.max())
    shown.apply_scale(100.0 / real)
    tmp = job / "model.ply.part"
    shown.export(tmp, file_type="ply")
    tmp.replace(job / "model.ply")
    info = {"size_mm": parts_["size_mm"], "tools": parts_["tools"], "clearance_mm": BX.CLEARANCE,
            "grid": bool(d.get("grid"))}  # fmt: skip
    (out / "shelf.json").write_text(json.dumps(info))
    return M.report(shown) | {"ai": "shelf", "real_mm": round(real, 2), "object": "", "suitable": True, "shelf": info}


def is_shelf(job: Path) -> bool:
    return (job / "shelf" / "shelf.json").exists()
