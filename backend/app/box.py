"""Кутия за предмет: от една снимка отгоре и мерките на потребителя. Очертанието на предмета (същото изрязване като в
инженерния режим, cad/service.shots, с поправка с докосване) става гнездо в основата на кутията, с хлабина CLEARANCE
навсякъде, така че предметът да влиза, без да се клати. Две полукръгли изрези за пръстите (FINGER) по дългите страни
на гнездото, до дъното му: предметът се хваща отстрани и се вади лесно. Капакът се надява отгоре върху основата
(с хлабина LID_PLAY) и се печата с горната страна на плочата, без подпори; основата се печата, както стои.

Мащабът: дългата и късата страна на очертанието (най-малкият завъртян правоъгълник около него) стават измерените
дължина и ширина. Двете мерки поправят и лекия наклон на телефона, който свива снимката повече в едната посока.
Пази се в задачата (box/base.stl, box/lid.stl) и като модела ѝ (model.ply: двете части една до друга, най-дълга
страна 100, като всеки модел; истинският размер е real_mm), така че всичко за модел (STL, AR, линк) работи и за нея.

Надпис на капака по желание: гравиран (вдлъбнат) в горната страна. Капакът се печата с нея на плочата, така че
изпъкнали букви биха искали подпори, а вдлъбнатите са просто празни места в първите слоеве. Затова в модела за печат
буквите са отдолу и огледални: обърнат върху кутията, капакът се чете нормално."""

import json
import math
from pathlib import Path

import numpy as np
import trimesh
from shapely import affinity, set_precision
from shapely.geometry import Point, Polygon, box as rect
from shapely.ops import unary_union

from . import mesh as M

CLEARANCE = 1.0  # мм около предмета в гнездото (отпечатъците излизат с до 0,3-0,5 мм по-големи навътре)
TOP_PLAY = 0.5  # мм над предмета до капака
FLOOR = 2.0  # мм под гнездото
WALL = 2.4  # мм от гнездото и изрезите до външната стена (6 линии с дюза 0,4)
FINGER = 10.0  # радиус на изреза за пръст (мм): пръст е широк около 16-20 мм
CORNER = 3.0  # радиус на външните ъгли
LID_TOP = 2.0  # дебелина на капака
LID_WALL = 1.6
LID_PLAY = 0.3  # хлабина между полата на капака и основата
LID_SKIRT = 8.0  # колко се надява капакът върху основата
LID_LIFT = 1.0  # при ниска кутия полата свършва толкова над масата: иначе капакът стъпва на нея, а не на основата
GAP = 10.0  # между двете части на плочата
SIMPLIFY = 0.2  # мм: по-гъсто от това очертанието само прави мрежата тежка
MIN_MM, MAX_MM = 3.0, 400.0
TEXT_DEPTH = 0.8  # мм гравиране (4 слоя по 0,2; от капака остават 1,2 мм)
TEXT_MARGIN = 4.0  # мм от вътрешната страна на полата до буквите
TEXT_MIN_H = 5.0  # мм: по-ниски букви от дюза 0,4 излизат нечетливи
TEXT_MAX_H = 25.0  # мм: голям надпис на голям капак изглежда като стикер
TEXT_MAX = 30  # знака
FONT = "DejaVuSans-Bold.ttf"  # идва с matplotlib (свободен лиценз), с кирилица


class BoxError(Exception):
    pass


def outline_mm(outer_px: list, L: float, W: float) -> Polygon:
    """Очертанието от снимката (пиксели) в мм: дългата страна по x, центрирано в началото, мащабирано по двете
    измерени страни."""
    poly = Polygon(outer_px).buffer(0)
    if poly.geom_type != "Polygon" or poly.area <= 0:
        raise BoxError("Очертанието на предмета не се прочете. Снимайте отново.")
    frame = poly.minimum_rotated_rectangle
    c = np.asarray(frame.exterior.coords)[:4]
    sides = [c[1] - c[0], c[2] - c[1]]
    long_side = max(sides, key=np.linalg.norm)
    angle = math.degrees(math.atan2(long_side[1], long_side[0]))
    poly = affinity.rotate(poly, -angle, origin=poly.centroid)
    x0, y0, x1, y1 = poly.bounds
    poly = affinity.scale(poly, L / (x1 - x0), -W / (y1 - y0), origin=((x0 + x1) / 2, (y0 + y1) / 2))  # y на снимката е надолу
    poly = affinity.translate(poly, -(x0 + x1) / 2, -(y0 + y1) / 2)
    return poly.simplify(SIMPLIFY, preserve_topology=True)


CENTER_PULL = 0.15  # мм отклонение навън, които струват 1 мм от средата: изрезът е на най-външния ръб, по-близо до средата


def finger_spots(pocket: Polygon) -> list[tuple[float, float]]:
    """Центровете на изрезите за пръсти, по един от всяка дълга страна, на ръба на гнездото (половината кръг е в
    гнездото, другата половина е изрезът в стената): там, където ръбът е най-навън, по-близо до средата. При Г-образен
    предмет изрезът е на края на рамото, а не на вътрешното стъпало, където двата изреза се сливаха."""
    x0, y0, x1, y1 = pocket.bounds
    cx = (x0 + x1) / 2
    margin = min(FINGER / 2, (x1 - x0) / 4)
    lows, highs = [], []
    for x in np.linspace(x0 + margin, x1 - margin, 41):
        cut = Polygon([(x - 1e-3, y0 - 1), (x + 1e-3, y0 - 1), (x + 1e-3, y1 + 1), (x - 1e-3, y1 + 1)]).intersection(pocket)
        if cut.is_empty:
            continue
        lo, hi = cut.bounds[1], cut.bounds[3]
        pull = CENTER_PULL * abs(x - cx)
        lows.append((lo + pull, x, lo))
        highs.append((hi - pull, x, hi))
    _, xl, yl = min(lows)
    _, xh, yh = max(highs)
    return [(xl, yl), (xh, yh)]


def clean_text(text: str) -> str:
    return " ".join(text.split())[:TEXT_MAX]


def glyphs(text: str) -> Polygon:
    """Буквите като многоъгълници (мм, размер 10), с дупките на "О", "А", "8"."""
    import matplotlib
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextPath
    from fontTools.ttLib import TTFont

    font = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / FONT
    cmap = TTFont(font, lazy=True).getBestCmap()
    if missing := sorted({ch for ch in text if not ch.isspace() and ord(ch) not in cmap}):
        raise BoxError(f"Тези знаци не могат да се гравират: {' '.join(missing)}")
    path = TextPath((0, 0), text, size=10, prop=FontProperties(fname=str(font)))
    shape = Polygon()
    for ring in path.to_polygons(closed_only=True):
        if len(ring) >= 3:
            shape = shape.symmetric_difference(Polygon(ring).buffer(0))  # четно-нечетно: вътрешният контур е дупка
    return shape


def lettering(text: str, room: Polygon) -> Polygon | None:
    """Надписът, вписан в средата на room (мм), огледален по x (чете се отгоре, когато капакът е обърнат)."""
    text = clean_text(text)
    if not text:
        return None
    shape = glyphs(text)
    if shape.is_empty:
        return None
    inner = room.buffer(-TEXT_MARGIN)
    x0, y0, x1, y1 = shape.bounds
    ix0, iy0, ix1, iy1 = inner.bounds
    k = min((ix1 - ix0) / (x1 - x0), (iy1 - iy0) / (y1 - y0), TEXT_MAX_H / (y1 - y0))
    for _ in range(20):  # заоблените ъгли: по-малко, докато влезе
        fit = affinity.scale(shape, -k, k, origin=((x0 + x1) / 2, (y0 + y1) / 2))
        fit = affinity.translate(fit, (ix0 + ix1) / 2 - (x0 + x1) / 2, (iy0 + iy1) / 2 - (y0 + y1) / 2)
        if inner.contains(fit):
            break
        k *= 0.95
    if (y1 - y0) * k < TEXT_MIN_H or not inner.contains(fit):
        raise BoxError("Надписът е твърде дълъг за капака. Съкратете го.")
    return fit.simplify(0.02, preserve_topology=True)


def rounded(x0: float, y0: float, x1: float, y1: float, r: float) -> Polygon:
    return rect(x0 + r, y0 + r, x1 - r, y1 - r).buffer(r, quad_segs=8)


MESH_GRID = 1e-4  # мм: точките на очертанието се закръглят до толкова


def prism(poly: Polygon, z0: float, z1: float) -> trimesh.Trimesh:
    # Две точки на 1e-14 мм една от друга (след обединяване на гнездо и изрез) се сливаха в мрежата и тя оставаше
    # отворена: около една на осем поставки спираше с грешка.
    clean = set_precision(poly, MESH_GRID)
    poly = max(clean.geoms, key=lambda g: g.area) if hasattr(clean, "geoms") else clean
    m = trimesh.creation.extrude_polygon(poly, z1 - z0)
    m.apply_translation([0, 0, z0])
    return m


def build(outer_px: list, L: float, W: float, H: float, text: str = "") -> dict:
    """Основата и капакът (мм, z нагоре, всяка на плочата) и размерите на кутията."""
    for v in (L, W, H):
        if not MIN_MM <= v <= MAX_MM:
            raise BoxError(f"Размерите трябва да са от {MIN_MM:g} до {MAX_MM:g} мм.")
    if W > L:
        L, W = W, L
    item = outline_mm(outer_px, L, W)
    pocket = item.buffer(CLEARANCE, quad_segs=8)
    fingers = [Point(p).buffer(FINGER, quad_segs=16) for p in finger_spots(pocket)]
    x0, y0, x1, y1 = pocket.union(fingers[0]).union(fingers[1]).bounds
    outside = rounded(x0 - WALL, y0 - WALL, x1 + WALL, y1 + WALL, CORNER)
    depth = H + TOP_PLAY
    height = FLOOR + depth

    cut = prism(pocket, FLOOR, height + 1)
    for f in fingers:
        cut = cut.union(prism(f, FLOOR, height + 1))
    base = prism(outside, 0, height).difference(cut)

    skirt_in = outside.buffer(LID_PLAY, quad_segs=8)
    skirt_out = skirt_in.buffer(LID_WALL, quad_segs=8)
    skirt = min(LID_SKIRT, height - LID_LIFT)
    lid = prism(skirt_out, 0, LID_TOP).union(prism(skirt_out.difference(skirt_in), LID_TOP, LID_TOP + skirt))
    if (letters := lettering(text, skirt_in)) is not None:
        letters = unary_union(letters)
        polys = list(getattr(letters, "geoms", [letters]))
        lid = lid.difference(trimesh.util.concatenate([prism(g, -1, TEXT_DEPTH) for g in polys]))
    # Капакът до основата, по късата им страна.
    bx = base.bounds
    lid.apply_translation([0, bx[1][1] - lid.bounds[0][1] + GAP, 0])
    for m in (base, lid):
        if not m.is_watertight:
            raise BoxError("Кутията не се построи. Проверете мерките.")
    ox0, oy0, ox1, oy1 = outside.bounds
    return {"base": base, "lid": lid, "size_mm": [round(ox1 - ox0, 1), round(oy1 - oy0, 1), round(height, 1)],
            "item_mm": [round(L, 1), round(W, 1), round(H, 1)], "text": clean_text(text)}  # fmt: skip


def make(job: Path, outer_px: list, L: float, W: float, H: float, text: str = "") -> dict:
    """Строи кутията, записва файловете и модела на задачата. Връща отчета ѝ."""
    parts = build(outer_px, L, W, H, text)
    out = job / "box"
    out.mkdir(exist_ok=True)
    parts["base"].export(out / "base.stl")
    parts["lid"].export(out / "lid.stl")
    both = trimesh.util.concatenate([parts["base"], parts["lid"]])
    both.apply_translation(-both.bounds.mean(0) * [1, 1, 0])
    real = float(both.extents.max())
    shown = both.copy()
    shown.apply_scale(100.0 / real)
    tmp = job / "model.ply.part"
    shown.export(tmp, file_type="ply")
    tmp.replace(job / "model.ply")
    info = {"size_mm": parts["size_mm"], "item_mm": parts["item_mm"], "clearance_mm": CLEARANCE}
    if parts["text"]:
        info["text"] = parts["text"]
    (out / "box.json").write_text(json.dumps(info))
    return M.report(shown) | {"ai": "box", "real_mm": round(real, 2), "object": "", "suitable": True, "box": info}


def is_box(job: Path) -> bool:
    return (job / "box" / "box.json").exists()
