"""Стандартните портове по стената (USB-A, USB-C, micro-USB): по размера и формата на тъмния отвор на снимката
(details.find го намира като "port") се познава кой е, и размерите му са от стандарта, а не въпроси към човека.
Моделът получава отвора с формата и дълбочината по стандарта и езичето вътре.

Размерите (мм) са от чертежите на USB-IF:
- USB-A: USB 2.0 Specification, Figure 6-7 "USB Series A Receptacle Interface": отвор 12,50 x 5,12 (R 0,64), езиче
  11,10 x 1,84 (R 0,32), дълбочина 8,88, езичето 8,38 от дъното; лицето на езичето е на 0,38 над средата на отвора,
  тоест езичето е до едната стена (центърът му на 1,30 от средата).
- USB-C: USB Type-C Cable and Connector Specification R2.5, Figure 3-1: отвор 8,34 x 2,56 с полукръгли краища,
  езиче 6,69 x 0,70 в средата (R 0,3), 4,45 от дъното, дълбочина 6,20.
- micro-USB B: Micro-USB Specification 1.01, Figure 4-10: отвор 6,9 x 1,85, долу 5,4 (скосени ъгли по 0,75),
  дълбочина 3,5; езичето (около 3,4 x 0,48, мерено по чертежа) е на 0,75 под широката страна, 2,7 от дъното.

На снимката се вижда отворът заедно с ръба на металната обвивка, затова познатият размер е между отвора и
обвивката (VISIBLE): USB-C на powerbank беше 8,77 x 2,85 при отвор 8,34 x 2,56."""

import math

import numpy as np
from shapely.geometry import Polygon

PORTS = {
    "usb_a": {"name": "USB-A", "w": 12.5, "h": 5.12, "r": 0.64, "depth": 8.88,
              "tongue": {"w": 11.1, "t": 1.84, "r": 0.32, "len": 8.38, "off": 1.3}},
    "usb_c": {"name": "USB-C", "w": 8.34, "h": 2.56, "r": 1.28, "depth": 6.2,
              "tongue": {"w": 6.69, "t": 0.7, "r": 0.3, "len": 4.45, "off": 0.0}},
    "micro_usb": {"name": "micro-USB", "w": 6.9, "h": 1.85, "r": 0.0, "depth": 3.5, "bottom": 5.4,
                  "tongue": {"w": 3.4, "t": 0.48, "r": 0.0, "len": 2.7, "off": 0.925 - 0.75 - 0.24}},
}  # fmt: skip
# Какво се вижда на снимката (отворът с ръба на обвивката): по USB-C и micro-USB на powerbank 2026-12-10.
VISIBLE = {"usb_a": (12.9, 5.0), "usb_c": (8.8, 2.9), "micro_usb": (7.5, 2.35)}
WIDE_TOL = 0.15  # по дългата страна на снимката до толкова (log) от видимото
TALL_TOL = 0.3  # по късата - до толкова (тя е малка: пиксел-два са голям дял)
ROUND_ENDS = 0.8  # USB-C: запълва най-много толкова от описания правоъгълник в краищата (полукръг: 0,79)


def sides(poly: Polygon) -> tuple[float, float, np.ndarray]:
    """Дългата и късата страна на най-малкия завъртян правоъгълник и посоката на дългата (единичен вектор)."""
    rect = np.asarray(poly.minimum_rotated_rectangle.exterior.coords)[:4]
    e1, e2 = rect[1] - rect[0], rect[2] - rect[1]
    a, b = float(np.linalg.norm(e1)), float(np.linalg.norm(e2))
    if a >= b:
        return a, b, e1 / max(a, 1e-9)
    return b, a, e2 / max(b, 1e-9)


def end_fill(poly: Polygon) -> float:
    """Колко от описания правоъгълник запълва отворът в двата си края (по 15% от дължината): полукръглите краища
    на USB-C запълват около 0,79, правоъгълните на USB-A - около 1."""
    from shapely import affinity

    long_, short, e = sides(poly)
    ang = math.degrees(math.atan2(e[1], e[0]))
    flat = affinity.rotate(poly, -ang, origin=poly.centroid)
    x0, y0, x1, y1 = flat.bounds
    k = 0.15 * (x1 - x0)
    ends = [Polygon([(x0, y0), (x0 + k, y0), (x0 + k, y1), (x0, y1)]),
            Polygon([(x1 - k, y0), (x1, y0), (x1, y1), (x1 - k, y1)])]  # fmt: skip
    return float(np.mean([flat.intersection(b).area / max(b.area, 1e-9) for b in ends]))


def identify(pts_mm: np.ndarray) -> str | None:
    """Кой стандартен порт е отворът (точки в мм на стената), или None: по дългата и късата страна, а USB-C и
    micro-USB, които са близки по размер, и по краищата (USB-C е с полукръгли)."""
    poly = Polygon(np.asarray(pts_mm, float)).buffer(0)
    if poly.is_empty or poly.geom_type != "Polygon":
        return None
    long_, short, _ = sides(poly)
    if short <= 0:
        return None
    best, score = None, None
    for key, (w, h) in VISIBLE.items():
        dw, dh = abs(math.log(long_ / w)), abs(math.log(short / h))
        if dw > WIDE_TOL or dh > TALL_TOL:
            continue
        s = dw + 0.5 * dh
        if score is None or s < score:
            best, score = key, s
    if best in ("usb_c", "micro_usb"):
        rounded = end_fill(poly) <= ROUND_ENDS
        other = "micro_usb" if best == "usb_c" else "usb_c"
        w, h = VISIBLE[other]
        fits_other = abs(math.log(long_ / w)) <= WIDE_TOL and abs(math.log(short / h)) <= TALL_TOL
        if best == "micro_usb" and rounded and fits_other:
            best = "usb_c"
        elif best == "usb_c" and not rounded and fits_other:
            best = "micro_usb"
    return best


def scale_check(found: list[tuple[str, float]]) -> float | None:
    """Колко пъти размерите по снимката (от измерените общи) са по-големи от стандарта: медианата по
    разпознатите портове ((вид, дълга страна в мм)); None без портове."""
    ks = [long_ / VISIBLE[key][0] for key, long_ in found if key in VISIBLE]
    return float(np.median(ks)) if ks else None
