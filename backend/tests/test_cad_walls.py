"""Дълбочините и стените по ръбовете на снимката (app/cad/walls.py, app/cad/planes.py): снимката е нарисувана точно по
перспективата на известна камера, затова и верните размери се знаят до стотна."""

import math

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter
from shapely.geometry import LineString, MultiPoint, Point, Polygon, box
from shapely.ops import unary_union

from app.cad import assemble as AS
from app.cad import levels as LV
from app.cad import planes as PL
from app.cad import proof
from app.cad import rounds as RO
from app.cad import walls as WA

L, W, H = 100.0, 70.0, 30.0
SIZE, FPX, FAR = (1200, 900), 1500.0, 230.0  # пикселите на снимката, фокусното, височината на телефона над масата
EYE = (56.0, 30.0)  # точно под телефона: встрани от средата на детайла, както е винаги
TABLE, TOP, WALLS, FLOOR = (196, 178, 150), (150, 154, 160), (84, 88, 94), (128, 132, 138)
POCKET = box(20, 12, 72, 50)


def on_photo(q, high: float) -> np.ndarray:
    """Къде са на снимката точките q (мм) на височина high."""
    k = FPX / (FAR - high)
    q = np.asarray(q, float)
    return np.c_[SIZE[0] / 2 + (q[:, 0] - EYE[0]) * k, SIZE[1] / 2 - (q[:, 1] - EYE[1]) * k]


def drawn(*parts, base=None, floor=FLOOR, faces=()):
    """(ръбовете на снимката, картата за камерата). parts: (очертание, височина на дъното) за джоб в блока L x W x H или
    (очертание, височина на основата, "up") за издатина до H; base: височината на блока под издатините; faces: още стени
    отгоре, всяка (ъглите ѝ (x, y, z), цветът)."""
    s, high = 3, H if base is None else base
    im = Image.new("RGB", (SIZE[0] * s, SIZE[1] * s), TABLE)
    d = ImageDraw.Draw(im)
    fill = lambda q, z, c: d.polygon([tuple(p) for p in on_photo(q, z) * s], fill=c)  # noqa: E731
    block = box(0, 0, L, W)

    def hull(poly, z0, z1):  # изпъкнала призма между двете височини
        return MultiPoint(np.r_[on_photo(poly.exterior.coords, z0), on_photo(poly.exterior.coords, z1)]).convex_hull

    d.polygon([tuple(p) for p in np.asarray(hull(block, 0, high).exterior.coords) * s], fill=WALLS)
    fill(block.exterior.coords, high, TOP)
    outer = hull(block, 0, high)
    for poly, z, *up in parts:
        if up:
            body = hull(poly, z, H)
            outer = outer.union(body)
            d.polygon([tuple(p) for p in np.asarray(body.exterior.coords) * s], fill=WALLS)
            fill(poly.exterior.coords, H, FLOOR)
            continue
        rim = Polygon(on_photo(poly.exterior.coords, high))
        bottom = Polygon(on_photo(poly.exterior.coords, z)).intersection(rim)
        d.polygon([tuple(p) for p in np.asarray(rim.exterior.coords) * s], fill=WALLS)
        d.polygon([tuple(p) for p in np.asarray(bottom.exterior.coords) * s], fill=floor)
    for corners, colour in faces:
        d.polygon([tuple(on_photo([q[:2]], q[2])[0] * s) for q in corners], fill=colour)
    im = im.resize(SIZE, Image.BOX).filter(ImageFilter.GaussianBlur(0.8))
    a = np.asarray(im, float) + np.random.default_rng(1).normal(0, 1.5, (SIZE[1], SIZE[0], 3))
    shot = {"outer": np.asarray(outer.exterior.coords)[:-1], "size": SIZE}
    m = {"name": "top", "axis": "z", "sign": 1, "face": "top", "U": L, "V": W, "T": H, "shot": shot, "eu": np.array([1.0, 0.0]), "ev": np.array([0.0, 1.0]),
         "cam": {"fpx": FPX, "zc": FAR, "a0": -EYE[0], "b0": -EYE[1], "su": 1.0, "sv": 1.0}}  # fmt: skip
    return RO.Edges(Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)), shot["outer"]), m


def level(high: float) -> np.ndarray:
    return np.full((190, 133), high)


@pytest.fixture(scope="module")
def pocket():
    e, m = drawn((POCKET, 12.0))
    return e, proof.Sight(m)


def test_the_depth_of_a_pocket_comes_from_the_edge_of_its_floor(pocket):
    e, sight = pocket
    found = WA.depth(e, sight, [WA.Wall(POCKET, level(H), (L, W))])
    assert found[0]["low"] == pytest.approx(12.0, abs=0.25) and found[0]["seen"] > 0.8
    assert WA.likely(found, 17.0, 4.0) == pytest.approx(12.0, abs=0.25)  # мрежата е сгрешила с 5 мм


def test_a_floor_of_the_same_colour_has_no_depth():
    """Дъното не се различава от стените: по-добре никаква дълбочина, отколкото измислена."""
    e, m = drawn()
    found = WA.depth(e, proof.Sight(m), [WA.Wall(POCKET, level(H), (L, W))])
    assert WA.likely(found, 17.0, 4.0) is None


def test_an_outline_goes_to_the_edge_on_the_photo(pocket):
    e, sight = pocket
    rough = box(20.6, 11.5, 71.3, 50.4)
    now, share = WA.on_rim(e, sight, rough, level(H), (L, W))
    assert now.bounds == pytest.approx(POCKET.bounds, abs=0.08) and share > 0.8
    other, share = WA.on_rim(e, sight, box(76, 55, 96, 66), level(H), (L, W))  # тук няма нищо
    assert share < LV.ON_RIM


def test_a_round_hole_stays_round():
    hole = Point(66, 44).buffer(9, 48)
    e, m = drawn((hole, 14.0))
    now, share = WA.on_rim(e, proof.Sight(m), Point(66.4, 43.7).buffer(9.4, 48), level(H), (L, W), ring=True)
    b = np.array(now.bounds)
    assert (b[2:] - b[:2]) == pytest.approx((18.0, 18.0), abs=0.12) and share > 0.8
    assert (b[2:] + b[:2]) / 2 == pytest.approx((66.0, 44.0), abs=0.06)


def test_vertical_walls_tell_where_the_phone_was():
    """Камерата е с 5 мм встрани, а наклонът го скрива по очертанието; отвесните стени на издатината го показват."""
    boss = Point(80, 50).buffer(13, 48)
    e, m = drawn((boss, 10.0, "up"), base=10.0)
    sight = proof.Sight(m)
    sight.p[0] += 5.0
    sight.p[3] -= 5.0 / (FAR - 10)  # така основата остава почти на мястото си
    near = np.where(np.hypot(*(np.indices((190, 133)) * (L / 190) - np.array([80, 50])[:, None, None])) < 13, H, 10.0)
    seen, _ = WA.on_rim(e, sight, boss, near, (L, W), True, True)  # така го намира и levels.exact: на 0,45 мм встрани
    assert seen.centroid.x == pytest.approx(80.45, abs=0.1)
    way, off = WA.lean(e, sight, [([WA.Wall(seen, near, (L, W), True)], 10.0, 0.3)])
    assert way[0] == pytest.approx(-5.0, abs=2.0) and abs(way[1]) < 1.5
    assert off[0] < 4


def test_likely_wants_a_clear_answer():
    row = lambda low, seen, fine=0.5: {"low": low, "seen": seen, "points": 100, "fine": fine}  # noqa: E731
    assert WA.likely([row(10, 0.8), row(20, 0.3)], 12, 4) == 10
    assert WA.likely([row(10, 0.8), row(14, 0.78)], 12, 4) is None  # две еднакво вероятни
    assert WA.likely([row(10, 0.3)], 12, 4) is None  # едва личи
    assert WA.likely([row(10, 0.8, 5.0)], 12, 4) is None  # пиксел е 5 мм в дълбочината


@pytest.mark.parametrize("at", (78.0, 40.0))  # стената се вижда цялата; скрита е зад ръба си
def test_a_wall_is_found_by_its_edge_on_the_photo(at):
    """Стъпало с ръб на x = at; във формата досега той е с 1 мм встрани. Долният ръб на стената не е горният."""
    e, m = drawn((box(at, 0, L, W), 10.0, "up"), base=10.0)
    for wrong in (-1.0, 1.0):
        model = LV.Model(L, W, H)
        model.cut("z", 1, ~model.raster("z", [box(at + wrong, 0, L, W).exterior.coords]), H - 10)
        lines = PL.Lines(model, m, e, proof.Sight(m))
        go, off = lines.find(0, at + wrong, H, 0.0, W)
        assert go == pytest.approx(-wrong, abs=0.15) and off < 0.5


def test_photos_that_agree_move_a_wall():
    assert PL.together([(0.8, 0.2), (0.7, 0.3)], 1.0) == pytest.approx(0.75, abs=0.08)
    assert PL.together([], 1.0) is None
    assert abs(PL.together([(0.5, 0.2), (0.5, 0.2), (-2.5, 0.2)], 1.0)) < 0.6  # едната е хванала друг ръб
    assert PL.together([(4.0, 0.1)], 0.5) is None  # толкова встрани не може да е
    assert math.isclose(PL.together([(0.0, 0.2)], 1.0), 0.0)


@pytest.mark.parametrize("shape, square", [(box(40, 20, 56, 36), True), (Point(48, 28).buffer(8, 48), False)])
def test_a_square_pocket_and_a_round_hole_are_told_apart(shape, square):
    """Размазаната карта ги показва еднакви: на снимката в ъглите на квадратния не е стената."""
    e, m = drawn((shape, 10.0), floor=(62, 66, 72))
    place = lambda q: on_photo(q, H)  # noqa: E731
    b, seen = WA.straight(e, place, (39.5, 20.6, 56.4, 35.7), 2.0)
    middle = Point((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
    lines = [place(np.asarray(q.exterior.coords)[:-1]) for q in (box(*b), middle.buffer((b[2] - b[0]) / 2, 48))]
    yes, same = RO.corners(e, lines[0], lines)
    assert same < 0.5 and (yes[0] > yes[1] + 0.4 if square else yes[1] > yes[0] + 0.4)
    if square:
        assert b == pytest.approx(shape.bounds, abs=0.15) and seen.min() > 0.8


def test_a_side_on_the_edge_of_the_part_stays():
    e, m = drawn((POCKET, 12.0))
    b, seen = WA.straight(e, lambda q: on_photo(q, H), (20.6, 11.4, 73.0, 50.5), 2.0, free=(2,))
    assert b[2] == 73.0 and (b[0], b[1], b[3]) == pytest.approx((20.0, 12.0, 50.0), abs=0.15)


@pytest.mark.parametrize("right", (True, False))
def test_the_thickness_of_a_sloped_rib(right):
    """Ребро от H до 10 мм височина: ръбът му на снимката е наклонен в пространството и не е на една височина."""
    a, b = 70.0, 74.0  # истинските стени; във формата е с по 0,7 мм по-дебело от всяка страна
    top = [(a, 8, H), (b, 8, H), (b, 62, 10), (a, 62, 10)]
    side = [(a, 8, H), (a, 62, 10), (a, 8, 10)]
    e, m = drawn(base=10.0, faces=[(side, WALLS), (top, FLOOR)])
    model = LV.Model(L, W, H)
    n = model.occ.shape
    x, y, z = ((np.indices(n).T + 0.5) / n * [L, W, H]).T
    rib = (x > a - 0.7) & (x < b + 0.7) & (y > 8) & (z < H - (y - 8) * (H - 10) / 54)
    model.occ = (z < 10) | rib
    lines = PL.Lines(model, m, e, proof.Sight(m))
    at, inner = (b + 0.7, -1) if right else (a - 0.7, 1)
    assert lines.find(0, at, H, 8.0, 62.0) is None  # само на една височина не се намира
    go, off = lines.find(0, at, H, 8.0, 62.0, inner)
    assert go == pytest.approx(-0.7 if right else 0.7, abs=0.15) and off < 0.6


def test_a_floor_far_from_the_map_is_something_else():
    assert WA.likely([{"low": 10, "seen": 0.8, "points": 100, "fine": 0.5}], 17, 2) is None


@pytest.mark.parametrize("wall", [1.2, 1.6, 2.4])
def test_a_wall_too_thin_for_the_map_is_measured_on_the_photo(wall):
    """Кутия с тънка стена: мрежата не я вижда, а на снимката вътрешният ѝ ръб е права до самия край."""
    e, m = drawn((box(wall, 12, 60, 50), 6.0))
    place = lambda q: LV.to_photo(m, q, H)  # noqa: E731
    assert WA.thin(e, place, 0, 0.0, 1, (12, 50), 4.5) == pytest.approx(wall, abs=0.15)
    assert WA.thin(e, place, 0, L, -1, (12, 50), 4.5) is None  # отдясно джоб няма


def open_box(wall: float):
    """Кутия с тънка стена отляво, отворена отпред: там се вижда краят на дъното, а зад него - масата."""
    pocket, floor = box(wall, -1, 60, 50), 6.0
    top = box(0, 0, L, W).difference(pocket)
    at = lambda q, z: Polygon(on_photo(np.asarray(q)[:, :2], z))  # noqa: E731
    shapes = [(at(box(0, 0, L, W).exterior.coords, floor), FLOOR)]
    for (x0, y0), (x1, y1) in (((wall, 0), (wall, 50)), ((wall, 50), (60, 50)), ((60, 50), (60, 0))):
        shapes.append((Polygon(np.r_[on_photo([(x0, y0), (x1, y1)], floor), on_photo([(x1, y1), (x0, y0)], H)]), WALLS))
    shapes.append((at(top.exterior.coords, H), TOP))
    im = Image.new("RGB", (SIZE[0] * 3, SIZE[1] * 3), TABLE)
    for q, colour in shapes:
        ImageDraw.Draw(im).polygon([tuple(p) for p in np.asarray(q.exterior.coords) * 3], fill=colour)
    im = im.resize(SIZE, Image.BOX).filter(ImageFilter.GaussianBlur(0.8))
    _, m = drawn()
    m["shot"]["outer"] = np.asarray(unary_union([q.buffer(0.01) for q, _ in shapes]).exterior.coords)[:-1]
    m["shot"]["edges"] = RO.Edges(im, m["shot"]["outer"])
    return m | {"photo": "top.jpg", "Z": np.full((190, 133), H), "M": np.ones((190, 133), bool), "step": (L / 190, W / 133)}


def test_a_pocket_that_leaked_through_a_thin_wall_gets_it_back():
    """Картата вижда джоба до самия край на кутията; стената отляво личи на снимката, а отпред джобът наистина е отворен."""
    m, leaked = open_box(1.6), box(0, 0, 60, 50)
    reader = LV.Reader.__new__(LV.Reader)
    s = {"t": "rect", "u": 30.0, "v": 25.0, "w": 60.0, "h": 50.0, "r": 0.0, "touch": ["u-", "v-"], "score": 0.9}
    got = reader.walled(m, {"level": 6.0}, leaked, s)
    assert got["touch"] == ["v-"]
    assert got["u"] - got["w"] / 2 == pytest.approx(1.6, abs=0.15) and got["u"] + got["w"] / 2 == pytest.approx(60.0)
    assert (got["v"], got["h"]) == (25.0, 50.0)
    assert reader.walled(m, {"level": 6.0, "up": True}, leaked, s) == s  # издатина до края няма стена


@pytest.mark.parametrize("shape, square", [(box(40, 20, 56, 28), True), (LineString([(44, 24), (52, 24)]).buffer(4, 24), False)])
def test_a_dark_opening_in_a_dark_wall(shape, square):
    """Отворът е почти с цвета на стената и ъглите му по цвят нищо не казват: правоъгълен е, ако и четирите му страни
    личат от край до край, а каналът със заоблени краища остава канал."""
    e, m = drawn(faces=[([(x, y, H) for x, y in shape.exterior.coords[:-1]], FLOOR)])
    m |= {"Z": level(H), "M": np.ones((190, 133), bool), "step": (L / 190, W / 133)}
    r = LV.Reader(AS.assemble({k: {"outer": np.array([(0, 0), (u, 0), (u, v), (0, v)], float), "holes": [], "U": u, "V": v, "each": [], "blind": []}
                               for k, u, v in (("top", L, W), ("side", L, H), ("end", W, H))}, L, W, H), {}, {})  # fmt: skip
    r.photo, r.rings = lambda m: e, lambda m: []
    got = r.square(m, {}, LineString([(44.7, 24), (51.3, 24)]).buffer(3.3, 24), {"t": "slot", "touch": []}, shrunk=True)
    assert (got is not None) == square
    if square:
        assert (got["w"], got["h"], got["r"]) == pytest.approx((16, 8, 0), abs=0.4)
