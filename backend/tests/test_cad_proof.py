"""Проверката по снимките (app/cad/proof.py), нивата, които тя пази (levels.py), и главните мерки (rank.py): снимките са
изчислени от известни детайли."""

import math

import numpy as np
import pytest
from shapely.geometry import Point, box

from app.cad import design as D
from app.cad import levels as LV
from app.cad import proof
from app.cad import rank
from app.cad import trace
from tests.test_cad_levels import design_of, photo, plate_with_boss, rect_view, steps, top_map

L, W, H = 100.0, 70.0, 30.0
BLOCK = box(0, 20, 30, 50)  # висока част до левия край: отгоре отблизо стърчи извън плочата


def model(height: float, plate: float = 10.0) -> LV.Model:
    m = LV.Model(L, W, H)
    top = m.raster("z", [BLOCK.exterior.coords])
    m.cut("z", 1, ~top, H - plate)
    if height < H:
        m.cut("z", 1, top, H - height)
    return m


@pytest.fixture(scope="module")
def sight():
    return proof.Sight(top_map(steps((box(0, 0, L, W), 10.0), (BLOCK, H)), L, W, H))


def test_the_true_shape_explains_the_photo(sight):
    occ = model(H).occ
    assert sight.fit(occ) < 0.002 and sight.close > 0.97
    more, less = sight.wrong(occ)
    assert max(proof.thick(more), proof.thick(less)) < 0.012 * proof.CELLS


def test_a_wrong_height_shows_in_the_photo(sight):
    right, low = model(H).occ, model(16).occ
    sight.fit(right)
    good = sight.miss(right)
    assert sight.miss(low) > good + 0.0012  # дял от размера; самите кубчета са груби с 0,002
    was = sight.p.copy()
    sight.miss(low)
    assert np.array_equal(sight.p, was)  # сравняването не мести камерата


def test_missing_material_is_found_where_it_is(sight):
    occ = model(H).occ
    sight.fit(occ)
    less = occ.copy()
    n = less.shape
    less[int(0.8 * n[0]):, : int(0.3 * n[1])] = False  # отрязан ъгъл, който на снимката го има
    more, missing = sight.wrong(less)
    iu, iv = np.nonzero(missing)
    grid = sight.grid(proof.CELLS)
    u, v = grid[0] + iu.mean() * grid[2], grid[1] + iv.mean() * grid[2]
    assert proof.thick(missing) > 0.1 * proof.CELLS and u > 0.7 * L and v < 0.4 * W
    assert proof.thick(more) < 0.012 * proof.CELLS


def test_slabs_are_the_same_solid():
    occ = model(H).occ
    parts = proof.slabs(occ, H)
    assert len(parts) == 2
    assert sum(layer.sum() * (b - a) for layer, a, b in parts) == pytest.approx(occ.sum() * H / occ.shape[2])


@pytest.fixture(scope="module")
def front():
    """Същият детайл отпред: плочата е до 70 мм от задната стена, високата част - до 50."""
    disp, crop, shot = photo(steps((box(0, 0, L, 10), W), (box(0, 10, 30, H), 50.0)), L, H, W)
    o = {"view": "side", "eu": np.array([1.0, 0.0]), "ev": np.array([0.0, 1.0])}
    return LV.placed(LV.ortho(disp, crop, shot, o["eu"], o["ev"], L, H, W), o, shot, disp, crop) | {"name": "front"}


@pytest.mark.parametrize("plate", (8.0, 12.0))
def test_a_wall_is_measured_in_the_photo(front, plate):
    """Плочата във формата е с 2 мм по-ниска или по-висока: снимката отпред казва колко."""
    m = model(H, plate)
    s = proof.Sight(front)
    s.fit(m.occ)
    shape, size = m.shadow("y"), [L, H]
    n = shape.shape
    floor = [(*w, False) for w in LV.sides(shape, 1, round(plate / H * n[1]), 1, size)]
    rim = [(*w, True) for i in (0, 1) for w in LV.sides(shape, i, 0, -1, size) + LV.sides(shape, i, n[i], 1, size)]
    assert len(floor) == 1 and len(rim) >= 4
    off = s.walls(m.occ, shape, floor + rim)
    assert off[0] == pytest.approx(10 - plate, abs=0.5)  # остатъкът е за втория път (floors): камерата е по грешната форма
    assert np.nanmax(np.abs(off[1:])) < 0.4


def test_the_height_of_a_step_comes_from_the_other_photos(front):
    views = {"top": rect_view(L, W), "side": rect_view(L, H), "end": rect_view(W, H)}
    from app.cad import assemble as AS

    d = AS.assemble(views, L, W, H)
    r = LV.Reader(d, {"front": front}, views)
    f = r.add({"face": "top", "axis": "z", "view": "top", "U": L, "V": W}, None, H - 12)
    r.model = model(H, 12)
    r.floors()
    assert D.value(d, f["depth"]) == pytest.approx(20, abs=0.4)
    assert next(a[3] for what, a in r.model.steps if what == "cut") == pytest.approx(20, abs=0.4)


def test_only_the_wall_of_a_canal_may_be_dark():
    """Стената вътре в канала може да е в сянка; горната страна на стъпалото, отворено навън, се вижда."""
    occ = np.ones((100, 60, 30), bool)
    grid, size, eye = (-20.0, -20.0, 0.25, 640, 480), (100.0, 60.0, 30.0), (50.0, 5.0, 150.0)
    canal = occ.copy()
    canal[40:, 25:35] = False
    _, wall = proof.looks(proof.slabs(canal, 30.0), size, eye, grid)
    iu, iv = np.nonzero(wall)
    assert wall.any() and iu.min() * 0.25 - 20 > 37 and 29 < iv.min() * 0.25 - 20 and iv.max() * 0.25 - 20 < 43
    step = occ.copy()
    step[:, 30:, 10:] = False
    assert not proof.looks(proof.slabs(step, 30.0), size, eye, grid)[1].any()


@pytest.mark.parametrize("ring", [
    [(3, 2), (13, 2), (13, 9), (3, 9)],
    [(2.3, 1.6), (17.8, 4.1), (11.2, 18.7)],
    [(1, 1), (18, 1), (18, 6), (7, 6), (7, 17), (1, 17)],
])  # fmt: skip
@pytest.mark.parametrize("turn", [1, -1])
def test_a_shape_is_filled_by_the_middles_of_the_cells(ring, turn):
    """Правоъгълник от 10 на 7 клетки става точно 70 клетки, а не с по една повече във всяка посока."""
    from shapely import contains_xy
    from shapely.geometry import Polygon

    u, v = np.meshgrid(np.arange(20) + 0.5, np.arange(20) + 0.5, indexing="ij")
    got = proof.fill(ring[::turn], 20, 20)
    assert (got == contains_xy(Polygon(ring), u, v)).all()
    assert abs(got.sum() - Polygon(ring).area) < 6
    if len(ring) == 4:
        assert got.sum() == 70


def test_a_shape_outside_the_grid_fills_what_is_inside():
    assert proof.fill([(-5, -5), (25, -5), (25, 25), (-5, 25)], 20, 20).all()
    assert proof.fill([(-9, 5), (4, 5), (4, 8), (-9, 8)], 20, 20).sum() == 4 * 3
    assert not proof.fill([(30, 2), (40, 2), (40, 9), (30, 9)], 20, 20).any()


def test_only_the_floor_next_to_the_walls_is_shaded():
    """Канал, широк 20 клетки: до четвърт от него от двете страни, но не повече от most; материалът никога."""
    made = np.ones((60, 40), bool)
    made[20:40] = False
    for most, wide in ((50, 5), (3, 3)):
        dark = proof.shaded(made, most)
        assert np.flatnonzero(dark[:, 20]).tolist() == [*range(20, 20 + wide), *range(40 - wide, 40)]
        assert not (dark & made).any()
        assert (proof.shaded(made.T, most) == dark.T).all()
    step = np.ones((60, 40), bool)
    step[30:] = False  # отворено навън: няма втора стена
    assert not proof.shaded(step, 50).any()


def test_an_outline_wall_at_the_floor_of_a_step_has_its_size():
    from app.cad import assemble as AS

    views = {"top": rect_view(L, W), "side": rect_view(L, H), "end": rect_view(W, H)}
    d = AS.assemble(views, L, W, H)
    r = LV.Reader(d, {}, views)
    f = r.add({"face": "left", "axis": "x", "view": "end", "U": W, "V": H}, None, 30.0)
    r.drawn("top", [(*p, 0.0, "") for p in ((0, 15), (30.6, 15), (30.6, 0), (L, 0), (L, W), (0, W))], L, W)
    at = {p[0] for p in d["views"]["top"]["pts"]}
    assert [d["levels"][i]["dim"] for i in at if i in d["levels"]] == [f["depth"]]


def test_walls_move_together_and_the_frame_stays():
    cs = [(*p, r, "") for p, r in (((0, 0), 0.0), ((100, 0), 0.0), ((100, 20), 0.0), ((60, 20), 4.0), ((60, 60), 0.0),
                                   ((100, 60), 0.0), ((100, 80), 0.0), ((0, 80), 0.0))]  # fmt: skip
    lines = trace.walls(cs, 100, 80)
    assert [k for k, w in lines.items() if w[3]] == [0, 1, 5, 6, 7]
    got = trace.shifted(cs, {k: 1.0 for k in lines}, 100, 80)  # навън: каналът се стеснява, а дъното му отива надясно
    assert np.allclose([c[:2] for c in got], [(0, 0), (100, 0), (100, 21), (61, 21), (61, 59), (100, 59), (100, 80), (0, 80)])
    assert got[3][2] == 4.0


def test_a_slanted_wall_costs_more():
    square = [(0, 0, 0.0, ""), (10, 0, 0.0, ""), (10, 10, 0.0, ""), (0, 10, 0.0, "")]
    assert trace.count(square) == 4
    assert trace.count([*square[:2], (9, 10, 0.0, ""), square[3]]) == 5


def counterbored(spots, wide=11.0, small=6.0):
    plate = box(0, 0, L, W)
    parts = [(plate, 20.0)]
    parts += [(Point(p).buffer(wide / 2, 32), 13.0) for p in spots]
    parts += [(Point(p).buffer(small / 2, 32), 0.5) for p in spots]
    return steps(*parts)


def test_a_hole_like_the_others_is_like_the_others():
    """Една от четирите зенковани дупки е разпозната само с вътрешния си отвор: и тя е като другите."""
    spots = [(12, 12), (88, 12), (88, 58), (12, 58)]
    m = top_map(counterbored(spots), L, W, 20.0)
    views = {"top": rect_view(L, W), "side": rect_view(L, 20.0), "end": rect_view(W, 20.0)}
    from app.cad import assemble as AS

    r = LV.Reader(AS.assemble(views, L, W, 20.0), {"top": m}, views)
    root = r.trees(m)
    r.tol = 0.9
    pairs = [k for k in root["kids"] if k["kids"]]
    assert len(root["kids"]) == 4 and len(pairs) == 4
    k = pairs[1]
    inner = k["kids"][0]
    k.update(mask=inner["mask"], base=inner["mask"], level=inner["level"], kids=[], shapes=r.shapes(m, inner))
    r.twins(m, root)
    assert len(k["kids"]) == 1
    wide, small = k["shapes"][0], k["kids"][0]["shapes"][0]
    assert wide["d"] == pytest.approx(11, abs=0.8) and small["d"] == pytest.approx(6, abs=0.8)
    assert min(math.hypot(wide["u"] - u, wide["v"] - v) for u, v in spots) < 0.6


def test_a_plain_hole_stays_plain():
    spots = [(12, 12), (88, 12), (88, 58)]
    field = counterbored(spots)
    plain = Point(12, 58).buffer(3, 32)
    from shapely import contains_xy

    m = top_map(lambda u, v: np.where(contains_xy(plain, u, v), 0.5, field(u, v)), L, W, 20.0)
    views = {"top": rect_view(L, W), "side": rect_view(L, 20.0), "end": rect_view(W, 20.0)}
    from app.cad import assemble as AS

    r = LV.Reader(AS.assemble(views, L, W, 20.0), {"top": m}, views)
    root = r.trees(m)
    r.tol = 0.9
    r.twins(m, root)
    assert sorted(len(k["kids"]) for k in root["kids"]) == [0, 1, 1, 1]


def sockets(wide):
    """Цокъл с три големи гнезда Ø20 до 6 мм; около тях стъпало Ø28 до 16 мм, но само на тези от wide."""
    spots = [(22, 35), (60, 35), (98, 35)]
    field = steps((box(0, 0, 120, 70), 24.0), *((Point(spots[k]).buffer(14, 32), 16.0) for k in wide),
                  *((Point(p).buffer(10, 32), 6.0) for p in spots))  # fmt: skip
    m = top_map(field, 120.0, 70.0, 24.0)
    views = {"top": rect_view(120.0, 70.0), "side": rect_view(120.0, 24.0), "end": rect_view(70.0, 24.0)}
    from app.cad import assemble as AS

    r = LV.Reader(AS.assemble(views, 120.0, 70.0, 24.0), {"top": m}, views)
    root = r.trees(m)
    r.tol = 1.08
    return r, m, root, sorted(root["kids"], key=lambda k: r.shapes(m, k)[0]["u"])


def test_equal_sockets_are_read_the_same():
    """Стъпалото на средното гнездо е пропуснато от областите, но височините му са като на другите две."""
    r, m, root, kids = sockets((0, 1, 2))
    X, Y = np.meshgrid(*((np.arange(n) + 0.5) * q for n, q in zip(m["Z"].shape, m["step"])), indexing="ij")
    small = np.hypot(X - 60, Y - 35) < 10
    kids[1].clear()
    kids[1].update(mask=small, base=small, level=6.0, flat=True, seen=False, up=False, kids=[])
    r.repeats(m, root)
    for k, u in zip(kids, (22, 60, 98)):
        wide, (small,) = k["shapes"][0], k["kids"]
        assert wide["d"] == pytest.approx(28, abs=0.8) and small["shapes"][0]["d"] == pytest.approx(20, abs=0.8)
        assert (wide["u"], wide["v"]) == pytest.approx((u, 35), abs=0.6)
        assert k["level"] == pytest.approx(16, abs=1) and small["level"] == pytest.approx(6, abs=1)


def test_a_different_socket_stays_different():
    r, m, root, kids = sockets((0, 2))
    r.repeats(m, root)
    assert kids[1]["shapes"][0]["d"] == pytest.approx(20, abs=0.8) and not kids[1]["kids"]
    assert all(k["shapes"][0]["d"] == pytest.approx(28, abs=0.8) for k in (kids[0], kids[2]))


def test_clips_beside_the_body_stay_separate():
    """Три клеми на ниска ивица до тялото: отстрани са един силует, а отгоре се вижда, че между тях няма нищо. Ивицата е
    прочетена като неравна заради тях."""
    clips = [box(a, 5, a + 14, 17) for a in (12, 53, 94)]
    field = steps((box(0, 0, 120, 60), 8.0), (box(0, 20, 120, 60), 40.0), *((c, 24.0) for c in clips))
    m = top_map(field, 120.0, 60.0, 40.0)
    side = [(0, 0), (120, 0), (120, 40), (0, 40)]
    end = [(0, 0), (60, 0), (60, 40), (20, 40), (20, 24), (5, 24), (5, 8), (0, 8)]
    views = {"top": rect_view(120.0, 60.0), "side": rect_view(120.0, 40.0, side), "end": rect_view(60.0, 40.0, end)}
    from app.cad import assemble as AS

    r = LV.Reader(AS.assemble(views, 120.0, 60.0, 40.0), {"top": m}, views)
    m["root"] = root = r.trees(m)
    low = min(LV.walk(root), key=lambda n: n["level"])
    assert low["level"] == pytest.approx(8, abs=1) and low["flat"]
    low.update(flat=False, level=15.0)
    r.run()
    x = [int(q / 120 * r.model.n["x"]) for q in (6, 19, 39, 60, 80, 101, 113)]
    y, z = int(11 / 60 * r.model.n["y"]), int(16 / 40 * r.model.n["z"])
    assert [bool(r.model.occ[i, y, z]) for i in x] == [False, True, False, True, False, True, False]


@pytest.mark.parametrize("high, stays", [(14.0, True), (26.0, False)])
def test_a_shaft_the_map_sees_a_little_low_is_not_cut(high, stays):
    """Ос до тялото (вилката): мрежата вижда гърба ѝ с 4 мм по-ниско, отколкото е отстрани. Това е нейна грешка, а не
    празно място; маха се само материал, който е много над видяното."""
    from app.cad import assemble as AS

    m = top_map(steps((box(0, 0, 120, 60), 8.0), (box(0, 20, 120, 60), 40.0)), 120.0, 60.0, 40.0)
    end = [(0, 0), (60, 0), (60, 40), (20, 40), (20, high), (0, high)]
    side = [(0, 0), (120, 0), (120, 40), (0, 40)]
    views = {"top": rect_view(120.0, 60.0), "side": rect_view(120.0, 40.0, side), "end": rect_view(60.0, 40.0, end)}
    r = LV.Reader(AS.assemble(views, 120.0, 60.0, 40.0), {"top": m}, views)
    m["root"] = r.trees(m)
    low = min(LV.walk(m["root"]), key=lambda n: n["level"])
    low["flat"] = False
    m["Z"] = np.where(low["base"], 8.0, m["Z"])
    r.model.keep("x", r.model.raster("x", [end]))  # както в run(): формата вече е изрязана по очертанието
    r.spare(m)
    n = r.model.n
    assert bool(r.model.occ[n["x"] // 2, int(10 / 60 * n["y"]), int((high - 2) / 40 * n["z"])]) == stays


def test_a_spike_in_the_side_view_does_not_lower_the_ribs():
    """Радиатор: на едно ребро перспективата е оставила шип, а другите изглеждат с 8% по-ниски от мярката."""
    base, high, n = 6.0, 22.0, 5
    width = 50.0
    ribs = [box(0, k * 11.0, 70, k * 11.0 + 6.0) for k in range(n)]
    field = steps((box(0, 0, 70, width), base), *((r, high) for r in ribs))
    end = [(0, 0), (width, 0)]
    for k in reversed(range(n)):
        a, b = k * 11.0, k * 11.0 + 6.0
        top = high if k == 1 else 0.92 * high
        end += [(b, base), (b, top), (a, top), (a, base)]
    end = [p for k, p in enumerate(end) if p != (0.0, base)]
    d = design_of(field, 70.0, width, high, [(0, 0), (70, 0), (70, high), (0, high)], end)
    slots = [f for f in d["features"] if f["t"] == "rect" and not f.get("keep")]
    assert len(slots) == n - 1 and not any(f.get("keep") or f["t"] == "layer" for f in d["features"])
    assert all(D.depth_of(d, f) == pytest.approx(high - base, abs=1.2) for f in slots)


def test_main_questions_come_first():
    d = plate_with_boss()
    qs = rank.questions(d)
    assert [q["id"] for q in qs[:3]] == ["L", "W", "H"]
    assert sorted(q["id"] for q in qs) == sorted(q["id"] for q in D.questions(d))
    flags = [q["main"] for q in qs]
    assert flags == sorted(flags, reverse=True)


def test_small_details_are_optional():
    """Голям джоб и дванадесет плитки вдлъбнатини: джобът и отворът са главни, повечето вдлъбнатини - по желание."""
    d = D.new("block", 100, 80, 20)
    d = D.add_feature(d, {"t": "rect", "face": "top", "through": False, "centered": [True, True]})
    d = D.add_feature(d, {"t": "hole", "face": "top", "through": True, "centered": [False, False]})
    pocket, hole = d["features"]
    vals = {pocket["w"]: 50.0, pocket["h"]: 40.0, pocket["depth"]: 12.0, hole["d"]: 5.0}
    for k in range(12):
        d = D.add_feature(d, {"t": "rect", "face": "bottom", "through": False, "centered": [False, False]})
        f = d["features"][-1]
        vals |= {f["w"]: 3.0 + 0.1 * k, f["h"]: 2.0 + 0.1 * k, f["depth"]: 0.5}
        vals |= {d["levels"][f[key]["lvl"]]["dim"]: 8.0 + 6 * k for key in ("u", "v")}
    d = D.set_values(d, {i: min(v, 70.0) for i, v in vals.items()})
    for dim in d["dims"].values():
        dim["src"], dim["v"] = "photo", dim["v"] or 10.0
    qs = rank.questions(d)
    main = {q["id"] for q in qs if q["main"]}
    assert {pocket["w"], pocket["h"], pocket["depth"], hole["d"]} <= main
    assert len(main) <= rank.MOST + 3 < len(qs)
    assert all(d["dims"][q["id"]]["v"] is not None for q in qs)  # изчислението не променя описанието


def test_dims_of_a_feature():
    d = plate_with_boss()
    boss = next(f for f in d["features"] if f.get("keep"))
    layer = next(f for f in d["features"] if f["t"] == "layer")
    dims = D.feature_dims(d, boss)
    assert dims[0] == boss["d"] and D.feature_dims(d, layer) == [layer["depth"]]
    assert set(dims) <= set(D.used_dims(d))


def side_photo(name: str, field) -> dict:
    """Картата на релефа field(хоризонтално, z), гледан отпред ("front") или отзад ("back", огледално)."""
    way = -1.0 if name == "back" else 1.0
    disp, crop, shot = photo((lambda u, v: field(L - u, v)) if name == "back" else field, L, H, W)
    o = {"view": "side", "eu": np.array([way, 0.0]), "ev": np.array([0.0, 1.0])}
    m = LV.placed(LV.ortho(disp, crop, shot, o["eu"], o["ev"], L, H, W), o, shot, disp, crop) | {"name": name}
    assert m["face"] == name
    return m


def reader(maps: dict) -> LV.Reader:
    from app.cad import assemble as AS

    views = {"top": rect_view(L, W), "side": rect_view(L, H), "end": rect_view(W, H)}
    return LV.Reader(AS.assemble(views, L, W, H), maps, views)


def test_a_thin_flange_is_as_high_as_the_side_photo_says():
    """Кутия с фланец от 3,5 мм около капака: в картата отгоре ивицата е размазана с масата и височината ѝ излиза с 8 мм
    грешна, а на снимката отпред личи точно къде свършва."""
    lid = box(3.5, 3.5, L - 3.5, W - 3.5)
    r = reader({"front": side_photo("front", steps((box(0, 0, L, 20), W), (box(3.5, 20, L - 3.5, H), W - 3.5)))})
    f = r.add({"face": "top", "axis": "z", "view": "top", "U": L, "V": W}, None, 18.0)
    r.model.cut("z", 1, ~r.model.raster("z", [lid.exterior.coords]), 18.0, f)
    r.floors()
    assert D.value(r.d, f["depth"]) == pytest.approx(10, abs=0.5)
    r.floors()  # втори път нищо не се мести
    assert D.value(r.d, f["depth"]) == pytest.approx(10, abs=0.5)


@pytest.mark.parametrize("real", (True, False))
def test_a_cut_across_that_the_side_photos_do_not_show_is_dropped(real):
    parts = [(box(0, 0, L, H), W)] + ([(box(40, 24, 60, H), 0.0)] if real else [])
    r = reader({n: side_photo(n, steps(*parts)) for n in ("front", "back")})
    s = {"t": "rect", "u": 50.0, "v": W / 2, "w": 20.0, "h": W, "r": 0.0, "touch": ["v-", "v+"]}
    f = r.add({"face": "top", "axis": "z", "view": "top", "U": L, "V": W}, s, 6.0)
    r.model.cut("z", 1, r.model.raster("z", [box(40, 0, 60, W).exterior.coords]), 6.0, f)
    assert not r.model.occ.all()
    r.floors()
    assert (f in r.new) == (f in r.d["features"]) == real
    assert r.model.occ.all() != real


def test_a_narrow_canal_that_the_camera_cannot_see_through_stays():
    """Канал 4 мм близо до края: погледнат от средата, през него не се вижда и очертанието отпред е цял правоъгълник.
    Това не значи, че го няма (радиатор: един от седемте канала изчезваше)."""
    r = reader({n: side_photo(n, steps((box(0, 0, L, H), W))) for n in ("front", "back")})
    s = {"t": "rect", "u": 90.0, "v": W / 2, "w": 4.0, "h": W, "r": 0.0, "touch": ["v-", "v+"]}
    f = r.add({"face": "top", "axis": "z", "view": "top", "U": L, "V": W}, s, 20.0)
    r.model.cut("z", 1, r.model.raster("z", [box(88, 0, 92, W).exterior.coords]), 20.0, f)
    r.floors()
    assert f in r.new and not r.model.occ.all()


def test_a_canal_like_the_others_is_as_long_as_they_are():
    canal = lambda v, long=70.0, wide=4.3: {"t": "rect", "u": 35.0, "v": v, "w": long, "h": wide, "r": 0.0,  # noqa: E731
                                            "touch": ["u-", "u+"] if long == 70 else []}  # fmt: skip

    def after(*shapes) -> list[float]:
        root = {"kids": [{"kids": [], "shapes": [q]} for q in shapes]}
        LV.Reader.as_long(reader({}), {"U": 70.0, "V": 50.0}, root)
        return [q["w"] for q in shapes]

    assert after(canal(10), canal(20), canal(30, 63.2)) == [70, 70, 70]
    assert after(canal(10), canal(20), canal(30, 40.0)) == [70, 70, 40.0]  # къс джоб
    assert after(canal(10), canal(20), canal(30, 63.2, 8.0)) == [70, 70, 63.2]  # друг канал
    assert after(canal(10), canal(30, 63.2)) == [70, 63.2]  # само един като него


def test_the_scale_of_a_photo_is_of_the_wall_that_it_shows():
    """Горната половина е с 3 мм по-тясна от всяка страна и закрива долната: очертанието на снимката отгоре е нейно, а не
    общият размер. Без това всичко отгоре излиза с 6% по-голямо."""
    upper = box(3, 3, L - 3, W - 3)
    m = top_map(steps((box(0, 0, L, W), 10.0), (upper, H)), L, W, H)
    notched = lambda a, b: [(0, 0), (a, 0), (a, 10), (a - 3, 10), (a - 3, b), (3, b), (3, 10), (0, 10)]  # noqa: E731
    views = {"top": rect_view(L, W), "side": rect_view(L, H, notched(L, H)), "end": rect_view(W, H, notched(W, H))}
    from tests.test_cad_levels import FPX, SIZE

    k = FPX / (300 - H)
    truth = np.array([(3, 3), (L - 3, 3), (L - 3, W - 3)])
    corner = np.c_[SIZE[0] / 2 + (truth[:, 0] - L / 2) * k, SIZE[1] / 2 - (truth[:, 1] - W / 2) * k]
    away = lambda m: np.abs(LV.to_photo(m, truth, H) - corner).max() / k  # noqa: E731
    now = LV.reframed({"top": m}, views)["top"]
    assert away(m) > 2 and away(now) < 0.4
    assert now["cam"]["zc"] == pytest.approx(300, rel=0.03)
    plain = {v: rect_view(*size) for v, size in (("top", (L, W)), ("side", (L, H)), ("end", (W, H)))}
    assert LV.reframed({"top": m}, plain)["top"]["cam"]["su"] == pytest.approx(m["cam"]["su"], rel=0.01)  # без стъпало е същото


@pytest.mark.parametrize("shape, hole", [({"t": "slot", "len": 5.0, "w": 4.6}, True), ({"t": "rect", "w": 3.1, "h": 2.9}, True),
                                         ({"t": "rect", "w": 3.1, "h": 2.9, "sure": True}, False), ({"t": "rect", "w": 6.0, "h": 3.0}, False),
                                         ({"t": "rect", "w": 14.0, "h": 13.0}, False), ({"t": "hole", "d": 3.0}, False)])  # fmt: skip
def test_a_small_blob_is_a_round_hole(shape, hole):
    assert LV.small_round(shape | {"touch": []}, 100.0) == hole
    assert not LV.small_round(shape | {"touch": ["u-"]}, 100.0)
