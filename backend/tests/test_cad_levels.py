"""Нивата по стените (app/cad/levels.py) върху изчислена дълбочина: детайлите са измислени, височините - известни."""

import copy
import functools
import math

import numpy as np
import pytest
from PIL import Image
from shapely.geometry import Point, Polygon, box

from app.cad import assemble as AS
from app.cad import design as D
from app.cad import levels as LV

F35 = 26
SIZE = (1200, 1600)
FPX = F35 * math.hypot(*SIZE) / 43.27


def photo(field, U, V, T, zc=300.0):
    """(близостта за всеки пиксел, изрязването, снимката) на релеф field(u, v) (мм над масата), гледан отгоре."""
    w, h = SIZE
    ys, xs = np.mgrid[0:h:2, 0:w:2]
    ru, rv = (xs + 1 - w / 2) / FPX, (h / 2 - ys - 1) / FPX
    hit = np.zeros(xs.shape)
    open_ = np.ones(xs.shape, bool)
    for z in np.linspace(T, 0.0, 121)[:-1]:
        on = open_ & (field(U / 2 + ru * (zc - z), V / 2 + rv * (zc - z)) >= z - 1e-6)
        hit[on], open_ = z, open_ & ~on
    from skimage import measure

    c = max(measure.find_contours((hit > 0).astype(float), 0.5), key=len)
    outer = c[:, ::-1] * 2 + 1
    return (1 / (zc - hit)).astype(np.float32), (0, 0, w, h), {"outer": outer, "size": SIZE, "f35": F35, "holes": []}


def steps(*parts):
    """Релеф от (форма, височина): по-късните са върху по-ранните."""
    from shapely import contains_xy

    def field(u, v):
        z = np.zeros(np.shape(u))
        for shape, height in parts:
            z[contains_xy(shape, u, v)] = height
        return z

    return field


def top_map(field, U, V, T):
    disp, crop, shot = photo(field, U, V, T)
    o = {"view": "top", "eu": np.array([1.0, 0.0]), "ev": np.array([0.0, 1.0])}
    m = LV.ortho(disp, crop, shot, o["eu"], o["ev"], U, V, T)
    return LV.placed(m, o, shot, disp, crop) | {"name": "top"}


def rect_view(U, V, pts=None):
    outer = np.array(pts or [(0, 0), (U, 0), (U, V), (0, V)], float)
    return {"outer": outer, "holes": [], "U": U, "V": V, "each": [], "blind": []}


def design_of(field, L, W, H, side, end):
    m = top_map(field, L, W, H)
    views = {"top": rect_view(L, W), "side": rect_view(L, H, side), "end": rect_view(W, H, end)}
    d = AS.assemble(views, L, W, H)
    return LV.apply(d, {"top": m}, views)


def plate_with_boss():
    return copy.deepcopy(plate_once())


@functools.cache
def plate_once():
    L, W, H = 80.0, 60.0, 20.0
    field = steps((box(0, 0, L, W), 6.0), (Point(40, 30).buffer(12, 32), H))
    side = [(0, 0), (L, 0), (L, 6), (52, 6), (52, H), (28, H), (28, 6), (0, 6)]
    end = [(0, 0), (W, 0), (W, 6), (42, 6), (42, H), (18, H), (18, 6), (0, 6)]
    return design_of(field, L, W, H, side, end)


def volume(d, tmp_path):
    import trimesh

    from app.cad import build as B

    D.check(d)
    B.build(d, tmp_path)
    return trimesh.load(tmp_path / "part.stl", force="mesh").volume


def test_map_has_no_perspective():
    U, V, T = 100.0, 70.0, 30.0
    m = top_map(steps((box(0, 0, U, V), 10.0), (box(20, 20, 50, 50), T)), U, V, T)
    high = m["Z"] > 20
    iu, iv = np.nonzero(high)
    assert iu.min() * m["step"][0] == pytest.approx(20, abs=1.0)
    assert (iu.max() + 1) * m["step"][0] == pytest.approx(50, abs=1.0)
    assert (iv.max() + 1) * m["step"][1] == pytest.approx(50, abs=1.0)
    assert float(np.median(m["Z"][m["M"] & ~high])) == pytest.approx(10, abs=0.8)


def test_round_boss_stays_round():
    d = plate_with_boss()
    layer = next(f for f in d["features"] if f["t"] == "layer")
    boss = next(f for f in d["features"] if f.get("keep"))
    assert layer["islands"] == [boss["id"]] and boss["t"] == "hole"
    assert D.value(d, boss["d"]) == pytest.approx(24, abs=0.8)
    assert D.depth_of(d, layer) == pytest.approx(14, abs=0.6)
    assert layer["thick"] and D.value(d, layer["depth"]) == pytest.approx(6, abs=0.6)  # мери се плочата с челюстите
    assert len(d["views"]["side"]["pts"]) == len(d["views"]["end"]["pts"]) == 4  # очертанията отстрани са излишни


def test_boss_volume(tmp_path):
    want = 80 * 60 * 6 + math.pi * 144 * 14
    assert volume(plate_with_boss(), tmp_path) == pytest.approx(want, rel=0.05)


def test_pocket_with_post(tmp_path):
    L, W, H = 90.0, 60.0, 25.0
    field = steps((box(0, 0, L, W), H), (box(5, 5, 85, 55), 5.0), (Point(30, 30).buffer(6, 32), 15.0))
    d = design_of(field, L, W, H, None, None)
    pocket = next(f for f in d["features"] if f.get("islands"))
    post = next(f for f in d["features"] if f.get("keep"))
    assert pocket["t"] == "rect" and D.value(d, pocket["depth"]) == pytest.approx(20, abs=1.0)
    assert post["t"] == "hole" and D.value(d, post["depth"]) == pytest.approx(10, abs=1.0)
    want = L * W * H - 80 * 50 * 20 + math.pi * 36 * 10
    assert volume(d, tmp_path) == pytest.approx(want, rel=0.06)


def flange():
    """Плоча 8 мм с втулка до 25 мм, ниска издатина до 14 мм, джоб в плочата (дъно на 4) и глух отвор във втулката
    (дъно на 15)."""
    return copy.deepcopy(flange_once())


@functools.cache
def flange_once():
    L, W, H = 100.0, 70.0, 25.0
    field = steps((box(0, 0, L, W), 8.0), (Point(35, 35).buffer(18, 32), H), (box(65, 40, 90, 60), 14.0),
                  (box(66, 10, 88, 26), 4.0), (Point(35, 35).buffer(9, 32), 15.0))  # fmt: skip
    return design_of(field, L, W, H, None, None)


def test_depths_are_measured_from_the_surface_next_to_them(tmp_path):
    """С дълбокомер се мери от повърхността до самия елемент: джобът в плочата е дълбок 4, а не 21 от върха на
    втулката; издатината стърчи на 6 над плочата; отворът във втулката е 10 от горния ѝ край."""
    from app.cad import build as B

    d = flange()
    layer = next(f for f in d["features"] if f["t"] == "layer")
    hub = next(f for f in d["features"] if f.get("keep") and f["t"] == "hole")
    low = next(f for f in d["features"] if f.get("keep") and f["t"] == "rect")
    pocket = next(f for f in d["features"] if not f.get("keep") and f["t"] == "rect")
    bore = next(f for f in d["features"] if not f.get("keep") and f["t"] == "hole")
    own = lambda f: D.value(d, f["depth"])  # noqa: E731
    assert layer["thick"] and own(layer) == pytest.approx(8, abs=0.8)
    assert pocket["on"] == layer["id"] and own(pocket) == pytest.approx(4, abs=0.9)
    assert low["on"] == layer["id"] and low["up"] and own(low) == pytest.approx(6, abs=0.9)
    assert bore["on"] == hub["id"] and own(bore) == pytest.approx(10, abs=0.9) and not hub.get("depth")
    for f, z in ((layer, 8), (pocket, 4), (low, 14), (bore, 15)):
        assert 25 - D.depth_of(d, f) == pytest.approx(z, abs=0.9)
    ask = {q["id"]: q["ask"] for q in D.questions(d)}
    assert "дебела" in ask[layer["depth"]] and "стърчи" in ask[low["depth"]] and "до него" in ask[pocket["depth"]]
    d = D.set_values(d, {layer["depth"]: 8, pocket["depth"]: 4, low["depth"]: 6, bore["depth"]: 10})
    want = 100 * 70 * 8 + math.pi * 18**2 * 17 + 25 * 20 * 6 - 22 * 16 * 4 - math.pi * 81 * 10
    assert volume(B.clean(d), tmp_path) == pytest.approx(want, rel=0.02)


def test_without_the_surface_the_depth_is_from_the_one_under_it():
    """Стъпалото е махнато: джобът в него вече се мери от стената. Втулката е махната: отворът в нея - от плочата."""
    d = flange()
    layer = next(f for f in d["features"] if f["t"] == "layer")
    hub = next(f for f in d["features"] if f.get("keep") and f["t"] == "hole")
    flat = D.remove(d, layer["id"])
    assert all("on" not in f for f in flat["features"]) and not any(f.get("keep") for f in flat["features"])
    pocket = next(f for f in flat["features"] if f["t"] == "rect")
    assert D.depth_of(flat, pocket) == pytest.approx(4, abs=0.9)
    lower = D.remove(d, hub["id"])
    bore = next(f for f in lower["features"] if not f.get("keep") and f["t"] == "hole")
    assert bore["on"] == layer["id"]


def test_a_surface_that_does_not_exist_is_refused():
    from app.cad import build as B

    d = flange()
    pocket = next(f for f in d["features"] if not f.get("keep") and f["t"] == "rect")
    low = next(f for f in d["features"] if f.get("up"))
    B.clean(d)
    for f, on in ((pocket, "nothing"), (low, low["id"]), (low, pocket["id"])):
        was, f["on"] = f["on"], on
        with pytest.raises(D.DesignError):
            B.clean(d)
        f["on"] = was


def test_pocket_sizes_say_the_direction():
    """Отгоре "височина на джоба" подвежда: размерите казват по коя посока се мери."""
    d = design_of(steps((box(0, 0, 80, 50), 20), (box(15, 10, 65, 35), 8)), 80, 50, 20, None, None)
    f = next(f for f in d["features"] if f["t"] == "rect")
    names = [d["dims"][f[k]]["name"] for k in ("w", "h")]
    assert names == ["Размер на джоба по дължината", "Размер на джоба по ширината"]


def test_plain_block_gets_nothing():
    L, W, H = 80.0, 50.0, 20.0
    d = design_of(steps((box(0, 0, L, W), H)), L, W, H, None, None)
    assert d["features"] == []


def test_removing_the_step_removes_its_islands():
    d = plate_with_boss()
    layer = next(f for f in d["features"] if f["t"] == "layer")
    d["features"] = [f for f in d["features"] if f is not layer]
    D.drop_islands(d)
    assert d["features"] == []


def test_clean_keeps_the_levels():
    from app.cad import build as B

    d = plate_with_boss()
    again = B.clean(d)
    assert [f.get("islands") for f in again["features"]] == [f.get("islands") for f in d["features"]]
    bad = dict(d, features=[dict(f, islands=["x y"]) if f.get("islands") else f for f in d["features"]])
    with pytest.raises(D.DesignError):
        B.clean(bad)


def test_a_step_can_be_taken_out_of_the_model():
    m = LV.Model(40.0, 30.0, 20.0)
    half = np.zeros((m.n["x"], m.n["y"]), bool)
    half[: m.n["x"] // 2] = True
    m.keep("z", half)
    m.cut("z", 1, np.ones_like(half), 5.0)
    both = m.occ.sum()
    m.replay(0)
    assert m.occ.sum() == pytest.approx(2 * both, rel=0.03)
    m.replay(None)
    assert m.occ.sum() == both


def test_side_outline_follows_the_levels():
    from app.cad import render as R

    d = plate_with_boss()
    side = Polygon(R.silhouette(d, "side")).buffer(0)
    want = box(0, 0, 80, 6).union(box(28, 6, 52, 20))
    assert LV.iou(side, want) > 0.95
    assert Polygon(R.silhouette(d, "top")).area == pytest.approx(80 * 60, rel=0.01)


def test_features_have_their_own_ids():
    d = plate_with_boss()
    ids = [f["id"] for f in d["features"]]
    assert len(ids) == len(set(ids))


def test_depth_is_read_once_when_two_ask_together(tmp_path):
    """Предварителното четене и описанието може да поискат една и съща снимка едновременно."""
    import threading
    import time

    (tmp_path / "photos").mkdir()
    path = tmp_path / "photos" / "top.jpg"
    Image.new("RGB", (200, 160), (120, 120, 120)).save(path)
    shot = {"outer": [[50, 40], [150, 40], [150, 120], [50, 120]], "size": [200, 160]}
    calls, got = [], []

    def load():
        def run(im):
            calls.append(im.size)
            time.sleep(0.2)
            return np.zeros((im.size[1], im.size[0]), np.float32)

        return run

    work = [threading.Thread(target=lambda: got.append(LV.disparity(tmp_path, "top", path, shot, load))) for _ in range(3)]
    for t in work:
        t.start()
    for t in work:
        t.join()
    assert len(calls) == 1 and len(got) == 3 and all(g[1] == got[0][1] for g in got)


def test_large_print_is_not_a_socket():
    """QR код или лого: на картата е наравно със стената, значит е печат; вдлъбнатото е отвор."""
    from shapely.geometry import box

    Z = np.full((100, 60), 20.0, np.float32)
    Z[60:80, 20:40] = 8.0
    m = {"Z": Z, "M": np.ones(Z.shape, bool), "U": 100.0, "V": 60.0, "T": 20.0, "axis": "z"}
    assert LV.printed({"top": m}, "top", box(15, 20, 35, 40))
    assert not LV.printed({"top": m}, "top", box(60, 20, 80, 40))
    assert not LV.printed({"top": m}, "top", box(15, 20, 20, 23))  # малък порт: картата не го вижда
    assert not LV.printed({}, "top", box(15, 20, 35, 40))


def test_groove_runs_out_at_the_ends(tmp_path):
    """Радиатор: каналите излизат от двете страни, а не спират на половин милиметър от ръба; джоб с тънка стена остава."""
    L, W, H = 70.0, 50.0, 22.0
    d = design_of(steps((box(0, 0, L, W), H), (box(0, 10, L, 16), 5.0), (box(0, 30, L, 36), 5.0)), L, W, H, None, None)
    cuts = [f for f in d["features"] if f["t"] == "rect"]
    assert len(cuts) == 2 and all(set(f["over"]) == {"u-", "u+"} for f in cuts)
    assert volume(d, tmp_path) == pytest.approx(L * W * H - 2 * L * 6 * 17, rel=0.04)


def test_a_thin_end_wall_stays():
    """Каналът се удължава до ръба само ако между края му и ръба няма нищо високо."""
    Z = np.full((140, 100), 22.0, np.float32)
    Z[2:138, 30:70] = 5.0
    m = {"Z": Z, "M": np.ones(Z.shape, bool), "U": 70.0, "V": 50.0, "T": 22.0}
    s = {"t": "rect", "u": 35.0, "v": 25.0, "w": 68.0, "h": 20.0, "r": 0.0, "touch": [], "score": 0.95}
    assert LV.opened(m, 5.0, s) == s
    m["Z"] = np.where((np.arange(100) >= 30) & (np.arange(100) < 70), 5.0, 22.0) * np.ones((140, 1))
    got = LV.opened(m, 5.0, s)
    assert set(got["touch"]) == {"u-", "u+"} and got["w"] == 70.0 and got["h"] == 20.0


def test_a_thin_wall_beside_a_pocket_stays():
    """Джоб на 2 мм от края на детайл от 100 мм: стената до него остава, макар че е по-тънка от 3% от размера."""
    shape = {"t": "rect", "u": 9.0, "v": 35.0, "w": 14.0, "h": 30.0, "r": 0.0}
    for tol, edge in ((LV.THIN_WALL, 2.0), (None, 0.0)):  # без tol ръбът е самият край на детайла
        d = D.new("block", 100, 70, 30)
        AS.add_hole(d, None, "z", "top", 100, blind="top", shape=dict(shape), tol=tol)
        assert D.coord(d, d["features"][0]["u"]["lvl"]) == edge


@pytest.mark.parametrize("dip, count", [(0.4, 4), (0, 3)])
def test_the_fourth_mounting_hole(dip, count):
    """Три еднакви отвора в ъглите и слабо вдлъбване в четвъртия: отворите са четири. Без вдлъбване остават три."""
    L, W, H = 70.0, 50.0, 12.0
    at = [(10, 10), (60, 10), (10, 40)]
    parts = [(box(0, 0, L, W), H)] + [(Point(p).buffer(3, 24), 0.0) for p in at]
    if dip:
        parts.append((Point(60, 40).buffer(3, 24), H - dip))
    d = design_of(steps(*parts), L, W, H, None, None)
    holes = [f for f in d["features"] if f["t"] == "hole"]
    assert len(holes) == count
    if dip:
        spots = [D.feature_place(d, f) for f in holes]
        assert any(math.hypot(p["u"] - 60, p["v"] - 40) < 1.5 for p in spots)
        assert len({round(D.value(d, f["d"]), 1) for f in holes}) == 1


def test_a_hole_through_a_wall_asks_for_no_depth():
    """Прозорец в стената на кутия няма дъно: дълбочина не се пита, а отворът стига до празното зад стената."""
    L, W, H = 80.0, 50.0, 30.0
    views = {"top": rect_view(L, W), "side": rect_view(L, H), "end": rect_view(W, H)}
    d = AS.assemble(views, L, W, H)
    r = LV.Reader(d, {}, views)
    r.model.cut("z", 1, r.model.raster("z", [box(3, 3, L - 3, W - 3).exterior.coords]), H - 3)
    spot = {"t": "hole", "u": 30.0, "v": 15.0, "d": 8.0, "touch": [], "score": 1.0}
    mask = r.model.raster("y", [LV.polygon_of(spot).exterior.coords])
    wall = r.model.wall("y", -1, mask)
    assert wall[0] == pytest.approx(3, abs=0.6) and wall[1] == pytest.approx(W - 6, abs=1.0)
    m = {"axis": "y", "sign": -1, "face": "front", "view": "side", "U": L, "V": H, "T": W}
    before = {q["id"] for q in D.questions(d)}
    r.window(m, spot, mask, wall)
    f = d["features"][-1]
    assert 3 < D.value(d, f["depth"]) < W - 3
    asked = {q["id"] for q in D.questions(d)} - before
    assert f["depth"] not in asked and f["d"] in asked
    assert next(i for i in D.describe(d) if i["id"] == f["id"])["text"].endswith("(през стената)")


def plate_maps(field, L, W, H, top_rounds, bottom_rounds=None):
    """Картите на плоча отгоре и (ако bottom_rounds не е None) отдолу. Кръговете са (u, v, d, "table") в мм, по стената;
    след тях може "dark", височината, на която е кръгът, и "light"."""

    def rounds(spots, flip):
        t = np.arange(72) * math.pi / 36
        out = []
        for u, v, dia, table, *more in spots:
            v = W - v if flip else v
            dark, z, light = [*more, *(0.0, H, 1.0)[len(more):]]
            x = SIZE[0] / 2 + (u + dia / 2 * np.cos(t) - L / 2) * FPX / (300.0 - z)
            y = SIZE[1] / 2 - (v + dia / 2 * np.sin(t) - W / 2) * FPX / (300.0 - z)
            out.append({"pts": np.c_[x, y].tolist(), "full": 1.0, "table": table, "dark": dark, "part": 0.0, "light": light})
        return out

    maps = {}
    for name, spots in (("top", top_rounds), ("bottom", bottom_rounds)):
        if spots is None:
            continue
        flip = name == "bottom"
        disp, crop, shot = photo((lambda u, v: field(u, W - v)) if flip else field, L, W, H)
        shot["rounds"] = rounds(spots, flip)
        o = {"view": "top", "eu": np.array([1.0, 0.0]), "ev": np.array([0.0, -1.0 if flip else 1.0])}
        m = LV.ortho(disp, crop, shot, o["eu"], o["ev"], L, W, H)
        maps[name] = LV.placed(m, o, shot, disp, crop) | {"name": name}
        assert maps[name]["face"] == name
    views = {"top": rect_view(L, W), "side": rect_view(L, H), "end": rect_view(W, H)}
    return LV.apply(AS.assemble(views, L, W, H), maps, views)


@pytest.mark.parametrize("bottom, table, count", [([(20, 15, 5, 0.9)], 0.0, 1), ([], 0.9, 0), ([(26, 15, 5, 0.9)], 0.0, 0),
                                                  (None, 0.9, 1), (None, 0.0, 0)])  # fmt: skip
def test_small_hole_that_only_the_photos_show(bottom, table, count):
    """Отвор, през който се вижда масата: картата е гладка там, но ръбът му личи на двете срещуположни снимки (или, ако
    снимката е само една, масата личи през него)."""
    L, W, H = 70.0, 50.0, 12.0
    d = plate_maps(steps((box(0, 0, L, W), H)), L, W, H, [(20, 15, 5, table)], bottom)
    holes = [f for f in d["features"] if f["t"] == "hole"]
    assert len(holes) == count
    if count:
        place = D.feature_place(d, holes[0])
        assert (place["u"], place["v"]) == pytest.approx((20, 15), abs=0.3)
        assert D.value(d, holes[0]["d"]) == pytest.approx(5, abs=0.1) and not holes[0].get("depth")


@pytest.mark.parametrize("dark, bottom, count, through", [(1.0, [], 1, False), (0.3, [], 0, False), (1.0, None, 1, False),
                                                          (1.0, [(20, 15, 5, 0.0, 1.0)], 1, True)])  # fmt: skip
def test_a_dark_circle_without_a_twin_is_a_blind_hole(dark, bottom, count, through):
    """Малък тъмен кръг, който картата не показва: глух отвор, чиято дълбочина се мери; ако го има и на срещуположната
    снимка, е проходен. Кръг, който не е тъмен (надпис, петно), не е отвор."""
    L, W, H = 70.0, 50.0, 12.0
    d = plate_maps(steps((box(0, 0, L, W), H)), L, W, H, [(20, 15, 5, 0.0, dark)], bottom)
    holes = [f for f in d["features"] if f["t"] == "hole"]
    assert len(holes) == count
    if count:
        f = holes[0]
        assert D.value(d, f["d"]) == pytest.approx(5, abs=0.1) and bool(f.get("depth")) != through
        if not through:
            assert 0 < D.depth_of(d, f) < H and f["depth"] in {q["id"] for q in D.questions(d)}


def test_equal_posts_with_screw_holes_ask_once():
    """Кутия с четири стойки за платка: картата ги вижда различно високи (с под 1 мм), а отворите в тях - изобщо не. Една
    височина, един диаметър и една дълбочина за четирите, а отворите са по средата на стойките."""
    L, W, H = 90.0, 60.0, 25.0
    at = [(14, 14), (76, 14), (14, 46), (76, 46)]
    parts = [(box(0, 0, L, W), H), (box(3, 3, L - 3, W - 3), 3.0)]
    parts += [(Point(p).buffer(5, 32), 14.0 + 0.8 * (k == 2)) for k, p in enumerate(at)]
    d = plate_maps(steps(*parts), L, W, H, [(u + 0.2, v, 3.0, 0.0, 1.0, 14.0) for u, v in at])
    posts = [f for f in d["features"] if f["t"] == "hole" and f.get("keep")]
    holes = [f for f in d["features"] if f["t"] == "hole" and not f.get("keep")]
    assert len(posts) == len(holes) == 4
    for fs in (posts, holes):
        assert len({f["depth"] for f in fs}) == 1 and len({f["d"] for f in fs}) == 1
    spots = lambda fs: sorted((round(D.feature_place(d, f)["u"], 2), round(D.feature_place(d, f)["v"], 2)) for f in fs)  # noqa: E731
    assert spots(posts) == spots(holes)
    assert all(D.depth_of(d, f) > D.depth_of(d, posts[0]) for f in holes)


def test_the_circle_in_the_photo_gives_the_size_of_the_hole():
    """Картата е размазана около отвора, а на снимката ръбът му е ясен: размерът и мястото са от нея."""
    L, W, H = 70.0, 50.0, 20.0
    field = steps((box(0, 0, L, W), H), (Point(40, 25).buffer(8, 48), 8.0))
    d = plate_maps(field, L, W, H, [(40.1, 25.1, 16.5, 0.0)])
    hole = next(f for f in d["features"] if f["t"] == "hole")
    place = D.feature_place(d, hole)
    assert D.value(d, hole["d"]) == pytest.approx(16.5, abs=0.1)
    assert (place["u"], place["v"]) == pytest.approx((40.1, 25.1), abs=0.12)
    assert D.depth_of(d, hole) == pytest.approx(12, abs=0.8)


# --- Огледални елементи ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("off, light, count", [(0.0, 1.0, 4), (0.4, 1.05, 4), (6.0, 1.0, 3), (0.0, 2.2, 3)])
def test_a_hole_like_its_mirror_twins_is_a_hole_too(off, light, count):
    """Картата показва три от четирите отвора в ъглите. На мястото на четвъртия снимката има същия кръг: и той е отвор.
    Кръг на друго място или с друг вид (светла глава на винт) не е."""
    L, W, H, d = 70.0, 50.0, 12.0, 8.0
    spots = [(12, 12), (58, 12), (12, 38)]
    field = steps((box(0, 0, L, W), H), *((Point(p).buffer(d / 2), 0.0) for p in spots))
    rounds = [(u, v, d, 0.9) for u, v in spots] + [(58 + off, 38, d, 0.9, 0.0, H, light)]
    found = plate_maps(field, L, W, H, rounds, [(u, v, d, 0.9) for u, v in spots])
    holes = [f for f in found["features"] if f["t"] == "hole"]
    assert len(holes) == count and all(not f.get("depth") for f in holes)
    assert len({f["d"] for f in holes}) == 1  # един размер за всички
    if count == 4:
        place = [D.feature_place(found, f) for f in holes]
        assert any((p["u"], p["v"]) == pytest.approx((58 + off, 38), abs=0.6) for p in place)


def test_mirrored_pockets_have_one_size_and_one_depth():
    """Четирите джоба в ъглите излизат от картата с малко различни размери и дълбочини, а се мерят веднъж."""
    L, W, H = 90.0, 70.0, 20.0
    pockets = [(box(6, 6, 20, 18), 11.0), (box(70, 6, 84.6, 18.4), 10.0), (box(6, 52, 19.4, 64), 11.6), (box(70, 51.7, 84, 64), 10.6)]
    d = plate_maps(steps((box(0, 0, L, W), H), *pockets), L, W, H, [])
    cuts = [f for f in d["features"] if f["t"] == "rect"]
    assert len(cuts) == 4
    for key in ("w", "h", "depth"):
        assert len({f[key] for f in cuts}) == 1, key
    assert D.value(d, cuts[0]["w"]) == pytest.approx(14, abs=0.9) and D.depth_of(d, cuts[0]) == pytest.approx(9.2, abs=0.9)


def test_different_pockets_on_both_sides_stay_different():
    L, W, H = 90.0, 70.0, 20.0
    d = plate_maps(steps((box(0, 0, L, W), H), (box(8, 20, 26, 50), 12.0), (box(60, 25, 82, 45), 12.0)), L, W, H, [])
    cuts = [f for f in d["features"] if f["t"] == "rect"]
    assert len(cuts) == 2 and len({f["w"] for f in cuts}) == 2 and len({f["h"] for f in cuts}) == 2


def test_the_body_under_a_lip_is_round_like_the_box(tmp_path):
    """Кутия с устна: тялото под нея е прибрано от всички страни и ъглите му са заоблени, а не остри от двете очертания."""
    L, W, H, lip, r = 100.0, 80.0, 50.0, 30.0, 14.0
    whole, body = box(0, 0, L, W).buffer(-r).buffer(r, 32), box(4, 4, L - 4, W - 4).buffer(-10).buffer(10, 32)
    sides = [[(4, 0), (U - 4, 0), (U - 4, lip), (U, lip), (U, H), (0, H), (0, lip), (4, lip)] for U in (L, W)]
    views = {"top": rect_view(L, W, np.asarray(whole.exterior.coords)[:-1].tolist()), "side": rect_view(L, H, sides[0]), "end": rect_view(W, H, sides[1])}
    maps = {"top": top_map(steps((whole, H)), L, W, H)}
    disp, crop, shot = photo(steps((whole, H - lip), (body, H)), L, W, H)
    o = {"view": "top", "eu": np.array([1.0, 0.0]), "ev": np.array([0.0, -1.0])}
    maps["bottom"] = LV.placed(LV.ortho(disp, crop, shot, o["eu"], o["ev"], L, W, H), o, shot, disp, crop) | {"name": "bottom"}
    d = LV.apply(AS.assemble(views, L, W, H), maps, views)
    f = next(f for f in d["features"] if f.get("keep") and f["face"] == "bottom")
    assert D.value(d, f["w"]) == pytest.approx(92, abs=0.8) and D.value(d, f["r"]) == pytest.approx(10, abs=2.5)
    assert volume(d, tmp_path) == pytest.approx(whole.area * (H - lip) + body.area * lip, rel=0.01)


@pytest.mark.parametrize("v, count", [(7.0, 0), (3.0, 1)])
def test_a_side_hole_needs_a_wall_around_it(v, count):
    """Плоча 6 мм с втулка: отвор откъм предната стена на ръба на плочата е наполовина във въздуха, а в нея е истински."""
    d = plate_with_boss()
    r = LV.Reader(d, {}, {})
    r.model.cut("z", 1, ~r.model.raster("z", [Point(40, 30).buffer(12, 32).exterior.coords]), 14.0)
    m = {"face": "front", "view": "side", "axis": "y", "sign": -1, "U": 80.0, "V": 20.0}
    f = r.add(m, {"t": "hole", "u": 20.0, "v": v, "d": 3.0, "touch": []}, 25.0)
    r.model.cut("y", -1, r.model.raster("y", [Point(20, v).buffer(1.5, 24).exterior.coords]), 25.0, f)
    r.adrift()
    assert len(r.new) == count and (f in d["features"]) == bool(count)


def test_posts_of_different_heights_are_not_twins():
    """Огледални издатини с еднакво очертание, но едната е ниска: височината ѝ не става като на другата."""
    from app.cad import mirror

    d = AS.assemble({"top": rect_view(80, 60), "side": rect_view(80, 30), "end": rect_view(60, 30)}, 80.0, 60.0, 30.0)
    r = LV.Reader(d, {}, {})
    m = {"face": "top", "view": "top", "axis": "z", "sign": 1, "U": 80.0, "V": 60.0}
    fs = [r.add(m, {"t": "rect", "u": u, "v": 30.0, "w": 10.0, "h": 8.0, "touch": []}, deep, keep=True) for u, deep in ((15, 2.0), (65, 14.0))]
    mirror.equal(r)
    assert [D.value(d, f["depth"]) for f in fs] == [2.0, 14.0]


def test_steps_of_one_hole_are_not_twins():
    """Стъпаловиден отвор в средата: двата кръга са огледални сами на себе си и с близки диаметри, но дълбочините са си техни."""
    from app.cad import mirror

    d = AS.assemble({"top": rect_view(80, 60), "side": rect_view(80, 50), "end": rect_view(60, 50)}, 80.0, 60.0, 50.0)
    r = LV.Reader(d, {}, {})
    m = {"face": "top", "view": "top", "axis": "z", "sign": 1, "U": 80.0, "V": 60.0}
    fs = [r.add(m, {"t": "hole", "u": 40.0, "v": 30.0, "d": wide, "touch": []}, deep) for wide, deep in ((30.0, 4.0), (26.5, 25.0))]
    mirror.equal(r)
    assert [(D.value(d, f["d"]), D.value(d, f["depth"])) for f in fs] == [(30.0, 4.0), (26.5, 25.0)]


def test_an_outline_that_crosses_itself_does_not_lose_the_pockets():
    """Стъпалото отстрани се чертае, после общ размер се уточнява и го пресича: само очертанието става по снимката."""
    d = AS.assemble({"top": rect_view(80, 60), "side": rect_view(80, 30), "end": rect_view(60, 30)}, 80.0, 60.0, 30.0)
    r = LV.Reader(d, {}, {})
    cs = [(0, 0, 0.0, ""), (80, 0, 0.0, ""), (80, 30, 0.0, ""), (50, 30, 0.0, ""), (50, 12, 0.0, ""), (30, 12, 0.0, ""), (30, 30, 0.0, ""), (0, 30, 0.0, "")]
    r.drawn("side", cs, 80.0, 30.0)
    lvl = next(p[0] for p in d["views"]["side"]["pts"] if D.coord(d, p[0]) == pytest.approx(30, abs=1) and p[0] in d["levels"])
    d["dims"][d["levels"][lvl]["dim"]]["v"] = 70.0
    f = r.add({"face": "top", "view": "top", "axis": "z", "sign": 1, "U": 80.0, "V": 60.0},
              {"t": "hole", "u": 15.0, "v": 20.0, "d": 8.0, "touch": []}, 5.0)  # fmt: skip
    with pytest.raises(D.DesignError):
        D.check(d)
    r.sound()
    D.check(d)
    assert f in d["features"] and len(d["views"]["side"]["pts"]) == 8


@pytest.mark.parametrize("deep, count", [(1.5, 1), (0.0, 0)])
def test_a_very_shallow_pocket_is_not_lost(deep, count):
    """Плоча, която мрежата вижда леко наклонена, с плитък канал в по-високия край: дъното му е почти на средната ѝ
    височина, но пада по целия си ръб."""
    hole = steps((box(37, 5, 67, 13), deep))
    m = top_map(lambda u, v: np.where((u >= 0) & (u <= 100) & (v >= 0) & (v <= 70), 20 - 1.8 * v / 70, 0.0) - hole(u, v), 100, 70, 20)
    kids = [k for k in LV.tree(m, *LV.regions(m))["kids"] if k.get("dent")]
    assert len(kids) == count
    if count:
        r = LV.Reader(AS.assemble({"top": rect_view(100, 70), "side": rect_view(100, 20), "end": rect_view(70, 20)}, 100.0, 70.0, 20.0), {}, {})
        r.where = "top"
        assert r.dented(m, kids[0]) and kids[0]["dent"] == pytest.approx(deep, abs=0.4)
        s = r.shapes(m, kids[0])[0]
        assert s["t"] == "rect" and s["w"] == pytest.approx(30, abs=1) and s["h"] == pytest.approx(8, abs=1)


def test_pits_stay_inside_the_round_body():
    """Джоб, чиято стена е отишла точно на края на прибраното тяло, и отвор, който заобленият ъгъл отрязва: и двата
    остават затворени."""
    d = AS.assemble({"top": rect_view(100, 80), "side": rect_view(100, 50), "end": rect_view(80, 50)}, 100.0, 80.0, 50.0)
    r = LV.Reader(d, {}, {})
    m = {"face": "bottom", "view": "top", "axis": "z", "sign": -1, "U": 100.0, "V": 80.0}
    layer = r.add(m, None, 30.0)
    host = r.add(m, {"t": "rect", "u": 50.0, "v": 40.0, "w": 96.0, "h": 76.0, "r": 16.0, "touch": []}, None, keep=True)
    layer["islands"] = [host["id"]]
    r.hosts.append(host)
    pit = r.add(m, {"t": "rect", "u": 50.0, "v": 9.0, "w": 14.0, "h": 14.0, "r": 0.0, "touch": []}, 10.0)
    hole = r.add(m, {"t": "hole", "u": 9.0, "v": 71.0, "d": 6.0, "touch": []}, 10.0)
    near = r.add(m, {"t": "hole", "u": 91.8, "v": 71.8, "d": 10.4, "touch": []}, 10.0)  # на 1 мм от страните
    r.walled_in()
    body = LV.feature_polygon(d, host)
    assert D.value(d, host["r"]) < 16
    for f in (pit, hole):
        assert body.buffer(-0.9).contains(LV.feature_polygon(d, f))
    assert body.buffer(-0.7).contains(LV.feature_polygon(d, near))


@pytest.mark.parametrize("found, leaning, right", [
    ([(0.26, 51.7), (0.19, 60.0)], True, 51.7),  # рамката на ключ: пред нея в едното очертание стърчи клавиш
    ([(0.26, 51.7), (0.19, 60.0)], False, 60.0),  # нищо наклонено: по-равното
    ([(0.26, 59.2), (0.19, 60.0)], True, 60.0),  # почти еднакви: по-равното
])
def test_a_tilted_key_hides_the_frame_behind_it(found, leaning, right):
    assert LV.lowest(found, 2.7, leaning) == right


@pytest.mark.parametrize("ways, leaning", [((1, -1), True), ((0, 0), False)])
def test_only_faces_tilted_apart_count_as_leaning(ways, leaning):
    """Рамка на 10 мм и върху нея две съседни лица: наклонени на различни страни или равни."""
    n, T = 100, 20.0
    x = (np.arange(n) + 0.5) / n
    img = np.full((n, n), 10.0)
    img[20:80, 20:80] = 17.0
    over = img.copy()
    for way, part in zip(ways, (slice(20, 50), slice(50, 80))):
        over[20:80, part] += way * 6.0 * (x[20:80, None] - 0.5)
    m = {"M": np.ones((n, n), bool), "over": over, "T": T, "U": 100.0, "V": 100.0, "step": (1.0, 1.0), "Z": over}
    assert LV.leans(m, img, 10.0) is leaning
