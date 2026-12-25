"""Нивата по стените (app/cad/levels.py) върху изчислена дълбочина: детайлите са измислени, височините - известни."""

import math

import numpy as np
import pytest
from shapely.geometry import Point, box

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
    assert D.value(d, layer["depth"]) == pytest.approx(14, abs=0.6)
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
