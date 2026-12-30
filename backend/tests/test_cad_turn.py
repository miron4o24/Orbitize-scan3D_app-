"""Кръглите тела (app/cad/turn.py): шийка, гнездо и конус стават кръгли, а квадратното си остава квадратно. Детайлите са
измислени, дълбочината е изчислена."""

import copy
import functools
import math

import numpy as np
import pytest
from shapely.geometry import Point, Polygon, box

from app.cad import assemble as AS
from app.cad import build as B
from app.cad import design as D
from app.cad import levels as LV
from app.cad import render as R
from app.cad import service as S
from app.cad import turn as TN
from tests.test_cad_levels import photo, rect_view, volume

W, H = 40.0, 60.0
C = W / 2


def bottle(z):
    """Радиусът на дъното, конуса и шийката."""
    return np.where(z < 25, 20.0, np.where(z < 40, 20.0 - (z - 25) / 15 * 11, 9.0))


def section(shape, r):
    """Половината дебелина на сечението на разстояние x от средата: кръг, квадрат или заоблен квадрат с радиус 0,3 r."""

    def half(x):
        x = np.abs(x)
        if shape == "round":
            return np.where(x < r, np.sqrt(np.maximum(r * r - x * x, 0)), 0.0)
        q = 0.3 * r if shape == "soft" else 0.0
        over = np.maximum(x - (r - q), 0.0)
        return np.where(x < r, r - q + np.sqrt(np.maximum(q * q - over * over, 0)), 0.0)

    return half


def side_map(name, shape, radius):
    """Картата отпред или отстрани на тяло с това сечение и този радиус по височината."""

    def field(u, v):
        inside = (v >= 0) & (v <= H)
        got = section(shape, radius(np.clip(v, 0, H)))(u - C)
        return np.where(inside & (got > 0), C + got, 0.0)

    disp, crop, shot = photo(field, W, H, W)
    view = {"front": "side", "right": "end"}[name]
    o = {"view": view, "eu": np.array([1.0, 0.0]), "ev": np.array([0.0, 1.0])}
    return LV.placed(LV.ortho(disp, crop, shot, o["eu"], o["ev"], W, H, W), o, shot, disp, crop) | {"name": name}


def outline(radius):
    z = np.linspace(0, H, 241)
    r = radius(z)
    return [(C + q, h) for q, h in zip(r, z)] + [(C - q, h) for q, h in zip(r[::-1], z[::-1])]


def views_of(radius, top):
    face = [tuple(q) for q in np.asarray(top.exterior.coords)[:-1]]
    return {"top": rect_view(W, W, face), "side": rect_view(W, H, outline(radius)), "end": rect_view(W, H, outline(radius))}


@functools.cache
def maps_of(shape, radius):
    return {name: side_map(name, shape, radius) for name in ("front", "right")}


ROUND, SQUARE = Point(C, C).buffer(C, 64), box(0, 0, W, W)
SOFT = box(6, 6, W - 6, W - 6).buffer(6, 32)


def test_a_bottle_is_one_round_body(tmp_path):
    views = views_of(bottle, ROUND)
    got = TN.find(views, maps_of("round", bottle), W, W, H)
    assert got["axis"] == "z" and got["c"] == pytest.approx([0.5, 0.5], abs=0.01) and len(got["profile"]) == 1
    d = AS.assemble(views, W, W, H)
    before = volume(copy.deepcopy(d), tmp_path / "a")
    whole = math.pi * (20**2 * 25 + 15 / 3 * (20**2 + 20 * 9 + 9**2) + 9**2 * 20)
    after = volume(B.clean(TN.add(d, got)), tmp_path / "b")
    assert before > 1.05 * whole and after == pytest.approx(whole, rel=0.02)


def test_an_unclear_edge_does_not_leave_a_thin_plate(tmp_path):
    """До самото дъно двете очертания се разминават (сянка): там не бива да остане лист с размера на целия детайл."""
    views = views_of(bottle, ROUND)
    end = [(C + (q - C) * (0.8 if h < 1.5 else 1.0), h) for q, h in outline(bottle)]
    got = TN.find(views | {"end": rect_view(W, H, end)}, maps_of("round", bottle), W, W, H)
    assert got["profile"][0][0][0] == 0.0 and got["profile"][-1][-1][0] == 1.0


def test_a_rounded_end_has_no_sheet_on_top():
    """Заоблен връх: силуетът свършва малко под мярката. Последните редове са като до тях, а не с по-големия радиус отдолу."""
    dome = lambda z: np.where(z < 45, 20.0, 20.0 * np.sqrt(np.clip(1 - ((z - 45) / 14.7) ** 2, 0.0, 1)))  # noqa: E731
    line = [q for q in outline(dome) if q[1] <= 59.4]
    got = TN.find(views_of(dome, ROUND) | {v: rect_view(W, H, line) for v in ("side", "end")}, maps_of("round", dome), W, W, H)
    q = np.array(got["profile"][-1])
    assert q[-1, 0] == 1.0 and q[-1, 1] <= q[q[:, 0] < 0.985][-1, 1]


@pytest.mark.parametrize("shape, top", [("square", SQUARE), ("soft", SOFT)])
def test_a_square_post_stays_square(shape, top):
    """Същите очертания отпред и отстрани, но стените са равни (или само ъглите са заоблени)."""
    assert TN.find(views_of(bottle, top), maps_of(shape, bottle), W, W, H) is None


def test_the_outline_from_above_decides_too():
    """Отстрани личи кръгло, но отгоре е квадрат: кръгло е само това, което се събира в него и личи на страните."""
    maps = {"front": maps_of("round", bottle)["front"], "right": maps_of("square", bottle)["right"]}
    assert TN.find(views_of(bottle, ROUND), maps, W, W, H) is None  # от едната посока е равно


def mixed(z):
    return np.where(z < 25, 20.0, 9.0)


def test_only_the_round_section_of_a_square_base_turns(tmp_path):
    """Квадратна основа с кръгла шийка: завърта се само шийката."""
    square, round_ = maps_of("square", mixed), maps_of("round", mixed)
    maps = {}
    for name in square:
        a, b = square[name], round_[name]
        low = np.arange(a["over"].shape[1]) < 25 / H * a["over"].shape[1]
        maps[name] = a | {"over": np.where(low[None], a["over"], b["over"]), "M": np.where(low[None], a["M"], b["M"])}
    views = views_of(mixed, SQUARE)
    got = TN.find(views, maps, W, W, H)
    (first, *_, last) = got["profile"][0]
    assert len(got["profile"]) == 1 and first[0] == pytest.approx(25 / H, abs=0.02) and last[0] == 1.0
    d = TN.add(AS.assemble(views, W, W, H), got)
    assert volume(d, tmp_path) == pytest.approx(W * W * 25 + math.pi * 81 * 35, rel=0.02)


def test_a_gear_keeps_its_teeth(tmp_path):
    """Зъбно колело с главина: главината е кръгла, а зъбите остават."""
    n = 16
    t = np.arange(4 * n) * 2 * math.pi / (4 * n)
    teeth = Polygon([(C + r * math.cos(a), C + r * math.sin(a)) for a, r in zip(t, np.tile([20, 20, 16, 16], n))])
    views = views_of(mixed, teeth)
    got = TN.find(views, maps_of("round", mixed), W, W, H)
    assert got["profile"][0][0][0] == pytest.approx(25 / H, abs=0.02)
    assert volume(TN.add(AS.assemble(views, W, W, H), got), tmp_path) == pytest.approx(teeth.area * 25 + math.pi * 81 * 35, rel=0.02)


@pytest.mark.parametrize("axis", "xyz")
def test_the_model_and_the_solid_agree_on_every_axis(axis, tmp_path):
    size = {"x": 40.0, "y": 40.0, "z": 40.0} | {axis: 60.0}
    d = D.new("block", size["x"], size["y"], size["z"])
    TN.add(d, {"axis": axis, "c": [0.45, 0.5], "profile": [[[0.0, 0.2], [0.3, 0.2]], [[0.6, 0.4], [1.0, 0.1]]]})
    model = LV.Model(size["x"], size["y"], size["z"])
    f = d["features"][0]
    model.turn(f["axis"], f["c"], f["profile"])
    whole = size["x"] * size["y"] * size["z"]
    want = 1600 * 18 + math.pi * 64 * 18 + math.pi * 24 / 3 * (16**2 + 16 * 4 + 4**2)
    assert volume(B.clean(d), tmp_path) == pytest.approx(want, rel=0.005)
    assert model.occ.mean() * whole == pytest.approx(want, rel=0.02)


def test_the_round_body_can_be_removed_and_is_checked():
    d = TN.add(D.new("block", 40, 40, 60), {"axis": "z", "c": [0.5, 0.5], "profile": [[[0.0, 0.5], [1.0, 0.2]]]})
    assert D.label(d, d["features"][0]) == "Кръгло тяло: завъртяно около височината"
    assert B.clean(d)["features"] == d["features"] and not D.remove(d, "turn1")["features"]
    for bad in ({"axis": "q"}, {"c": [0.5]}, {"profile": []}, {"profile": [[[0.5, 0.2], [0.1, 0.2]]]}, {"profile": [[[0, 0.2], [1, "2"]]]},
                {"profile": [[[0, 0.0], [1, 0.2]]]}):  # fmt: skip
        with pytest.raises(D.DesignError):
            B.clean(d | {"features": [d["features"][0] | bad]})


@pytest.mark.parametrize("flipped", [False, True])
def test_a_map_seen_inside_out_is_not_believed(flipped):
    """Отдолу мрежата вижда стърчащата шийка като дупка: според очертанията там няма как да е високо."""
    d = TN.add(D.new("block", W, W, H), {"axis": "z", "c": [0.5, 0.5], "profile": [[[0.0, 0.5], [0.4, 0.5], [0.41, 0.2], [1.0, 0.2]]]})
    x = (np.arange(200) + 0.5) / 200 * W
    far = np.hypot(x[:, None] - C, x[None] - C)
    Z = np.where(far < 8, H, np.where(far < C, 24.0, 0.0))
    m = {"axis": "z", "sign": 1, "T": H, "M": far < C, "Z": np.where(far < C, H + 24.0 - Z, 0.0) if flipped else Z}
    r = LV.Reader(d, {"top": m}, {})
    r.model.turn("z", *(d["features"][0][k] for k in ("c", "profile")))
    assert r.believable(m) is not flipped


@pytest.mark.parametrize("already", ["round", "square"])
def test_what_is_already_round_is_not_turned_again(already):
    """Дръжка, прочетена като цилиндър с диаметър, остава с мярката си: силуетът я показва малко по-тънка."""
    m = LV.Model(W, W, H)
    x = (np.arange(m.n["x"]) + 0.5) / m.n["x"] * W - C
    y = (np.arange(m.n["y"]) + 0.5) / m.n["y"] * W - C
    far = np.hypot(x[:, None], y[None]) if already == "round" else np.maximum(abs(x)[:, None], abs(y)[None])
    m.cut("z", 1, far > 10, 40.0)
    got = {"axis": "z", "c": [0.5, 0.5], "profile": [[[0.4, 9.3 / W], [1.0, 9.3 / W]]]}
    assert (TN.needed(got, m) is None) is (already == "round")


def test_the_user_is_told_when_the_depth_could_not_be_read(tmp_path, monkeypatch):
    """Свърши ли паметта за дълбочината, детайлът е само по очертанията си и приложението го казва (notes)."""
    def full(*a, **k):
        raise RuntimeError("bad allocation")

    views = views_of(bottle, ROUND)
    (tmp_path / "cad").mkdir()
    monkeypatch.setattr(S, "LEVELS", True)
    monkeypatch.setattr(LV, "available", lambda: True)
    monkeypatch.setattr(LV, "read", full)
    monkeypatch.setattr(S, "shots", lambda job: {})
    monkeypatch.setattr(S.P, "layout", lambda sh, *a, **k: {"orient": {}, "warnings": []})
    monkeypatch.setattr(S.P, "resolve", lambda lay, values: (W, W, H))
    monkeypatch.setattr(S, "read_photos", lambda job, sh, size, flips, flat: ({"orient": {}, "warnings": []}, views, [], S.level_maps(job, sh, {}, *size)))
    monkeypatch.setattr(S, "seams", lambda *a: [])
    monkeypatch.setattr(S, "add_details", lambda *a, **k: None)
    monkeypatch.setattr(S, "present", lambda job: [])
    assert S.NO_LEVELS in S.assemble(tmp_path, {"L": W, "W": W, "H": H})["notes"]


@pytest.mark.parametrize("axis, view", [("z", "side"), ("z", "end"), ("x", "side"), ("x", "top"), ("y", "end")])
def test_the_drawing_shows_the_neck(axis, view):
    """Чертежът и въпросите в приложението показват шийката, а не цялата кутия."""
    d = TN.add(D.new("block", W, W, W), {"axis": axis, "c": [0.5, 0.5], "profile": [[[0.5, 0.2], [1.0, 0.2]]]})
    seen = Polygon(R.stepped_outline(d, view, np.array([(0, 0), (W, 0), (W, W), (0, W)], float)))
    assert R.stepped(d) and seen.area == pytest.approx(W * W / 2 + W / 2 * 0.4 * W, rel=0.01)
    assert R.drawing(d).size[0] > 100


@pytest.mark.parametrize("angle", [0, 20, -35])
def test_a_round_flange_over_a_box_is_measured_along_the_box(angle):
    """Отгоре почти всичко е кръг, а късите прави на тялото и ушите му показват осите: най-малкият описан правоъгълник
    беше завъртян с 20 градуса и детайлът изглеждаше почти квадратен."""
    from shapely.affinity import rotate

    from app.cad.fit import main_axes

    shape = Point(0, 0).buffer(25, 64).union(box(-21, -18, 21, 18)).union(box(-33, -14, 0, -5)).union(box(0, -1, 32, 8))
    ring = np.asarray(rotate(shape, angle, origin=(0, 0)).exterior.coords)[:-1]
    assert main_axes(ring)[2] == pytest.approx(angle, abs=1.5)
