"""Дълбоки отвори и кухи детайли (levels.Reader.sunken, spare, build.lower): каквото снимката показва като отвор, не
остава плътно, а дълбочина, която не се вижда, се пита."""

import math

import numpy as np
import pytest
from shapely.geometry import Point, box

from app.cad import assemble as AS
from app.cad import build as B
from app.cad import design as D
from app.cad import levels as LV
from app.cad import rank
from app.cad import rounds as RO
from tests.test_cad_levels import rect_view, steps, top_map

L, W, H = 80.0, 60.0, 50.0


def reader(depth: float, shape=None, wide: float = 28.0):
    """Кутия с кръгъл отвор отгоре, от който картата е видяла парчето shape на дълбочина depth."""
    m = top_map(steps((box(0, 0, L, W), H)), L, W, H)
    views = {"top": rect_view(L, W), "side": rect_view(L, H), "end": rect_view(W, H)}
    r = LV.Reader(AS.assemble(views, L, W, H), {"top": m}, views)
    disc = Point(40, 30).buffer(wide / 2, 64)
    if shape is None:
        s = LV.round_shape(disc)
    else:
        q = disc.difference(shape)
        x0, y0, x1, y1 = q.bounds
        s = {"t": "rect", "u": (x0 + x1) / 2, "v": (y0 + y1) / 2, "w": x1 - x0, "h": y1 - y0, "touch": [],
             "shape": [((x - x0) / (x1 - x0), (y - y0) / (y1 - y0)) for x, y in list(q.exterior.coords)[:-1]]}
        s["corners"] = []
    f = r.add(m, s, depth)
    r.model.cut("z", 1, r.model.raster("z", [LV.polygon_of(s).exterior.coords]), depth, f)
    return r, m


def looks(monkeypatch, r, part: float) -> None:
    monkeypatch.setattr(type(r), "photo", lambda self, m: object())
    monkeypatch.setattr(RO, "within", lambda e, line: {"part": part})


def open_at(r, x: float, y: float, z: float) -> bool:
    n = r.model.n
    return not r.model.occ[int(x / L * n["x"]), int(y / W * n["y"]), int(z / H * n["z"])]


def test_a_piece_of_a_round_opening_is_the_whole_opening():
    """Нещо в отвора закрива средата му и половината: останалото парче пак има кръгъл ръб."""
    r, m = reader(20.0, box(36, 12, 44, 38))
    assert not open_at(r, 40, 25, 40)
    r.sunken(m)
    (f,) = r.new
    assert f["t"] == "hole" and D.value(r.d, f["d"]) == pytest.approx(28, abs=0.6)
    assert open_at(r, 40, 25, 40) and open_at(r, 50, 30, 40) and not open_at(r, 40, 25, 25)


def test_an_arc_around_something_is_the_whole_opening():
    """Контактите на фасунга закриват всичко без тясна дъга покрай стената."""
    r, m = reader(20.0, Point(42, 30).buffer(13.5).union(box(50, 20, 60, 40)), 32.0)
    r.sunken(m)
    (f,) = r.new
    assert f["t"] == "hole" and D.value(r.d, f["d"]) == pytest.approx(32, abs=1.5) and open_at(r, 42, 30, 40)


def test_the_groove_around_a_post_does_not_cut_the_post():
    """Гърлото на фасунга е по-високо от дъното около него: дъгата не става отвор, който го изрязва."""
    r, m = reader(20.0, Point(42, 30).buffer(13.5).union(box(50, 20, 60, 40)), 32.0)
    r.add(m, LV.round_shape(Point(40, 30).buffer(13, 64)), 5.0, keep=True)
    r.sunken(m)
    assert sorted(f["t"] for f in r.new) == ["hole", "rect"] and not open_at(r, 42, 30, 40)


def test_the_edge_of_a_post_is_not_a_hole_through_it():
    r, m = reader(20.0)
    r.add(m, LV.round_shape(Point(40, 30).buffer(13.6, 64)), 5.0, keep=True)
    r.sunken(m)
    assert [bool(f.get("keep")) for f in r.new] == [True] and not open_at(r, 40, 30, 40)


def test_an_opening_in_a_wide_post_is_still_the_whole_opening():
    """Отворът е в по-широка издатина: тя не е нещо в него."""
    r, m = reader(20.0, box(36, 12, 44, 38))
    r.add(m, LV.round_shape(Point(40, 30).buffer(25, 64)), 1.0, keep=True)
    r.sunken(m)
    assert sorted(f["t"] for f in r.new) == ["hole", "hole"] and open_at(r, 40, 25, 40)


def test_a_pocket_that_is_not_round_keeps_its_shape():
    r, m = reader(20.0, box(20, 0, 60, 31))  # половин кръг
    r.sunken(m)
    assert [f["t"] for f in r.new] == ["rect"]


def asked(r):
    """Въпросът за дълбочината, както стига до телефона и сайта: след връщане на описанието към сървъра."""
    r.doubts()
    (q,) = [q for q in rank.questions(B.clean(r.d)) if q["id"] == r.new[0]["depth"]]
    return q


def test_a_deep_narrow_opening_keeps_the_photo_number_and_is_asked(monkeypatch):
    """Тесен отвор, който и по картата е дълбок: удвоен би минал през целия детайл."""
    r, m = reader(30.0, wide=17.0)
    looks(monkeypatch, r, 0.1)
    r.sunken(m)
    q = asked(r)
    assert q["value"] == pytest.approx(30, abs=0.1) and q["unsure"]


def test_a_floor_that_is_not_seen_is_asked(monkeypatch):
    r, m = reader(20.0)
    looks(monkeypatch, r, 0.1)
    r.sunken(m)
    q = asked(r)
    assert q["value"] == pytest.approx(40, abs=0.5) and q["unsure"] and q["main"]
    assert q["hint"].startswith(LV.UNSURE["dark"])


def test_an_opening_with_something_inside_is_asked_too(monkeypatch):
    r, m = reader(20.0)
    looks(monkeypatch, r, 0.9)
    r.new[0]["islands"] = [r.add(m, LV.round_shape(Point(40, 30).buffer(4, 64)), 12.0, keep=True)["id"]]
    r.sunken(m)
    q = asked(r)
    assert q["value"] == 20.0 and q["unsure"] and q["main"] and q["hint"].startswith(LV.UNSURE["inside"])


def test_the_reason_is_never_cut_off():
    """Подсказката е единственото, което и старите версии на приложението показват."""
    r, _ = reader(20.0)
    longest = "С дълбокомера: рамото е върху ръба на джоба, пръчката - до издатината."
    for why, text in LV.UNSURE.items():
        dim = r.d["dims"][r.new[0]["depth"]] | {"hint": f"{text} {longest}"}
        r.d["dims"][r.new[0]["depth"]] = dim
        assert B.clean(r.d)["dims"][r.new[0]["depth"]]["hint"] == dim["hint"], why


def test_only_the_widest_few_are_asked():
    r, m = reader(20.0)
    for x, deep in ((12, 5.0), (68, 9.0)):
        r.add(m, LV.round_shape(Point(x, 10).buffer(6 + deep / 10, 64)), deep)
    r.unsure = {f["id"]: ("dark", LV.feature_polygon(r.d, f).area) for f in r.new}
    r.doubts()
    assert [bool(r.d["dims"][f["depth"]].get("unsure")) for f in r.new] == [True, False, True]


def test_a_floor_the_photo_shows_keeps_its_depth(monkeypatch):
    r, m = reader(20.0)
    looks(monkeypatch, r, 0.9)
    r.sunken(m)
    assert D.value(r.d, r.new[0]["depth"]) == 20.0 and not r.unsure


def test_a_measured_depth_is_not_changed(monkeypatch):
    r, m = reader(20.0)
    looks(monkeypatch, r, 0.1)
    r.told = [(r.new[0]["depth"], 20.0, 21.0)]  # перспективата го е измерила
    r.sunken(m)
    assert D.value(r.d, r.new[0]["depth"]) == 20.0


def test_a_floor_always_stays_under_the_opening(monkeypatch):
    r, m = reader(49.0)
    looks(monkeypatch, r, 0.1)
    r.sunken(m)
    assert D.value(r.d, r.new[0]["depth"]) == pytest.approx(H - LV.SUNK_LEFT[0] * H, abs=0.6)
    assert not open_at(r, 40, 30, 1)


def test_the_wall_seen_at_an_angle_is_not_empty_space():
    """Леко конусно тяло, снимано малко отстрани: до едната му страна се вижда тясна ивица от стената, а не празно."""
    m = top_map(steps((box(0, 0, L, W), H)), L, W, H)
    views = {"top": rect_view(L, W), "side": rect_view(L, H), "end": rect_view(W, H)}
    r = LV.Reader(AS.assemble(views, L, W, H), {"top": m}, views)
    X = (np.arange(m["Z"].shape[0]) + 0.5) * m["step"][0]
    for wide, cut in ((4.0, False), (20.0, True)):
        low = np.repeat((X < wide)[:, None], m["Z"].shape[1], 1)
        q = m | {"Z": np.where(low, 30.0, m["Z"]), "root": {"mask": low, "base": low, "level": 30.0, "flat": False, "kids": [], "seen": True}}
        r.spare(q)
        assert open_at(r, 2, 30, 45) is cut


def test_a_post_already_cut_away_does_not_lose_the_pocket():
    """Двустранна черупка: издатина в долния джоб е там, където горният вече е махнал всичко. Долният пак се реже."""
    pytest.importorskip("cadquery")

    d = D.new("block", L, W, H)
    d = D.set_values(d, {i: q["v"] for i, q in d["dims"].items()})
    for face, w, depth in (("top", 40.0, 30.0), ("bottom", 70.0, 25.0)):
        d = D.add_feature(d, {"t": "rect", "face": face, "through": False, "centered": [True, True]})
        f = d["features"][-1]
        d = D.set_values(d, {f["w"]: w, f["h"]: 0.7 * w, f["depth"]: depth})
    text = B.code(B.clean(D.set_values(d, {i: q["v"] for i, q in d["dims"].items()})))
    ns: dict = {}
    exec(text, ns)  # noqa: S102 (както build.solid)
    cq = ns["cq"]
    whole = cq.Workplane("XY").box(L, W, H, centered=False)
    first = ns["lower"](whole, "z", "+", H, 30.0, (40, 30, lambda wp: wp.circle(20)), [])
    both = ns["lower"](first, "z", "-", H, 25.0, (40, 30, lambda wp: wp.circle(25)), [(40, 30, lambda wp: wp.circle(5), 20.0)])
    want = L * W * H - math.pi * 20**2 * 30 - math.pi * 25**2 * 25 + math.pi * 20**2 * 5
    assert ns["volume"](both) == pytest.approx(want, rel=0.01)


def test_a_post_the_kernel_cannot_join_is_dropped_and_not_the_whole_pocket(monkeypatch):
    pytest.importorskip("cadquery")

    r, m = reader(20.0, None, 40.0)
    pit = r.new[0]
    post = r.add(m, {"t": "hole", "u": 40.0, "v": 30.0, "d": 10.0, "touch": []}, 5.0, keep=True)
    pit["islands"] = [post["id"]]
    d = D.set_values(r.d, {i: q["v"] for i, q in r.d["dims"].items()})
    real = B.code
    broken = lambda d, *a: real(d, *a).replace("a, b = volume(body), volume(more)", "raise ValueError('failed')")  # noqa: E731
    monkeypatch.setattr(B, "code", broken)
    assert B.failing(B.clean(d)) == {post["id"]}
    monkeypatch.undo()
    assert B.failing(B.clean(d)) == set()
