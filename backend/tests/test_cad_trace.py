"""Очертанията от прави и дъги (app/cad/trace.py) и изгледите от тях: формите са измислени, шумът е като на снимка."""

import math

import numpy as np
import pytest
from shapely.geometry import Polygon, box

from app.cad import assemble as AS
from app.cad import build as B
from app.cad import design as D
from app.cad import fit
from app.cad import levels as LV
from app.cad import trace as T


def noisy(points, noise=0.12, step=0.3):
    rng = np.random.default_rng(0)
    r = np.asarray(Polygon(points).segmentize(step).exterior.coords)[:-1]
    return np.asarray(Polygon(r + rng.normal(0, noise, r.shape)).buffer(0).exterior.coords)[:-1]


def arc(u, v, r, a, b, n=40):
    t = np.radians(np.linspace(a, b, n))
    return [(u + r * math.cos(x), v + r * math.sin(x)) for x in t]


STEPPED = [(0, 0), (56, 0), (56, 10), (40, 10), (40, 20), (15, 20), (15, 10), (0, 10)]
FORK = [(0, 6), (30, 6), (30, 0), (75, 0), (75, 9), (41, 9), (41, 21), (75, 21), (75, 30), (30, 30), (30, 24), (0, 24)]
RIB = [(0, 0), (60, 0), (60, 5), (45, 5), (5, 40), (5, 50), (0, 50)]
LIPPED = [(2, 0), (98, 0), (98, 34), (100, 36), (100, 42), (98, 42), (98, 56), (2, 56), (2, 42), (0, 42), (0, 36), (2, 34)]


def ring_of(got):
    return Polygon(fit.rounded(got["corners"]) if got["corners"] else got["pts"])


@pytest.mark.parametrize("points, U, V", [(STEPPED, 56, 20), (FORK, 75, 30), (RIB, 60, 50)])
def test_straight_outline_keeps_its_corners(points, U, V):
    got = T.lined(noisy(points), U, V)
    corners = np.array([c[:2] for c in got["corners"]])
    assert len(corners) == len(points) and not any(c[2] for c in got["corners"])
    for p in points:
        assert np.linalg.norm(corners - p, axis=1).min() < 0.8


def test_a_small_lip_is_not_lost():
    """Устна от 2 мм на детайл от 100 мм: старите ъгли (fit.corners) я приемаха за шум и детайлът ставаше кутия."""
    got = T.lined(noisy(LIPPED), 100, 56)
    made, true = ring_of(got), Polygon(LIPPED)
    assert made.symmetric_difference(true).area < 0.006 * true.area
    assert not T.apart(np.asarray(made.exterior.coords), np.array(LIPPED, float), 100)
    assert T.apart(np.array([(0, 0), (100, 0), (100, 56), (0, 56)], float), np.array(LIPPED, float), 100)


def test_roundings_get_their_radius_and_the_walls_stay_flat():
    r = 6
    plate = [*arc(r, r, r, 180, 270), *arc(80 - r, r, r, 270, 360), *arc(80 - r, 50 - r, r, 0, 90), *arc(r, 50 - r, r, 90, 180)]
    got = T.lined(noisy(plate), 80, 50)["corners"]
    assert len(got) == 4 and all(abs(c[2] - r) < 0.9 for c in got)
    assert {round(c[0]) for c in got} == {0, 80} and {round(c[1]) for c in got} == {0, 50}


def test_a_half_round_end_is_two_tangent_corners():
    end = [(0, 0), (60, 0), *arc(60, 15, 15, -90, 90), (0, 30)]
    got = T.lined(noisy(end), 75, 30)["corners"]
    assert sorted(round(c[2]) for c in got) == [0, 0, 15, 15]


def test_an_arc_between_walls_stays_an_arc():
    top = [(0, 0), (80, 0), (80, 30), *arc(40, -5, math.hypot(40, 35), math.degrees(math.atan2(35, 40)), 180 - math.degrees(math.atan2(35, 40))), (0, 30)]
    V = -5 + math.hypot(40, 35)
    got = T.lined(noisy(top), 80, V)
    assert got["corners"] is None and len(got["arcs"]) == 1
    tags = T.tagged(got)
    assert [t[3] for t in tags].count("arc") == 1 and [t[3] for t in tags].count("") == 3
    assert ring_of(got).symmetric_difference(Polygon(top)).area < 0.01 * Polygon(top).area


def test_a_coin_is_left_to_the_smooth_curve():
    assert T.lined(noisy(arc(20, 20, 20, 0, 356, 90)), 40, 40) is None


def test_the_simplest_outline_costs_least():
    """От няколко очертания на един изглед вярното е най-простото: перспективата добавя наклони."""
    tilted = [(0, 0), (56, 0), (56, 9), (40, 10.5), (40, 20), (15, 20), (15, 10.5), (0, 9)]
    assert T.cost(noisy(STEPPED), 56, 20) + 1 < T.cost(noisy(tilted), 56, 20)


def test_an_almost_symmetric_outline_becomes_symmetric():
    crooked = [(0, 0), (100, 0), (100, 30), (70.4, 30), (70.4, 50), (30.2, 50), (30.2, 30.4), (0, 30.4)]
    got = T.even(noisy(crooked), 100, 50)
    mirrored = Polygon(np.c_[100 - got[:, 0], got[:, 1]])
    assert Polygon(got).symmetric_difference(mirrored).area < 1.0
    assert Polygon(got).symmetric_difference(Polygon(crooked)).area < 0.02 * Polygon(crooked).area


def test_a_one_sided_step_stays_one_sided():
    ell = noisy([(0, 0), (100, 0), (100, 20), (40, 20), (40, 50), (0, 50)])
    assert T.even(ell, 100, 50) is ell


def design(U=100.0, V=56.0):
    return D.new("block", U, 40.0, V)


def test_side_view_keeps_the_lip_and_asks_only_for_long_walls():
    d = design()
    d["views"]["side"] = AS.fine_view(d, T.tagged(T.lined(noisy(LIPPED), 100, 56)), "x", "z", 100, 56, "side", [])
    asked = [i for i in D.used_dims(d) if i not in ("L", "W", "H")]
    assert len(asked) == 1 and abs(d["dims"][asked[0]]["v"] - 2) < 0.4  # еднаквият отстъп от двата края: един размер
    made = Polygon([p[:2] for p in D.outline(d, "side")])
    assert made.symmetric_difference(Polygon(LIPPED)).area < 0.01 * Polygon(LIPPED).area


def test_levels_never_cross_the_outline():
    """Ниво, преместено до вече измерена стена, може да обърне очертанието: тогава остават без нея."""
    d = design(100, 50)
    d["levels"]["Ldp"] = {"axis": "z", "dim": D.add_dim(d, "dp", 20.5, "Дълбочина", ""), "from": "end", "tag": "own"}
    cs = [(0, 0, 0, ""), (100, 0, 0, ""), (100, 29.0, 0, ""), (60, 29.0, 0, ""), (60, 28.0, 0, ""), (55, 28.0, 0, ""),
          (55, 29.4, 0, ""), (50, 29.4, 0, ""), (50, 50, 0, ""), (0, 50, 0, "")]  # fmt: skip
    spec = AS.fine_view(d, cs, "x", "z", 100, 50, "side", [], [("z", 29.5, "Ldp")])
    d["views"]["side"] = spec
    assert Polygon([p[:2] for p in D.outline(d, "side")]).is_valid
    D.check(d)


@pytest.mark.parametrize("shift", [0.0, 0.2])
def test_notches_made_by_other_elements_are_filled(shift):
    """round_box: изрезът, който не трябва, го няма, а заобленият край остава заоблен и на 0,2 мм от рамката."""
    cs = [(0, 0, 0, ""), (100 - shift, 0, 15.0, ""), (100 - shift, 30, 15.0, ""), (60, 30, 0, ""), (60, 20, 0, ""),
          (40, 20, 0, ""), (40, 30, 0, ""), (0, 30, 0, "")]  # fmt: skip
    kept = T.round_box(cs, 100.0, 30.0, lambda poly: True)
    assert len(kept) == 8 and [c[2] for c in kept].count(15.0) == 2
    gone = T.round_box(cs, 100.0, 30.0, lambda poly: None)
    assert len(gone) == 4 and [c[2] for c in gone].count(15.0) == 2
    assert [c[:3] for c in T.round_box(cs, 100.0, 30.0, lambda poly: False)] == [(0, 0, 0), (100, 0, 0), (100, 30, 0), (0, 30, 0)]


def test_a_dome_over_a_step_is_part_of_the_cut_beside_it():
    """Стъпалото до купола вече го има отгоре, но заоблянето му - не: изрезът се мери заедно с него."""
    dome = [(0, 0, 0, ""), (100, 0, 0, ""), (100, 15, 0, ""), (75, 15, 0, ""), (75, 60, 25, ""), (25, 60, 25, ""), (25, 15, 0, ""), (0, 15, 0, "")]
    cuts = []
    kept = T.round_box(dome, 100.0, 60.0, lambda poly: cuts.append(poly) or True)
    assert [c[:3] for c in kept] == [c[:3] for c in dome]
    steps = [box(75, 15, 100, 60), box(0, 15, 25, 60)]  # направени от други елементи
    corner = 25**2 * (1 - math.pi / 4)
    left = [min(poly.difference(s).area for s in steps) for poly in cuts]
    assert len(cuts) == 2 and all(abs(a - corner) < 0.02 * corner for a in left)
    one = T.round_box(dome, 100.0, 60.0, lambda poly: poly.bounds[0] > 40)
    assert [c[:3] for c in one] == [(0, 0, 0), (100, 0, 0), (100, 15, 0), (75, 15, 0), (75, 60, 25), (0, 60, 0)]


def test_an_outline_must_reach_the_measured_size():
    """Без тънката устна очертанието е по-тясно от измерената дължина: такова не става."""
    lipless = [(2, 0, 0, ""), (98, 0, 0, ""), (98, 56, 5, ""), (2, 56, 5, "")]
    assert not T.fills(lipless, 100, 56, 0.4)
    assert T.fills([(*p, 0, "") for p in LIPPED], 100, 56, 0.4)
    assert T.fills([(0, 0, 28, ""), (100, 0, 28, ""), (100, 56, 28, ""), (0, 56, 28, "")], 100, 56, 0.4)


def test_an_arc_cut_by_the_frame_stays_an_arc():
    dome = [(0, 0, 0, ""), (80, 0, 0, ""), (80, 30, 0, "arc"), *((u, v, 0, "~") for u, v in arc(40, 0, 50, 52, 128, 7)), (0, 30, 0, "")]
    V = max(c[1] for c in dome)
    halves = iter([True, False])
    out = T.round_box(dome, 80.0, V, lambda poly: next(halves))
    tags = [c[3] for c in out]
    assert tags.count("arc") == 1 and tags[-1] != "~" and Polygon([c[:2] for c in out]).is_valid


def test_arcs_and_walls_are_built_exactly(tmp_path):
    """Изглед с устна, дъга отгоре и стени: обемът на тялото е лицето на очертанието по ширината."""
    top = [(2, 0), (98, 0), (98, 30), (100, 32), (100, 36), (98, 38), (98, 44), *arc(50, -40, math.hypot(48, 84), math.degrees(math.atan2(84, 48)), 180 - math.degrees(math.atan2(84, 48))), (2, 44), (2, 38), (0, 36), (0, 32), (2, 30)]
    V = -40 + math.hypot(48, 84)
    d = design(100.0, V)
    d["views"]["side"] = AS.fine_view(d, T.tagged(T.lined(noisy(top), 100, V)), "x", "z", 100, V, "side", [])
    assert d["views"]["side"].get("arcs")
    out = B.build(d, tmp_path)
    assert out["volume_mm3"] == pytest.approx(Polygon(top).area * 40, rel=0.01)
    assert (tmp_path / "part.step").stat().st_size < 60_000  # равнини и цилиндри, не сплайн през стотици точки


def test_arcs_start_only_at_corners():
    assert B.clean_arcs([0, 3, 5, "7", True], [0, 3, 4]) == [0, 3]
    assert B.clean_arcs("0", [0]) == [] and B.clean_arcs([1], None) == []


def test_heights_along_an_outline_become_flat_pieces():
    x = np.linspace(0, 1, 400, endpoint=False)
    true = np.select([x < 0.4, x < 0.6], [0.0, 0.4], 1.0)  # дял от височината
    ring = np.c_[np.cos(2 * np.pi * x), np.sin(2 * np.pi * x)] * 50
    got = LV.steady(true + np.random.default_rng(1).normal(0, 0.03, len(x)), ring)
    away = np.minimum(np.abs(x - 0.4), np.minimum(np.abs(x - 0.6), np.minimum(x, 1 - x))) > 0.02
    assert np.abs(got - true)[away].max() < 0.03


def test_dents_in_the_inner_corners_go_and_real_steps_stay():
    dented = box(0, 0, 100, 30).union(box(0, 0, 40, 60)).difference(box(40, 26, 41.5, 31))
    got = LV.without_spikes(dented, 100)
    assert got.symmetric_difference(box(0, 0, 100, 30).union(box(0, 0, 40, 60))).area < 0.5
    lip = Polygon(LIPPED)
    assert LV.without_spikes(lip, 100).symmetric_difference(lip).area < 4
