"""Зъбните колела (app/cad/repeat.py): повтарящите се зъби и сгрешените между тях."""

import numpy as np
import pytest
from shapely.geometry import Polygon

from app.cad import assemble, build, fit, repeat, trace
from app.cad import design as D

R0, R1 = 23.5, 28.0


def gear(n: int, turn: float = 0.0, root: float = 0.30, tip: float = 0.16) -> np.ndarray:
    a = [(k + s + turn) / n * 2 * np.pi for k in range(n) for s in (-root, -tip, tip, root)]
    h = np.tile([R0, R1, R1, R0], n)
    return np.c_[np.cos(a) * h, np.sin(a) * h] + R1


def boxed(poly) -> tuple[np.ndarray, float, float]:
    x0, y0, x1, y1 = poly.bounds
    return np.asarray(poly.exterior.coords)[:-1] - [x0, y0], x1 - x0, y1 - y0


def alike(got, true) -> float:
    a, b = Polygon(got).buffer(0), Polygon(true).buffer(0)
    return a.intersection(b).area / a.union(b).area


def photo(shape: Polygon, seed: int, noise: float = 0.12) -> Polygon:
    """Както излиза от снимката: заоблени ъгли и малко шум по ръба."""
    ring = np.asarray(fit.largest_poly(shape.buffer(-0.4).buffer(0.8).buffer(-0.4)).exterior.segmentize(0.25).coords)[:-1]
    return fit.largest_poly(Polygon(ring + np.random.default_rng(seed).normal(size=ring.shape) * noise / 2).buffer(0))


@pytest.mark.parametrize("n, turn", [(24, 0.0), (24, 0.31), (17, 0.2), (40, 0.1), (9, 0.4)])
def test_the_filled_gaps_between_teeth_are_opened(n, turn):
    whole = Polygon(gear(n, turn))
    bad = whole
    for k in range(0, n // 4):  # междузъбията от едната страна са в сянка: запълнени до върха
        a = (k + 0.5 + turn) / n * 2 * np.pi
        bad = bad.union(Polygon([(R1 + r * np.cos(b), R1 + r * np.sin(b)) for r, b in (
            (20, a - 0.2), (R1 * 0.99, a - 1.6 / n), (R1 * 0.99, a + 1.6 / n), (20, a + 0.2))]))  # fmt: skip
    true, U, V = boxed(whole)
    outer = np.asarray(photo(bad, n).exterior.coords)[:-1] - whole.bounds[:2]
    got = repeat.teeth(outer, U, V)
    assert got is not None and got[1] and len(got[0]) == 4 * n  # прави зъби с точни ъгли
    got = got[0]
    assert alike(got, true) > 0.985 > alike(outer, true), (alike(got, true), alike(outer, true))
    assert alike(trace.even(outer, U, V), true) > 0.985
    again = repeat.teeth(np.array(got), U, V)
    assert again is not None and again[1] and alike(again[0], got) > 0.99


def wavy(n: int, high: float) -> np.ndarray:
    a = np.linspace(0, 2 * np.pi, 1500, endpoint=False)
    r = 25 + high * np.cos(n * a)
    return np.c_[np.cos(a) * r, np.sin(a) * r]


def odd_teeth() -> np.ndarray:
    """Ключалка: издатини с различна дължина и ширина."""
    rng = np.random.default_rng(4)
    a = np.sort(rng.random(24)) * 2 * np.pi
    r = np.repeat(rng.uniform(22, 28, 24), 2)
    return np.c_[np.cos(np.repeat(a, 2)) * np.roll(r, 1), np.sin(np.repeat(a, 2)) * np.roll(r, 1)]


@pytest.mark.parametrize("shape", [
    Polygon([(0, 0), (60, 0), (60, 60), (0, 60)]), Polygon(wavy(1, 0.0)), Polygon(wavy(3, 1.5)), Polygon(wavy(7, 0.8)),
    Polygon(wavy(24, 0.1)), Polygon(odd_teeth()).buffer(0),
    Polygon([(np.cos(k * np.pi / 3) * 30, np.sin(k * np.pi / 3) * 30) for k in range(6)]),
])  # fmt: skip
def test_other_shapes_are_left_alone(shape):
    outer, U, V = boxed(photo(shape, 1))
    assert repeat.teeth(outer, U, V) is None


def test_waves_all_round_keep_their_shape():
    outer, U, V = boxed(photo(Polygon(wavy(12, 1.5)), 2))
    got = repeat.teeth(outer, U, V)
    assert got is not None and not got[1] and alike(got[0], boxed(Polygon(wavy(12, 1.5)))[0]) > 0.985


def test_the_teeth_are_counted_and_not_asked_about():
    true, U, V = boxed(Polygon(gear(24, 0.3)))
    d = D.new("block", U, V, 20.0)
    d["views"]["top"] = assemble.toothed_view(d, true, "x", "y", U, V)
    assert "зъбно колело с 24 зъба" in " ".join(i["text"] for i in D.describe(d))
    d = build.clean(d)
    assert d["views"]["top"]["teeth"] == 24 and set(d["dims"]) == {"L", "W", "H"}
    d["views"]["top"]["teeth"] = 30  # не е това, което е нарисувано
    assert "teeth" not in build.clean(d)["views"]["top"]
