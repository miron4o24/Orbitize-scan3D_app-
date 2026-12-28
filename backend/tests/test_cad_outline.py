"""Очертанието на детайла по ръбовете на снимките (levels.Reader: sharp, rims) и кубчетата, които следват размерите
(redraw): снимките са изчислени от детайли с известни размери."""

import numpy as np
import pytest
from PIL import Image, ImageFilter
from shapely.geometry import Point, Polygon, box

from app.cad import design as D
from app.cad import levels as LV
from app.cad import proof, trace
from app.cad import rounds as RO
from tests.test_cad_levels import design_of, steps, top_map

U, V, T = 60.0, 50.0, 10.0


def reader(shape: Polygon) -> tuple[LV.Reader, proof.Sight]:
    """Четец с една снимка отгоре на плоча с това очертание: светъл детайл с по-тъмни стени върху кафява маса."""
    m = top_map(steps((shape, T)), U, V, T)
    high = 1 / m["disp"].min() - 1 / m["disp"]  # над масата
    colour = np.where((high > 0.02 * T)[..., None], (140, 143, 150), (120, 86, 60))
    im = Image.fromarray(np.where((high > 0.98 * T)[..., None], (215, 218, 222), colour).astype(np.uint8))
    im = im.resize(m["shot"]["size"], Image.NEAREST)
    m["shot"]["edges"] = RO.Edges(im.filter(ImageFilter.GaussianBlur(1.0)), m["shot"]["outer"])
    m["photo"] = "drawn"
    r = LV.Reader.__new__(LV.Reader)
    r.model, r.maps, r.sure = LV.Model(U, V, T), {"top": m}, {"top"}
    return r, proof.Sight(m)


CORNERS = [(0, 0), (60, 0), (60, 20), (25, 20), (25, 50), (0, 50)]  # буква Г: вътрешният ъгъл е четвъртият


@pytest.mark.parametrize("radius, left", [(0.0, 0.0), (6.0, 6.0)])
def test_only_a_false_rounding_of_an_inner_corner_goes(radius, left):
    true = Polygon(CORNERS).buffer(radius, 32).buffer(-radius, 32)  # запълва вътрешния ъгъл, външните остават остри
    r, sight = reader(true)
    read = [(u, v, 6.0 if k == 3 else 0.0, "") for k, (u, v) in enumerate(CORNERS)]  # прочетено е заобляне 6 мм
    r.model.steps, r.model.whose = [], []
    r.model.occ &= r.model.raster("z", [true.exterior.coords])[..., None]
    got = r.sharp("z", read, [sight])
    assert got[3][2] == left and [c[2] for k, c in enumerate(got) if k != 3] == [0.0] * 5


def test_a_channel_read_too_narrow_gets_its_walls_back():
    def u_shape(a: float, b: float) -> list:
        return [(0, 0), (60, 0), (60, 50), (b, 50), (b, 12), (a, 12), (a, 50), (0, 50)]

    r, sight = reader(Polygon(u_shape(20, 40)))
    cs = [(u, v, 0.0, "") for u, v in u_shape(20.8, 39.2)]  # сянката е минала за детайл: по 0,8 мм от всяка страна
    on = r.model.raster("z", [trace.ring(cs)], fine=3)
    lines = trace.walls(cs, U, V)
    moves = r.rims("z", cs, lines, on, [sight])
    sides = {round(float(lines[k][0][0]), 1): go for k, go in moves.items() if abs(lines[k][2][0]) > 0.9}
    assert set(sides) == {20.8, 39.2}
    assert sides == pytest.approx({20.8: -0.8, 39.2: -0.8}, abs=0.25)  # минус: навътре, каналът се разширява


def test_the_blocks_follow_the_size_of_the_feature():
    L, W, H = 60.0, 50.0, 10.0
    d = design_of(steps((box(0, 0, L, W), H), (Point(20, 25).buffer(6, 32), 0.0)), L, W, H, None, None)
    (f,) = [f for f in d["features"] if f["t"] == "hole"]
    r = LV.Reader(d, {}, d["views"])
    r.new = [f]
    r.model.cut("z", 1, r.model.raster("z", [LV.feature_polygon(d, f).exterior.coords]), None, f)
    kept = r.model.raster("z", [box(40, 10, 50, 20).exterior.coords])
    r.model.cut("z", 1, kept, 4.0)  # стъпка без елемент: остава, каквато е

    def gone() -> float:
        return float((~r.model.occ).all(2).sum() * r.model.h**2)

    before = gone()
    d["dims"][f["d"]]["v"] = D.value(d, f["d"]) + 2.0
    r.redraw()
    wide = D.value(d, f["d"])
    assert abs(gone() - np.pi * wide**2 / 4) < 5 and gone() > before + 20
    assert np.array_equal(r.model.steps[1][1][2], kept)
