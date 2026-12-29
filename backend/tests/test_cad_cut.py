"""Контурът за лазерно рязане (app/cad/cut.py): само за пластина, затворени линии от прави и дъги, 1:1 в мм."""

import math

import cadquery as cq
import ezdxf
import numpy as np
import pytest
from ezdxf import path as DP
from shapely.geometry import Polygon

from app.cad import cut


def loops(file) -> list[Polygon]:
    """Затворените контури от файла."""
    doc = ezdxf.readfile(file)
    assert doc.units == ezdxf.units.MM
    assert {e.dxftype() for e in doc.modelspace()} <= {"LINE", "ARC", "CIRCLE"}
    segs = [[(p.x, p.y) for p in DP.make_path(e).flattening(0.005)] for e in doc.modelspace()]
    out = []
    while segs:
        run = segs.pop()
        while math.dist(run[0], run[-1]) > 0.01:
            k, back = min(((k, b) for k in range(len(segs)) for b in (False, True)),
                          key=lambda t: math.dist(run[-1], segs[t[0]][-1 if t[1] else 0]))  # fmt: skip
            more = segs.pop(k)[:: -1 if back else 1]
            assert math.dist(run[-1], more[0]) < 0.01, "контурът е прекъснат"
            run += more[1:]
        out.append(Polygon(run))
    return sorted(out, key=lambda p: -p.area)


def plate(thick: float = 4.0):
    return (cq.Workplane().rect(80, 50).extrude(thick).edges("|Z").fillet(6).faces(">Z").workplane()
            .pushPoints([(-25, 0), (25, 0)]).hole(8).faces(">Z").workplane().slot2D(20, 6).cutThruAll())  # fmt: skip


def test_a_plate_gives_its_outline_and_holes_in_real_size(tmp_path):
    shape = plate().val()
    assert cut.write(shape, shape.Volume(), tmp_path / "cut.dxf") == 4.0
    got = loops(tmp_path / "cut.dxf")
    assert len(got) == 4  # очертанието, двата отвора и каналът
    x0, y0, x1, y1 = got[0].bounds
    assert (x1 - x0, y1 - y0) == pytest.approx((80, 50), abs=0.01)
    assert got[0].area - sum(p.area for p in got[1:]) == pytest.approx(shape.Volume() / 4, rel=0.002)


def test_a_curve_from_the_photo_becomes_arcs(tmp_path):
    a = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    r = 30 + 4 * np.cos(3 * a)
    shape = cq.Workplane().spline(list(zip(r * np.cos(a), r * np.sin(a))), periodic=True).close().extrude(3).val()
    volume = 3 * loops_area(a)
    assert cut.write(shape, volume, tmp_path / "cut.dxf") == 3.0
    got = loops(tmp_path / "cut.dxf")
    assert len(got) == 1 and got[0].area == pytest.approx(volume / 3, rel=0.003)


def loops_area(a: np.ndarray) -> float:
    fine = np.linspace(0, 2 * np.pi, 4000, endpoint=False)
    r = 30 + 4 * np.cos(3 * fine)
    return Polygon(np.c_[r * np.cos(fine), r * np.sin(fine)]).area


@pytest.mark.parametrize("shape", [
    plate().faces(">Z").workplane().circle(12).extrude(5),  # издатина
    plate().faces(">Z").workplane().rect(60, 30).cutBlind(-1),  # джоб
    plate().faces(">Z").edges().chamfer(1.0),  # фаска
    cq.Workplane().box(30, 30, 40),  # кубче
    cq.Workplane().rect(60, 40).extrude(6).faces(">X").workplane().hole(3),  # отвор отстрани
    cq.Workplane().rect(60, 40).workplane(offset=5).rect(50, 30).loft(),  # наклонени стени
])  # fmt: skip
def test_a_part_that_cannot_be_cut_from_a_sheet_has_no_outline(shape, tmp_path):
    assert cut.write(shape.val(), shape.val().Volume(), tmp_path / "cut.dxf") is None
    assert not (tmp_path / "cut.dxf").exists()
