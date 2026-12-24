"""Снимките отгоре и отдолу на детайл с неправилна форма (app/cad/photos.py)."""

import math

import numpy as np
from shapely import affinity
from shapely.geometry import LineString, Point
from shapely.ops import unary_union

from app.cad import photos as P


def hook():
    """Кука с кръгла глава и извита опашка: няма прави страни, по които да се вземат осите."""
    arc = [(60 + 22 * math.cos(t), 18 * math.sin(t)) for t in np.linspace(-0.55 * math.pi, 0.8 * math.pi, 40)]
    return unary_union([Point(0, 0).buffer(14), LineString([(0, -4), *arc]).buffer(5)])


def shot(poly, turn, mirrored=False, k=9.0):
    p = affinity.scale(poly, -1 if mirrored else 1, 1, origin=(0, 0))
    p = affinity.translate(affinity.scale(affinity.rotate(p, turn, origin=(0, 0)), k, -k, origin=(0, 0)), 1000, 1000)
    return {"outer": np.asarray(p.exterior.coords)[:-1].tolist(), "holes": [], "size": [2000, 2000]}


def test_underside_matches_when_its_own_axes_are_at_another_angle():
    """Осите на всяка снимка са от нейното очертание: при кука излизаха с 13-27 градуса встрани от тези отгоре и
    верните снимки се отхвърляха като друга страна."""
    top, below = P.Frame(shot(hook(), 20)), P.Frame(shot(hook(), 130, mirrored=True))
    for wrong in (13, 27, 90, 200):
        t = math.radians(wrong)
        R = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
        ou, ov = P.turned_over(top, top.l, top.s, below, R @ below.l, R @ below.s)
        assert P.iou(top.normalized(top.l, top.s), below.normalized(ou, ov)) > 0.97, wrong
        assert ou[0] * ov[1] - ou[1] * ov[0] < 0  # огледална: отдолу


def test_a_different_part_below_is_still_refused():
    other = unary_union([LineString([(0, 0), (90, 0)]).buffer(6), LineString([(45, 0), (45, 40)]).buffer(6)])
    lay = P.layout({"top": shot(hook(), 20), "bottom": shot(other, 60, mirrored=True)})
    assert not lay["same"]["bottom"] and lay["warnings"]


def test_thin_part_is_the_average_of_both_photos_and_a_tall_one_their_union():
    from shapely.geometry import Polygon, box

    a, b = ({"outer": np.asarray(box(10, 10, 90, y).exterior.coords)[:-1], "holes": []} for y in (30, 32))
    height = lambda f: np.ptp(np.asarray(f["outer"])[:, 1])  # noqa: E731
    assert abs(height(P.fuse(a, b, 100, 50, mean=True)) - 21) < 0.2
    assert abs(height(P.fuse(a, b, 100, 50)) - 22) < 0.2
    assert Polygon(P.fuse(a, b, 100, 50)["outer"]).is_valid


def test_pale_hole_under_flash_is_seen_and_a_rivet_or_print_is_not():
    """Под светкавица отворът на бяла кука е бледосив (масата през него), а SAM го запълваше: детайл без отвор."""
    from app.cad import vision as VI

    rng = np.random.default_rng(0)
    y, x = np.mgrid[:400, :600]
    rgb = np.full((400, 600, 3), 205.0)  # осветената маса
    solid = (x > 80) & (x < 520) & (y > 90) & (y < 310)
    rgb[solid] = 252
    spot = lambda cx, cy, r: (x - cx) ** 2 + (y - cy) ** 2 < r * r  # noqa: E731
    rgb[spot(180, 200, 24)] = 208  # отвор: цветът на масата
    rgb[spot(300, 200, 24)] = (40, 60, 150)  # син нит
    rgb[(abs(x - 420) < 60) & (abs(y - 200) < 5)] = 206  # сива черта
    rgb = np.clip(rgb + rng.normal(0, 2, rgb.shape), 0, 255).astype(np.uint8)
    got = VI.surface_spots(rgb, solid)
    assert len(got) == 1
    mask, (cx, cy) = got[0]
    assert abs(cx - 180) < 2 and abs(cy - 200) < 2 and abs(mask.sum() / (math.pi * 24**2) - 1) < 0.12
    assert VI.surface_spots(rgb, solid & ~spot(180, 200, 26)) == []  # вече намерен отвор не се повтаря
