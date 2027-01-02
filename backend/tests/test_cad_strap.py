"""Каишката на ролетката в очертанието (app/cad/strap.py): маха се само когато я няма на срещуположната снимка."""

import numpy as np
from shapely.geometry import LineString, box

from app.cad import photos as P
from app.cad import strap as ST


def shot(shape) -> dict:
    """Очертанието в пиксели: 10 на мм, y надолу, детайлът в средата на снимка 1200 x 1200."""
    ring = np.asarray(shape.exterior.segmentize(0.5).coords)[:-1]
    mid = np.array([(shape.bounds[0] + shape.bounds[2]) / 2, (shape.bounds[1] + shape.bounds[3]) / 2])
    return {"outer": ((ring - mid) * [10, -10] + 600).tolist(), "holes": [], "size": [1200, 1200]}


TOP, END = box(0, 0, 80, 36), box(4, 4, 32, 61).buffer(4)
STRAP = LineString([(30, 10), (52, 12), (58, 30), (50, 44)]).buffer(2.5)


def photos(right, left) -> dict:
    return {"top": shot(TOP), "right": shot(right), "left": shot(left)}


def test_strap_seen_from_one_side_is_removed():
    sh = photos(END, END.union(STRAP))
    assert P.layout(sh)["iou"]["left"] < P.FUSE_IOU
    got = ST.cleaned(sh)
    assert list(got) == ["left"] and got["left"]["strap"]
    assert P.layout(sh | {"left": sh["left"] | got["left"]})["iou"]["left"] > 0.95
    size = np.ptp(np.asarray(got["left"]["outer"]), 0) / 10
    assert np.allclose(size, (36, 65), atol=1.5)


def test_handle_seen_from_both_sides_stays():
    part = END.union(STRAP)
    assert ST.cleaned(photos(part, part)) == {}


def test_outline_corrected_by_tapping_stays():
    sh = photos(END, END.union(STRAP))
    sh["left"]["points"] = [[0.5, 0.5]]
    assert "left" not in ST.cleaned(sh)


def test_without_the_opposite_photo_nothing_changes():
    sh = photos(END, END.union(STRAP))
    del sh["right"]
    assert ST.cleaned(sh) == {}
