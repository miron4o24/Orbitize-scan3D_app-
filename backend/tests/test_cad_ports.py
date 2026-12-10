"""Ръката на снимката, ъглите под нея и стандартните портове (powerbank, държан отстрани, 2026-12-10)."""

import math

import numpy as np
import pytest
from PIL import Image
from shapely.geometry import LineString, Polygon, box

from app import sam3 as SAM3
from app.cad import assemble as A
from app.cad import design as D
from app.cad import fit
from app.cad import ports as PT
from app.cad import vision as V


def stadium(L: float, H: float, n: int = 40) -> np.ndarray:
    """Профилът на powerbank отпред: L x H с полукръгли краища, от (0, 0)."""
    poly = LineString([(H / 2, H / 2), (L - H / 2, H / 2)]).buffer(H / 2, quad_segs=n)
    return np.asarray(poly.exterior.coords)[:-1]


def test_the_hand_holding_the_part_is_cut_away_and_the_covered_corner_is_marked(monkeypatch):
    """По кутия изрязването взимаше и дланта: тя се маха, мястото под върха на пръста се допълва до изпъкналата
    обвивка, а ръбът до ръката е "скрит" (оттам ъглите не се четат)."""
    h, w = 300, 400
    part = np.zeros((h, w), bool)
    part[100:200, 150:350] = True  # детайлът
    hand = np.zeros((h, w), bool)
    hand[60:240, 20:160] = True  # дланта отляво
    hand[90:120, 320:360] = True  # върхът на пръста на горния десен ъгъл
    monkeypatch.setattr(SAM3, "ready", lambda: False)  # без облака: без ново изрязване
    solid = part | hand  # изрязването е взело и ръката
    field_ = solid.astype(np.float32)
    f2, s2, box_, hidden = V.no_hands(None, hand, field_, solid, (0, 0, w, h))
    assert box_ == (0, 0, w, h)
    assert not (s2 & hand & ~part).any()  # без ръката
    assert s2[100:200, 165:315].all()  # детайлът е там (под пръста е до изпъкналата обвивка, ъгълът е от fit.unhide)
    assert (s2 & part).sum() >= 0.9 * part.sum()  # без закритото от дланта
    assert np.array_equal(f2 > 0.5, s2)  # полето за очертанието е по маската
    xs = np.array([p[0] for p in hidden])
    assert len(hidden) > 10 and (xs < 170).any() and (xs > 310).any()  # до дланта и до пръста


def test_a_small_hand_on_the_part_is_part_of_it_and_no_hand_changes_nothing():
    """Ръката на фигурка (малка спрямо нея) не е ръка, която я държи; без маска на ръцете нищо не се пипа."""
    solid = np.zeros((200, 200), bool)
    solid[20:180, 20:180] = True
    hand = np.zeros_like(solid)
    hand[30:40, 30:40] = True
    field_ = solid.astype(np.float32)
    assert V.no_hands(None, hand, field_, solid, (0, 0, 200, 200))[3] == []
    assert V.no_hands(None, None, field_, solid, (0, 0, 200, 200))[1] is solid


def test_a_corner_under_the_finger_is_taken_from_its_mirror():
    """Отпред powerbank 90 x 13,5 е със заоблени краища, но пръстът на горния десен ъгъл го правеше остър: под
    пръста очертанието се взима от огледалния ъгъл (долния десен)."""
    good = stadium(90, 13.5)
    bad = Polygon(good).union(box(80, 7, 90, 13.5))  # остър ъгъл горе вдясно
    pts = np.asarray(bad.exterior.coords)[:-1]
    hidden = np.array([[88.0, 13.0], [89.5, 12.0], [86.0, 13.5]])
    fixed = fit.unhide(pts, hidden, 90, 13.5)
    a, b = Polygon(fixed), Polygon(good)
    assert a.symmetric_difference(b).area < 0.02 * b.area
    cs = fit.same_radii(fit.symmetric_round(fit.corners(fixed, 90, 13.5, raw=True), 90, 13.5))
    assert len(cs) == 4 and all(r == pytest.approx(6.75, abs=0.5) for *_, r in cs)
    assert np.array_equal(fit.unhide(pts, np.zeros((0, 2)), 90, 13.5), pts)  # без скрито: същото


def test_a_mirror_is_not_used_when_the_part_is_not_symmetric():
    """Г-образен профил не е симетричен: скритото място остава както е на снимката."""
    pts = np.array([[0, 0], [40, 0], [40, 10], [10, 10], [10, 30], [0, 30]], float)
    assert np.array_equal(fit.unhide(pts, np.array([[38.0, 9.0]]), 40, 30), pts)


def test_four_rounded_corners_get_one_radius_and_outer_corners_sit_on_the_size():
    cs = [(0, 0, 5.6), (90, 0, 7.6), (90, 64, 8.8), (0, 64, 7.6)]
    assert [r for *_, r in fit.same_radii(cs)] == [pytest.approx(7.4)] * 4
    odd = [(0, 0, 2.0), (90, 0, 8.0), (90, 64, 8.0), (0, 64, 8.0)]  # един малък ъгъл: различен
    assert fit.same_radii(odd) == odd
    moved = A.to_extremes([(0, 0, 6), (90, 0, 6), (90, 13.01, 6), (0, 13.01, 6)], 90, 13.5)
    assert [c[1] for c in moved] == [0, 0, 13.5, 13.5]  # без стъпало от 0,49 мм под горната страна


@pytest.mark.parametrize("w,h,rounded,key", [
    (12.82, 4.83, False, "usb_a"), (13.04, 5.05, False, "usb_a"), (8.77, 2.85, True, "usb_c"),
    (7.54, 2.38, False, "micro_usb"), (20.0, 5.0, False, None), (12.0, 12.0, False, None), (4.0, 1.2, False, None),
])  # fmt: skip
def test_ports_are_known_by_size_and_shape(w, h, rounded, key):
    """Размерите от снимките на powerbank (отворът с ръба на обвивката)."""
    poly = LineString([(h / 2, 0), (w - h / 2, 0)]).buffer(h / 2, quad_segs=16) if rounded else box(0, 0, w, h)
    assert PT.identify(np.asarray(poly.exterior.coords)[:-1]) == key


def test_round_ends_tell_usb_c_from_micro_usb():
    """USB-C и micro-USB са близки по размер: USB-C е с полукръгли краища."""
    sq = box(0, 0, 8.2, 2.6)
    rnd = LineString([(1.3, 0), (6.9, 0)]).buffer(1.3, quad_segs=16)
    assert PT.identify(np.asarray(sq.exterior.coords)[:-1]) == "micro_usb"
    assert PT.identify(np.asarray(rnd.exterior.coords)[:-1]) == "usb_c"


def test_wrong_overall_sizes_are_seen_on_the_ports():
    """Портовете са с известен размер: общите размери с 8% повече правят и тях с толкова по-големи."""
    d = {"features": [{"port": "usb_a", "seen_long": 12.9 * 1.08}, {"port": "usb_c", "seen_long": 8.8 * 1.08}]}
    msg = A.port_check(d)
    assert msg and "8%" in msg and "по-големи" in msg and "seen_long" not in d["features"][0]
    assert A.port_check({"features": [{"port": "usb_a", "seen_long": 12.9 * 1.02}]}) is None


def test_ports_of_one_kind_on_one_wall_have_the_tongue_on_the_same_side():
    d = D.new("block", 90, 64, 13.5)
    for x0, light in ((10, [0.0, -1.0]), (40, None)):
        A.add_detail(d, np.asarray(box(x0, 4, x0 + 12.9, 9).exterior.coords)[:-1], "x", "end", 64, "right", "port",
                     {"light": light} if light else {})  # fmt: skip
    A.same_port_sides(d)
    assert [f["flip"] for f in d["features"]] == [True, True] and all("seen" not in f for f in d["features"])


def test_the_hands_come_from_sam3_by_text(monkeypatch):
    from tests.test_sam3 import Reply, encode_rle

    monkeypatch.setenv(SAM3.KEY_NAME, "k")
    im = Image.new("RGB", (400, 300))
    sent = {}

    def post(url, headers, json, timeout):
        sent.update(url=url, json=json)
        m = np.zeros((300, 400), bool)
        m[50:100, 20:80] = True
        weak = np.zeros_like(m)
        weak[200:250, 300:350] = True
        return Reply(200, {"prompt_results": [{"predictions": [
            {"confidence": 0.9, "masks": encode_rle(m)}, {"confidence": 0.2, "masks": encode_rle(weak)}]}]})

    got = SAM3.hands(im, post=post)
    assert sent["url"].endswith("/sam3/concept_segment") and sent["json"]["prompts"] == [{"type": "text", "text": "hand"}]
    assert got.shape == (300, 400) and got[70, 50] and not got[220, 320]  # слабата не се брои
    assert SAM3.hands(im, post=lambda *a, **k: Reply(403, {})) is None


def test_a_standard_port_has_its_tongue_inside(tmp_path):
    """Моделът: отворът на USB-C по стандарта с езичето 6,69 x 0,70 в средата, на 1,75 мм навътре от стената."""
    import trimesh

    from app.cad import build as B

    d = D.new("block", 60, 30, 10)
    A.add_detail(d, np.asarray(LineString([(10, 5), (16, 5)]).buffer(1.45, quad_segs=16).exterior.coords)[:-1],
                 "x", "end", 30, "right", "port")  # fmt: skip
    f = d["features"][0]
    assert f["port"] == "usb_c" and not D.questions(d)[3:]
    rep = B.build(D.set_values(d, {i: dim["v"] for i, dim in d["dims"].items()}), tmp_path)
    assert rep["solids"] == 1
    m = trimesh.load(tmp_path / "part.stl")

    def ray(y, z):
        return m.ray.intersects_location([[70, y, z]], [[-1, 0, 0]], multiple_hits=False)[0][0][0]

    assert ray(13, 5) == pytest.approx(60 - 1.75, abs=0.05)  # челото на езичето (портът е в (13, 5))
    assert ray(13, 5.8) == pytest.approx(60 - 6.2, abs=0.05)  # над езичето: дъното на отвора
    assert math.isclose(ray(13, 9.5), 60, abs_tol=0.05)  # извън порта: стената
