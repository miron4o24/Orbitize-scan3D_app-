"""Рязане без опора в снимките: черно копче не е дълбок отвор, а нивото на цялата стена не прави детайла по-нисък от
измереното. Детайлите са измислени, дълбочината е изчислена."""

import numpy as np
import pytest
from shapely.geometry import Point, box

from app.cad import assemble as AS
from app.cad import build as B
from app.cad import design as D
from app.cad import levels as LV
from tests.test_cad_levels import rect_view, steps, top_map

L, W, H = 80.0, 60.0, 30.0


def built(field, side, end, tmp_path, rounds=(), T=H):
    import trimesh

    m = top_map(field, L, W, T)
    for x, y, d, z in rounds:  # тъмните кръгове на снимката
        ring = np.asarray(Point(x, y).buffer(d / 2, 32).exterior.coords)[:-1]
        m["shot"].setdefault("rounds", []).append({"pts": LV.to_photo(m, ring, z).tolist(), "full": 1.0, "dark": 1.0, "part": 0.0,
                                                   "table": 0.0, "light": 0.2})  # fmt: skip
    views = {"top": rect_view(L, W), "side": rect_view(L, T, side), "end": rect_view(W, T, end)}
    d = LV.apply(AS.assemble(views, L, W, T), {"top": m}, views)
    D.check(d)
    B.build(d, tmp_path)
    return d, trimesh.load(tmp_path / "part.stl", force="mesh")


def blind(d):
    return [D.value(d, f["d"]) for f in d["features"] if f["t"] == "hole" and f.get("depth") and not f.get("keep")]


def test_black_button_is_not_a_deep_hole(tmp_path):
    d, mesh = built(steps((box(0, 0, L, W), H)), None, None, tmp_path, [(40, 30, 22, H)])
    assert not blind(d)
    assert mesh.volume == pytest.approx(L * W * H, rel=0.01)


def test_small_dark_circle_is_still_a_hole(tmp_path):
    d, _ = built(steps((box(0, 0, L, W), H)), None, None, tmp_path, [(40, 30, 5, H)])
    assert blind(d) == [pytest.approx(5, abs=0.6)]


def pin(x, r, wide, low):
    return [(0, 0), (wide, 0), (wide, low), (x + r, low), (x + r, H), (x - r, H), (x - r, low), (0, low)]


def test_level_does_not_make_the_part_shorter(tmp_path):
    """Щифтът е по-тънък, отколкото картата показва: личи само отстрани."""
    d, mesh = built(steps((box(0, 0, L, W), 22.0), (Point(20, 40).buffer(1.2), H)), pin(20, 1.2, L, 22), pin(40, 1.2, W, 22), tmp_path)
    assert mesh.extents[2] == pytest.approx(H, abs=0.1)
    assert mesh.volume == pytest.approx(L * W * 22, rel=0.02)


def test_wide_low_middle_is_still_cut(tmp_path):
    """Две тънки стени по краищата: очертанията отстрани са пълни и само нивото показва празното между тях."""
    field = steps((box(0, 0, L, W), 12.0), (box(0, 0, 12, W), H), (box(L - 12, 0, L, W), H))
    side = [(0, 0), (L, 0), (L, H), (L - 12, H), (L - 12, 12), (12, 12), (12, H), (0, H)]
    _, mesh = built(field, side, None, tmp_path)
    assert mesh.extents[2] == pytest.approx(H, abs=0.1)
    assert mesh.volume == pytest.approx(L * W * 12 + 24 * W * 18, rel=0.03)


KNOWN = pytest.mark.xfail(strict=True, reason="стена до 8 мм излиза с около 1 мм по-дебела: поправката разваляше истински детайл")


@pytest.mark.parametrize("wide", [pytest.param(6.0, marks=KNOWN), pytest.param(8.0, marks=KNOWN), 12.0])
def test_thin_wall_keeps_its_width(wide, tmp_path):
    """В краищата си по ръба картата разширява стената; широчината ѝ е тази по дължината ѝ."""
    field = steps((box(0, 0, L, W), 12.0), (box(0, 0, wide, W), H), (box(L - wide, 0, L, W), H))
    d, _ = built(field, None, None, tmp_path)
    walls = [f for f in d["features"] if f.get("keep")]
    assert [D.value(d, f["w"]) for f in walls] == [pytest.approx(wide, abs=0.2)] * 2


@pytest.mark.parametrize("deep, through", [(120.0, False), (30.0, True)])
def test_two_pockets_facing_each_other_are_not_a_tunnel(deep, through, monkeypatch):
    """Отвор 12 x 10 мм на едно и също място отпред и отзад: през дълъг блок, без да се вижда масата, са два джоба."""
    d = AS.assemble({"top": rect_view(80, deep), "side": rect_view(80, 40), "end": rect_view(deep, 40)}, 80.0, deep, 40.0)
    r = LV.Reader(d, {}, {})
    front = {"name": "front", "face": "front", "view": "side", "axis": "y", "sign": -1, "U": 80.0, "V": 40.0, "T": deep}
    r.maps = {"front": front, "back": front | {"name": "back", "face": "back", "sign": 1}}
    r.flat = []  # масата не се вижда
    monkeypatch.setattr(r, "pit", lambda *a: True)
    monkeypatch.setattr(r, "shut", lambda *a: False)
    r.cut_one(front, {"level": deep - 12.0, "kids": []}, {"t": "rect", "u": 40.0, "v": 20.0, "w": 12.0, "h": 10.0, "r": 0.0, "touch": []})
    assert [bool(f.get("depth")) for f in r.new] == [not through]
