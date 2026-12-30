"""Проверката на построеното по снимките (app/cad/trust.py): хваща счупено тяло, без да знае верния модел, и не пипа вярно."""

import copy

import pytest

pytest.importorskip("cadquery")

from app.cad import build as B  # noqa: E402
from app.cad import design as D  # noqa: E402
from app.cad import trust as TR  # noqa: E402

L, W, H = 60.0, 40.0, 20.0
OUTERS = {v: [(0, 0), (a, 0), (a, b), (0, b)] for v, a, b in (("top", L, W), ("side", L, H), ("end", W, H))}


def block() -> dict:
    d = D.new("block", L, W, H)
    return D.set_values(d, {i: dim["v"] for i, dim in d["dims"].items()})


def pocketed(depth: float, w: float = 30.0, h: float = 20.0) -> dict:
    d = D.add_feature(block(), {"t": "rect", "face": "top", "through": False, "centered": [True, True]})
    f = d["features"][0]
    d = D.set_values(d, {f["w"]: w, f["h"]: h, f["depth"]: depth})
    return D.set_values(d, {i: dim["v"] for i, dim in d["dims"].items()})


def test_a_good_reading_stays_and_the_other_is_not_even_built():
    share = 1 - 30 * 20 * 10 / (L * W * H)
    got = TR.verdict(pocketed(10.0), block(), OUTERS, share)
    assert got["keep"] and got["why"] is None and got["plain"] is None
    assert got["new"]["volume"] == pytest.approx(share, abs=0.002) and min(got["new"]["fit"].values()) > 0.99


def test_a_solid_that_lost_most_of_itself_is_not_trusted(monkeypatch):
    """Ядрото връща здраво тяло, от което са останали няколко парчета (блокът с пружините): очертанията му не са тези от
    снимките."""
    import cadquery as cq

    real = B.solid
    monkeypatch.setattr(B, "solid", lambda text: cq.Workplane("XY").box(8, W, H, centered=False).val() if "cut_tool('z'" in text else real(text))
    got = TR.verdict(pocketed(10.0), block(), OUTERS, None)
    assert not got["keep"] and got["new"]["whole"] and got["plain"]["fit"]["top"] > 0.99


def test_a_solid_with_another_volume_than_the_reading_is_not_trusted():
    """Отвън всичко е наред, но джобът вътре е изял тялото: обемът не е този на прочетената форма."""
    got = TR.verdict(pocketed(18.0, 56.0, 36.0), block(), OUTERS, 0.9)
    assert min(got["new"]["fit"].values()) > 0.99 and not got["keep"]


def test_a_hollow_part_with_a_lost_pocket_does_not_become_solid():
    """Прочетена е тънка черупка, а ядрото е изпуснало един джоб: тялото пак е много по-близо до нея от плътното."""
    got = TR.verdict(pocketed(16.0, 52.0, 32.0), block(), OUTERS, 0.2)
    assert got["why"] and got["new"]["volume"] > 0.2 + TR.VOLUME and got["keep"]


def test_a_reading_that_cannot_be_built_gives_way_only_to_one_that_can(monkeypatch):
    good, real = block(), TR.measured
    monkeypatch.setattr(TR, "measured", lambda d, o, own=None: None if d.get("bad") else real(d, o, own))
    bad = copy.deepcopy(good) | {"bad": True}
    assert not TR.verdict(bad, good, OUTERS, None)["keep"]
    assert TR.verdict(bad, bad, OUTERS, None)["keep"]


def test_when_the_plain_one_is_as_far_from_the_photos_the_reading_stays():
    """Очертанието от снимката е лошо и за двете: нивата не са виновни."""
    outers = OUTERS | {"side": [(0, 0), (L / 2, 0), (L / 2, H), (0, H)]}
    got = TR.verdict(pocketed(10.0), block(), outers, None)
    assert got["why"] and got["keep"]


@pytest.mark.parametrize("lost, own, keep", [(0.12, 0.7, True), (0.27, 0.72, False), (0.32, 0.97, True), (0.7, 0.97, False)])
def test_the_photo_alone_does_not_condemn_what_was_built_as_read(monkeypatch, lost, own, keep):
    """Малко ниско стъпало (12%) не е счупено тяло; страна, изпусната от ядрото, е. Ребрата на радиатор пък се сливат в
    очертанието от снимката, а картата ги вижда: тялото е точно прочетеното и остава. Почти нищо общо: не остава."""
    parts = {"new": {"fit": {"top": 0.99, "end": 0.98 - lost}, "own": {"end": own}}, "plain": {"fit": {"top": 0.99, "end": 0.98}, "own": {}}}
    monkeypatch.setattr(TR, "measured", lambda d, o, own=None: parts[d] | {"volume": 0.6, "whole": True})
    assert TR.verdict("new", "plain", OUTERS, 0.6)["keep"] is keep


def test_the_silhouette_is_compared_with_the_shape_that_was_read():
    import numpy as np

    full, half = np.ones((60, 20), bool), np.ones((60, 20), bool)
    half[:, 10:] = False
    got = TR.measured(block(), OUTERS, {"side": full})
    assert got["own"]["side"] > 0.99
    assert TR.measured(block(), OUTERS, {"side": half})["own"]["side"] == pytest.approx(0.5, abs=0.02)
