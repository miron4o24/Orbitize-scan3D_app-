"""Наклонени лица (app/cad/levels.py: tilted): двоен ключ, чиито клавиши са наклонени на различни страни. Отстрани силуетът
им е само по-високото от двете, а отгоре се вижда кой накъде е."""

import copy
import functools

import numpy as np
import pytest

from app.cad import build as B
from app.cad import design as D
from app.cad import rank
from app.cad import render as R
from tests.test_cad_levels import design_of, volume

L, W, H, FRAME, LOW = 100.0, 70.0, 40.0, 30.0, 32.0
X, Y = (10.0, 90.0), (6.0, 64.0)  # клавишите
SIDE = [(0, 0), (L, 0), (L, FRAME), (X[1], FRAME), (X[1], H), (50, (H + LOW) / 2), (X[0], H), (X[0], FRAME), (0, FRAME)]
END = [(0, 0), (W, 0), (W, FRAME), (Y[1], FRAME), (Y[1], H), (Y[0], H), (Y[0], FRAME), (0, FRAME)]


def switch(ways):
    """Рамка и по един клавиш за всяка посока в ways: 1 - вдига се по дължината, -1 - спуска се, 0 - равен."""

    def field(u, v):
        k = np.clip(((v - Y[0]) / (Y[1] - Y[0]) * len(ways)).astype(int), 0, len(ways) - 1)
        t = (u - X[0]) / (X[1] - X[0]) - 0.5
        top = np.where(np.array(ways)[k] == 0, H, (H + LOW) / 2 + np.array(ways)[k] * t * (H - LOW))
        on = (u >= X[0]) & (u <= X[1]) & (v >= Y[0]) & (v <= Y[1])
        return np.where((u >= 0) & (u <= L) & (v >= 0) & (v <= W), np.where(on, top, FRAME), 0.0)

    return field


@functools.cache
def double():
    return design_of(switch((1, -1)), L, W, H, SIDE, END)


def test_two_rockers_tilt_their_own_ways(tmp_path):
    d = copy.deepcopy(double())
    fs = sorted((f for f in d["features"] if f.get("tilt")), key=lambda f: D.feature_place(d, f)["v"])
    assert len(fs) == 2 and all(f["keep"] and f["tilt"]["along"] == "u" for f in fs)
    first, second = (D.tilt_of(d, f) for f in fs)
    assert first == pytest.approx((H - LOW, 0), abs=0.8) and second == pytest.approx((0, H - LOW), abs=0.8)
    whole = L * W * FRAME + (X[1] - X[0]) * (Y[1] - Y[0]) * ((H + LOW) / 2 - FRAME)
    assert volume(d, tmp_path) == pytest.approx(whole, rel=0.02)


def test_the_tilt_survives_the_app(tmp_path):
    """Приложението връща описанието: наклонът е проверен, пита се за него и мярката му сменя модела."""
    d = B.clean(copy.deepcopy(double()))
    f = next(f for f in d["features"] if f.get("tilt"))
    dim = f["tilt"]["lo"] or f["tilt"]["hi"]
    assert dim in [q["id"] for q in rank.questions(d)]
    assert "Наклонена" in D.label(d, f) and R.question(d, dim).size[0] > 0
    assert volume(D.set_values(d, {dim: 5.0}), tmp_path / "a") > volume(d, tmp_path / "b") + 500
    with pytest.raises(D.DesignError):
        f["tilt"]["along"] = "z"
        B.clean(d)


def test_a_flat_top_has_no_tilt():
    d = design_of(switch((0,)), L, W, H, [(0, 0), (L, 0), (L, FRAME), (X[1], FRAME), (X[1], H), (X[0], H), (X[0], FRAME), (0, FRAME)], END)
    assert not any(f.get("tilt") for f in d["features"])


def test_the_low_ends_are_on_the_drawing(tmp_path):
    from app.cad import sheet as SH

    d = copy.deepcopy(double())
    B.build(d, tmp_path)
    page = SH.compose(d, SH.load(tmp_path, d))
    shown = {i for f in d["features"] if f.get("tilt") for i in (f["tilt"]["lo"], f["tilt"]["hi"]) if i}
    assert shown and all(any(SH.number(d, i, SH.DEPTH) in str(op) for op in page.ops) for i in shown)
