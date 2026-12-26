"""Без готови форми: очертанието е по снимката (монета от 20 цента със 7 вдлъбнатини не става кръг)."""

import math

import numpy as np
from shapely.geometry import Polygon

from app.cad import assemble as A
from app.cad import design as D
from app.cad import fit
from app.cad import photos as P


def coin(turn: float = 0.0, n: int = 7, size: float = 22.25) -> np.ndarray:
    """Монета с n вдлъбнатини по ръба (дълбоки 0,25 мм), завъртяна на `turn` радиана, в изглед size x size."""
    t = np.linspace(0, 2 * np.pi, 1400, endpoint=False)
    r = size / 2 - 0.25 * np.exp(-(((t * n / (2 * np.pi)) % 1 - 0.5) / 0.06) ** 2)
    return np.c_[np.cos(t + turn) * r, np.sin(t + turn) * r] + size / 2


def notch_count(outer: np.ndarray, size: float = 22.25) -> int:
    ring = Polygon(outer).exterior
    d = np.array([ring.interpolate(f, normalized=True).coords[0] for f in np.linspace(0, 1, 3000)]) - size / 2
    k = ((np.arctan2(d[:, 1], d[:, 0]) + np.pi) / (2 * np.pi) * 360).astype(int) % 360
    r = np.full(360, np.nan)
    np.fmax.at(r, k, np.hypot(d[:, 0], d[:, 1]))
    low = r < size / 2 - 0.12
    return int((low & ~np.roll(low, 1)).sum())


def test_the_back_photo_of_a_round_coin_is_turned_to_the_front_before_joining():
    front = {"outer": coin(), "holes": []}
    back = {"outer": coin(0.45), "holes": []}  # обърната монета: вдлъбнатините са другаде
    assert notch_count(P.fuse(front, back, 22.25, 22.25)["outer"]) < 7  # обединението ги запълва
    turned = P.turned_like(front, back, 22.25, 22.25)
    assert notch_count(P.fuse(front, turned, 22.25, 22.25)["outer"]) == 7
    plain = np.c_[np.cos(np.linspace(0, 6.28, 400)), np.sin(np.linspace(0, 6.28, 400))] * 11 + 11.125
    same = {"outer": plain, "holes": []}
    assert P.turned_like(same, same, 22.25, 22.25) is same  # гладък кръг: без завъртане


def test_a_notched_coin_keeps_its_notches_and_is_not_a_circle():
    d = A.assemble({"top": {"outer": coin(), "holes": [], "U": 22.25, "V": 22.25}}, 22.25, 22.25, 2.14, flat=True)
    top = d["views"]["top"]
    assert top.get("free") and not top.get("round")
    pts = np.array([[float(a.split("~")[1]) * 22.25, float(b.split("~")[1]) * 22.25] for a, b, _ in top["pts"]])
    assert notch_count(pts) == 7


def ring_mm(flat: float = 0.0, noise: float = 0.0, size: float = 80.0) -> np.ndarray:
    """Кръг с шум като от снимка; flat: колко мм са отрязани от едната му страна."""
    t = np.linspace(0, 2 * np.pi, 3000, endpoint=False)
    r = size / 2 + noise * np.sin(17 * t) + noise / 2 * np.sin(101 * t)
    q = np.c_[r * np.cos(t), r * np.sin(t)]
    q[:, 0] = np.minimum(q[:, 0], size / 2 - flat)
    return q - q.min(0)


def test_a_true_circle_is_a_circle_and_one_with_a_flat_is_not():
    size = np.ptp(ring_mm(noise=0.1), axis=0)
    d = A.assemble({"top": {"outer": ring_mm(noise=0.1), "holes": [], "U": size[0], "V": size[1]}}, *size, 8.0)
    assert d["views"]["top"].get("round") and D.check(d) is None
    for flat in (0.5, 1.0, 3.0):
        q = ring_mm(flat, 0.05)
        u, v = np.ptp(q, axis=0)
        d = A.assemble({"top": {"outer": q, "holes": [], "U": u, "V": v}}, u, v, 8.0)
        assert not d["views"]["top"].get("round")


def test_lines_and_arcs_need_straight_sides():
    assert fit.straight_share([(0, 0, 7), (93, 0, 7), (93, 64, 7), (0, 64, 7)]) > 0.8  # powerbank
    five_arcs = [(2.33, 22.2, 10.71), (-1.73, 5.39, 10.88), (8.61, 0.02, 0.0), (22.25, 0.02, 11.1), (22.25, 22.2, 11.1)]
    assert fit.straight_share(five_arcs) < fit.STRAIGHT_MIN  # монетата "от 5 дъги"
    assert fit.corners(coin(), 22.25, 22.25) is None
    box = Polygon([(0, 0), (93, 0), (93, 64), (0, 64)]).buffer(-7).buffer(7, quad_segs=16)
    cs = fit.corners(np.asarray(box.exterior.coords)[:-1], 93, 64)
    assert cs is not None and len(cs) == 4 and all(math.isclose(c[2], 7, abs_tol=0.5) for c in cs)
