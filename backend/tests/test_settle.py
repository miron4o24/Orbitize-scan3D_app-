"""Наместването на дълбочините една спрямо друга (app/settle.py)."""

import numpy as np
import pytest

from app import settle as SE

SIZE, SHAPE = 2.0, (120, 120)
K = np.array([[200.0, 0, 160], [0, 200.0, 140], [0, 0, 1]])
BOX = (100, 80, 220, 200)


def bump(angle: float):
    """Сфера с радиус 0,9 в началото с две по-малки по нея, снимана отстрани: (поза, кутия, дълбочина)."""
    a = np.radians(angle)
    ahead = np.array([np.cos(a), np.sin(a), 0])
    R = np.stack([[-np.sin(a), np.cos(a), 0], [0, 0, -1.0], ahead])
    C = -4.0 * ahead
    v, u = np.mgrid[0 : SHAPE[0], 0 : SHAPE[1]]
    ray = np.stack([(u + BOX[0] - K[0, 2]) / K[0, 0], (v + BOX[1] - K[1, 2]) / K[1, 1], np.ones(SHAPE)], -1)
    d = ray @ R
    z = np.full(SHAPE, np.inf)
    for middle, r in (((0, 0, 0), 0.9), ((0.7, 0.3, 0.4), 0.4), ((-0.5, 0.6, -0.3), 0.45)):
        o = C - np.array(middle)
        A, B, D = (d * d).sum(-1), (d @ o), (o @ o) - r * r
        inside = B * B - A * D
        z = np.minimum(z, np.where(inside > 0, (-B - np.sqrt(np.maximum(inside, 0))) / A, np.inf))
    return (R, C, K), BOX, np.where(np.isfinite(z), z, 0).astype(np.float32)


def test_depths_that_disagree_are_brought_to_the_same_surface():
    exact = [bump(a) for a in range(0, 360, 20)]
    rng = np.random.default_rng(1)
    wrong = [(pose, box, np.where(d > 0, d + rng.normal(0, 0.02), 0).astype(np.float32)) for pose, box, d in exact]
    said = []
    bends = SE.settled(wrong, SIZE, say=said.append)

    def error(depths):
        return np.mean([np.median(np.abs(d - e[2])[e[2] > 0]) for d, e in zip(depths, exact)]) / SIZE

    before, after = error([w[2] for w in wrong]), error([b(w[2]) for b, w in zip(bends, wrong)])
    assert after < 0.6 * before
    assert len(said) == 1 and "settled" in said[0]


def test_big_frames_are_compared_smaller_and_leave_nothing_behind(monkeypatch):
    """50 изрязвания от 1100 x 1100 пиксела искаха 2 GB и сливането спираше: сравняват се умалени, поправката е върху целите."""
    monkeypatch.setattr(SE, "SIDE", 60)
    exact = [bump(a) for a in range(0, 360, 20)]
    rng = np.random.default_rng(1)
    wrong = [(pose, box, np.where(d > 0, d + rng.normal(0, 0.02), 0).astype(np.float32)) for pose, box, d in exact]
    bends = SE.settled(wrong, SIZE)
    new = [b(w[2]) for b, w in zip(bends, wrong)]
    assert all(n.shape == SHAPE and n.dtype == np.float32 for n in new)

    def error(depths):
        return np.mean([np.median(np.abs(d - e[2])[e[2] > 0]) for d, e in zip(depths, exact)])

    assert error(new) < 0.65 * error([w[2] for w in wrong])
    kept = sum(a.nbytes for b in bends for a in vars(b.__self__).values() if isinstance(a, np.ndarray))
    assert kept < 0.05 * sum(w[2].nbytes for w in wrong)


def test_depths_that_agree_already_stay_where_they_are():
    exact = [bump(a) for a in range(0, 360, 20)]
    for bend, (_, _, d) in zip(SE.settled(exact, SIZE), exact):
        new = bend(d)
        assert np.array_equal(new > 0, d > 0)
        assert np.abs(new - d).max() < 0.004 * SIZE


def test_a_frame_with_almost_no_depth_or_no_neighbours_is_left_alone():
    pose, box, d = bump(0)
    empty = np.zeros_like(d)
    bends = SE.settled([(pose, box, d), (pose, box, empty)], SIZE)
    assert np.array_equal(bends[1](empty), empty)
    assert bends[0](d) == pytest.approx(d, abs=1e-5)
