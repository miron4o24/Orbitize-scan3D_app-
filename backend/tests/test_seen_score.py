"""Оценката на модел само по видимата повърхност (scripts/seen_score.py)."""

import sys
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import seen_score as SS  # noqa: E402


def looking_from(eyes: np.ndarray):
    """Камери в точките eyes, които гледат към началото."""
    R, t = [], []
    for eye in eyes:
        z = -eye / np.linalg.norm(eye)
        x = np.cross(z, [0, 0, 1.0])
        x /= np.linalg.norm(x)
        R.append(np.stack([x, np.cross(z, x), z]))
        t.append(-R[-1] @ eye)
    return np.array(R), np.array(t), np.tile([900.0, 900.0, 320.0, 240.0], (len(eyes), 1))


def ring(height: float, n: int = 12) -> np.ndarray:
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([500 * np.cos(a), 500 * np.sin(a), np.full(n, height)], 1)


def points_of(mesh: trimesh.Trimesh, n: int):
    P, f = trimesh.sample.sample_surface(mesh, n, seed=1)
    return np.asarray(P), np.asarray(mesh.face_normals)[f]


def test_the_underside_and_the_inside_are_not_seen():
    box, inner = trimesh.creation.box((100, 100, 60)), trimesh.creation.box((40, 40, 20))
    whole = trimesh.util.concatenate([box, inner])
    P, N = points_of(whole, 20_000)
    see = SS.seen(points_of(whole, 400_000)[0], P, N, *looking_from(ring(300)))
    outside = np.abs(P).max(1) > 25  # отвън: само там има точки на повече от 20 от средата
    assert see[outside & (N[:, 2] > 0.9)].mean() > 0.95 and see[outside & (np.abs(N[:, 2]) < 0.1)].mean() > 0.9
    assert see[outside & (N[:, 2] < -0.9)].mean() < 0.01 and see[~outside].mean() < 0.01


def test_a_place_in_only_two_frames_does_not_count():
    box = trimesh.creation.box((100, 100, 60))
    P, N = points_of(box, 5_000)
    dense = points_of(box, 400_000)[0]
    assert not SS.seen(dense, P, N, *looking_from(ring(300)[:2])).any()


def test_the_error_is_measured_only_on_the_given_points():
    exact = trimesh.creation.box((100, 80, 60)).subdivide().subdivide().subdivide()
    model = exact.copy()
    model.vertices[model.vertices[:, 2] < -29.9, 2] -= 6  # дъното е с 6% по-ниско
    P, N = points_of(exact, 40_000)
    top = P[:, 2] > -25
    good = SS.score(model, np.eye(4), P[top], N[top])
    assert good["off"] < 0.2 and good["within"] > 0.97, good
    assert SS.score(model, np.eye(4), P, N)["within"] < good["within"] - 0.1
