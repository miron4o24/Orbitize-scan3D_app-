"""Връщането на плиткия релеф от посоките в кадрите (app/relief.py)."""

import numpy as np
import trimesh

from app import relief as RE

RADIUS, WAVE, HIGH = 0.9, 40.0, 0.003
K = np.array([[400.0, 0, 320], [0, 400.0, 280], [0, 0, 1]])
BOX, SHAPE = (200, 160, 440, 400), (240, 240)


def ringed_normals(P: np.ndarray) -> np.ndarray:
    """Нормалите на сфера с плитки пръстени по височина."""
    n = P / np.linalg.norm(P, axis=-1, keepdims=True)
    slope = HIGH * WAVE * np.cos(WAVE * P[..., 2:]) * np.array([0, 0, 1.0])
    return RE.unit(n - (slope - (slope * n).sum(-1, keepdims=True) * n))


def ringed(angle: float, up: float, off: float):
    """Сферата с пръстените, снимана отстрани; дълбочината ѝ е изместена с off."""
    a, b = np.radians(angle), np.radians(up)
    ahead = -np.array([np.cos(a) * np.cos(b), np.sin(a) * np.cos(b), np.sin(b)])
    right = RE.unit(np.cross(ahead, [0, 0, 1.0]))
    R = np.stack([right, np.cross(ahead, right), ahead])
    C = -4.0 * ahead
    v, u = np.mgrid[0 : SHAPE[0], 0 : SHAPE[1]]
    d = np.stack([(u + BOX[0] - K[0, 2]) / K[0, 0], (v + BOX[1] - K[1, 2]) / K[1, 1], np.ones(SHAPE)], -1) @ R
    A, B, D = (d * d).sum(-1), d @ C, C @ C - RADIUS**2
    inside = B * B - A * D
    z = np.where(inside > 0.02, (-B - np.sqrt(np.maximum(inside, 0))) / A, 0)
    P = C + d * z[..., None]
    n = P / np.maximum(np.linalg.norm(P, axis=-1, keepdims=True), 1e-9)
    z = np.where(z > 0, z + HIGH * np.sin(WAVE * P[..., 2]) / np.minimum((d * n).sum(-1), -0.2) + off, 0)
    return (R, C, K), BOX, z.astype(np.float32)


def error(mesh: trimesh.Trimesh) -> float:
    c = (mesh.face_normals * ringed_normals(mesh.triangles_center)).sum(1)
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))).mean())


def test_rings_lost_in_the_model_come_back_from_the_frames_even_when_their_depths_are_off():
    rng = np.random.default_rng(0)
    frames = [ringed(a, up, rng.normal(0, 0.01)) for a in range(0, 360, 40) for up in (-40, 10, 50)]
    smooth = trimesh.creation.icosphere(subdivisions=5, radius=RADIUS)
    seen = RE.directions(frames)
    assert len(seen) == min(len(frames), RE.FRAMES) and seen[0][2].dtype == np.int8
    mesh = RE.bent(smooth, *RE.targets(smooth, seen, np.eye(3)))
    assert error(mesh) < 0.6 * error(smooth)
    assert np.array_equal(mesh.faces, smooth.faces)
    assert np.linalg.norm(mesh.vertices - smooth.vertices, axis=1).max() <= RE.MOST * 2 * RADIUS * 1.01


def test_the_model_may_stand_in_other_coordinates_than_the_cameras():
    frames = [ringed(a, up, 0.0) for a in range(0, 360, 60) for up in (-30, 30)]
    smooth = trimesh.creation.icosphere(subdivisions=4, radius=RADIUS)
    turn = trimesh.transformations.rotation_matrix(0.7, [1, 2, 3])[:3, :3]  # ред на мрежата @ turn = в света
    stood = trimesh.Trimesh(smooth.vertices @ turn.T, smooth.faces, process=False)
    want, w = RE.targets(smooth, RE.directions(frames), np.eye(3))
    want2, w2 = RE.targets(stood, RE.directions(frames), turn)
    both = (w > 1) & (w2 > 1)
    assert both.mean() > 0.7
    assert (RE.unit(want[both]) * RE.unit(want2[both] @ turn)).sum(1).mean() > 0.999


def test_faces_no_frame_sees_stay():
    ball = trimesh.creation.icosphere(subdivisions=3, radius=RADIUS)
    still = RE.bent(ball, np.zeros((len(ball.faces), 3)), np.zeros(len(ball.faces)))
    assert np.abs(still.vertices - ball.vertices).max() < 1e-4
