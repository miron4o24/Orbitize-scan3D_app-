"""Ръбовете по очертанията (app/rims.py): кутия с точно известна форма, снимана отвсякъде, и модел с хлътнал ръб."""

import numpy as np
import pytest
import trimesh
from PIL import Image, ImageDraw
from scipy import ndimage
from scipy.spatial import ConvexHull

from app import rims as RI

SIZE = np.array([1.0, 0.6, 0.5])
TURN = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])  # свят -> модел (като to_up)
W, H = 200, 150


def cameras(n: int = 24):
    """(R, C, K) в света, гледащи към средата на кутията от два кръга."""
    out = []
    for k in range(n):
        a, e = 2 * np.pi * k / n, np.radians((15, 45)[k % 2])
        C = 3.0 * np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)]) + [0, 0, 0.25]
        z = np.array([0, 0, 0.25]) - C
        z /= np.linalg.norm(z)
        x = np.cross(z, [0, 0, 1.0])
        x /= np.linalg.norm(x)
        R = np.stack([x, np.cross(z, x), z]) @ TURN  # камерите са в света, а кутията стои изправена в модела
        out.append((R, TURN.T @ C, np.array([[330.0, 0, W / 2], [0, 330.0, H / 2], [0, 0, 1]])))
    return out


def outline(R, C, K, wider: int = 0) -> np.ndarray:
    """Маската на точната кутия, като от сегментирането: смалена от по-едра, с меки ръбове."""
    corners = np.array([[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (0, 1)]) * SIZE @ TURN
    p = (corners - C) @ R.T @ K.T
    p = p[:, :2] / p[:, 2:] * 4
    img = Image.new("L", (W * 4, H * 4), 0)
    ImageDraw.Draw(img).polygon([tuple(q) for q in p[ConvexHull(p).vertices]], fill=255)
    if wider:
        img = Image.fromarray(ndimage.grey_dilation(np.asarray(img), footprint=disk(4 * wider)))
    return np.asarray(img.resize((W, H), Image.BOX))


def disk(r: int) -> np.ndarray:
    y, x = np.mgrid[-r : r + 1, -r : r + 1]
    return x * x + y * y <= r * r


def box() -> trimesh.Trimesh:
    m = trimesh.creation.box(SIZE)
    m.apply_translation([0, 0, SIZE[2] / 2])
    return m.subdivide_to_size(0.012)


def off(mesh: trimesh.Trimesh, at: np.ndarray) -> np.ndarray:
    """Колко навътре от точната кутия са точките."""
    q = np.abs(mesh.vertices[at] - [0, 0, SIZE[2] / 2]) - SIZE / 2
    return np.abs(q.max(1))


@pytest.fixture(scope="module")
def dented():
    """Кутията с горен ръб, хлътнал навътре с до 2,5% от размера, и кои точки са хлътнали."""
    m = box()
    V = m.vertices.copy()
    far = np.linalg.norm((V - [0.5, 0, 0.5])[:, [0, 2]], axis=1)
    deep = 0.025 * np.exp(-((far / 0.08) ** 2)) * np.exp(-((V[:, 1] / 0.2) ** 2))
    m.vertices = V - deep[:, None] * np.array([1.0, 0, 1.0]) / np.sqrt(2)
    return m, np.flatnonzero(deep > 0.012), np.flatnonzero(deep < 1e-4)


def test_a_worn_edge_comes_back_to_the_outline(dented, monkeypatch):
    monkeypatch.setattr(RI, "SAMPLES", 300_000)
    mesh, worn, rest = dented
    got, info = RI.fitted(mesh, [(*c, outline(*c)) for c in cameras()], TURN)
    assert info["used"] and info["after"] > info["before"]
    assert off(got, worn).mean() < 0.7 * off(mesh, worn).mean()
    assert off(got, rest).mean() < 0.003  # останалото стои на мястото си
    assert len(got.faces) == len(mesh.faces) and got.is_watertight


def test_outlines_that_are_all_too_wide_do_not_blow_the_model_up(monkeypatch):
    monkeypatch.setattr(RI, "SAMPLES", 300_000)
    mesh = box()
    got, _ = RI.fitted(mesh, [(*c, outline(*c, wider=1)) for c in cameras()], TURN)
    assert abs(got.volume / mesh.volume - 1) < 0.01


def test_what_stands_on_the_table_stays_on_it(dented, monkeypatch):
    monkeypatch.setattr(RI, "SAMPLES", 300_000)
    mesh, _, _ = dented
    got, info = RI.fitted(mesh, [(*c, outline(*c)) for c in cameras()], TURN, floor=0.0)
    low = mesh.vertices[:, 2] < 1e-6
    assert info["used"] and np.allclose(got.vertices[low, 2], 0) and got.vertices[:, 2].min() > -1e-9


def test_without_enough_frames_nothing_is_changed(dented):
    mesh, _, _ = dented
    empty = np.zeros((H, W), np.uint8)
    views = [(*c, outline(*c)) for c in cameras(2)] + [(*c, empty) for c in cameras(5)]
    got, info = RI.fitted(mesh, views, TURN)
    assert got is mesh and not info["used"] and info["frames"] == 2
