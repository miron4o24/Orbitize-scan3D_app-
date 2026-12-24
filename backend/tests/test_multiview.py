"""AI дълбочината от много кадри наведнъж (app/multiview.py): насочената камера и пътят обратно до пикселите."""

import numpy as np
import pytest
from PIL import Image
from scipy.spatial.transform import Rotation

from app import depth as D
from app import multiview as MV

K = np.array([[900.0, 0, 640], [0, 900.0, 360], [0, 0, 1]])
BOX = (820, 90, 1100, 420)  # предметът е встрани от средата


def plane_depth(normal, back: np.ndarray, u, v) -> np.ndarray:
    """Дълбочината (z) на равнината normal . X = 2 по лъча на всеки пиксел (back: обратната матрица на камерата)."""
    ray = np.stack([u, v, np.ones_like(u)], -1) @ back.T
    return 2 * ray[..., 2] / (ray @ normal)


def test_the_aimed_camera_looks_at_the_object_and_the_depth_comes_back_to_its_pixels():
    T, Kv = MV.aimed(K, BOX)
    assert np.allclose(T @ T.T, np.eye(3)) and np.linalg.det(T) == pytest.approx(1)
    mid = Kv @ T @ np.linalg.inv(K) @ [(BOX[0] + BOX[2]) / 2, (BOX[1] + BOX[3]) / 2, 1]
    assert np.allclose(mid[:2] / mid[2], MV.SIDE / 2)
    for x in (BOX[0], BOX[2]):
        for y in (BOX[1], BOX[3]):  # целият предмет се вижда
            p = Kv @ T @ np.linalg.inv(K) @ [x, y, 1]
            assert (np.abs(p[:2] / p[2] - MV.SIDE / 2) <= MV.SIDE / 2 * MV.FILL + 1e-6).all()
    # Наклонена равнина, видяна от насочената камера и върната: същата като видяна от самия кадър.
    n = np.array([0.3, -0.2, 0.93])
    g = np.arange(MV.SIDE) + 0.5
    aimed = plane_depth(T @ n, np.linalg.inv(Kv), *np.meshgrid(g, g))
    x0, y0, x1, y1 = BOX
    real = plane_depth(n, np.linalg.inv(K), *np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5))
    assert np.allclose(1 / MV.back_in_frame(aimed, K, T, Kv, BOX), real, rtol=1e-4)


def test_the_shot_puts_a_mark_where_the_aimed_camera_sees_it():
    image = np.zeros((720, 1280, 3), np.uint8)
    image[196:204, 996:1004] = 255  # средата му е на (1000, 200)
    T, Kv = MV.aimed(K, BOX)
    got = MV.shot(image, K, T, Kv)[..., 0]
    v, u = np.mgrid[: MV.SIDE, : MV.SIDE] + 0.5
    at = Kv @ T @ np.linalg.inv(K) @ [1000, 200, 1]
    assert np.allclose([(u * got).sum() / got.sum(), (v * got).sum() / got.sum()], at[:2] / at[2], atol=0.15)


def test_every_group_goes_around_the_object_and_no_frame_is_left_out():
    for n in (3, 17, 18, 50, 100):
        parts = MV.groups(n)
        assert sorted(np.concatenate(parts)) == list(range(n)) and max(map(len, parts)) <= MV.GROUP
        assert min(map(len, parts)) >= min(n, MV.GROUP // 2)


def test_cameras_are_told_relative_to_the_first():
    R = Rotation.from_euler("y", [[10], [50], [90], [130]], degrees=True).as_matrix()
    C = np.array([[0, 0, 5.0], [3, 1, 4], [5, 0, 0], [4, -1, -3]])
    E = MV.relative(R, C)
    assert np.allclose(E[0], np.eye(4))
    centres = np.linalg.inv(E)[:, :3, 3]
    far = np.linalg.norm(centres, axis=1)
    assert np.median(far) == pytest.approx(1)
    real = np.linalg.norm(C - C[0], axis=1)
    assert np.allclose(far / far[1], real / real[1])


def test_without_the_new_model_or_when_it_fails_the_old_one_is_used(tmp_path, monkeypatch, capsys):
    photos = []
    for i in range(3):
        photos.append(tmp_path / f"{i}.png")
        Image.new("RGB", (200, 150), (90, 90, 90)).save(photos[-1])
    mask = np.zeros((150, 200), np.uint8)
    mask[40:110, 60:140] = 255
    cams = (np.tile(np.eye(3), (3, 1, 1)), np.zeros((3, 3)), np.tile([200.0, 200, 100, 75], (3, 1)))
    monkeypatch.setattr(MV, "ready", lambda: False)
    assert D.together(photos, [mask] * 3, *cams) is None
    monkeypatch.setattr(MV, "ready", lambda: True)

    def broken(*a):
        raise MemoryError("not enough memory")

    monkeypatch.setattr(MV, "disparities", broken)
    assert D.together(photos, [mask] * 3, *cams) is None and "Depth Anything V2" in capsys.readouterr().out
    # Кадър без предмет се пропуска, другите получават своята дълбочина върху своето изрязване.
    photos.append(photos[0])
    masks = [mask, 0 * mask, mask, mask]
    cams = [np.concatenate([c, c[:1]]) for c in cams]

    def fake(load, boxes, crops, R, t, K):
        assert load(0).shape == (150, 200, 3) and boxes[0] == (60, 40, 140, 110)
        return [np.full((c[3] - c[1], c[2] - c[0]), k + 1.0) for k, c in enumerate(crops)]

    monkeypatch.setattr(MV, "disparities", fake)
    got = D.together(photos, masks, *cams)
    assert got[1] is None and [f.disp[0, 0] for f in got if f] == [1, 2, 3]
    assert all(f.disp.shape == f.inner.shape for f in got if f)
