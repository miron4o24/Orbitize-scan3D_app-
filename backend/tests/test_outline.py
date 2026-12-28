"""Формата от очертанията на предмета (app/outline.py): тънките части, които малките грешки на камерите изтриват, и
кадрите, чиято камера е изместена спрямо предмета."""

import numpy as np
from scipy import ndimage

from app import mesh as M
from app import outline as OL
from app import segment as S

W, H, F = 960, 720, 1000.0  # кадърът; маските са при 1/MASK_SCALE от него
HORN = np.array([[0.75, 0.0, 1.0], [1.05, 0.0, 1.75]])  # оста на рога, с радиус HORN_R
HORN_R = 0.045


def body(horn: bool) -> np.ndarray:
    """Точки в туловище (елипсоид) с рог или без."""
    rng = np.random.default_rng(3)
    v = rng.normal(size=(60_000, 3))
    v = v / np.linalg.norm(v, axis=1, keepdims=True) * rng.random((len(v), 1)) ** (1 / 3)
    pts = v * [1.0, 0.55, 0.6] + [0, 0, 0.7]
    if horn:
        a, b = HORN
        along = rng.random((12_000, 1))
        r = rng.normal(size=(len(along), 3))
        r = r / np.linalg.norm(r, axis=1, keepdims=True) * HORN_R * rng.random((len(along), 1)) ** (1 / 3)
        pts = np.r_[pts, a + along * (b - a) + r]
    return pts


def filmed(pts: np.ndarray, off: float, moved: dict[int, float] | None = None, n: int = 30):
    """Камери в кръг около предмета, верните им очертания и камерите, както ги е дал решаващият алгоритъм: всяка
    изместена случайно с около off (дял от разстоянието до предмета), а тези в moved - с толкова."""
    rng = np.random.default_rng(5)
    R, t, masks = [], [], []
    k = np.array([F, F, W / 2, H / 2])
    for i, a in enumerate(np.linspace(0, 2 * np.pi, n, endpoint=False)):
        eye = np.array([5 * np.cos(a), 5 * np.sin(a), 1.8 + 0.8 * np.sin(3 * a)])
        z = [0, 0, 0.8] - eye
        z /= np.linalg.norm(z)
        x = np.cross(z, [0, 0, 1.0])
        x /= np.linalg.norm(x)
        turn = np.stack([x, np.cross(z, x), z])
        move = -turn @ eye
        shape = OL.shown(pts, 0.03, turn, move, k, (H // S.MASK_SCALE, W // S.MASK_SCALE), S.MASK_SCALE)
        masks.append(shape.astype(np.uint8) * 255)
        wrong = np.r_[rng.normal(size=2) * off, 0] * 5
        if moved and i in moved:
            wrong = np.array([moved[i] * 5, 0, 0])
        R.append(turn)
        t.append(move + wrong)
    views = M.Views(np.array(R), np.array(t), np.tile(k, (n, 1)), [f"img_{i:04d}.jpg" for i in range(n)])
    return views, masks


def cloud_of(pts: np.ndarray) -> M.Cloud:
    return M.Cloud(points=pts, normals=np.zeros_like(pts), colors=np.zeros((len(pts), 4)), to_up=np.eye(3), ground_z=0.0)


def inside_at(occ: np.ndarray, axes, step: float, pts: np.ndarray) -> np.ndarray:
    idx = np.stack([np.floor((pts[:, k] - axes[k][0]) / step + 0.5).astype(int) for k in range(3)], 1)
    ok = ((idx >= 0) & (idx < occ.shape)).all(1)
    out = np.zeros(len(pts), bool)
    out[ok] = occ[tuple(idx[ok].T)]
    return out


def test_a_thin_horn_lost_by_small_camera_errors_is_put_back():
    pts = body(horn=True)
    views, masks = filmed(pts, off=0.007)
    frac, axes, step = M.hull_volume(views, masks, S.MASK_SCALE, cloud_of(pts), cells=128)
    strict = frac >= 0.95
    along = HORN[0] + np.linspace(0.25, 0.92, 40)[:, None] * (HORN[1] - HORN[0])  # над туловището
    before = inside_at(strict, axes, step, along).mean()
    more, parts = OL.thin_parts(frac, strict, axes, step, np.eye(3), views, masks, S.MASK_SCALE)
    after = inside_at(more, axes, step, along).mean()
    assert before < 0.6 and after > 0.9 and parts >= 1, (before, after, parts)
    # само рогът: далеч от него нищо не е надебеляло
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1)
    a, b = HORN
    s = np.clip(((grid - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1)
    away = np.linalg.norm(grid - (a + s[..., None] * (b - a)), axis=-1) > 0.2
    assert not (more & ~strict & away).any()


def test_a_thin_part_joined_to_a_loose_shell_is_put_back_without_it(monkeypatch):
    # Антена на кола играчка: при дяла, при който се появява, тя е едно цяло с рехава обвивка около цялата кола.
    pts = body(horn=True)
    views, masks = filmed(pts, off=0.0)
    frac, axes, step = M.hull_volume(views, masks, S.MASK_SCALE, cloud_of(pts), cells=128)
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1)
    strict = (frac >= 0.95) & ((((grid - [0, 0, 0.7]) / [1.05, 0.6, 0.65]) ** 2).sum(-1) <= 1)
    horn = (frac >= 0.95) & ~strict & (grid[..., 2] > 1.0) & (grid[..., 0] > 0.6)
    shell = ndimage.binary_dilation(strict, iterations=5) & ~strict & (grid[..., 2] > 0.1)
    loose = np.where(strict, 1.0, np.where(horn, 0.86, np.where(shell, 0.84, 0.0)))
    along = HORN[0] + np.linspace(0.3, 0.9, 40)[:, None] * (HORN[1] - HORN[0])

    more, parts = OL.thin_parts(loose, strict, axes, step, np.eye(3), views, masks, S.MASK_SCALE)
    assert parts == 1 and inside_at(more, axes, step, along).mean() > 0.9
    assert (more & shell).sum() < 0.1 * shell.sum()  # само около мястото, на което е хванат
    monkeypatch.setattr(OL, "THIN_FURTHER", (1,))
    more, _ = OL.thin_parts(loose, strict, axes, step, np.eye(3), views, masks, S.MASK_SCALE)
    assert inside_at(more, axes, step, along).mean() < 0.5  # както беше преди


def test_smoothing_does_not_cut_a_thin_part_off():
    # Антена, по-тънка при основата: заглаждането я късаше там и от повърхността оставаше само тялото.
    occ = np.zeros((50, 50, 70), bool)
    occ[5:45, 5:45, 5:30] = True
    occ[24:28, 24:28, 33:62] = True
    occ[25:27, 25:26, 30:33] = True
    axes = [np.arange(n) + 0.5 for n in occ.shape]
    assert OL.surface(occ, axes, 1.0).bounds[1, 2] > 60
    occ[25:27, 25:26, 30:33] = False  # отделно парче и преди заглаждането: не е част от предмета
    assert OL.surface(occ, axes, 1.0).bounds[1, 2] < 32


def test_a_shape_without_thin_parts_stays_as_it_is():
    pts = body(horn=False)
    views, masks = filmed(pts, off=0.007)
    frac, axes, step = M.hull_volume(views, masks, S.MASK_SCALE, cloud_of(pts), cells=128)
    strict = frac >= 0.95
    more, parts = OL.thin_parts(frac, strict, axes, step, np.eye(3), views, masks, S.MASK_SCALE)
    assert parts == 0 and (more == strict).all()


def test_a_frame_whose_outline_is_shifted_is_left_out():
    pts = body(horn=True)
    views, masks = filmed(pts, off=0.0015, moved={7: 0.03, 19: -0.025})
    assert OL.misfits(views, masks, cloud_of(pts)) == ["img_0007.jpg", "img_0019.jpg"]


def test_when_every_frame_fits_none_is_left_out():
    pts = body(horn=True)
    views, masks = filmed(pts, off=0.0015)
    assert OL.misfits(views, masks, cloud_of(pts)) == []


def test_when_too_many_frames_are_shifted_nothing_is_decided():
    pts = body(horn=True)
    views, masks = filmed(pts, off=0.0015, moved={i: 0.03 * (-1) ** i for i in range(0, 30, 3)})
    assert len(OL.misfits(views, masks, cloud_of(pts))) <= OL.MISFIT_MOST * len(views)


def test_the_outer_layer_has_the_same_outline():
    occ = ndimage.binary_dilation(np.pad(np.ones((3, 5, 4), bool), 8), iterations=5)
    thin = OL.few(occ)
    assert thin.sum() < occ.sum()
    for k in range(3):
        assert (thin.any(k) == occ.any(k)).all()
