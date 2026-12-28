"""Части от сливането на дълбочината (app/fuse.py)."""

import json
import struct
from pathlib import Path

import numpy as np
import pytest
import trimesh
from scipy import ndimage

from app import fuse as F
from app import mesh as M
from app import pipeline as P


def test_facing_is_the_cosine_to_the_surface():
    K = np.array([[500.0, 0, 50], [0, 500.0, 50], [0, 0, 1]])
    box = (0, 0, 100, 100)
    flat = np.full((100, 100), 2.0, np.float32)  # стена право пред камерата
    assert np.allclose(F.facing(flat, K, box)[40:60, 40:60], 1.0, atol=1e-3)
    # Същата стена, завъртяна на 60 градуса около вертикалната ос: дълбочината расте през изображението.
    u = (np.arange(100) - 50) / 500.0
    tilt = np.tan(np.radians(60))
    z = 2.0 / (1 - u * tilt)  # точки X = u z върху равнината z = 2 + X tan(60)
    turned = np.broadcast_to(z[None, :], (100, 100)).astype(np.float32)
    cos = F.facing(turned, K, box)
    centre = cos[50, 50]
    assert abs(centre - np.cos(np.radians(60))) < 0.02
    # Без дълбочина: не влияе на ъгъла.
    holes = flat.copy()
    holes[10:20, 10:20] = 0
    assert (F.facing(holes, K, box)[9:21, 9:21] == 1.0).all()


def test_smoothing_flattens_ripples_and_keeps_the_edges():
    box = trimesh.creation.box(extents=(2.0, 2.0, 2.0))
    for _ in range(5):
        box = box.subdivide()
    rng = np.random.default_rng(0)
    noisy = trimesh.Trimesh(box.vertices + rng.normal(scale=0.004, size=box.vertices.shape), box.faces, process=False)
    smooth = F.smooth_keeping_edges(noisy, 20)

    def off(mesh):  # колко е всеки връх от повърхността на куба
        return np.abs(np.abs(mesh.vertices).max(1) - 1.0)

    assert off(smooth).mean() < 0.4 * off(noisy).mean()
    # Ръбовете не са закръглени: върховете при тях остават на куба.
    edge = np.sort(np.abs(box.vertices), axis=1)[:, 1] > 0.97
    assert off(smooth)[edge].max() < 0.02


def bumpy(mesh, scale, seed=0):

    rng = np.random.default_rng(seed)
    moved = mesh.vertices + mesh.vertex_normals * rng.normal(scale=scale, size=(len(mesh.vertices), 1))
    return trimesh.Trimesh(moved, mesh.faces, process=False)


def test_snapping_makes_a_bumpy_can_an_exact_cylinder_with_a_flat_top():

    can = trimesh.creation.cylinder(radius=1.0, height=1.6, sections=96)
    for _ in range(3):
        can = can.subdivide()
    noisy = bumpy(can, 0.008)
    out, shapes = F.snap_shapes(noisy, np.ones(len(noisy.vertices), bool))
    assert sorted(s[0] for s, _ in shapes) == ["flat", "flat", "round"]
    x, y, z = out.vertices.T
    side = np.abs(can.vertices[:, 2]) < 0.7
    assert np.abs(np.hypot(x, y)[side] - 1.0).max() < 0.004  # страната е на цилиндъра (шумът беше 0,008)
    top = (can.vertices[:, 2] > 0.79) & (np.hypot(*can.vertices[:, :2].T) < 0.9)
    assert np.ptp(z[top]) < 0.004  # капакът е плосък и напречен на оста


def test_snapping_leaves_a_ball_and_the_trusted_part_alone():

    ball = bumpy(trimesh.creation.icosphere(subdivisions=5), 0.008)
    out, shapes = F.snap_shapes(ball, np.ones(len(ball.vertices), bool))
    assert shapes == [] and np.array_equal(out.vertices, ball.vertices)
    # Само върховете, където държи обвивката, се търсят: без такива нищо не се мести.
    can = trimesh.creation.cylinder(radius=1.0, height=1.6, sections=96)
    for _ in range(3):
        can = can.subdivide()
    noisy = bumpy(can, 0.008)
    out, shapes = F.snap_shapes(noisy, np.zeros(len(noisy.vertices), bool))
    assert shapes == [] and np.array_equal(out.vertices, noisy.vertices)


def test_only_an_object_whose_depth_disagrees_is_held_to_its_outlines():
    assert F.untrusted(0.15) == 1.0  # метална колонка: кадрите са съгласни за 14-18% от повърхността
    assert F.untrusted(0.67) == 0.0  # фигурка от матова пластмаса
    assert F.untrusted(0.91) == 0.0  # плетена тиква
    assert 0 < F.untrusted(0.4) < 1


def test_the_correction_reaches_far_from_the_measured_pixels():
    # Измерен е само пръстен; корекцията вътре и далеч извън него е тази на пръстена, а не нула (преди: кратер).
    yy, xx = np.mgrid[:240, :240]
    ring = np.abs(np.hypot(xx - 120, yy - 120) - 40) < 3
    field = F.spread(np.where(ring, 1.0, 0.0), ring, 4.0)
    assert abs(field[120, 120] - 1) < 0.05 and abs(field[120, 230] - 1) < 0.05 and abs(field[5, 5] - 1) < 0.05


def test_each_tone_takes_its_correction_from_measured_pixels_of_its_own_tone():
    # Тъмна коса (измерена, корекция 0) до светла кожа, от която е измерена само ивица далеч от косата (корекция 1):
    # кожата до косата взема корекцията на кожата.
    tone = np.full((200, 200), 0.1, np.float32)
    tone[:, 60:] = 0.8
    good = np.zeros((200, 200), bool)
    good[:, :60] = True
    good[:, 110:120] = True
    r = np.where(tone > 0.5, 1.0, 0.0) * good
    field = F.toned_field(r, good, tone, 4.0)
    assert field[100, 70] > 0.9 and abs(field[100, 30]) < 0.1
    assert F.spread(r, good, 4.0)[100, 70] < 0.5  # без тона: корекцията на косата


def island_scene(dent: float):
    """Наклонена стена с неизмерен кръг (остров), в който AI дълбочината е вдлъбната с `dent`."""
    yy, xx = np.mgrid[:800, :800]
    wall = 0.5 - 0.0001 * xx  # обратна дълбочина: равнина
    island = np.hypot(xx - 400, yy - 400) < 20
    full = np.where(island, 1 / (1 / wall + dent), wall)
    inner = np.zeros((800, 800), bool)
    inner[40:-40, 40:-40] = True
    return full, wall, ~island & inner, inner, island


def test_a_shallow_dent_in_an_unmeasured_island_becomes_the_surface_through_its_rim():
    full, wall, good, inner, island = island_scene(0.004)  # 2,5% от ширината на острова
    out = F.islands(full, wall * good, good, inner, 500.0)
    core = np.hypot(*(np.mgrid[:800, :800] - 400)) < 12
    assert np.abs(1 / out[core] - 1 / wall[core]).max() < 0.0008  # по наклона на стената
    away = np.hypot(*(np.mgrid[:800, :800] - 400)) > 30
    assert np.allclose(out[away], full[away], rtol=0, atol=1e-9)


def test_a_deep_hole_in_an_unmeasured_island_is_kept():
    full, wall, good, inner, _ = island_scene(0.05)  # 31% от ширината: истинска дупка
    assert np.array_equal(F.islands(full, wall * good, good, inner, 500.0), full)


def test_measured_depth_far_from_the_fitted_ai_depth_asks_to_vote_on_its_own():
    # Стена на 2 с процеп, през който се вижда нещо на 2,5: AI дълбочината е гладка през процепа.
    K = np.array([[500.0, 0, 100], [0, 500.0, 100], [0, 0, 1]])
    wall = np.broadcast_to(2.0 + 0.001 * np.arange(200, dtype=np.float32), (200, 200))  # леко наклонена
    depth = wall.copy()
    depth[:, 100:106] += 0.5
    dm = F.DepthMap("a.jpg", (200, 200), K, np.eye(3), np.zeros(3), depth, np.ones((200, 200), np.float32))
    disp = 1 / wall
    every = np.ones((200, 200), bool)
    inner = every.copy()
    inner[:, :20] = False  # ивицата покрай очертанието
    _, _, free, own, near = F.completed(dm, disp, (0, 0, 200, 200), inner, every, ~every, None, every, 0.1)
    assert (own[:, 100:106] == depth[:, 100:106]).all() and (own[:, 30:95] == 0).all()
    # ивицата: иска да гласува сама, а ако съседните кадри не я потвърдят, остава само глас за празно пред нея
    assert (own[:, :20] == depth[:, :20]).all() and (free[:, :20] == depth[:, :20]).all()
    # най-близкото измерено в прозореца около всеки пиксел
    k = F.THROUGH_PX // 2
    assert all(near[50, x] == depth[50, x - k : x + k + 1].min() for x in (60, 99, 103))


def arc_camera(angle: float):
    """Камера на дъга около точката (0, 0, 2), гледаща към нея: (R, C, K) с R свят -> камера."""
    a = np.radians(angle)
    R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    C = np.array([2 * np.sin(a), 0, 2 - 2 * np.cos(a)])
    return R, C, np.array([[300.0, 0, 50], [0, 300.0, 50], [0, 0, 1]])


def wall_depth(R, C, K, wall: float = 2.0) -> np.ndarray:
    """Дълбочината на стената z = wall (световни координати) във всеки пиксел на камерата."""
    v, u = np.mgrid[:100, :100]
    ray = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones((100, 100))], -1) @ R
    return ((wall - C[2]) / ray[..., 2]).astype(np.float32)


def test_a_web_the_neighbouring_frames_see_through_is_found():
    frames, measured = [], []
    for angle in (0, -12, -6, 6, 12):
        pose = arc_camera(angle)
        depth = wall_depth(*pose)
        frames.append((pose, (0, 0, 100, 100), depth))
        measured.append(depth)
    web = frames[0][2].copy()
    web[40:60, 40:60] = 1.7  # ципа пред стената, която никой друг кадър не вижда
    frames[0] = (*frames[0][:2], web)
    agree, through = F.agreeing(frames, 0.02, measured, 0.1)[0]
    assert through[42:58, 42:58].all() and not agree[42:58, 42:58].any()
    assert agree[10:36, 10:90].all() and not through[10:36, 10:90].any()
    # Без измереното: само съгласието, както преди.
    assert np.array_equal(F.agreeing(frames, 0.02)[0], agree)


def test_measured_depth_no_other_frame_confirms_does_not_bend_the_ai_depth():
    """Гладката шапка на фигурка: OpenMVS я мери на петна до 5% по-дълбоко, а AI дълбочината тръгваше след тях."""
    frames = []
    for angle in (-12, -6, 0, 6, 12):  # първият гледа стената косо: дълбочината се мени
        pose = arc_camera(angle)
        frames.append((pose, (0, 0, 100, 100), wall_depth(*pose)))
    real = frames[0][2]
    wrong = real.copy()
    wrong[30:70, 30:70] += 0.08
    frames[0] = (*frames[0][:2], wrong)
    sure = F.agreeing(frames, 0.02, count=True)[0]
    assert not sure[32:68, 32:68].any() and (sure[10:26, 10:90] == 4).all()
    (R, C, K), box, _ = frames[0]
    dm = F.DepthMap("a.jpg", (100, 100), K, R, C, wrong, np.ones((100, 100), np.float32))
    every = np.ones((100, 100), bool)
    disp = 1 / real  # AI: самата стена
    bent, fixed = (F.completed(dm, disp, box, every, every, ~every, sure=k)[0] for k in (None, sure))
    assert np.abs((bent - real)[35:65, 35:65]).mean() > 0.05 and np.abs((fixed - real)[35:65, 35:65]).mean() < 0.02
    # Потвърдени са твърде малко: напасването е по всичко измерено, както преди.
    assert np.array_equal(F.completed(dm, disp, box, every, every, ~every, sure=0 * sure)[0], bent)


def test_measured_depth_the_ai_depth_contradicts_hardly_votes():
    """Петно, на което съседните кадри са се излъгали еднакво: само независимата AI дълбочина го издава. Дребен
    релеф, по-малък от прага, остава измереният."""
    K = np.array([[500.0, 0, 100], [0, 500.0, 100], [0, 0, 1]])
    wall = np.broadcast_to(2.0 + 0.001 * np.arange(200, dtype=np.float32), (200, 200))
    depth = wall.copy()
    depth[40:80, 40:80] += 0.08  # погрешно съвпадение
    depth[120:160, 120:160] -= 0.01  # истински релеф
    dm = F.DepthMap("a.jpg", (200, 200), K, np.eye(3), np.zeros(3), depth, np.ones((200, 200), np.float32))
    every = np.ones((200, 200), bool)
    got = lambda prior: F.completed(dm, 1 / wall, (0, 0, 200, 200), every, every, ~every, prior=prior)[:2]  # noqa: E731
    (bent, full), (fixed, light) = got(0.0), got(0.03)
    assert np.abs(bent - wall)[50:70, 50:70].mean() > 0.04 and np.abs(fixed - wall)[50:70, 50:70].mean() < 0.005
    assert np.allclose(light[50:70, 50:70] / full[50:70, 50:70], F.AI_WEIGHT * F.PRIOR_WEIGHT, rtol=0.05)
    # Потвърдено от почти всички съседи: измереното остава, каквото и да казва AI.
    many = np.full((200, 200), F.PRIOR_SURE)
    kept = F.completed(dm, 1 / wall, (0, 0, 200, 200), every, every, ~every, sure=many, prior=0.03)[0]
    assert np.array_equal(kept, bent)
    assert np.abs(fixed - depth)[135:145, 135:145].mean() < 0.004 and (light[135:145, 135:145] > 0.9).all()


def turned_body(bite: float = 0.0):
    """Бъчва върху масата (z от 0 до 1, радиус 1 до 1,1), на бучки; с `bite`: и нагризана отстрани."""

    z = np.linspace(0, 1, 150)
    profile = np.r_[[[0, 0]], np.stack([1 + 0.1 * np.sin(np.pi * z), z], 1), [[0, 1]]]
    body = trimesh.creation.revolve(profile, sections=144)
    v = bumpy(body, 0.005).vertices.copy()
    side = (body.vertices[:, 2] > 0.01) & (body.vertices[:, 2] < 0.99)
    angle = np.arctan2(v[:, 1], v[:, 0])
    bitten = side & (np.abs(angle) < 0.15) & (np.abs(v[:, 2] - 0.5) < 0.2)
    v[bitten, :2] *= 1 - bite
    return trimesh.Trimesh(v, body.faces, process=False), side


def test_a_bumpy_bitten_body_of_revolution_gets_its_exact_profile():
    mesh, side = turned_body(bite=0.08)
    shape = F.turned_shape(mesh, 0.0)
    assert shape is not None and shape[0] == "turned" and np.linalg.norm(shape[1]) < 0.01
    out = F.snap_turned(mesh, shape)
    x, y, z = out.vertices[side].T
    assert np.abs(np.hypot(x, y) - (1 + 0.1 * np.sin(np.pi * z))).max() < 0.012  # и нагризаното е запълнено
    assert np.allclose(out.vertices[~side, 2], mesh.vertices[~side, 2], atol=0.01)  # капаците остават


def test_a_round_hat_above_the_table_is_not_a_stand():
    mesh, _ = turned_body()
    assert F.turned_shape(mesh, 0.0) is not None
    assert F.turned_shape(mesh, -1.0) is None  # същото тяло на височина над масата: шапка на фигура


def test_a_box_and_a_ribbed_body_are_not_turned():

    box = trimesh.creation.box(extents=(2.0, 2.0, 1.0))
    for _ in range(5):
        box = box.subdivide()
    box.apply_translation((0, 0, 0.5))
    assert F.turned_shape(box, 0.0) is None
    # Ребра като на тиква (5% от радиуса): никой пояс не е кръгъл.
    mesh, _ = turned_body()
    v = mesh.vertices.copy()
    v[:, :2] *= (1 + 0.05 * np.cos(8 * np.arctan2(v[:, 1], v[:, 0])))[:, None]
    assert F.turned_shape(trimesh.Trimesh(v, mesh.faces, process=False), 0.0) is None


def test_calm_smoothing_flattens_shallow_waves_and_keeps_ridges():

    n = 120
    y, x = np.mgrid[:n, :n].astype(float)
    waves = 0.15 * np.sin(2 * np.pi * x / 12) * np.sin(2 * np.pi * y / 12)  # плитки вълни: наклон до 4,5 градуса
    ridges = 0.577 * np.abs((x % 8) - 4)  # гънки със стени на 30 градуса
    z = np.where(y < n / 2, waves, ridges)
    i = (np.arange(n - 1)[:, None] * n + np.arange(n - 1)[None, :]).ravel()
    faces = np.concatenate([np.stack([i, i + 1, i + n], 1), np.stack([i + 1, i + n + 1, i + n], 1)])
    out = F.calm_smoothed(trimesh.Trimesh(np.stack([x, y, z], -1).reshape(-1, 3), faces, process=False))
    got = out.vertices[:, 2].reshape(n, n)
    # CALM_PASSES е 8 (с 25 вълните падаха под 0,25, но с тях се стапяше и истински детайл: гривата на лъв).
    assert np.ptp(got[15:45, 15:105]) < 0.45 * np.ptp(waves[15:45, 15:105])
    assert np.ptp(got[75:105, 15:105]) > 0.85 * np.ptp(ridges[75:105, 15:105])


def test_dents_go_only_from_a_smooth_object():
    """Плитките вълни по стените на кутия изчезват, ръбовете ѝ остават; същите вълни по предмет, целия на гънки (вълна,
    козина), са негови и не се пипат."""
    box = trimesh.creation.box(extents=(2.0, 1.2, 1.0))
    for _ in range(6):
        box = box.subdivide()
    v = np.asarray(box.vertices)
    side, up = v[:, 1] < -0.6 + 1e-9, v[:, 2] > 0.5 - 1e-9
    wave = 0.003 * np.sin(2 * np.pi * v[:, 0] / 0.12) * np.sin(2 * np.pi * v[:, 2] / 0.12)
    dented = v.copy()
    dented[side, 1] += wave[side]
    out, smooth = F.calm_dents(trimesh.Trimesh(dented, box.faces, process=False))
    inner = side & (np.abs(v[:, 0]) < 0.85) & (np.abs(v[:, 2]) < 0.35)
    assert smooth > F.DENT_SMOOTH[1] and np.std(out.vertices[inner, 1]) < 0.35 * np.std(dented[inner, 1])
    edge = side & up & (np.abs(v[:, 0]) < 0.9)
    assert np.linalg.norm(out.vertices[edge] - v[edge], axis=1).max() < 0.012
    ball = trimesh.creation.icosphere(subdivisions=6, radius=1.0)
    p = np.asarray(ball.vertices)
    woolly = trimesh.Trimesh(p * (1 + 0.02 * np.sin(40 * p[:, :1]) * np.sin(40 * p[:, 1:2])), ball.faces, process=False)
    same, smooth = F.calm_dents(woolly)
    assert same is woolly and smooth < F.DENT_SMOOTH[0]


def test_cells_inside_a_closed_shape():
    ball = trimesh.creation.icosphere(subdivisions=4, radius=1.0)
    ring = trimesh.creation.torus(major_radius=1.0, minor_radius=0.35)
    for shape, true in ((ball, lambda x: np.linalg.norm(x, axis=-1) < 1),
                        (ring, lambda x: np.hypot(np.hypot(x[..., 0], x[..., 1]) - 1, x[..., 2]) < 0.35)):  # fmt: skip
        lo, step, n = np.full(3, -1.5), 0.04, (76, 76, 76)
        got = F.enclosed(shape, lo, n, step)
        want = true(np.stack(np.meshgrid(*[np.arange(76)] * 3, indexing="ij"), -1) * step + lo)
        assert (got != want).mean() < 0.004  # само по повърхността: многоъгълникът е вписан в окръжността
        assert abs(got.sum() * step**3 / shape.volume - 1) < 0.01


def test_a_hole_in_the_shape_does_not_leak():
    ball = trimesh.creation.icosphere(subdivisions=4, radius=1.0)
    whole = F.enclosed(ball, np.full(3, -1.5), (76, 76, 76), 0.04)
    ball.update_faces(np.arange(len(ball.faces)) != np.argmax(ball.triangles_center[:, 2]))
    torn = F.enclosed(ball, np.full(3, -1.5), (76, 76, 76), 0.04)
    assert (torn != whole).sum() < 20


def test_near_is_the_exact_distance():
    mask = np.random.default_rng(0).random((40, 30, 50)) < 0.0008
    true = ndimage.distance_transform_edt(~mask)
    got = F.near(mask, 9)
    assert np.allclose(got[true <= 9], true[true <= 9], atol=1e-5) and (got[true > 9] > 9).all()


def test_distance_to_the_outline_shape():
    box = trimesh.creation.box((1.0, 0.6, 0.4))
    step, lo = 0.02, np.array([-0.7, -0.5, -0.4])
    d = F.hull_distance(box, lo, (71, 51, 41), step, 9)
    assert d[35, 25, 20] == pytest.approx(-9 * step, abs=step)  # на 0,2 навътре, но се мери само до 9 клетки
    assert d[35, 25, 34] == pytest.approx(0.08, abs=0.6 * step) and d[35, 25, 27] == pytest.approx(-0.06, abs=0.6 * step)


def test_a_depth_map_is_read_without_keeping_the_file(tmp_path):
    w, h, name = 6, 4, b"img_0007.jpg"
    depth, conf = np.random.default_rng(1).random((2, h, w)).astype(np.float32)
    K, R, C = np.arange(9.0), np.eye(3).ravel(), np.array([1.0, 2.0, 3.0])
    body = struct.pack(F.HEADER, struct.unpack("<H", b"DR")[0], F.HAS_NORMAL | F.HAS_CONF | F.HAS_VIEWS, 0, 12, 8, w, h, 0.1, 9.0)
    body += struct.pack("<H", len(name)) + name + struct.pack("<3I", 2, 5, 6) + K.tobytes() + R.tobytes() + C.tobytes()
    body += depth.tobytes() + np.zeros((h, w, 3), np.float32).tobytes() + conf.tobytes() + bytes(4 * w * h)
    path = tmp_path / "depth0007.dmap"
    path.write_bytes(body)
    dm = F.read_dmap(path)
    assert dm.image == "img_0007.jpg" and dm.image_size == (12, 8)
    assert np.array_equal(dm.depth, depth) and np.array_equal(dm.conf, conf)
    assert np.array_equal(dm.K.ravel(), K) and np.array_equal(dm.R.ravel(), R) and np.array_equal(dm.C, C)
    for a in (dm.depth, dm.conf, dm.K, dm.R, dm.C):  # всеки държи само своето, а не целия файл
        base = a if a.base is None else a.base
        assert base.nbytes == a.nbytes
    path.write_bytes(body + b"x")
    with pytest.raises(ValueError):
        F.read_dmap(path)


@pytest.mark.parametrize("broken, voxels", [(0, [1.0]), (1, [1.0, P.COARSER]), (2, [1.0, P.COARSER])])
def test_when_the_fusion_runs_out_of_memory_it_is_done_again_on_a_coarser_grid(tmp_path, broken, voxels):
    """Без сливането остава само гладката форма от очертанията (кутия с панти излизаше като бала), затова има втори опит
    с под половината от паметта."""
    work = tmp_path / "work"
    work.mkdir()
    np.savez(work / P.CROPS, x=1)
    ball = trimesh.creation.icosphere(subdivisions=4)
    cloud = M.Cloud(ball.vertices.copy(), ball.vertex_normals.copy(), np.ones((len(ball.vertices), 4)), np.eye(3), None)
    views = M.Views(np.zeros((4, 3, 3)), np.zeros((4, 3)), np.zeros((4, 4)), list("abcd"))
    tried = []

    def sh(name, argv):
        with np.load(argv[3]) as z:
            tried.append((float(z["voxel"]) / 0.0025, float(z["most"]) / F.MAX_VOXELS))
        if len(tried) <= broken:
            raise P.Failed("exit code 1")
        ball.export(argv[5])
        Path(argv[5]).with_suffix(".json").write_text(json.dumps({"frames": 4, "total": 4, "shapes": []}))

    mesh = P.fused_surface(work, tmp_path, views, cloud, ball, sh, voxel=0.0025)
    assert (mesh is None) == (broken == 2)
    assert [a for a, _ in tried] == pytest.approx(voxels)
    assert [b for _, b in tried] == pytest.approx([v**-3 for v in voxels])
    assert M.finishing(ball) == M.LIGHT  # само слетият не се заглажда втори път, и след копиране
    assert mesh is None or M.finishing(mesh.copy()) == 0


def test_only_the_largest_piece_of_the_surface_stays():
    ball, crumb = trimesh.creation.icosphere(subdivisions=3), trimesh.creation.box()
    crumb.apply_translation([5, 0, 0])
    both = trimesh.util.concatenate([crumb, ball, crumb.copy().apply_translation([0, 5, 0])])
    verts, faces = F.largest_piece(np.asarray(both.vertices), np.asarray(both.faces))
    assert len(verts) == len(ball.vertices) and len(faces) == len(ball.faces)
    left = trimesh.Trimesh(verts, faces, process=False)
    assert left.is_watertight and abs(left.volume - ball.volume) < 1e-9
    assert F.signed_volume(verts, faces) == pytest.approx(ball.volume)
    assert F.signed_volume(verts, faces[:, ::-1]) == pytest.approx(-ball.volume)


def test_a_thin_deep_crack_is_filled_but_a_groove_and_a_gap_stay():
    """Кутия с пукнатина (2 клетки широка, 12 дълбока), плитък жлеб (4 широк, 2 дълбок) и процеп (10 широк)."""
    solid = np.zeros((60, 40, 40), bool)
    solid[5:55, 5:35, 5:35] = True
    solid[14:16, 5:35, 23:] = False
    solid[24:28, 5:35, 33:] = False
    solid[38:48, 5:35, 20:] = False
    vol = np.where(solid, -1.0, 1.0).astype(np.float32)
    assert F.fill_cracks(vol, F.CRACK_NARROW, F.CRACK_DEEP, 12) > 0
    got = vol < 0
    assert got[14:16, 8:32, 23:33].all()
    assert not got[24:28, 8:32, 34].any() and not got[40:46, 8:32, 24:].any()
    assert (got | ~solid).all()  # нищо не е изрязано
    outside = np.ones_like(solid)
    outside[5:55, 5:35, 5:35] = False
    assert not got[outside].any()


def test_a_shape_without_cracks_is_left_as_it_is():
    g = np.stack(np.meshgrid(*[np.arange(48) - 23.5] * 3, indexing="ij"))
    vol = np.clip((np.linalg.norm(g, axis=0) - 15) / 12, -1, 1).astype(np.float32)
    was = vol.copy()
    assert F.fill_cracks(vol, F.CRACK_NARROW, F.CRACK_DEEP, 12) == 0 and np.array_equal(vol, was)


CELL = 0.01


def voted(seen: list[tuple[float, float]], trunc: int, back: int) -> np.ndarray:
    """Клетките по права през стената z = 2 след гласовете на кадри (ъгъл на камерата, на коя клетка зад z = 2 вижда
    стената): True вътре в предмета. Правата тръгва 25 клетки пред стената и стига 25 зад нея."""
    frames = []
    for angle, behind in seen:
        R, C, K = arc_camera(angle)
        d = wall_depth(R, C, K, 2 + behind * CELL)
        cam = (R.astype(np.float32), C.astype(np.float32), K)
        frames.append((cam, (0, 0, 100, 100), d, np.ones_like(d), np.zeros_like(d), np.ones(d.shape, bool)))
    line = np.zeros((51, 3), np.float32)
    line[:, 2] = 2 + CELL * (np.arange(51) - 25 + 0.25)
    tsdf, weight = np.ones(51, np.float32), np.full(51, 1e-3, np.float32)
    empty = F.seen_empty_from(frames, line) if back < trunc else None
    F.vote_block(frames, line, np.arange(51), tsdf, weight, None, trunc * CELL, None, back * CELL, empty)
    return tsdf < 0


def surfaces(inside: np.ndarray) -> int:
    """Колко пъти правата влиза в предмета."""
    return int((np.diff(inside.astype(int)) > 0).sum())


def test_frames_of_one_side_that_disagree_make_one_surface_not_two():
    seen = [(a, 8 * (k % 2)) for k, a in enumerate(range(-20, 21, 5))]  # половината виждат стената 8 клетки по-назад
    assert surfaces(voted(seen, 6, 6)) == 2  # тясната ивица: люспа, празно и пак повърхност
    one = voted(seen, 12, F.BEHIND)
    assert surfaces(one) == 1
    assert 25 <= np.flatnonzero(one)[0] <= 33  # между двете


def test_a_plate_seen_from_both_sides_stays_thin():
    seen = [(a, 0) for a in range(-20, 21, 10)] + [(a, 4) for a in range(160, 201, 10)]  # дебела 4 клетки
    narrow = voted(seen, 6, 6)
    assert voted(seen, 12, 12).sum() > narrow.sum() + 8  # всеки кадър гласува дълбоко: плочката надебелява
    assert np.array_equal(voted(seen, 12, F.BEHIND), narrow)  # от коя страна е празно я пази, както с тясната ивица
    thin = np.flatnonzero(voted(seen, 12, 2))
    assert 3 <= len(thin) <= 5 and 24 <= thin[0] and thin[-1] <= 30


def test_the_side_from_which_a_place_is_empty():
    seen = [(a, 0) for a in range(-20, 21, 10)]
    frames = []
    for angle, _ in seen:
        R, C, K = arc_camera(angle)
        d = wall_depth(R, C, K)
        frames.append(((R, C, K), (0, 0, 100, 100), d, np.ones_like(d), np.zeros_like(d)))
    way = F.seen_empty_from(frames, np.array([[0, 0, 1.9], [0, 0, 2.1]], np.float32))
    assert way[0] @ [0, 0, -1] > 0.99  # пред стената: към камерите
    assert not way[1].any()  # зад нея никой не вижда
