"""Снимката върху модела от една снимка (app/projection.py): гледната точка от силуета, само видяната страна и
изравняването на цветовете."""

import numpy as np
import pytest
import trimesh
from PIL import Image

from app import photo3d as PH
from app import projection as PR


def bottle() -> trimesh.Trimesh:
    """Шише с дръжка отстрани (без нея всяко завъртане около оста би дало същия силует)."""
    body = trimesh.creation.cylinder(radius=30, height=120, sections=64)
    body.apply_translation([0, 0, 60])
    neck = trimesh.creation.cylinder(radius=12, height=40, sections=32)
    neck.apply_translation([0, 0, 140])
    handle = trimesh.creation.box([15, 30, 60])
    handle.apply_translation([37, 0, 70])
    return trimesh.util.concatenate([body, neck, handle])


TRUE = PR.View(PR.turn(8, 20), 4.0, np.array([300.0, 660.0]))
SIZE = (600, 760)


def photo_of(mesh: trimesh.Trimesh, view: PR.View, size=SIZE) -> np.ndarray:
    """Маската на модела от view (като изрязания предмет на снимката)."""
    px, d = view.pixels(np.asarray(mesh.vertices))
    _, owner, _ = PR.zbuffer(px, d, np.asarray(mesh.faces), *size)
    return owner >= 0


CLOSE = PR.View(PR.turn(8, 20), 4.0, np.array([300.0, 400.0]), persp=0.45 / 160, mid=0.0)  # телефонът е близо


@pytest.mark.parametrize("true", [TRUE, CLOSE])
def test_the_view_is_found_from_the_outline(true):
    mesh = bottle()
    if true is CLOSE:
        mesh.apply_translation([0, 0, -80])
    found = PR.fit(np.asarray(mesh.vertices), np.asarray(mesh.faces), photo_of(mesh, true))
    assert found.iou > 0.95
    assert found.pitch == pytest.approx(20, abs=8) and found.yaw == pytest.approx(8, abs=5)
    # Важно е къде пада всяка видима точка на снимката (височина и перспектива отчасти се заместват).
    front = np.asarray(mesh.vertices)[mesh.vertex_normals @ true.toward() > 0.2]
    px, _ = found.pixels(front)
    want, _ = true.pixels(front)
    assert np.median(np.linalg.norm(px - want, axis=1)) < 8  # пиксели при предмет от около 600


def test_the_photo_goes_only_on_the_side_the_camera_saw():
    mesh = trimesh.creation.cylinder(radius=30, height=100, sections=96)
    mesh.visual.vertex_colors = np.tile([40, 40, 200, 255], (len(mesh.vertices), 1))
    mask = photo_of(mesh, TRUE)
    picture = np.zeros((*mask.shape, 3), np.uint8)
    picture[mask] = (220, 30, 30)
    photo = PR.Photo(Image.fromarray(picture), mask, TRUE, np.asarray(mesh.vertices), np.asarray(mesh.faces))
    verts, faces, normals, uv, img = PR.atlas(mesh)
    on, points, n, _, _ = PR.surface(verts, faces, normals, uv, img.size)
    w, colors = photo.weights(points, n)
    facing = n @ TRUE.toward()
    side = np.abs(n[:, 2]) < 0.5  # по стената, не по капаците
    assert (w[side & (facing > 0.8)] > 0.95).mean() > 0.95
    assert (colors[side & (facing > 0.8)][:, 0] > 180).mean() > 0.95
    # Гърбът не е видян (нормалите са без знак: отпада от дълбочината); само заоблените ръбове на капака до силуета
    # взимат малко.
    assert (w[facing < -0.1] > 0).mean() < 0.02 and w[facing < -0.1].max() < 0.2
    _, share = PR.paint_texture(photo, verts, faces, normals, uv, img)
    assert 0.2 < share < 0.5


def test_the_ai_colours_are_matched_to_the_photo():
    """Гърбът, невидян от снимката, взима поправката на цветовете от видяната страна: без шев между тях."""
    mesh = trimesh.creation.cylinder(radius=30, height=100, sections=96).subdivide().subdivide()
    mask = photo_of(mesh, TRUE)
    picture = np.zeros((*mask.shape, 3), np.uint8)
    picture[mask] = (200, 160, 120)
    photo = PR.Photo(Image.fromarray(picture), mask, TRUE, np.asarray(mesh.vertices), np.asarray(mesh.faces))
    ai = np.tile([100.0, 80.0, 60.0], (len(mesh.vertices), 1))  # ИИ: същият цвят, двойно по-тъмен
    colors, w = photo.blend(np.asarray(mesh.vertices), mesh.vertex_normals, ai)
    back = colors[w == 0]
    assert len(back) and np.abs(back.astype(int) - [200, 160, 120]).max() <= 2


def test_a_model_unlike_the_photo_is_left_alone():
    mesh = trimesh.creation.cylinder(radius=10, height=100, sections=32)  # тясна колона
    mesh.visual.vertex_colors = np.tile([10, 200, 10, 255], (len(mesh.vertices), 1))
    mask = np.zeros((400, 400), bool)
    yy, xx = np.mgrid[:400, :400]
    mask[(yy - 200) ** 2 + (xx - 200) ** 2 < 150**2] = True  # кръгла топка на снимката
    raw, img, note = PH.on_photo(mesh, None, None, Image.new("RGB", (400, 400)), mask)
    assert raw is None and img is None and "not painted" in note
    assert (mesh.visual.vertex_colors[:, 1] == 200).all()
