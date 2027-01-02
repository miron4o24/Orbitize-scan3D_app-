"""Файлът за AR (app/ar.py): по изискванията на Scene Viewer (метри, без цветове на върховете, текстури до 2048)."""

import io
import json
import struct

import numpy as np
import trimesh
from PIL import Image

from app import ar as AR


def gltf(data: bytes) -> tuple[dict, bytes]:
    n = struct.unpack("<I", data[12:16])[0]
    doc = json.loads(data[20 : 20 + n])
    return doc, data[20 + n + 8 :]


def image_of(doc: dict, binary: bytes, k: int = 0) -> Image.Image:
    v = doc["bufferViews"][doc["images"][k]["bufferView"]]
    return Image.open(io.BytesIO(binary[v["byteOffset"] : v["byteOffset"] + v["byteLength"]])).convert("RGB")


def colored_box(tmp_path, cad=False):
    """Кутия 100 x 50 x 20 (най-дълга страна 100, като всеки модел), отдолу червена, отгоре синя."""
    mesh = trimesh.creation.box([100, 50, 20])
    mesh.apply_translation([0, 0, 10])
    top = mesh.vertices[:, 2] > 10
    colors = np.where(top[:, None], [0, 0, 255, 255], [255, 0, 0, 255]).astype(np.uint8)
    mesh = trimesh.Trimesh(mesh.vertices, mesh.faces, vertex_colors=colors, process=False)
    mesh.export(tmp_path / "model.ply")
    if cad:
        (tmp_path / "cad" / "out").mkdir(parents=True)
        (tmp_path / "cad" / "out" / "display.ply").write_bytes(b"")
    return mesh


def test_colors_become_a_texture(tmp_path):
    colored_box(tmp_path)
    doc, binary = gltf(AR.make(tmp_path, 250))
    prim = doc["meshes"][0]["primitives"][0]
    assert "COLOR_0" not in prim["attributes"] and "TEXCOORD_0" in prim["attributes"]
    assert doc["extensionsUsed"] == ["KHR_materials_unlit"]
    pos = doc["accessors"][prim["attributes"]["POSITION"]]
    size = np.subtract(pos["max"], pos["min"])
    assert abs(size.max() - 0.25) < 1e-6 and abs(size[1] - 0.05) < 1e-6  # метри, y нагоре (височина 20 мм -> 5 см)
    assert abs(pos["min"][1]) < 1e-9  # на пода
    im = image_of(doc, binary)
    assert max(im.size) <= AR.TEXTURE
    px = np.asarray(im, float)
    reds = ((px[..., 0] > 200) & (px[..., 2] < 60)).sum()
    blues = ((px[..., 2] > 200) & (px[..., 0] < 60)).sum()
    assert reds > 0 and blues > 0


def test_each_triangle_gets_its_own_colors():
    mesh = trimesh.Trimesh([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], [[0, 1, 2], [1, 3, 2]],
                           vertex_colors=[[255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255], [255, 255, 255, 255]],
                           process=False)  # fmt: skip
    part = AR.baked(mesh)
    im = np.asarray(Image.open(io.BytesIO(part["jpeg"])).convert("RGB"), float)
    w, h = part["size"]
    for corner, want in zip(part["uv"][:3], ([255, 0, 0], [0, 255, 0], [0, 0, 255])):
        x, y = int(corner[0] * w), int((1 - corner[1]) * h)  # центърът на ъгловия тексел
        assert np.abs(im[y, x] - want).max() < 40
    assert len(part["vertices"]) == 6 and part["faces"].tolist() == [[0, 1, 2], [3, 4, 5]]


def test_cad_part_keeps_light_and_sharp_edges(tmp_path):
    box = colored_box(tmp_path, cad=True)
    doc, _ = gltf(AR.make(tmp_path, 80))
    assert "extensionsUsed" not in doc  # осветен: сив детайл без светлина е плосък силует
    prim = doc["meshes"][0]["primitives"][0]
    assert doc["accessors"][prim["attributes"]["POSITION"]]["count"] == 3 * len(box.faces)


def test_heavy_cad_part_fits_scene_viewer(tmp_path):
    """Детайл от инженерния режим с много триъгълници (истински беше 139 хил. и 15 MB) става до FACES и под 10 MB, с
    точния размер, острите ръбове и обема си."""
    part = trimesh.creation.annulus(r_min=20, r_max=50, height=20, sections=64).subdivide_to_size(0.9, max_iter=12)
    part.apply_translation([0, 0, 10])
    assert len(part.faces) > 1.5 * AR.FACES
    shown = trimesh.graph.smooth_shade(part, angle=np.radians(30), facet_minarea=None)
    grey = np.tile(np.uint8([204, 204, 204, 255]), (len(shown.vertices), 1))
    trimesh.Trimesh(shown.vertices, shown.faces, vertex_colors=grey, process=False).export(tmp_path / "model.ply")
    (tmp_path / "cad" / "out").mkdir(parents=True)
    (tmp_path / "cad" / "out" / "display.ply").write_bytes(b"")
    data = AR.make(tmp_path, 100)
    assert len(data) < 10e6
    doc, binary = gltf(data)
    prim = doc["meshes"][0]["primitives"][0]
    assert doc["accessors"][prim["indices"]]["count"] <= 3 * AR.FACES

    def read(name):
        acc = doc["accessors"][prim["attributes"][name]]
        start = doc["bufferViews"][acc["bufferView"]]["byteOffset"]
        return np.frombuffer(binary, np.float32, 3 * acc["count"], start).reshape(-1, 3)

    pos, normal = read("POSITION"), read("NORMAL")
    assert np.allclose(np.ptp(pos, axis=0), [0.1, 0.02, 0.1], atol=2e-4)
    solid = trimesh.Trimesh(pos, np.arange(len(pos)).reshape(-1, 3))
    assert abs(solid.volume / (part.volume * 1e-9) - 1) < 0.005
    top = pos[:, 1] > 0.0199
    up = np.abs(normal[top][:, 1])
    assert ((up > 0.95) | (up < 0.3)).mean() > 0.99  # ръбът между горната страна и стената остава остър


def test_cached_file_follows_the_size(tmp_path):
    colored_box(tmp_path)
    a = AR.cached(tmp_path, 1000)
    assert a.exists() and AR.cached(tmp_path, 1000) == a
    b = AR.cached(tmp_path, 1205)
    assert b.exists() and not a.exists()  # пази се един размер


def test_page_gets_the_same_model_with_light(tmp_path):
    """Осветеният файл за страницата и iPhone: само без KHR_materials_unlit, формата и текстурата са същите."""
    colored_box(tmp_path)
    glb = AR.make(tmp_path, 250)
    light = AR.lit(glb)
    (doc, binary), (before, binary_before) = gltf(light), gltf(glb)
    assert "extensionsUsed" not in doc and all("extensions" not in m for m in doc["materials"])
    assert binary == binary_before and doc["accessors"] == before["accessors"]
    assert struct.unpack("<I", light[8:12])[0] == len(light)
    assert AR.lit(light) == light  # детайл от инженерния режим вече е осветен


def test_sizes_on_the_page():
    assert AR.size_mm([100, 50, 20], 250) == [250, 125, 50]
    assert AR.size_mm(None, 120) == [120]
