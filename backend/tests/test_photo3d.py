"""Модел от една снимка (app/photo3d.py) с подправен fal.ai: заявката, опашката, изтеглянето и превръщането в модел
за печат с текстура. Без истински заявки (всяка струва пари)."""

import io
import json

import numpy as np
import pytest
import trimesh
from PIL import Image

from app import photo3d as PH
from app import texture as TX


def textured_glb() -> bytes:
    """Цилиндър (y нагоре, като GLB от Hunyuan) с текстура: горната половина червена, долната синя."""
    mesh = trimesh.creation.cylinder(radius=0.4, height=1.0, sections=48)
    mesh.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))  # оста по y
    uv = np.c_[(np.arctan2(mesh.vertices[:, 2], mesh.vertices[:, 0]) / (2 * np.pi)) % 1, mesh.vertices[:, 1] + 0.5]
    img = Image.new("RGB", (256, 256), (0, 0, 255))
    img.paste((255, 0, 0), (0, 0, 256, 128))  # горе на изображението = v близо до 1
    mesh.visual = trimesh.visual.TextureVisuals(uv=uv, material=trimesh.visual.material.PBRMaterial(baseColorTexture=img))
    return trimesh.Scene(mesh).export(file_type="glb")


class Reply:
    def __init__(self, code=200, data=None, content=b""):
        self.status_code, self._data, self.content = code, data, content
        self.text = json.dumps(data) if data is not None else ""

    def json(self):
        return self._data


class FakeFal:
    """Опашката на fal.ai: заявка, два пъти "в опашката", после готово и файлът."""

    def __init__(self, submit=None, result=None):
        self.submit = submit or Reply(200, {"request_id": "r1", "status_url": "https://q/status", "response_url": "https://q/result"})
        self.result = result or Reply(200, {"model_glb": {"url": "https://cdn/model.glb"}, "seed": 7})
        self.polls, self.sent = 0, None

    def post(self, url, headers, json, timeout):
        assert url.endswith(PH.ENDPOINT) and headers["Authorization"] == "Key test-key"
        assert json["input_image_url"].startswith("data:image/jpeg;base64,") and json["generate_type"] == "Normal"
        self.sent = json
        return self.submit

    def get(self, url, headers=None, timeout=None):
        if url == "https://q/status":
            self.polls += 1
            return Reply(200, {"status": "COMPLETED" if self.polls >= 3 else "IN_QUEUE"})
        if url == "https://q/result":
            return self.result
        assert url == "https://cdn/model.glb"
        return Reply(200, content=textured_glb())


@pytest.fixture()
def job(tmp_path, monkeypatch):
    monkeypatch.setenv(PH.KEY_NAME, "test-key")
    monkeypatch.setattr(PH, "POLL_S", 0)
    monkeypatch.setattr(PH, "cutout", lambda photo: (Image.new("RGB", (512, 512), "white"), "test"))
    (tmp_path / "photos").mkdir()
    Image.new("RGB", (640, 480), "gray").save(tmp_path / "photos" / "photo.jpg")
    return tmp_path


def test_photo_becomes_a_printable_textured_model(job):
    fal, steps = FakeFal(), []
    report = PH.run(job, True, lambda s: steps.append(s), lambda s: steps.append(s), http=fal)
    assert report["ai"] == "photo" and report["watertight"] and fal.polls == 3
    model = trimesh.load(job / "model.ply", force="mesh")
    assert model.is_watertight and max(model.extents) == pytest.approx(100, abs=0.01)
    assert model.extents[2] == pytest.approx(100, abs=1.5)  # y нагоре в GLB -> z нагоре (височина 1.0 > диаметър 0.8)
    assert model.bounds[0][2] == pytest.approx(0, abs=1e-6)
    parts = TX.load(job)
    assert parts and len(parts) == 1
    p = parts[0]
    assert np.abs(p["vertices"].max(0) - model.bounds[1]).max() < 3  # текстурата е върху модела
    # Горната част е червена: v на върховете отгоре сочи в червената половина на изображението.
    img = np.asarray(Image.open(io.BytesIO(p["jpeg"])).convert("RGB"))
    top = p["vertices"][:, 2] > 80
    v = p["uv"][top, 1]
    rows = ((1 - v) * (img.shape[0] - 1)).astype(int)
    assert (img[rows, 10, 0] > 150).mean() > 0.9
    assert "finding the object" in steps and "ai modelling" in steps


def test_out_of_credit_and_failed_requests(job):
    with pytest.raises(PH.PhotoError, match="Кредитът"):
        PH.run(job, True, lambda s: None, lambda s: None, http=FakeFal(submit=Reply(402, {"detail": "no balance"})))
    with pytest.raises(PH.PhotoError, match="не можа"):
        PH.run(job, True, lambda s: None, lambda s: None, http=FakeFal(result=Reply(422, {"detail": "bad image"})))


def test_without_a_key_it_is_off(monkeypatch, tmp_path):
    monkeypatch.delenv(PH.KEY_NAME, raising=False)
    monkeypatch.setattr(PH, "ENV_FILE", tmp_path / "none.env")
    assert not PH.ready()
    (tmp_path / "k.env").write_text('OTHER=1\nFAL_KEY="abc:def"\n')
    monkeypatch.setattr(PH, "ENV_FILE", tmp_path / "k.env")
    assert PH.key() == "abc:def"


def test_framed_cutout_is_centered_on_white():
    im = Image.new("RGB", (400, 300), (0, 128, 0))
    mask = np.zeros((300, 400), bool)
    mask[100:200, 50:150] = True
    out = PH.framed(im, mask)
    a = np.asarray(out)
    assert out.size[0] == out.size[1]
    assert (a[0, 0] > 240).all() and (a[a.shape[0] // 2, a.shape[1] // 2] == [0, 128, 0]).all()
