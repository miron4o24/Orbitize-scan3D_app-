"""Модел от една снимка (app/photo3d.py) с подправено демо на TRELLIS и подправен TripoSR: безплатната видеокарта,
преминаването към TripoSR, отказът и превръщането в модел за печат с текстура. Без истински заявки (квотата е малка)."""

import io
from pathlib import Path

import numpy as np
import pytest
import trimesh
from PIL import Image

from app import photo3d as PH
from app import texture as TX


def textured_glb() -> bytes:
    """Цилиндър (y нагоре, като GLB от TRELLIS) с текстура: горната половина червена, долната синя."""
    mesh = trimesh.creation.cylinder(radius=0.4, height=1.0, sections=48)
    mesh.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))  # оста по y
    uv = np.c_[(np.arctan2(mesh.vertices[:, 2], mesh.vertices[:, 0]) / (2 * np.pi)) % 1, mesh.vertices[:, 1] + 0.5]
    img = Image.new("RGB", (256, 256), (0, 0, 255))
    img.paste((255, 0, 0), (0, 0, 256, 128))  # горе на изображението = v близо до 1
    mesh.visual = trimesh.visual.TextureVisuals(uv=uv, material=trimesh.visual.material.PBRMaterial(baseColorTexture=img))
    return trimesh.Scene(mesh).export(file_type="glb")


class FakeJob:
    def __init__(self, result=None, error=None, polls=2):
        self._result, self._error, self.polls, self.cancelled = result, error, polls, False

    def done(self):
        self.polls -= 1
        return self.polls < 0

    def cancel(self):
        self.cancelled = True

    def result(self):
        if self._error:
            raise self._error
        return self._result


class FakeTrellis:
    """Демото на Hugging Face: изрязване (връща същия файл), после изграждане с GLB като третия изход."""

    def __init__(self, tmp, error=None, polls=2):
        glb = tmp / "sample.glb"
        glb.write_bytes(textured_glb())
        self.job = FakeJob(({"video": "v.mp4"}, str(glb), str(glb)), error, polls)
        self.calls = []

    def predict(self, *args, api_name):
        self.calls.append(api_name)
        if api_name == "/preprocess_image":
            self.sent = Image.open(args[0]["path"]).copy()  # handle_file(...) -> {"path": ...}
            return args[0]["path"]
        return None

    def submit(self, **kw):
        self.calls.append(kw["api_name"])
        assert kw["mesh_simplify"] == PH.SIMPLIFY and Path(kw["image"]["path"]).exists()
        return self.job


def fake_triposr(name, cmd):
    """single3d като отделен процес: цилиндър с цветове по върховете, z нагоре (както го дава TripoSR)."""
    assert name == "ai modelling" and Path(cmd[2]).joinpath("photo.jpg").exists()
    with np.load(cmd[3]) as z:
        assert z["photo.jpg"].any()
    m = trimesh.creation.cylinder(radius=0.3, height=0.5, sections=32)
    m.visual.vertex_colors = np.tile([10, 200, 10, 255], (len(m.vertices), 1))
    m.export(cmd[4])


@pytest.fixture()
def job(tmp_path, monkeypatch):
    monkeypatch.setattr(PH, "POLL_S", 0)
    mask = np.zeros((480, 640), bool)
    mask[100:400, 200:450] = True
    monkeypatch.setattr(PH, "cutout", lambda photo: (Image.new("RGB", (640, 480), "gray"), mask, "test"))
    (tmp_path / "photos").mkdir()
    Image.new("RGB", (640, 480), "gray").save(tmp_path / "photos" / "photo.jpg")
    return tmp_path


def test_photo_becomes_a_printable_textured_model(job):
    trellis, steps = FakeTrellis(job), []
    report = PH.run(job, True, steps.append, steps.append, fake_triposr, client=trellis)
    assert report["ai"] == "photo" and report["photo_by"] == "trellis" and report["watertight"]
    assert trellis.calls == ["/start_session", "/preprocess_image", PH.ENDPOINT]
    sent = trellis.sent
    assert sent.mode == "RGBA" and sent.getpixel((0, 0))[3] == 0  # прозрачен фон, както го иска TRELLIS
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
    rows = ((1 - p["uv"][top, 1]) * (img.shape[0] - 1)).astype(int)
    assert (img[rows, 10, 0] > 150).mean() > 0.9
    assert "finding the object" in steps and "ai modelling" in steps


@pytest.mark.parametrize("error", ["quota", "offline"])
def test_without_the_free_gpu_triposr_makes_it(job, error):
    if error == "quota":
        client = FakeTrellis(job, error=RuntimeError("You have exceeded your ZeroGPU quota (120s requested vs. 10s left)."))
    else:
        client = FakeTrellis(job)
        client.predict = lambda *a, **k: (_ for _ in ()).throw(ConnectionError("no network"))
    report = PH.run(job, False, lambda s: None, lambda s: None, fake_triposr, client=client)
    assert report["photo_by"] == "triposr" and report["watertight"]
    assert not TX.load(job)  # цветове по върховете, без текстура
    model = trimesh.load(job / "model.ply", force="mesh")
    assert model.visual.vertex_colors[:, 1].mean() > 150
    assert "TripoSR on the server" in (job / "log.txt").read_text()


def test_cancelling_cancels_the_free_gpu_job(job):
    class Cancelled(Exception):
        pass

    def step(name):
        if name == "ai modelling":
            raise Cancelled()

    trellis = FakeTrellis(job, polls=5)
    with pytest.raises(Cancelled):
        PH.run(job, True, lambda s: None, step, fake_triposr, client=trellis)
    assert trellis.job.cancelled


def test_the_token_is_optional(monkeypatch, tmp_path):
    monkeypatch.delenv(PH.KEY_NAME, raising=False)
    monkeypatch.setattr(PH, "ENV_FILE", tmp_path / "none.env")
    assert PH.key() == ""
    (tmp_path / "k.env").write_text('OTHER=1\nHF_TOKEN="hf_abc"\n')
    monkeypatch.setattr(PH, "ENV_FILE", tmp_path / "k.env")
    assert PH.key() == "hf_abc"


def test_framed_cutout_is_centered_on_transparent():
    im = Image.new("RGB", (400, 300), (0, 128, 0))
    mask = np.zeros((300, 400), bool)
    mask[100:200, 50:150] = True
    out = PH.framed(im, mask)
    a = np.asarray(out)
    assert out.size[0] == out.size[1] and out.mode == "RGBA"
    assert a[0, 0, 3] == 0 and (a[a.shape[0] // 2, a.shape[1] // 2] == [0, 128, 0, 255]).all()
