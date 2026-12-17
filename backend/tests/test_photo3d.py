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
    """Демата на Hugging Face: изрязване (връща същия файл), после TRELLIS.2 (генериране, после GLB) или TRELLIS (GLB
    като третия изход). fail: заявките, на които квотата е свършила; error: за всички."""

    def __init__(self, tmp, error=None, polls=2, fail=()):
        glb = tmp / "sample.glb"
        glb.write_bytes(textured_glb())
        self.glb, self.error, self.polls, self.fail = str(glb), error, polls, set(fail)
        self.calls, self.jobs = [], []

    def predict(self, *args, api_name):
        self.calls.append(api_name)
        if api_name == "/preprocess_image":
            self.sent = Image.open(args[0]["path"]).copy()  # handle_file(...) -> {"path": ...}
            return args[0]["path"]
        return None

    def submit(self, **kw):
        name = kw["api_name"]
        self.calls.append(name)
        error = self.error or (RuntimeError("You have exceeded your ZeroGPU quota (180s requested vs. 10s left).")
                               if name in self.fail else None)  # fmt: skip
        if name == "/image_to_3d":
            assert kw["resolution"] == PH.RESOLUTION and Path(kw["image"]["path"]).exists()
            out = (None, "<html>")
        elif name == "/extract_glb":
            assert kw["decimation_target"] == PH.DECIMATE
            out = (self.glb, self.glb)
        else:
            assert name == PH.ENDPOINT and kw["mesh_simplify"] == PH.SIMPLIFY and Path(kw["image"]["path"]).exists()
            out = ({"video": "v.mp4"}, "v.mp4", self.glb, self.glb)
        self.jobs.append(FakeJob(out, error, self.polls))
        return self.jobs[-1]


V2 = ["/start_session", "/preprocess_image", "/image_to_3d", "/extract_glb"]
V1 = ["/start_session", "/preprocess_image", PH.ENDPOINT]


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
    assert report["ai"] == "photo" and report["photo_by"] == "trellis2" and report["watertight"]
    assert trellis.calls == V2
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
    assert TX.load(job)  # текстура и за TripoSR: снимката отпред, цветовете на върховете отзад
    log = (job / "log.txt").read_text()
    assert "TripoSR on the server" in log and "photo painted on" in log


@pytest.mark.parametrize("fail", ["/image_to_3d", "/extract_glb"])
def test_without_trellis2_quota_trellis_makes_it(job, fail):
    trellis = FakeTrellis(job, fail=[fail])
    report = PH.run(job, True, lambda s: None, lambda s: None, fake_triposr, client=trellis)
    assert report["photo_by"] == "trellis" and report["watertight"] and TX.load(job)
    v2 = V2[: V2.index(fail) + 1]
    assert trellis.calls == v2 * len(PH.TRELLIS2_SPACES) + V1
    log = (job / "log.txt").read_text()
    assert all(f"{s} not available" in log for s in PH.TRELLIS2_SPACES) and "ZeroGPU quota" in log


def test_cancelling_cancels_the_free_gpu_job(job):
    class Cancelled(Exception):
        pass

    def step(name):
        if name == "ai modelling":
            raise Cancelled()

    trellis = FakeTrellis(job, polls=5)
    with pytest.raises(Cancelled):
        PH.run(job, True, lambda s: None, step, fake_triposr, client=trellis)
    assert trellis.calls == V2[:3] and trellis.jobs[0].cancelled  # не продължава с другите демота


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


R = trimesh.transformations.rotation_matrix


def turned(m: trimesh.Trimesh, deg: float, axis=(0, 1, 0)) -> trimesh.Trimesh:
    m = m.copy()
    m.apply_transform(R(np.radians(deg), axis))
    return m


def tilt(T: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(T[2, 2], -1, 1))))


def figure() -> trimesh.Trimesh:
    """Фигурка на два кръгли крака (без плоска основа) с плосък гръб."""
    body = trimesh.creation.capsule(height=40, radius=12)
    body.apply_translation([0, 0, 40])
    head = trimesh.creation.icosphere(radius=12)
    head.apply_translation([0, 0, 80])
    feet = [trimesh.creation.icosphere(radius=5) for _ in range(2)]
    feet[0].apply_translation([-6, 0, 10])
    feet[1].apply_translation([6, 0, 10])
    back = trimesh.creation.box([30, 4, 70])
    back.apply_translation([0, 13, 50])
    return trimesh.util.concatenate([body, head, back, *feet])


BOTTLE = trimesh.creation.cylinder(radius=15, height=100, sections=64)


@pytest.mark.parametrize(("deg", "axis"), [(35, (0, 1, 0)), (20, (1, 0, 0)), (-30, (0, 1, 0))])
def test_a_tilted_bottle_is_stood_on_its_base(deg, axis):
    m = turned(BOTTLE, deg, axis)
    T = PH.standing(m)
    assert tilt(T) == pytest.approx(abs(deg), abs=1)
    m.apply_transform(T)
    assert m.extents[2] == pytest.approx(100, abs=0.5)


@pytest.mark.parametrize(
    "shape",
    [BOTTLE, turned(BOTTLE, 90), figure(), turned(trimesh.creation.cone(20, 50), 180), trimesh.creation.icosphere(radius=20)],
    ids=["upright", "lying (too far to stand up)", "figure on round feet", "cone on its tip", "ball"],
)
def test_without_a_clearly_better_base_nothing_turns(shape):
    assert np.allclose(PH.standing(shape), np.eye(4))


def test_the_photo_model_stands_upright(job):
    def tilted_triposr(name, cmd):
        m = turned(trimesh.creation.cylinder(radius=0.15, height=0.5, sections=48), 30)
        m.visual.vertex_colors = np.tile([10, 200, 10, 255], (len(m.vertices), 1))
        m.export(cmd[4])

    client = FakeTrellis(job, error=RuntimeError("You have exceeded your ZeroGPU quota (120s requested vs. 10s left)."))
    PH.run(job, True, lambda s: None, lambda s: None, tilted_triposr, client=client)
    model = trimesh.load(job / "model.ply", force="mesh")
    assert model.extents[2] == pytest.approx(100, abs=1)  # изправен: височината е най-дългата страна
    bottom = (model.triangles_center[:, 2] < 0.5) & (model.face_normals[:, 2] < -0.99)
    assert model.area_faces[bottom].sum() > 0.8 * np.pi * 30**2  # стои на цялото си дъно (радиус 30 мм при 100 мм)
    assert "stood upright" in (job / "log.txt").read_text()


def test_the_chosen_model_makes_it_or_the_job_says_why(job):
    trellis = FakeTrellis(job)
    report = PH.run(job, True, lambda s: None, lambda s: None, fake_triposr, client=trellis, only="trellis")
    assert report["photo_by"] == "trellis" and trellis.calls == V1  # TRELLIS.2 не се пробва

    trellis = FakeTrellis(job)
    report = PH.run(job, True, lambda s: None, lambda s: None, fake_triposr, client=trellis, only="triposr")
    assert report["photo_by"] == "triposr" and trellis.calls == []  # без безплатната видеокарта

    trellis = FakeTrellis(job, fail=["/image_to_3d"])
    with pytest.raises(PH.PhotoError, match="TRELLIS.2 не е достъпен сега .квотата"):
        PH.run(job, True, lambda s: None, lambda s: None, fake_triposr, client=trellis, only="trellis2")
    assert trellis.calls == V2[:3] * len(PH.TRELLIS2_SPACES)  # без TRELLIS и TripoSR след това
