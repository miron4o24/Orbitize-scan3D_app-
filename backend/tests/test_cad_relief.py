"""Релефът по горното и долното лице (app/cad/relief.py), със снимки и модел за дълбочина, направени тук.

Истински релеф: издатина 2 x 2 мм в средата на лицето, осветена отстрани, затова яркостта на снимката следва наклона
ѝ, а измисленият модел за дълбочина я връща от яркостта (сбор по реда). Печат: светъл квадрат, който моделът (като
истинските понякога) бърка с височина."""

import io

import numpy as np
import pytest
import trimesh
from PIL import Image

from app.cad import relief as RL

L, W, H = 40.0, 30.0, 5.0
K = 10.0  # пиксела на мм на снимката
SLOPE = 40.0  # яркост на единица наклон (светлината отстрани)
A = [[K, 0.0, 50.0], [0.0, -K, 50.0 + W * K]]  # мм на изгледа отгоре (Y нагоре) -> пиксели (y надолу)


def part(tmp_path):
    m = trimesh.creation.box((L, W, H))
    m.apply_translation((L / 2, W / 2, H / 2))
    path = tmp_path / "part.stl"
    m.export(path)
    return path


def bump() -> np.ndarray:
    """Височината (в пиксели) на издатината в средата на лицето, гладка, за цялата снимка."""
    y, x = np.mgrid[: int(W * K) + 100, : int(L * K) + 100].astype(float)
    cx, cy = 50 + 20 * K, 50 + 15 * K
    return 6.0 * np.exp(-(((x - cx) / 9.0) ** 4 + ((y - cy) / 9.0) ** 4))


def save(tmp_path, name, a, seed=0):
    rng = np.random.default_rng(seed)
    a = a + rng.normal(0, 0.4, a.shape)
    path = tmp_path / f"{name}.png"
    Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).convert("RGB").save(path)
    return path


def relief_photo(tmp_path, name):
    return save(tmp_path, name, 128.0 + SLOPE * np.gradient(bump(), axis=1))


def printed_photo(tmp_path, name):
    a = np.full(bump().shape, 128.0)
    a[50 + int(14 * K): 50 + int(16 * K), 50 + int(19 * K): 50 + int(21 * K)] = 200.0  # светъл печат 2 x 2 мм
    return save(tmp_path, name, a)


def from_shading(crop: Image.Image) -> np.ndarray:
    """Моделът за дълбочина: височината от наклона, който се вижда по яркостта."""
    return np.cumsum((np.asarray(crop.convert("L"), np.float32) - 128.0) / SLOPE, axis=1)


def brightness(crop: Image.Image) -> np.ndarray:
    """Модел, който бърка яркостта с височина (печатът излиза релеф)."""
    return np.asarray(crop.convert("L"), np.float32)


def run(tmp_path, faces, depth_fn=from_shading):
    out = tmp_path / "out.stl"
    rep = RL.run({"stl": str(part(tmp_path)), "out": str(out), "faces": faces}, depth_fn)
    return rep, trimesh.load(out, force="mesh")


def test_a_raised_mark_on_the_top_photo_is_raised_on_the_top_face(tmp_path):
    face = {"name": "top", "side": "+", "A": A, "photo": str(relief_photo(tmp_path, "top"))}
    rep, m = run(tmp_path, [face])
    assert rep["faces"][0]["relief"] and rep["watertight"]
    a = rep["faces"][0]["height_mm"]
    assert 0.15 <= a <= 0.8
    top = m.vertices[m.vertices[:, 2] > H - 1]
    middle = top[(abs(top[:, 0] - 20) < 0.7) & (abs(top[:, 1] - 15) < 0.7)]
    corner = top[(abs(top[:, 0] - 6) < 2) & (abs(top[:, 1] - 6) < 2)]
    assert middle[:, 2].max() > H + 0.5 * a  # квадратът е изпъкнал
    assert abs(np.median(corner[:, 2]) - H) < 0.5 * a  # а гладкото около него не е
    assert m.bounds[0][2] == pytest.approx(0.0)  # долното лице не е пипнато
    assert np.allclose(m.bounds[:, :2], [[0, 0], [L, W]], atol=1e-3)  # нито стените


def test_the_bottom_face_gets_its_relief_outwards(tmp_path):
    face = {"name": "bottom", "side": "-", "A": A, "photo": str(relief_photo(tmp_path, "bottom"))}
    rep, m = run(tmp_path, [face])
    assert rep["faces"][0]["relief"] and rep["watertight"]
    assert m.bounds[0][2] < -0.5 * rep["faces"][0]["height_mm"]  # навън от детайла: надолу
    # отдолу изгледът отгоре е огледален: издатината е пак в средата
    assert np.allclose(m.vertices[np.argmin(m.vertices[:, 2]), :2], [20, 15], atol=1.5)
    assert m.bounds[1][2] == pytest.approx(H)


def test_a_full_size_photo_is_read_where_the_outline_was_found(tmp_path):
    """Очертанието (и A) е в пикселите на смалената снимка (vision.load), а на диска е оригиналът, по-голям: релефът
    се взима от същото място на детайла, не отместен (монетата от 9 декември: 2560 вместо 2400, 10% встрани)."""
    small = Image.open(relief_photo(tmp_path, "small"))
    big = tmp_path / "top.png"
    small.resize((small.width * 3 // 2, small.height * 3 // 2), Image.LANCZOS).save(big)
    face = {"name": "top", "side": "+", "A": A, "photo": str(big), "size": list(small.size)}
    rep, m = run(tmp_path, [face])
    assert rep["faces"][0]["relief"]
    assert np.allclose(m.vertices[np.argmax(m.vertices[:, 2]), :2], [20, 15], atol=1.5)


def test_the_relief_file_stays_closed_after_saving(tmp_path):
    face = {"name": "top", "side": "+", "A": A, "photo": str(relief_photo(tmp_path, "top"))}
    run(tmp_path, [face])
    back = trimesh.load(io.BytesIO((tmp_path / "out.stl").read_bytes()), file_type="stl")
    assert back.is_watertight and back.is_volume


def test_the_depth_is_kept_for_the_next_build(tmp_path):
    cache = tmp_path / "relief" / "top.npz"
    face = {"name": "top", "side": "+", "A": A, "photo": str(relief_photo(tmp_path, "top")), "cache": str(cache)}
    run(tmp_path, [face])
    assert cache.exists()
    calls = []
    out = tmp_path / "again.stl"
    RL.run({"stl": str(part(tmp_path)), "out": str(out), "faces": [face]}, lambda c: calls.append(1) or from_shading(c))
    assert calls == []  # от запазеното


def test_print_on_a_flat_face_does_not_become_relief(tmp_path):
    """Стикерът, надписът или петното, които моделът за дълбочина вижда като височина: лицето остава гладко."""
    face = {"name": "top", "side": "+", "A": A, "photo": str(printed_photo(tmp_path, "top"))}
    rep, m = run(tmp_path, [face], brightness)
    assert not rep["faces"][0]["relief"]
    assert m.bounds[1][2] == pytest.approx(H)
    assert len(m.faces) == 12  # същата кутия


def test_a_plain_face_stays_flat(tmp_path):
    face = {"name": "top", "side": "+", "A": A, "photo": str(save(tmp_path, "top", np.full(bump().shape, 128.0)))}
    rep, m = run(tmp_path, [face], brightness)
    assert not rep["faces"][0]["relief"] and len(m.faces) == 12


def test_relief_asked_for_in_the_app_is_made_even_when_the_shading_does_not_prove_it(tmp_path):
    """Монета при равна светлина: сенките не доказват релефа, но потребителят го избира ("force")."""
    face = {"name": "top", "side": "+", "A": A, "photo": str(printed_photo(tmp_path, "top"))}
    out = tmp_path / "out.stl"
    rep = RL.run({"stl": str(part(tmp_path)), "out": str(out), "faces": [face], "force": True}, brightness)
    m = trimesh.load(out, force="mesh")
    assert rep["faces"][0]["relief"] and rep["watertight"]
    assert m.bounds[1][2] > H
