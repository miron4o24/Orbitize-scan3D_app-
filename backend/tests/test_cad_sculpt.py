"""Извитата повърхност от снимките (app/cad/sculpt.py), със снимки на известно тяло, сметнати тук: яйце и кутия, гледани от
шест страни от телефон на 40 см, с точна дълбочина."""

import math

import numpy as np
import pytest
import trimesh

from app.cad import design as D
from app.cad import sculpt as SC
from app.cad import service
from app.cad import upright as UP

SIZE = (80.0, 60.0, 50.0)
FAR, F, SIDE = 400.0, 1500.0, 260  # далечната стена (мм от телефона), фокусът в пиксели, картата в клетки
VIEW = {"z": "top", "y": "side", "x": "end"}


def seen(shape: str, axis: str, sign: int) -> dict:
    """Снимката по оста: при s от 0 (далечната стена) до 1 мрежата дава обратното разстояние, както истинската."""
    dims = dict(zip("xyz", SIZE))
    (U, V), T = (dims[a] for a in D.plane_axes(axis)), dims[axis]
    w = 2 * F * 0.62 * max(U, V) / (FAR - T)  # снимката с малко място около детайла
    at = (np.arange(SIDE) + 0.5) * w / SIDE - w / 2
    a, b = np.meshgrid(at / F, -at / F)
    if shape == "box":
        r = np.full(a.shape, FAR - T)
        inside = (np.abs(a * r) < U / 2) & (np.abs(b * r) < V / 2)
        half = np.array([U, V]) / 2 / (FAR - T)
        ring = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * half
    else:  # лъчът (a r, b r, FAR - r) среща яйцето с център на T / 2
        A = (2 * a / U) ** 2 + (2 * b / V) ** 2 + (2 / T) ** 2
        B, C = -2 * (FAR - T / 2) * (2 / T) ** 2, ((FAR - T / 2) * 2 / T) ** 2 - 1
        disc = B * B - 4 * A * C
        inside = disc > 0
        r = (-B - np.sqrt(np.maximum(disc, 0))) / (2 * A)
        t, k = np.linspace(0, 2 * math.pi, 200, endpoint=False), 1 / math.sqrt((FAR - T / 2) ** 2 - (T / 2) ** 2)
        ring = np.c_[U / 2 * k * np.cos(t), V / 2 * k * np.sin(t)]
    disp = np.where(inside, 1 / r, 1 / FAR)
    cam = {"fpx": F, "zc": FAR, "a0": -U / 2, "b0": -V / 2, "su": 1.0, "sv": 1.0, "table": 1 / FAR, "high": 1 / (FAR - T)}
    shot = {"outer": (ring * [F, -F] + w / 2).tolist(), "size": [w, w]}
    return {"axis": axis, "sign": sign, "crop": (0, 0, w, w), "cam": cam, "T": T, "U": U, "V": V, "disp": disp,
            "eu": np.array([1.0, 0.0]), "ev": np.array([0.0, 1.0]), "shot": shot}  # fmt: skip


def outline(shape: str, axis: str) -> np.ndarray:
    U, V = (dict(zip("xyz", SIZE))[a] for a in D.plane_axes(axis))
    if shape == "box":
        return np.array([[0, 0], [U, 0], [U, V], [0, V]])
    t = np.linspace(0, 2 * math.pi, 240, endpoint=False)
    return np.c_[U / 2 * (1 + np.cos(t)), V / 2 * (1 + np.sin(t))]


def saved(path, shape: str):
    maps = {f"{a}{s}": seen(shape, a, s) for a in "zyx" for s in (1, -1)}
    SC.save(path, maps, {VIEW[a]: {"outer": outline(shape, a)} for a in "zyx"}, SIZE)
    return path


@pytest.fixture(scope="module")
def egg(tmp_path_factory):
    return saved(tmp_path_factory.mktemp("egg") / SC.FILE, "egg")


@pytest.fixture()
def block(tmp_path):
    path = tmp_path / "part.stl"
    trimesh.creation.box(SIZE).export(path)
    return path


def request(egg, block, tmp_path, **more) -> dict:
    return {"seen": str(egg), "stl": str(block), "out": str(tmp_path / "out.stl"), "size": list(SIZE)} | more


def test_round_body_replaces_the_block(egg, block, tmp_path):
    got = SC.run(request(egg, block, tmp_path))
    assert got["used"] and got["curved"] < 0.1 < got["plain"]
    m = trimesh.load(tmp_path / "out.stl", force="mesh")
    assert m.is_watertight and np.allclose(m.extents, SIZE, atol=0.01)
    assert m.volume == pytest.approx(math.pi / 6 * np.prod(SIZE), rel=0.04)
    off = np.linalg.norm((m.vertices / SIZE - 0.5) * 2, axis=1) - 1  # колко извън истинското яйце
    assert np.percentile(np.abs(off), 95) < 0.05


def test_changed_sizes_are_kept(egg, block, tmp_path):
    got = SC.run(request(egg, block, tmp_path, size=[84.0, 60.0, 50.0]))
    assert got["used"]
    assert np.allclose(trimesh.load(tmp_path / "out.stl", force="mesh").extents, (84, 60, 50), atol=0.01)


def test_box_stays_the_measured_box(block, tmp_path):
    got = SC.run(request(saved(tmp_path / "seen.npz", "box"), block, tmp_path))
    assert not got["used"] and got["plain"] < 0.1
    assert not (tmp_path / "out.stl").exists()


def test_measured_hole_is_cut_from_the_wall(egg):
    st = SC.load(egg)
    t = np.linspace(0, 2 * math.pi, 48, endpoint=False)
    cut = {"axis": "z", "side": "+", "depth": 12.0, "pts": np.c_[20 + 5 * np.cos(t), 30 + 5 * np.sin(t)].tolist()}
    f, h, pad = SC.solve(st, SC.surfaces(st), [cut])
    column = f[round(20 / h) + pad, round(30 / h) + pad] > 0
    top = (np.flatnonzero(column).max() + 1 - pad) * h
    wall = 25 * (1 + math.sqrt(1 - 0.5**2))  # яйцето на 20 мм от края
    assert wall - top == pytest.approx(12, abs=2)


def test_too_few_photos_change_nothing(block, tmp_path):
    maps = {a: seen("egg", a, 1) for a in "zy"}
    SC.save(tmp_path / SC.FILE, maps, {VIEW[a]: {"outer": outline("egg", a)} for a in "zyx"}, SIZE)
    assert not SC.run(request(tmp_path / SC.FILE, block, tmp_path))["used"]


def design(**more) -> dict:
    dims = {k: {"v": v, "src": "measured", "name": k} for k, v in zip("LWH", SIZE)}
    return {"kind": "block", "dims": dims, "features": [], "views": {}, "levels": {}} | more


def test_service_puts_it_in_the_preview_and_says_so(egg, block, tmp_path):
    job = tmp_path / "job"
    (job / "cad").mkdir(parents=True)
    (job / "cad" / SC.FILE).write_bytes(egg.read_bytes())
    got = service.surface(job, design(), tmp_path, {"solids": 1, "adjusted": ["a"]})
    assert got["sculpt"]["used"] and got["adjusted"] == ["a", service.CURVED]
    assert got["volume_mm3"] == pytest.approx(math.pi / 6 * np.prod(SIZE), rel=0.04)
    assert (tmp_path / "part.glb").exists() and (tmp_path / "display.ply").exists()
    assert trimesh.load(block, force="mesh").volume < 0.6 * np.prod(SIZE)


@pytest.mark.parametrize("d, solids", [(design(relief="off"), 1), (design(), 2), (design(flat=True), 1)])
def test_service_keeps_the_built_part(egg, block, tmp_path, d, solids):
    job = tmp_path / "job"
    (job / "cad").mkdir(parents=True)
    (job / "cad" / SC.FILE).write_bytes(egg.read_bytes())
    before = block.read_bytes()
    assert service.sculpt(job, d, tmp_path, {"solids": solids}) == {}
    assert block.read_bytes() == before


@pytest.mark.parametrize("cost, lead, want", [
    ({("end", (True, False)): 0.8}, -1.0, {"end": (True, False)}),  # ролетката: точките не решават, дълбочината да
    ({("end", (True, False)): 0.97}, -1.0, {}),  # почти същото: остава, както казва приложението
    ({("end", (True, False)): 0.5}, -6.0, {}),  # далеч назад по точки: дълбочината сама не стига
])  # fmt: skip
def test_points_and_depth_decide_together(monkeypatch, cost, lead, want):
    no = (False, False)
    monkeypatch.setattr(UP, "clash", lambda maps, views, view, f: cost.get((view, f), 1.0))
    note = {(no, no): (-20.0, []), (no, (True, False)): (-20.0 + lead, [])}
    assert UP.settled({}, {"side": {}, "end": {}}, note) == want


def test_only_a_narrow_lead_is_unsure():
    views, four = {"side": {}, "end": {}}, dict.fromkeys("abcd")
    no, yes = (False, False), (False, True)
    note = {(no, no): (-21.6, []), (no, yes): (-20.3, [])}
    assert UP.unsure({"end": yes}, four, views, note)
    assert not UP.unsure({"end": yes}, four, views, note | {(no, yes): (-12.0, [])})
    assert not UP.unsure({}, four, views, note)
