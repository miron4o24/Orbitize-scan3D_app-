"""Кутията за предмет (app/box.py): гнездото по очертанието от снимката, изрезите за пръсти и капакът."""

import numpy as np
import pytest
import trimesh
from shapely.geometry import Point

from app import box as BX


def l_shape_px(scale=4.0, angle_deg=20.0):
    """Г-образен предмет 60 x 30 мм (рамо 15 мм) на снимка: завъртян и в пиксели, y надолу."""
    pts = np.array([[0, 0], [60, 0], [60, 15], [15, 15], [15, 30], [0, 30]], float) * scale
    a = np.radians(angle_deg)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return (pts @ rot.T + [500, 400]).tolist()


def test_pocket_follows_the_outline():
    parts = BX.build(l_shape_px(), 60, 30, 12)
    base, lid = parts["base"], parts["lid"]
    assert base.is_watertight and lid.is_watertight
    item = BX.outline_mm(l_shape_px(), 60, 30)
    x0, y0, x1, y1 = item.bounds
    assert x1 - x0 == pytest.approx(60, abs=0.05) and y1 - y0 == pytest.approx(30, abs=0.05)
    assert item.area == pytest.approx(60 * 15 + 15 * 15, rel=0.01)  # формата, не правоъгълникът около нея

    height = BX.FLOOR + 12 + BX.TOP_PLAY
    assert base.extents[2] == pytest.approx(height)
    # На половин височина основата е плътна точно извън гнездото и изрезите за пръсти (проверка в мрежа от точки,
    # далеч от ръбовете).
    pocket = item.buffer(BX.CLEARANCE)
    cut = pocket.union(Point(BX.finger_spots(pocket)[0]).buffer(BX.FINGER)).union(Point(BX.finger_spots(pocket)[1]).buffer(BX.FINGER))
    lo, hi = base.bounds
    xs, ys = np.meshgrid(np.linspace(lo[0] + 1, hi[0] - 1, 40), np.linspace(lo[1] + 1, hi[1] - 1, 25))
    pts = [(x, y) for x, y in zip(xs.ravel(), ys.ravel()) if cut.exterior.distance(Point(x, y)) > 0.5]
    solid = base.contains([[x, y, BX.FLOOR + 6] for x, y in pts])
    assert (solid == np.array([not cut.contains(Point(x, y)) for x, y in pts])).all()
    assert solid.sum() > 50 and (~solid).sum() > 50


def test_finger_notches_reach_the_floor():
    parts = BX.build(l_shape_px(angle_deg=0), 60, 30, 12)
    base = parts["base"]
    pocket = BX.outline_mm(l_shape_px(angle_deg=0), 60, 30).buffer(BX.CLEARANCE)
    for x, y in BX.finger_spots(pocket):
        outward = 1 if y > pocket.centroid.y else -1
        probe = [x, y + outward * (BX.FINGER - 2), BX.FLOOR + 1]  # в изреза, извън гнездото
        assert not base.contains([probe])[0]
        assert base.contains([[x, y, BX.FLOOR / 2]])[0]  # дъното остава
    # Стената зад изреза остава цяла.
    lo, hi = base.bounds
    for x, y in BX.finger_spots(pocket):
        assert lo[1] <= y - BX.FINGER - BX.WALL + 1e-6 and y + BX.FINGER + BX.WALL <= hi[1] + 1e-6


def test_lid_fits_over_the_base():
    parts = BX.build(l_shape_px(), 60, 30, 12)
    base, lid = parts["base"], parts["lid"]
    bx, lx = base.extents, lid.extents
    play = 2 * (BX.LID_PLAY + BX.LID_WALL)
    assert lx[0] == pytest.approx(bx[0] + play, abs=0.05) and lx[1] == pytest.approx(bx[1] + play, abs=0.05)
    assert lx[2] == pytest.approx(BX.LID_TOP + BX.LID_SKIRT)
    assert lid.bounds[0][1] >= base.bounds[1][1]  # една до друга на плочата, без застъпване
    assert base.bounds[0][2] == pytest.approx(0) and lid.bounds[0][2] == pytest.approx(0)


def test_sizes_are_checked():
    with pytest.raises(BX.BoxError):
        BX.build(l_shape_px(), 60, 30, 0.5)
    parts = BX.build(l_shape_px(), 30, 60, 12)  # ширината и дължината разменени: дългата е дължина
    assert parts["item_mm"][:2] == [60, 30]


def test_make_saves_the_model(tmp_path):
    report = BX.make(tmp_path, l_shape_px(), 60, 30, 12)
    model = trimesh.load(tmp_path / "model.ply", force="mesh")
    assert max(model.extents) == pytest.approx(100, abs=0.01) and report["ai"] == "box"
    assert report["real_mm"] > 60 and BX.is_box(tmp_path)
    for name in ("base.stl", "lid.stl"):
        assert trimesh.load(tmp_path / "box" / name).is_watertight


def test_box_through_the_api(tmp_path, monkeypatch):
    """Снимка отгоре -> прочетено очертание (cad/read) -> кутия: готов модел с файловете, AR и STL в реален размер."""
    import io
    import os

    from fastapi.testclient import TestClient
    from PIL import Image

    os.environ.setdefault("API_TOKEN", "test-token-123")
    from app import jobs, main
    from app.cad import service, vision

    monkeypatch.setattr(jobs, "DATA", tmp_path)
    monkeypatch.setattr(service, "session", lambda: None)
    monkeypatch.setattr(service, "RELIEF", False)
    monkeypatch.setattr(vision, "segment", lambda sess, path, points=None: {
        "outer": l_shape_px(), "holes": [], "size": [800, 600], "by": "isnet"})
    buf = io.BytesIO()
    Image.new("RGB", (800, 600), "white").save(buf, "JPEG")
    with TestClient(main.app, headers={"Authorization": f"Bearer {os.environ['API_TOKEN']}"}) as c:
        job = c.post("/jobs").json()["id"]
        assert c.put(f"/jobs/{job}/photos/top.jpg", content=buf.getvalue()).status_code == 200
        plan = c.post(f"/jobs/{job}/cad/read", json={"flat": True})
        assert plan.status_code == 200, plan.text
        assert [q["id"] for q in plan.json()["overall"]] == ["L", "W", "H"]
        assert c.post(f"/jobs/{job}/box", json={"L": 60, "W": 30, "H": 0.1}).status_code == 400
        done = c.post(f"/jobs/{job}/box", json={"L": 60, "W": 30, "H": 12})
        assert done.status_code == 200, done.text
        report = done.json()["report"]
        assert done.json()["state"] == "done" and report["ai"] == "box" and report["box"]["item_mm"] == [60, 30, 12]
        stl = c.get(f"/jobs/{job}/result.stl", params={"longest_mm": report["real_mm"], "smooth": 2})
        mesh = trimesh.load(io.BytesIO(stl.content), file_type="stl")
        assert max(mesh.extents) == pytest.approx(report["real_mm"], abs=0.05)
        assert c.post(f"/jobs/{job}/ar", json={"longest_mm": report["real_mm"]}).status_code == 200
