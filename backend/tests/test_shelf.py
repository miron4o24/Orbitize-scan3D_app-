"""Поставката за рафт (app/shelf.py): мащабът от квадратчетата на снимана под наклон снимка, подредбата на гнездата и
самата поставка (дълбочината на всяко гнездо), поправката с докосване и пътят през API."""

import io
import json
import os

import numpy as np
import pytest
import trimesh
from PIL import Image, ImageDraw
from shapely import affinity
from shapely.geometry import Point, Polygon, box
from shapely.ops import unary_union

from app import box as BX
from app import shelf as SH

SIZE = (1600, 1200)


def camera(tilt=0.0004, turn=7.0, px_per_mm=4.4):
    """Хомографията мм върху листа -> пиксели на снимката: завъртяна и под наклон (по-далечните редове са по-ситни)."""
    t = np.radians(turn)
    Hm = np.array([[px_per_mm * np.cos(t), -px_per_mm * np.sin(t), 0], [px_per_mm * np.sin(t), px_per_mm * np.cos(t), 0],
                   [0, tilt, 1.0]])  # fmt: skip
    for _ in range(6):  # средата на листа (210, 150 мм) в средата на снимката
        p = Hm @ [210, 150, 1]
        Hm[0, 2] += (SIZE[0] / 2 - p[0] / p[2]) * p[2]
        Hm[1, 2] += (SIZE[1] / 2 - p[1] / p[2]) * p[2]
    return Hm


def tools_mm():
    """Инструментите (мм върху листа): ключ, клещи, Г-образен шестограм и отвертка."""
    wrench = unary_union([box(-80, -9, 80, 9), Point(-90, 0).buffer(20), Point(90, 0).buffer(16)])
    pliers = unary_union([Polygon([(-95, 10), (-90, 16), (0, 5), (60, 4), (60, -2), (0, -2)]),
                          Polygon([(-95, -10), (-90, -16), (0, -5), (60, -4), (60, 2), (0, 2)]), Point(0, 0).buffer(9)])  # fmt: skip
    key = unary_union([box(0, 0, 70, 5), box(0, 0, 5, 25)])
    driver = unary_union([box(-100, -14, 0, 14), box(0, -3, 120, 3)])
    return [affinity.translate(affinity.rotate(wrench, 5), 140, 60), affinity.translate(affinity.rotate(pliers, -8), 300, 130),
            affinity.translate(affinity.rotate(key, 30), 345, 200), affinity.translate(affinity.rotate(driver, -3), 200, 250)]  # fmt: skip


def project(Hm, pts):
    p = np.c_[np.asarray(pts, float), np.ones(len(pts))] @ Hm.T
    return p[:, :2] / p[:, 2:]


def photo_of(Hm, paper="grid"):
    """Снимка на инструментите върху лист (на квадратчета от 10 мм, милиметрова хартия или гладък) и очертанията
    им в пиксели. Правите остават прави при хомографията: многоъгълниците се рисуват направо в пиксели."""
    W, H = SIZE
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    q = np.linalg.inv(Hm) @ np.stack([xx.ravel(), yy.ravel(), np.ones(xx.size)])
    mx, my = (q[0] / q[2]).reshape(H, W), (q[1] / q[2]).reshape(H, W)
    img = np.full((H, W, 3), 236.0)
    steps = {"grid": [(10, 0.35, (150, 190, 225))], "plain": [],
             "mm": [(1, 0.1, (205, 225, 205)), (5, 0.2, (180, 210, 180)), (10, 0.35, (140, 190, 140))]}[paper]  # fmt: skip
    px_mm = np.hypot(np.gradient(mx, axis=1), np.gradient(my, axis=1))  # мм на пиксел: линиите поне пиксел широки
    for step, width, colour in steps:
        for m in (mx, my):
            d = np.abs((m + step / 2) % step - step / 2)
            line = np.clip(1 - d / np.maximum(width, px_mm), 0, 1)[..., None]
            img = img * (1 - line) + np.array(colour) * line
    rng = np.random.default_rng(1)
    img += rng.normal(0, 2.5, img.shape)
    im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    outlines = []
    for i, t in enumerate(tools_mm()):
        px = project(Hm, np.asarray(t.exterior.coords))
        d.polygon([tuple(p) for p in px], fill=(60 + 40 * i, 60, 70))
        outlines.append(px[:-1].tolist())
    return im, outlines


@pytest.mark.parametrize("paper", ["grid", "mm"])
def test_sizes_from_the_squares_of_a_tilted_photo(paper):
    Hm = camera()
    im, outlines = photo_of(Hm, paper)
    gr = SH.grid(im, outlines)
    assert gr is not None
    for o, t in zip(outlines, tools_mm()):
        L, W = SH.sides(SH.grid_outline(gr, o))
        tL, tW = SH.sides(t)
        assert L == pytest.approx(tL, rel=0.01, abs=0.5) and W == pytest.approx(tW, rel=0.01, abs=0.5)
    # По-далечните редове на снимката са с 10% по-ситни: с един мащаб за всичко размерите излизат с проценти грешни.
    assert np.ptp([Hm[2] @ [x, y, 1] for x, y in ((0, 0), (420, 300))]) > 0.1


def test_no_squares_no_scale():
    im, outlines = photo_of(camera(), "plain")
    assert SH.grid(im, outlines) is None


def test_thick_tools_are_measured_at_half_their_thickness():
    im, outlines = photo_of(camera(tilt=0.0))
    gr = SH.grid(im, outlines)
    flat = SH.grid_sizes(gr, outlines[0], 400.0)
    thick = SH.grid_sizes(gr, outlines[0], 400.0, 40.0)
    assert thick[0] / flat[0] == pytest.approx(1 - SH.TOP_HALF * 40 / 400)


def footprints(n=4):
    shapes = []
    for i in range(n):
        item = box(-60 + 5 * i, -12, 60 - 5 * i, 12)
        pocket, fingers = SH.pocket_of(item)
        shapes.append(unary_union([pocket, *fingers]))
    return shapes


def test_tools_are_spread_inside_the_shelf_without_touching():
    shapes = footprints()
    spots = SH.spread(shapes, 300, 200)
    placed = [affinity.translate(affinity.rotate(s, t, origin=(0, 0)), dx, dy) for s, (t, dx, dy) in zip(shapes, spots)]
    inner = box(0, 0, 300, 200).buffer(-SH.EDGE + 0.01, join_style=2)
    gaps = [a.distance(b) for i, a in enumerate(placed) for b in placed[i + 1:]]
    assert all(inner.contains(p) for p in placed)
    assert min(gaps) >= SH.GAP - 0.01
    assert min(gaps) > 2 * SH.GAP  # мястото е разпределено, а не всичко плътно в средата
    with pytest.raises(SH.ShelfError, match="не се побира"):
        SH.spread(footprints(12), 150, 100)


def rect_px(L, W, at):
    """Правоъгълен инструмент L x W мм на снимка с 4 пиксела на мм."""
    return (np.array([[0, 0], [L, 0], [L, W], [0, W]], float) * 4 + at).tolist()


def test_each_pocket_is_as_deep_as_its_tool():
    outlines = [rect_px(120, 20, [100, 100]), rect_px(80, 30, [100, 400]), rect_px(50, 50, [700, 100])]
    tools = [{"L": 120, "W": 20, "H": 8}, {"L": 80, "W": 30, "H": 20}, {"L": 50, "W": 50, "H": 3}]
    parts = SH.build(outlines, tools, 250, 180)
    body = parts["platform"]
    assert body.is_watertight
    top = SH.FLOOR + 20
    assert parts["size_mm"] == [249.0, 179.0, top]
    assert body.extents == pytest.approx([249, 179, top], abs=0.05)
    # Плътното на всяка височина: гнездата заемат точно лицето си (с хлабината и изрезите) до дълбочината си.
    pocket_area = [(SH.pocket_of(box(0, 0, t["L"], t["W"]))) for t in tools]
    full = 249 * 179 - (4 - np.pi) * BX.CORNER**2
    for z in (top - 2, top - 5, top - 10, top - 19):
        cut = sum(unary_union([p, *f]).area for (p, f), t in zip(pocket_area, tools) if t["H"] > top - z)
        area = body.section([0, 0, 1], [0, 0, z]).to_2D()[0].area
        assert area == pytest.approx(full - cut, rel=0.01)


def test_the_user_places_the_tools():
    """Подредбата от приложението: гнездото е точно там, където потребителят е сложил инструмента; застъпване или
    излизане до ръба се връща като грешка с номера на инструмента."""
    outlines = [rect_px(120, 20, [100, 100]), rect_px(60, 40, [100, 400])]
    tools = [{"L": 120, "W": 20, "H": 8}, {"L": 60, "W": 40, "H": 15}]
    shapes = [fp for _, _, fp in SH.footprints(outlines, tools)]
    spots = [(90.0, 40.0, 100.0), (0.0, 160.0, 60.0)]  # ключът изправен вляво, другият вдясно долу
    assert SH.clashes(shapes, spots, 249, 179) == []
    body = SH.build(outlines, tools, 250, 180, spots)["platform"]
    top = SH.FLOOR + 15
    # Средата на първото гнездо: (40, 100) от ъгъла на поставката, т.е. (40 - 124.5, 100 - 89.5) от средата ѝ.
    assert not body.contains([[40 - 124.5, 100 - 89.5, top - 4]])[0]
    assert body.contains([[40 - 124.5, 100 - 89.5, top - 9]])[0]  # под 8 мм е дъното
    assert body.contains([[-124.5 + 120, 100 - 89.5, top - 4]])[0]  # там е бил легнал, а сега е плътно
    assert SH.clashes(shapes, [(90.0, 40.0, 100.0), (0.0, 50.0, 100.0)], 249, 179) == [0, 1]
    assert SH.clashes(shapes, [(0.0, 20.0, 100.0), (0.0, 160.0, 60.0)], 249, 179) == [0]  # до левия ръб
    with pytest.raises(SH.ShelfError, match="Инструмент 1, 2 се застъпва"):
        SH.build(outlines, tools, 250, 180, [(90.0, 40.0, 100.0), (0.0, 50.0, 100.0)])


def test_tap_on_a_missed_part_joins_the_tool_it_touches():
    handle = rect_px(100, 28, [100, 100])
    shaft = (np.array([[100, 11], [220, 11], [220, 17], [100, 17]], float) * 4 + [100, 100]).tolist()
    other = rect_px(50, 50, [100, 400])
    tools = SH.merged([handle, other], shaft, 1600)
    assert len(tools) == 2
    whole = Polygon(tools[-1])
    assert whole.bounds[2] - whole.bounds[0] == pytest.approx(220 * 4, abs=2)
    assert len(SH.merged([handle, other], rect_px(30, 30, [600, 600]), 1600)) == 3  # отделно: нов инструмент


def test_shelf_through_the_api(tmp_path, monkeypatch):
    """Снимка -> инструментите -> мерките на рафта и инструментите (без квадратчета) -> готов модел и STL."""
    from fastapi.testclient import TestClient

    os.environ.setdefault("API_TOKEN", "test-token-123")
    from app import jobs, main
    from app.cad import service

    monkeypatch.setattr(jobs, "DATA", tmp_path)
    monkeypatch.setattr(service, "session", lambda: None)
    found = [rect_px(120, 20, [100, 100]), rect_px(60, 40, [100, 300])]
    monkeypatch.setattr(SH, "find", lambda sess, im: [list(o) for o in found])
    buf = io.BytesIO()
    Image.new("RGB", (800, 600), "white").save(buf, "JPEG")
    with TestClient(main.app, headers={"Authorization": f"Bearer {os.environ['API_TOKEN']}"}) as c:
        job = c.post("/jobs").json()["id"]
        assert c.put(f"/jobs/{job}/photos/top.jpg", content=buf.getvalue()).status_code == 200
        got = c.post(f"/jobs/{job}/shelf/read")
        assert got.status_code == 200, got.text
        assert got.json()["grid"] is False and [t["i"] for t in got.json()["tools"]] == [0, 1]
        assert c.get(f"/jobs/{job}/shelf/outline.jpg").headers["content-type"] == "image/jpeg"
        assert c.get(f"/jobs/{job}/shelf/tool/1.jpg").status_code == 200
        assert c.get(f"/jobs/{job}/shelf/tool/5.jpg").status_code == 400
        no_sizes = c.post(f"/jobs/{job}/shelf", json={"L": 300, "W": 200, "tools": [{"H": 10}, {"H": 12}]})
        assert no_sizes.status_code == 400 and "инструмент 1" in no_sizes.json()["detail"]
        wrong = c.post(f"/jobs/{job}/shelf", json={"L": 300, "W": 200, "tools": [{"L": 120, "W": 20, "H": 10}]})
        assert wrong.status_code == 400
        sizes = {"L": 300, "W": 200, "tools": [{"L": 120, "W": 20, "H": 10}, {"L": 60, "W": 40, "H": 25}]}
        lay = c.post(f"/jobs/{job}/shelf/layout", json=sizes)
        assert lay.status_code == 200, lay.text
        assert lay.json()["size"] == [299.0, 199.0] and len(lay.json()["tools"]) == 2
        spots = [{k: t[k] for k in ("turn", "x", "y")} for t in lay.json()["tools"]]
        assert c.post(f"/jobs/{job}/shelf/check", json=sizes | {"spots": spots}).json() == {"bad": []}
        on_top = [spots[0], dict(spots[0])]
        assert c.post(f"/jobs/{job}/shelf/check", json=sizes | {"spots": on_top}).json() == {"bad": [0, 1]}
        assert c.post(f"/jobs/{job}/shelf", json=sizes | {"spots": on_top}).status_code == 400
        done = c.post(f"/jobs/{job}/shelf", json=sizes | {"spots": spots})
        assert done.status_code == 200, done.text
        report = done.json()["report"]
        assert report["ai"] == "shelf" and report["shelf"]["size_mm"] == [299.0, 199.0, SH.FLOOR + 25]
        assert [t["H"] for t in report["shelf"]["tools"]] == [10, 25]
        stl = c.get(f"/jobs/{job}/result.stl", params={"longest_mm": report["real_mm"], "smooth": 2})
        mesh = trimesh.load(io.BytesIO(stl.content), file_type="stl")
        assert max(mesh.extents) == pytest.approx(report["real_mm"], abs=0.05)
        assert json.loads((tmp_path / job / "shelf" / "shelf.json").read_text())["grid"] is False


def test_missed_tool_is_found_at_the_second_look_and_hidden_ones_are_not_found_again(monkeypatch):
    """Мрежата вижда само най-открояващото се. След като то е закрито, намира пропуснатото; когато няма друго, посочва
    закритите места (те изместваха истинските очертания)."""
    from app import segment as S

    img = np.full((600, 800, 3), 230, np.uint8)
    img[100:500, 100:200] = 20  # откроява се
    img[100:400, 500:560] = 120  # пропуснато при първия поглед
    looks = []

    def predict(sess, im, size):
        a = np.asarray(im.convert("L"), float)
        if im.size == (800, 600) and size == (200, 150):
            looks.append(a)
            dark, mid = a < 60, (a > 60) & (a < 170)
            m = dark if dark.sum() > 5000 else mid
            if m.sum() < 5000:  # нищо друго: призрак върху закритото
                m = np.zeros_like(dark)
                m[90:520, 90:220] = True
        else:
            m = a < 170
        return np.asarray(Image.fromarray((m * 255).astype(np.uint8)).resize(size, Image.BILINEAR))

    monkeypatch.setattr(S, "predict", predict)
    found = [Polygon(o) for o in SH.find(None, Image.fromarray(img))]
    assert len(looks) == 3 and len(found) == 2
    assert found[0].symmetric_difference(box(100, 100, 200, 500)).area < 0.05 * 40000
    assert found[1].symmetric_difference(box(500, 100, 560, 400)).area < 0.07 * 18000


def test_two_points_on_top_of_each_other_do_not_open_the_pocket():
    """След обединяване на гнездо и изрез оставаха две точки на 1e-14 мм: „Not all meshes are volumes!“."""
    ring = [(0, 0), (50, 0), (50, 20), (25, 20), (25 - 3e-14, 20), (0, 20)]
    m = BX.prism(Polygon(ring), 0, 5)
    assert m.is_volume and m.volume == pytest.approx(5000)
