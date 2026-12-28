"""Инженерният режим през API: снимки -> прочетено описание -> мерки -> построен детайл и файловете. Изрязването на
снимките (IS-Net) се заменя с известни очертания, за да е бързо и без модела; самото четене е в
test_cad_read.py."""

import io
import math
import os

import numpy as np
import pytest

pytest.importorskip("cadquery")
os.environ["API_TOKEN"] = "test-token-123"


@pytest.fixture()
def client(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from app import jobs, main
    from app.cad import service, vision

    monkeypatch.setattr(jobs, "DATA", tmp_path)
    monkeypatch.setattr(service, "session", lambda: None)
    monkeypatch.setattr(service, "RELIEF", False)  # празните снимки: без модела за дълбочина (tests/test_cad_relief.py)

    def fake_segment(sess, path, points=None):
        """Плоча 60 x 30 x 8 мм (10 пиксела на мм): отгоре два ъгъла R5 вдясно и отвор Ø6 на 15 мм от левия край,
        отпред правоъгълник. Както го дава vision.segment: пиксели, y надолу."""
        U, V = (60.0, 30.0) if path.stem == "top" else (60.0, 8.0)
        if path.stem == "top":
            t = np.linspace(-math.pi / 2, math.pi / 2, 40)
            outer = np.r_[[[0, 0]], np.c_[U - 5 + 5 * np.cos(t[:20]), 5 + 5 * np.sin(t[:20])],
                          np.c_[U - 5 + 5 * np.cos(t[20:]), V - 5 + 5 * np.sin(t[20:])], [[0, V]]]  # fmt: skip
            outer = densify(outer)
            a = np.linspace(0, 2 * math.pi, 60, endpoint=False)
            holes = [np.c_[15 + 3 * np.cos(a), V / 2 + 3 * np.sin(a)]]
        else:
            outer, holes = densify(np.array([[0, 0], [U, 0], [U, V], [0, V]], float)), []

        def px(p):
            return (np.c_[100 + p[:, 0] * 10, 300 + (V / 2 - p[:, 1]) * 10]).tolist()  # детайлът е в средата на кадъра

        return {"outer": px(outer), "holes": [px(h) for h in holes], "size": [800, 600],
                "by": "tap" if points else "isnet"}

    monkeypatch.setattr(vision, "segment", fake_segment)
    with TestClient(main.app, headers={"Authorization": "Bearer test-token-123"}) as c:
        yield c


def densify(poly: np.ndarray, step: float = 0.1) -> np.ndarray:
    out = []
    for a, b in zip(poly, np.r_[poly[1:], poly[:1]]):
        n = max(1, int(np.linalg.norm(b - a) / step))
        out += [a + (b - a) * k / n for k in range(n)]
    return np.asarray(out)


def jpeg() -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (800, 600), (150, 110, 80)).save(buf, "JPEG")
    return buf.getvalue()


def test_read_measure_build_and_download(client):
    job = client.post("/jobs").json()["id"]
    for v in ("top", "front"):
        assert client.put(f"/jobs/{job}/photos/{v}.jpg", content=jpeg()).status_code == 200
    assert client.post(f"/jobs/{job}/cad/prepare").json()["ready"] == ["front", "top"]
    # Без мерки: кои общи размери и на коя снимка, всеки с картинка.
    plan = client.post(f"/jobs/{job}/cad/read", json={}).json()
    assert [(q["id"], q["photo"]) for q in plan["overall"]] == [("L", "top"), ("W", "top"), ("H", "front")]
    for q in plan["overall"]:
        r = client.get(f"/jobs/{job}/cad/question/{q['id']}.png")
        assert r.status_code == 200 and r.content[:4] == b"\x89PNG"
    got = client.post(f"/jobs/{job}/cad/read", json={"L": 60, "W": 30, "H": 8}).json()
    kinds = [i["kind"] for i in got["items"]]
    assert "rect" in kinds and got["design"]["kind"] == "block"
    asked = {q["id"]: q for q in got["questions"]}
    hole = next(f for f in got["design"]["features"] if f.get("shape"))  # кръглият отвор е по снимката, без готов кръг
    assert [asked[hole[k]]["est"] for k in ("w", "h")] == [pytest.approx(6, abs=0.1)] * 2
    assert got["views"] == ["top", "front"]
    # Картинките към въпросите (върху снимката) и снимките с очертанието.
    for q in got["questions"]:
        r = client.get(f"/jobs/{job}/cad/question/{q['id']}.png")
        assert r.status_code == 200 and r.content[:4] == b"\x89PNG"
    for v in ("top", "front"):
        assert client.get(f"/jobs/{job}/cad/photo/{v}.jpg").content[:3] == b"\xff\xd8\xff"
    # 3D прегледът по оценките: изправен (височината по Y, както всеки glTF и моделът в историята).
    import trimesh

    pv = client.get(f"/jobs/{job}/cad/preview.glb")
    assert pv.status_code == 200
    shown = trimesh.load(io.BytesIO(pv.content), file_type="glb", force="mesh", process=False)
    assert np.allclose(shown.extents, [60, 8, 30], atol=0.5)
    # Мерките: отворът 6,2 с шублера, другото по оценката.
    values = {q["id"]: q["est"] for q in got["questions"] if q["est"] is not None}
    values[hole["w"]] = values[hole["h"]] = 6.2
    got = client.post(f"/jobs/{job}/cad/edit", json={"design": got["design"], "op": {"values": values}}).json()
    assert got["design"]["dims"][hole["w"]]["src"] == "measured"
    # Без размер: обяснение, а не грешка на сървъра.
    bad = client.post(f"/jobs/{job}/cad/edit", json={"design": got["design"], "op": {"values": {"L": -1}}})
    assert bad.status_code == 400 and "между" in bad.json()["detail"]
    # Обръщане на снимката отпред (по името на снимката): описанието се сглобява наново.
    flipped = client.post(f"/jobs/{job}/cad/edit", json={"design": got["design"], "op": {"flip": ["front", 1]}}).json()
    assert flipped["design"]["flips"] == {"side": [False, True]}
    # Превключвателят за релефа: остава и след обръщане (описанието се сглобява наново).
    off = client.post(f"/jobs/{job}/cad/edit", json={"design": got["design"], "op": {"relief": "off"}}).json()
    assert off["design"]["relief"] == "off"
    again = client.post(f"/jobs/{job}/cad/edit", json={"design": off["design"], "op": {"flip": ["front", 1]}}).json()
    assert again["design"]["relief"] == "off"
    assert client.post(f"/jobs/{job}/cad/edit", json={"design": got["design"], "op": {"relief": "x"}}).status_code == 400
    assert client.get(f"/jobs/{job}/cad/check").status_code == 400  # още не е построен
    done = client.post(f"/jobs/{job}/cad/build", json={"design": got["design"]}).json()
    assert done["state"] == "done"
    cad = done["report"]["cad"]
    assert cad["size_mm"] == [60.0, 30.0, 8.0]
    for name in ("part.step", "part.py", "part.stl", "part.glb", "drawing.png", "drawing.pdf", "drawing.dxf"):
        r = client.get(f"/jobs/{job}/cad/file/{name}")
        assert r.status_code == 200 and len(r.content) > 100
    # Техническият чертеж е направен веднъж, при първото отваряне, а с ново име на сканирането - наново.
    from app import jobs
    from app.cad import service as CAD

    made = jobs.job_dir(job) / "cad" / "out" / "drawing.pdf"
    first = made.stat().st_mtime_ns
    assert client.get(f"/jobs/{job}/cad/file/drawing.pdf").content[:5] == b"%PDF-" and made.stat().st_mtime_ns == first
    CAD.drawing(jobs.job_dir(job), "drawing.pdf", "Капак за проба")
    assert made.stat().st_mtime_ns > first
    # Проверката по снимките: ред и картинка за всяка снимка, само на този, който може да види детайла.
    checked = client.get(f"/jobs/{job}/cad/check").json()
    assert [p["photo"] for p in checked["photos"]] == ["top", "front"] and checked["stamp"]
    assert all(p["off"] < 0.5 for p in checked["photos"]), checked  # очертанията в теста са без перспектива
    assert client.get(f"/jobs/{job}/cad/check/top.jpg").content[:2] == b"\xff\xd8"
    assert client.get(f"/jobs/{job}/cad/check/bottom.jpg").status_code == 404
    assert client.get(f"/jobs/{job}/cad/check", headers={"Authorization": "Bearer x"}).status_code == 401
    assert b"ISO-10303" in client.get(f"/jobs/{job}/cad/file/part.step").content[:200]
    assert client.get(f"/jobs/{job}/cad/file/../status.json").status_code == 404
    glb = client.get(f"/jobs/{job}/result.glb")  # прегледът в приложението
    assert glb.status_code == 200
    import json
    import struct

    n = struct.unpack("<I", glb.content[12:16])[0]
    attrs = json.loads(glb.content[20:20 + n])["meshes"][0]["primitives"][0]["attributes"]
    # Остри ръбове и цвят: с общи нормали през ръбовете (както при сканиране) детайлът изглеждаше размазан.
    assert {"NORMAL", "COLOR_0"} <= set(attrs)

    shown = trimesh.load(io.BytesIO(glb.content), file_type="glb", force="mesh", process=False)
    # По равните стени нормалите са точно перпендикулярни, не наклонени към ръбовете (отворът по снимката е крив).
    flat = np.isclose(np.abs(shown.face_normals).max(1), 1.0, atol=1e-6)
    on_flat = np.unique(shown.faces[flat])
    assert flat.sum() >= 12  # стените на кутията
    assert np.isclose(np.abs(shown.vertex_normals[on_flat]).max(1), 1.0, atol=1e-3).mean() > 0.9
    # Детайл, построен преди display.ply: при първото отваряне прегледът се прави наново от същото тяло (part.py).
    from app import jobs

    out = jobs.job_dir(job) / "cad" / "out"
    step = (out / "part.step").read_bytes()
    (out / "display.ply").unlink()
    again = client.get(f"/jobs/{job}/result.glb")
    assert again.status_code == 200 and (out / "display.ply").exists()
    assert (out / "part.step").read_bytes() == step  # файловете за изработка не се променят
    shown = trimesh.load(io.BytesIO(again.content), file_type="glb", force="mesh", process=False)
    flat = np.isclose(np.abs(shown.face_normals).max(1), 1.0, atol=1e-6)
    assert np.isclose(np.abs(shown.vertex_normals[np.unique(shown.faces[flat])]).max(1), 1.0, atol=1e-3).mean() > 0.9
    # Без part.py (не може да се направи наново): острите ръбове се разделят при изпращане.
    (out / "display.ply").unlink()
    (out / "part.py").unlink()
    old = client.get(f"/jobs/{job}/result.glb")
    assert old.status_code == 200 and not (out / "display.ply").exists()
    shown = trimesh.load(io.BytesIO(old.content), file_type="glb", force="mesh", process=False)
    flat = np.isclose(np.abs(shown.face_normals).max(1), 1.0, atol=1e-6)
    assert np.isclose(np.abs(shown.vertex_normals[np.unique(shown.faces[flat])]).max(1), 1.0, atol=1e-3).mean() > 0.9


def test_add_remove_and_through(client):
    job = client.post("/jobs").json()["id"]
    for v in ("top", "front"):
        client.put(f"/jobs/{job}/photos/{v}.jpg", content=jpeg())
    got = client.post(f"/jobs/{job}/cad/read", json={"L": 60, "W": 30, "H": 8}).json()
    got = client.post(f"/jobs/{job}/cad/edit", json={"design": got["design"], "op": {
        "add": {"t": "rect", "face": "front", "through": False, "centered": [True, False]}}}).json()  # fmt: skip
    rect = next(f for f in got["design"]["features"] if f["t"] == "rect" and not f.get("shape"))
    assert rect["axis"] == "y" and rect.get("depth")
    op = {"through": [rect["id"], True]}
    got = client.post(f"/jobs/{job}/cad/edit", json={"design": got["design"], "op": op}).json()
    assert not next(f for f in got["design"]["features"] if f["id"] == rect["id"]).get("depth")
    got = client.post(f"/jobs/{job}/cad/edit", json={"design": got["design"], "op": {"remove": rect["id"]}}).json()
    assert all(f["id"] != rect["id"] for f in got["design"]["features"])
    # Докосване на снимката с очертанието: празно място - няма елемент; извън снимката и непозната снимка - грешка.
    assert client.post(f"/jobs/{job}/cad/tap/top", json={"x": 0.02, "y": 0.02}).json() == {"id": None}
    assert client.post(f"/jobs/{job}/cad/tap/top", json={"x": 1.5, "y": 0.5}).status_code == 422
    assert client.post(f"/jobs/{job}/cad/tap/nowhere", json={"x": 0.5, "y": 0.5}).status_code == 404
    assert rect["w"] not in got["design"]["dims"] and rect["h"] not in got["design"]["dims"]  # размерите му също
    # Само снимка отгоре: става (плоча), височината без снимка е по схема.
    flat = client.post("/jobs").json()["id"]
    client.put(f"/jobs/{flat}/photos/top.jpg", content=jpeg())
    plan = client.post(f"/jobs/{flat}/cad/read", json={}).json()
    assert [(q["id"], q["photo"]) for q in plan["overall"]] == [("L", "top"), ("W", "top"), ("H", None)]
    assert client.get(f"/jobs/{flat}/cad/question/H.png").status_code == 200
    # Без снимка отгоре: ясно съобщение.
    other = client.post("/jobs").json()["id"]
    client.put(f"/jobs/{other}/photos/front.jpg", content=jpeg())
    r = client.post(f"/jobs/{other}/cad/read", json={})
    assert r.status_code == 400 and "отгоре" in r.json()["detail"]


def test_abandoned_part_is_kept_for_the_owner(client, tmp_path, monkeypatch):
    """Детайл, изоставен в приложението (то трие задачата): снимките и прочетеното остават за проверка, най-много
    KEPT; моделите не."""
    import io
    import zipfile

    from app.cad import service

    monkeypatch.setattr(service, "kept_root", lambda: tmp_path / "kept")
    monkeypatch.setattr(service, "KEPT", 2)
    ids = []
    for _ in range(3):
        job = client.post("/jobs").json()["id"]
        for v in ("top", "front"):
            assert client.put(f"/jobs/{job}/photos/{v}.jpg", content=jpeg()).status_code == 200
        client.post(f"/jobs/{job}/cad/prepare")
        assert client.delete(f"/jobs/{job}").status_code == 200
        assert client.get(f"/jobs/{job}").status_code == 404  # самата задача я няма
        ids.append(job)
    kept = client.get("/admin/cad-kept").json()
    assert [k["id"] for k in kept] == ids[:0:-1]  # последните два, най-новият първи
    z = zipfile.ZipFile(io.BytesIO(client.get(f"/admin/cad-kept/{ids[-1]}.zip").content))
    assert {"top.jpg", "front.jpg", "cad/shots.json", "kept.json"} <= set(z.namelist())
    assert client.get(f"/admin/cad-kept/{ids[0]}.zip").status_code == 404


def test_outline_check_and_fix_by_tap(client):
    """Проверката на очертанията: снимката с изрязаното от нея и поправка с докосване върху детайла (MobileSAM), която
    важи при следващото четене; без точки - отново автоматичното."""
    import json

    from app import jobs

    job = client.post("/jobs").json()["id"]
    for v in ("top", "front"):
        assert client.put(f"/jobs/{job}/photos/{v}.jpg", content=jpeg()).status_code == 200
    r = client.get(f"/jobs/{job}/cad/outline/top.jpg")
    assert r.status_code == 200 and r.content[:3] == b"\xff\xd8\xff"
    assert client.post(f"/jobs/{job}/cad/outline/top", json={"points": [[0.5, 0.5], [0.1, 0.1, 0]]}).json()["ok"]
    shots = json.loads((jobs.job_dir(job) / "cad" / "shots.json").read_text(encoding="utf-8"))
    assert shots["top"]["by"] == "tap" and shots["top"]["points"] == [[0.5, 0.5], [0.1, 0.1, 0]]
    assert shots["front"]["by"] == "isnet"
    assert client.get(f"/jobs/{job}/cad/outline/top.jpg").status_code == 200  # с докоснатите точки
    assert client.post(f"/jobs/{job}/cad/read", json={}).status_code == 200  # пази поправеното (същата снимка)
    shots = json.loads((jobs.job_dir(job) / "cad" / "shots.json").read_text(encoding="utf-8"))
    assert shots["top"]["by"] == "tap"
    assert client.post(f"/jobs/{job}/cad/outline/top", json={"points": []}).json()["ok"]
    shots = json.loads((jobs.job_dir(job) / "cad" / "shots.json").read_text(encoding="utf-8"))
    assert shots["top"]["by"] == "isnet" and "points" not in shots["top"]
    assert client.post(f"/jobs/{job}/cad/outline/top", json={"points": [[1.5, 0.5]]}).status_code == 422
    assert client.post(f"/jobs/{job}/cad/outline/..%2Fx", json={"points": [[0.5, 0.5]]}).status_code in (400, 404)
    assert client.get(f"/jobs/{job}/cad/outline/bottom.jpg").status_code == 400  # няма такава снимка


def test_flat_part_from_top_and_bottom_only(client):
    """Плосък детайл (кука, пластина): само снимки отгоре и отдолу. Третият размер е дебелината (линията е върху
    чертежа, не върху снимка отстрани в ръка), детайлът е с една дебелина навсякъде и се пита за заоблянето на
    ръбовете отгоре и отдолу; 0 там значи остри ръбове (и 0 за отвора: няма отвор)."""
    job = client.post("/jobs").json()["id"]
    for v in ("top", "bottom"):
        assert client.put(f"/jobs/{job}/photos/{v}.jpg", content=jpeg()).status_code == 200
    plan = client.post(f"/jobs/{job}/cad/read", json={"flat": True}).json()
    assert [(q["id"], q["photo"]) for q in plan["overall"]] == [("L", "top"), ("W", "top"), ("H", None)]
    assert plan["overall"][2]["name"] == "Дебелина"
    assert client.get(f"/jobs/{job}/cad/question/H.png").content[:4] == b"\x89PNG"
    got = client.post(f"/jobs/{job}/cad/read", json={"L": 60, "W": 30, "H": 3, "flat": True}).json()
    assert got["design"]["flat"] and got["items"][0]["text"].startswith("Плосък детайл")
    edge = next(f for f in got["design"]["features"] if f["t"] == "fillet")
    assert edge["edges"] == "flat"
    hole = next(f for f in got["design"]["features"] if f.get("shape"))  # по снимката
    asked = {q["id"]: q for q in got["questions"]}
    assert edge["r"] in asked and asked[edge["r"]]["est"] is None  # не се вижда на снимка отгоре: мери се
    for q in got["questions"]:
        assert client.get(f"/jobs/{job}/cad/question/{q['id']}.png").status_code == 200
    values = {q["id"]: q["est"] for q in got["questions"] if q["est"] is not None}
    sharp = client.post(f"/jobs/{job}/cad/edit", json={"design": got["design"],
                                                      "op": {"values": values | {edge["r"]: 0, hole["w"]: 0, hole["h"]: 0}}}).json()
    assert sharp["design"]["flat"]  # остава плосък и след промяна
    built = client.post(f"/jobs/{job}/cad/build", json={"design": sharp["design"]}).json()["report"]["cad"]
    assert built["size_mm"] == [60.0, 30.0, 3.0]
    plate = 60 * 30 - (4 - math.pi) * 25 / 2  # два ъгъла R5, без отвор
    assert built["volume_mm3"] == pytest.approx(plate * 3, rel=2e-3)
    round_ = client.post(f"/jobs/{job}/cad/edit", json={"design": got["design"],
                                                       "op": {"values": values | {edge["r"]: 1.0}}}).json()
    rounded = client.post(f"/jobs/{job}/cad/build", json={"design": round_["design"]}).json()["report"]["cad"]
    assert rounded["size_mm"] == pytest.approx([60.0, 30.0, 3.0], abs=0.01)
    assert rounded["volume_mm3"] < built["volume_mm3"] - math.pi * 9 * 3 - 50  # с отвора и заоблените ръбове


def test_the_ready_example_is_a_job_with_all_its_photos_and_goes_through_the_same_steps(client):
    from app import jobs, main

    got = client.post("/jobs/example").json()
    job = got["job"]["id"]
    assert got["sizes"] == {"L": 60, "W": 50, "H": 50} and got["name"] and "компютър" in got["about"]
    names = {p.name for p in (jobs.job_dir(job) / "photos").iterdir()}
    assert names == {f"{v}.jpg" for v in ("top", "front", "back", "right", "left", "bottom")}
    assert client.get(f"/jobs/{job}").json()["state"] == "uploading"
    plan = client.post(f"/jobs/{job}/cad/read", json={}).json()
    assert {q["id"] for q in plan["overall"]} == {"L", "W", "H"}
    assert client.post("/jobs/example").json()["job"]["id"] != job  # всеки опит е нова задача
    assert client.delete(f"/jobs/{job}").status_code == 200 and not jobs.job_dir(job).exists()
    assert (main.EXAMPLES / "bracket" / "top.jpg").exists()  # трие се копието, не примерът


def test_without_the_example_files_the_server_says_so_and_leaves_no_job(client, tmp_path, monkeypatch):
    from app import jobs, main

    monkeypatch.setattr(main, "EXAMPLES", tmp_path / "none")
    before = jobs.count()
    r = client.post("/jobs/example")
    assert r.status_code == 503 and "Примерът" in r.json()["detail"]
    assert jobs.count() == before


def test_the_example_needs_a_profile_like_any_other_job(client):
    assert client.post("/jobs/example", headers={"Authorization": "Bearer x"}).status_code == 401
