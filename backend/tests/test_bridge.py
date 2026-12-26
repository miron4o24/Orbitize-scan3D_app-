"""Съединяването на частите на камерите през модел с научени особености (app/pipeline.py same_place) и опората на
обвивката от очертанията (app/fuse.py rim_support)."""

import sqlite3

import numpy as np
import pytest
import trimesh
from scipy.spatial.transform import Rotation

from app import fuse as F
from app import matches as MA
from app import mesh as M
from app import pipeline as P


def ring(n: int, turn: np.ndarray, scale: float, shift: np.ndarray, start: int = 0) -> M.Views:
    """n камери в кръг около началото, гледащи към него, в свят X' = scale * turn @ X + shift."""
    R, t, names = [], [], []
    for k in range(n):
        a = 2 * np.pi * k / 24
        C = np.array([3 * np.cos(a), 3 * np.sin(a), 1.0 + 0.05 * k])
        z = -C / np.linalg.norm(C)
        x = np.cross(z, [0, 0, 1.0])
        x /= np.linalg.norm(x)
        Rc = np.stack([x, np.cross(z, x), z]) @ turn.T
        R.append(Rc)
        t.append(-Rc @ (scale * turn @ C + shift))
        names.append(f"img_{start + k:04d}.jpg")
    return M.Views(np.array(R), np.array(t), np.tile([500.0, 500.0, 320.0, 240.0], (n, 1)), names)


def test_same_place_finds_the_similarity_despite_misplaced_frames():
    turn = Rotation.from_euler("xyz", [20, -35, 70], degrees=True).as_matrix()
    a = ring(12, np.eye(3), 1.0, np.zeros(3))
    b = ring(12, turn, 2.5, np.array([1.0, -2.0, 0.5]))
    # Седем от дванайсетте кадъра на b са на грешно място (повтаряща се шарка): на куп, с други посоки.
    wrong = Rotation.from_euler("z", 90, degrees=True).as_matrix()
    for k in range(5, 12):
        b.R[k] = b.R[k] @ wrong
        b.t[k] = b.t[5] + 0.01 * k
    s, R, t, names = P.same_place(a, b)
    assert names == a.names[:5]
    assert abs(s - 2.5) < 1e-6 and np.allclose(R, turn, atol=1e-6) and np.allclose(t, [1.0, -2.0, 0.5], atol=1e-6)


def test_same_place_needs_enough_frames_in_the_same_place():
    a = ring(12, np.eye(3), 1.0, np.zeros(3))
    b = ring(12, np.eye(3), 1.0, np.zeros(3))
    assert P.same_place(a, ring(3, np.eye(3), 1.0, np.zeros(3))) is None  # три общи кадъра
    assert P.same_place(a, ring(6, np.eye(3), 1.0, np.zeros(3), start=20)) is None  # нито един общ
    rng = np.random.default_rng(0)
    for k in range(3, 12):  # само три кадъра остават на място
        b.R[k] = Rotation.random(random_state=rng).as_matrix()
        b.t[k] = rng.normal(size=3) * 3
    assert P.same_place(a, b) is None


def test_rim_support_marks_where_the_outline_touches_a_ball():
    ball = trimesh.creation.icosphere(subdivisions=4, radius=1.0)
    K = np.array([[800.0, 0, 400], [0, 800.0, 400], [0, 0, 1]])
    R = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])  # камера на -y, гледа по +y
    C = np.array([0.0, -6.0, 0.0])
    sup = F.rim_support(ball, [(R, C, K, (0, 0, 800, 800))])
    y = ball.vertices[:, 1]
    # Очертанието на кълбо от разстояние 6 е кръгът y = -1/6; далеч от него (към и от камерата) няма опора.
    assert sup[np.abs(y + 1 / 6) < 0.05].mean() > 0.9
    assert not sup[np.abs(y + 1 / 6) > 0.35].any()


def test_rim_support_ignores_a_flat_top_seen_along_its_edge():
    can = trimesh.creation.cylinder(radius=1.0, height=1.0, sections=64)
    for _ in range(4):
        can = can.subdivide()
    K = np.array([[800.0, 0, 400], [0, 800.0, 400], [0, 0, 1]])
    R = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])
    C = np.array([0.0, -6.0, 0.5])  # на височината на капака: той се вижда като черта
    sup = F.rim_support(can, [(R, C, K, (0, 0, 800, 800))])
    x, y, z = can.vertices.T
    top = (z > 0.499) & (np.hypot(x, y) < 0.8)
    side = (np.abs(np.abs(x) - 1) < 0.02) & (np.abs(z) < 0.4) & (np.abs(y + 1 / 6) < 0.1)
    assert top.sum() > 50 and side.sum() > 10
    assert sup[top].mean() < 0.05  # капакът лежи по целия лъч: очертанието не казва къде е
    assert sup[side].mean() > 0.9  # заоблената страна се докосва


def test_path_runs_break_where_the_camera_jumps():
    views = ring(12, np.eye(3), 1.0, np.zeros(3))  # 15 градуса между съседните кадри
    assert P.path_runs(views) == [list(range(12))]
    # Кадри 6-8 са на грешно място (гледат обратно): пътят се къса преди и след тях.
    flip = Rotation.from_euler("z", 180, degrees=True).as_matrix()
    for k in (6, 7, 8):
        views.R[k] = views.R[k] @ flip
    assert P.path_runs(views) == [[0, 1, 2, 3, 4, 5], [6, 7, 8], [9, 10, 11]]
    # Липсващи кадри: след повече от PATH_GAP не се знае дали пътят е непрекъснат.
    far = M.Views(views.R[:3], views.t[:3], views.K[:3], ["img_0001.jpg", "img_0002.jpg", "img_0020.jpg"])
    assert P.path_runs(far) == [[0, 1], [2]]


def test_frame_numbers_come_from_the_names():
    assert P.frame_numbers(["img_0012.jpg", "img_0003.jpg"]) == [12, 3]
    assert P.frame_numbers(["b.jpg", "a.jpg"]) == [1, 0]


def test_levelled_stands_a_leaning_can_upright_without_moving_it_in_the_world(tmp_path):
    lean = Rotation.from_euler("x", 6, degrees=True).as_matrix()
    can = trimesh.creation.cylinder(radius=1.0, height=1.6, sections=48)
    mesh = trimesh.Trimesh(can.vertices @ lean.T + [0.3, 0.2, 1.0], can.faces, process=False)
    mesh.metadata["shapes"] = [{"kind": "round", "up": list(lean @ [0, 0, 1.0]), "share": 0.5},
                               {"kind": "flat", "up": [1.0, 0, 0], "share": 0.9}]  # встрани: не е "нагоре"
    to_up = Rotation.from_euler("zyx", [20, 30, 40], degrees=True).as_matrix()
    cloud = M.Cloud(mesh.vertices[::7].copy(), mesh.vertex_normals[::7].copy(), np.ones((len(mesh.vertices[::7]), 4)),
                    ground_z=0.2, to_up=to_up)
    out, turned = P.levelled(tmp_path, mesh, cloud)
    assert np.ptp(mesh.vertices[:, 2]) > 1.79  # наклонена: по-висока от височината си
    assert np.ptp(out.vertices[:, 2]) == pytest.approx(1.6, abs=1e-6)  # изправена: оста е точно нагоре
    assert np.allclose(out.vertices @ turned.to_up, mesh.vertices @ to_up, atol=1e-9)  # същото място в света
    assert np.allclose(turned.points @ turned.to_up, cloud.points @ to_up, atol=1e-9)
    # Без форма почти нагоре нищо не се върти.
    mesh.metadata["shapes"] = mesh.metadata["shapes"][1:]
    same, kept = P.levelled(tmp_path, mesh, cloud)
    assert same is mesh and kept is cloud


def outline_scene():
    """24 камери в кръг около дълъг Г-образен предмет (не е симетричен: очертанията му издават грешно сложена
    камера), с маските му при размера на маските в приложението."""
    from app import segment as SG

    views = ring(24, np.eye(3), 1.0, np.zeros(3))
    rng = np.random.default_rng(0)
    box = rng.uniform([-0.7, -0.2, -0.35], [0.7, 0.2, 0.35], (60000, 3))
    X = box[~((box[:, 0] > 0) & (box[:, 2] > 0))]  # без единия горен квадрант
    masks = {}
    for n, R, t, K in zip(views.names, views.R, views.t, views.K):
        x = X @ R.T + t
        u = np.round((K[0] * x[:, 0] / x[:, 2] + K[2]) / SG.MASK_SCALE).astype(int)
        v = np.round((K[1] * x[:, 1] / x[:, 2] + K[3]) / SG.MASK_SCALE).astype(int)
        m = np.zeros((480 // SG.MASK_SCALE, 640 // SG.MASK_SCALE), bool)
        m[v, u] = True
        masks[n] = m
    return views, masks


def test_outline_join_fits_a_misplaced_piece_and_leaves_out_a_wrong_one():
    views, masks = outline_scene()
    true = {n: (R, t) for n, R, t in zip(views.names, views.R, views.t)}
    join = P.OutlineJoin({n: true[n] for n in views.names[:12]}, masks, views.K[0])
    assert join.alone > 0.8
    # Частта от другата страна, пренесена с грешка в завъртането, мястото и мащаба (като през няколко общи кадъра).
    rest = {n: true[n] for n in views.names[12:20]}
    off = P.nudged(rest, np.array([4.0, -5.0, 8.0, 10.0, -8.0, 6.0, 10.0]), join.fine.center, join.fine.size)
    ok, before, after = join.add(off, wide=True)
    assert ok and after > before + 0.05 and after > join.alone - P.JOIN_WORSE
    far = max(np.linalg.norm(-R.T @ t - (-true[n][0].T @ true[n][1])) for n, (R, t) in off.items())
    near = max(np.linalg.norm(-join.poses[n][0].T @ join.poses[n][1] - (-true[n][0].T @ true[n][1])) for n in off)
    assert near < far  # и камерите са по-близо до верните си места (само по очертания - не съвсем на тях)
    # Кадри, сложени на местата на други, на четвърт кръг от тях (грешна част): там предметът се вижда тесен, а в
    # техните очертания е широк. Толкова не се поправя с нагласяне, и не остават.
    wrong = {a: true[b] for a, b in zip(views.names[20:], views.names[14:18])}
    agreed = join.agreement()
    ok, _, _ = join.add(wrong, wide=True)
    assert not ok and set(wrong).isdisjoint(join.poses) and join.agreement() == agreed


def write_model(d, views: M.Views, focal: float = 500.0):
    """Модел на COLMAP (cameras.bin, images.bin, без точки) с камерите `views` и една камера SIMPLE_RADIAL."""
    import struct

    d.mkdir(parents=True)
    with open(d / "cameras.bin", "wb") as f:
        f.write(struct.pack("<Q", 1) + struct.pack("<iiQQ", 1, 2, 640, 480) + struct.pack("<4d", focal, 320, 240, 0))
    with open(d / "images.bin", "wb") as f:
        f.write(struct.pack("<Q", len(views)))
        for i, (name, R, t) in enumerate(zip(views.names, views.R, views.t)):
            x, y, z, w = Rotation.from_matrix(R).as_quat()
            f.write(struct.pack("<I7dI", i + 1, w, x, y, z, *t, 1) + name.encode() + b"\0" + struct.pack("<Q", 0))


def solved(tmp_path, wrong: range = range(0)):
    """Части на SIFT от 13 и 7 кадъра (всяка в свой мащаб и посока) и научен модел на всичките 24; кадрите `wrong`
    от втората част са на грешно място в научения (повтаряща се шарка)."""
    work, learned = tmp_path / "work", tmp_path / "work" / "learned"
    all24 = ring(24, Rotation.from_euler("xyz", [5, -10, 30], degrees=True).as_matrix(), 1.7, np.array([0.3, 0, -1]))
    flip = Rotation.from_euler("z", 90, degrees=True).as_matrix()
    for k in wrong:
        all24.R[13 + k] = all24.R[13 + k] @ flip
        all24.t[13 + k] = all24.t[13] + 0.01 * k
    write_model(work / "sparse" / "incremental" / "0", ring(13, np.eye(3), 1.0, np.zeros(3)))
    piece = ring(20, Rotation.from_euler("z", 40, degrees=True).as_matrix(), 0.6, np.array([2.0, 1, 0]))
    write_model(work / "sparse" / "incremental" / "1", M.subset(piece, np.arange(20) >= 13), focal=470.0)
    write_model(learned / "0", all24)
    return work, learned


def test_the_learned_model_is_used_alone_when_every_sift_piece_has_its_frames_in_the_same_place_there(tmp_path):
    """The Rock върху черна кутия: частите на SIFT (13 и 7 кадъра, с различно фокусно разстояние) са изцяло на
    мястото си в научения модел на всички кадри. Съединени, кадрите на по-малката част се използваха с фокусното
    разстояние на основата (двойни очи); сам, научения модел е съгласуван."""
    work, learned = solved(tmp_path)
    assert P.confirmed(tmp_path, work, learned)
    assert P.read_views(work / "sparse" / "learned" / "0").names == P.read_views(learned / "0").names


def test_the_pieces_are_joined_when_the_learned_model_misplaces_frames_of_one(tmp_path):
    """Колонката върху подноса: 6 от 15-те кадъра на високия кръг на мястото си в научения модел. Той не се използва
    сам; частите се съединяват през него (bridge_pieces)."""
    work, learned = solved(tmp_path, wrong=range(2, 7))
    assert not P.confirmed(tmp_path, work, learned)
    assert not (work / "sparse" / "learned").exists()


def test_a_sift_piece_with_misplaced_frames_does_not_overrule_a_better_learned_model(tmp_path):
    """Фродо върху черна кутия: частта на SIFT с кадрите на лицето на грешно място (очертанията ѝ 60%), наученият
    модел вярно (93%). Частта се пренебрегва и наученият модел се използва сам; без маските, които да го покажат - не."""
    views, bool_masks = outline_scene()
    masks = {n: m.astype(np.uint8) * 255 for n, m in bool_masks.items()}
    work, learned = tmp_path / "work", tmp_path / "work" / "learned"
    write_model(learned / "0", views)
    piece = M.subset(views, np.arange(24) < 14)
    turn = Rotation.from_euler("y", 70, degrees=True).as_matrix()
    for k in range(4, 9):  # пет кадъра от частта: обърнати и изместени
        piece.R[k] = piece.R[k] @ turn
        piece.t[k] = piece.t[k] + np.array([0.8, -0.4, 0.5])
    write_model(work / "sparse" / "incremental" / "0", piece)
    write_model(work / "sparse" / "incremental" / "1", M.subset(views, np.arange(24) >= 16))
    assert P.outline_agreement(views, masks) > P.outline_agreement(piece, masks) + P.LEARNED_BETTER
    assert not P.confirmed(tmp_path, work, learned)  # без маски частта решава: съединяване
    assert P.confirmed(tmp_path, work, learned, masks)
    log = (tmp_path / "log.txt").read_text(encoding="utf-8")
    assert "with the pieces that disagree" in log


def test_learned_features_run_as_many_at_a_time_as_the_memory_holds(tmp_path, monkeypatch):
    """12 мрежи наведнъж не се събраха в паметта и резервният път отпадна точно където е нужен (носорог на гола маса, 26 от
    50 кадъра): пускат се колкото се събират, а при неуспех - пак с по-малко."""
    (tmp_path / "sparse" / "incremental").mkdir(parents=True)
    monkeypatch.setattr(P, "THREADS", "12")
    monkeypatch.setattr(P.guard, "free_gb", lambda: 2.5 + 6.5)
    monkeypatch.setattr(P, "bridge_pieces", lambda *a: None)
    ran = []

    def sh(step, argv):
        argv = [str(a) for a in argv]
        many = next((int(argv[i + 1]) for i, a in enumerate(argv) if a.endswith("num_threads") and "Mapper" not in a), None)
        ran.append((argv[1], many))
        if argv[1] == "matches_importer" and many > 2:
            raise P.Failed("Failed to allocate memory")

    names = [f"img_{i:04d}.jpg" for i in range(8)]
    P.learned_cameras(tmp_path, tmp_path, tmp_path, names, True, {}, sh)
    assert ran == [("feature_extractor", 2), ("matches_importer", 6), ("matches_importer", 3), ("matches_importer", 1), ("mapper", None)]
    assert "again with 3 at a time" in (tmp_path / "log.txt").read_text(encoding="utf-8")

    def none(step, argv):
        raise P.Failed("Failed to allocate memory")

    P.learned_cameras(tmp_path, tmp_path, tmp_path, names, True, {}, none)  # и с една не става: остават частите на SIFT
    assert "keeping SIFT" in (tmp_path / "log.txt").read_text(encoding="utf-8")


def test_the_solver_goes_on_from_joined_pieces(tmp_path, monkeypatch):
    """Слепените части още нямат връзки помежду си: алгоритъмът продължава от слепения модел (динозавър, 35 + 30 кадъра). Ако
    не успее, остава слепеният."""
    many, sparse, fails = {}, tmp_path / "sparse", []

    def put(d, n):
        d.mkdir(parents=True, exist_ok=True)
        (d / "images.bin").write_bytes(b"")
        many[d] = n

    def sh(step, argv):
        if argv[1] in fails:
            raise P.Failed(argv[1])
        put(argv[argv.index("--output_path") + 1], {"model_merger": 49, "bundle_adjuster": 49, "mapper": 50}[argv[1]])

    put(sparse / "incremental" / "0", 35)
    put(sparse / "incremental" / "1", 30)
    monkeypatch.setattr(P, "read_views", lambda d: range(many[d]))
    P.merge_pieces(tmp_path, tmp_path, tmp_path / "photos", sparse, "incremental", sh)
    made = sparse / "merged-incremental"
    assert many[made / "0"] == 49 and many[made / "1"] == 50
    P.shutil.rmtree(made)
    fails.append("mapper")
    P.merge_pieces(tmp_path, tmp_path, tmp_path / "photos", sparse, "incremental", sh)
    assert [d.name for d in made.iterdir()] == ["0"]


def test_the_camera_model_that_most_matches_fit_wins_among_the_nearly_complete(tmp_path, monkeypatch):
    """Динозавър: слепеният модел имаше един съгласен кадър повече (грешен), а на решението наведнъж пасваха повече
    съвпадения; огледалният също има много, но кадрите му не гледат към предмета."""
    outlines = {"glued": 0.3, "both": 0.4, "same": 0.5, "mirror": 0.9}
    monkeypatch.setattr(P, "read_views", lambda d: d.name)
    monkeypatch.setattr(P, "outline_agreement", lambda views, masks: outlines[views])
    row = lambda name, many, fits: (tmp_path / name, many, [name], fits)  # noqa: E731
    models = [row("glued", 47, 79734), row("both", 46, 83659), row("mirror", 16, 90000)]
    best, placed, stray = P.the_best(models, {})
    assert (best.name, placed, stray) == ("both", 46, ["both"])
    assert P.the_best([*models, row("same", 46, 83659)], {})[0].name == "same"  # равни: по очертанията
    assert P.the_best([], {}) == (None, 0, [])


def matched(path, names: list[str], points: dict, pairs: dict) -> None:
    """База като на COLMAP: names - кадрите по номер (от 1), points: {кадър: [n, k]}, pairs: {(кадър, кадър): [m, 2]}."""
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE images (image_id INTEGER PRIMARY KEY, name TEXT)")
    for table in ("keypoints", "descriptors"):
        con.execute(f"CREATE TABLE {table} (image_id INTEGER, rows INTEGER, cols INTEGER, data BLOB)")
    for table in ("matches", "two_view_geometries"):
        con.execute(f"CREATE TABLE {table} (pair_id INTEGER, rows INTEGER, cols INTEGER, data BLOB)")
    ids = {n: i + 1 for i, n in enumerate(names)}
    con.executemany("INSERT INTO images VALUES (?, ?)", [(i, n) for n, i in ids.items()])
    for n, q in points.items():
        con.execute("INSERT INTO keypoints VALUES (?, ?, ?, ?)", (ids[n], *q.shape, q.astype(np.float32).tobytes()))
    for (a, b), m in pairs.items():
        assert ids[a] < ids[b]
        m = np.array(m, np.uint32)
        con.execute("INSERT INTO two_view_geometries VALUES (?, ?, ?, ?)", (MA.PAIR_ID * ids[a] + ids[b], *m.shape, m.tobytes()))
    con.commit()
    con.close()


def test_the_matches_of_sift_and_of_the_learned_features_become_one(tmp_path):
    """Научените особености идват след тези на SIFT, а съвпаденията им - с техните нови номера; кадрите в двете бази може да
    са с различни номера."""
    at = lambda n, k: np.arange(n * k, dtype=float).reshape(n, k)  # noqa: E731
    matched(tmp_path / "sift.db", ["a", "b", "c"], {"a": at(5, 6), "b": at(4, 6), "c": at(3, 6)}, {("a", "b"): [[0, 1], [4, 3]]})
    matched(tmp_path / "learned.db", ["c", "b", "a"], {"a": 100 + at(2, 2), "b": 100 + at(3, 2), "c": 100 + at(2, 2)},
            {("b", "a"): [[2, 1]], ("c", "a"): [[0, 1]]})  # fmt: skip
    many = MA.both_matches(tmp_path / "sift.db", tmp_path / "learned.db", tmp_path / "both.db", tmp_path / "both.txt")
    assert many == 2
    assert (tmp_path / "both.txt").read_text() == "a b\n0 1\n4 3\n6 6\n\na c\n6 3\n\n"
    points, pairs = MA.found_matches(tmp_path / "both.db")
    assert not pairs and [len(points[n]) for n in "abc"] == [7, 7, 5]
    assert points["a"][:5] == pytest.approx(at(5, 6)[:, :2]) and points["a"][5:] == pytest.approx(100 + at(2, 2))


def test_without_the_databases_the_pieces_stay(tmp_path):
    (tmp_path / "sparse").mkdir()
    assert P.both_cameras(tmp_path, tmp_path, tmp_path, lambda *a: None) is None
    assert "together failed" in (tmp_path / "log.txt").read_text(encoding="utf-8") and not (tmp_path / "sparse" / "both").exists()


def seen(views: M.Views, n: int = 60) -> tuple[dict, dict]:
    """({кадър: пикселите на n точки около началото}, {(кадър, кадър): съвпаденията}) при тези камери."""
    X = np.random.default_rng(1).uniform(-0.6, 0.6, (n, 3))
    points = {}
    for name, R, t, (fx, fy, cx, cy) in zip(views.names, views.R, views.t, views.K):
        q = X @ R.T + t
        points[name] = np.c_[fx * q[:, 0] / q[:, 2] + cx, fy * q[:, 1] / q[:, 2] + cy]
    k, same = len(views), np.stack([np.arange(n)] * 2, 1)
    near = [(i, (i + d) % k) for i in range(k) for d in (1, 2, 3, 7)]
    return points, {(views.names[min(p)], views.names[max(p)]): same for p in near}


def test_a_frame_in_a_wrong_place_is_found_by_its_matches():
    views = ring(24, np.eye(3), 1.0, np.zeros(3))
    found = seen(views)
    flat = lambda q: (q - [320, 240]) / 500  # noqa: E731
    every = sum(len(m) for m in found[1].values())
    assert MA.fitting(views, [found], flat) == (every, set())
    assert MA.fitting(views, [found, found], flat) == (2 * every, set())  # двата вида особености
    R, t = views.R.copy(), views.t.copy()
    R[5], t[5] = R[17], t[17]  # от обратната страна: очертанието там е почти същото, огледално
    fits, lost = MA.fitting(M.Views(R, t, views.K, views.names), [found], flat)
    assert lost == {views.names[5]} and every - 8 * 60 <= fits < every - 7 * 60
    few = {k: m[: MA.FIT_LEAST - 1] for k, m in found[1].items()}  # без достатъчно съвпадения нищо не се казва
    assert MA.fitting(M.Views(R, t, views.K, views.names), [(found[0], few)], flat) == (0, set())


@pytest.mark.parametrize("camera", [(2, 640, 480, (500.0, 320.0, 240.0, 0.06)), (4, 640, 480, (500.0, 510.0, 320.0, 240.0, 0.05, -0.02, 0.001, 0.002))])
def test_the_lens_distortion_is_undone(camera):
    x, y = np.random.default_rng(0).uniform(-0.6, 0.6, (2, 200))
    q = np.stack(P.distort(camera[0], camera[3], x, y), 1)
    assert np.allclose(P.straight(camera, q), np.c_[x, y], atol=1e-6)


def test_a_frame_that_lands_elsewhere_each_time_is_left_out(tmp_path, monkeypatch):
    """Решава се по няколко пъти от различно начало: кадърът без опора е всеки път другаде, а сбъркано цяло решение не
    изхвърля верните кадри."""
    views = ring(24, np.eye(3), 1.0, np.zeros(3))
    points, pairs = seen(views)
    matched(tmp_path / "db.db", views.names, points, pairs)
    matched(tmp_path / "learned.db", views.names, {}, {})

    def sh(step, argv):
        if argv[1] != "mapper":
            return
        seed = int(argv[argv.index("--Mapper.random_seed") + 1])
        t = views.t.copy()
        t[7] += [0.6 * (seed + 1), 0, 0]
        if seed == 2:
            t[12:] += np.random.default_rng(3).normal(size=(12, 3))
        write_model(argv[argv.index("--output_path") + 1] / "0", M.Views(views.R, t, views.K, views.names))

    monkeypatch.setattr(P, "colmap_prefixes", lambda: ("a", "b"))
    out = P.both_cameras(tmp_path, tmp_path, tmp_path, sh)
    assert out == tmp_path / "sparse" / "both" / "0" and (out / P.UNSTEADY).read_text() == views.names[7]
    monkeypatch.setattr(P.M, "consistent_frames", lambda v, masks, scale: np.ones(len(v), bool))
    ((d, many, stray, fits),) = P.judged(tmp_path, [out], dict.fromkeys(views.names, np.zeros((4, 4))), P.matches_in(tmp_path))
    assert (d, many, stray) == (out, 23, [views.names[7]]) and fits >= 60 * (len(pairs) - 8)
    assert views.names[7] in (tmp_path / "log.txt").read_text(encoding="utf-8")
