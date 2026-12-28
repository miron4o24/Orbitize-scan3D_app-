"""Проба на ИИ модела от видео върху истински видеа от телефон на предмети с точно 3D сканиране (NAVI на Google,
https://navidataset.github.io): истинска ръка, маса, светлина и компресия, за разлика от рисуваните кадри на
video_test.py. Пуска целия път на приложението (app/ai.py) върху видеото и сравнява модела с точната форма, със същите
мерки. Нищо в приложението и в data не се променя.

python navi_test.py <папка на набора> <папка за пробата> <предмет>/<сцена>... (rate:<проба>: само сравнението)
"""

import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageOps
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import seen_score as SS  # noqa: E402
import video_test as VT  # noqa: E402  (слага и backend в пътя)

from app import ai as AI  # noqa: E402
from app import motion as MO  # noqa: E402
from app import pipeline as P  # noqa: E402

EXTRA = 2.0  # част от модела на повече от толкова (% от размера) от точната форма е излишна (парче маса, петно)


def rotation(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])  # fmt: skip


def frames_per_second(video: Path) -> float:
    r = subprocess.run([P.FFMPEG, "-hide_banner", "-i", str(video)], capture_output=True, text=True, errors="replace")
    return float(re.search(r"([\d.]+) fps", r.stderr)[1])


def camera_path(scene: Path) -> tuple[np.ndarray, np.ndarray]:
    """(номер на кадъра във видеото, центърът на камерата в координатите на сканирания предмет)."""
    rows = {}
    for a in json.loads((scene / "annotations.json").read_text()):
        c = a["camera"]
        rows[int(re.search(r"(\d+)", a["filename"])[1])] = -rotation(c["q"]).T @ np.asarray(c["t"], float)
    at = sorted(rows)
    return np.array(at, float), np.array([rows[k] for k in at])


def upright(scan: trimesh.Trimesh, up: np.ndarray) -> np.ndarray:
    """4 x 4: сканираният предмет изправен (z нагоре), с размер 100, стъпил на 0, както в video_test.load_object."""
    R = np.asarray(P.M.rotation_to(up))
    V = scan.vertices @ R.T
    lo, hi = V.min(0), V.max(0)
    s = 100 / (hi - lo).max()
    N = np.eye(4)
    N[:3, :3] = s * R
    N[:3, 3] = -s * np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
    return N


def icp(M: np.ndarray, X: np.ndarray, T: np.ndarray, steps: int) -> tuple[np.ndarray, float]:
    """Точките X на модела върху точната форма T, по най-близките в двете посоки (само в едната мащабът избягва).
    Връща и колко далеч е моделът от 85% от точната форма."""
    size = np.cbrt(np.linalg.det(M[:3, :3]))
    tree = cKDTree(T)
    for _ in range(steps):
        Q = was = VT.moved(M, X)
        a, i = cKDTree(Q).query(T, workers=-1)
        b, j = tree.query(Q, workers=-1)
        p, q = a <= np.quantile(a, 0.85), b <= np.quantile(b, 0.8)  # парче маса или липсващо място не тегли
        M = VT.similarity(np.r_[X[i[p]], X[q]], np.r_[T[p], T[j[q]]])
        k = np.cbrt(np.linalg.det(M[:3, :3])) / size
        if not 0.8 < k < 1.25 or np.abs(VT.moved(M, X) - was).max() < 0.003:
            break
    a, _ = cKDTree(VT.moved(M, X)).query(T, workers=-1)
    return M, float(np.sort(a)[: int(0.85 * len(a))].mean())


def base_up(mesh: trimesh.Trimesh) -> np.ndarray:
    """Нагоре по плоското дъно на готовия модел (записан е в осите на камерите): най-голямата равна стена е долу."""
    n, w = mesh.face_normals, mesh.area_faces
    off = (mesh.triangles_center * n).sum(1) / mesh.scale
    _, i = np.unique(np.round(np.c_[n * 200, off * 500]).astype(int), axis=0, return_inverse=True)
    i = np.ravel(i)
    on = i == np.argmax(np.bincount(i, w))
    return -np.average(n[on], axis=0, weights=w[on])


def aligned(mesh: trimesh.Trimesh, truth: tuple) -> tuple[np.ndarray, float]:
    """(4 x 4: моделът върху точната форма, без камерите; колко е далеч). И двата са изправени: търси се само посоката
    около отвесната ос."""
    rng = np.random.default_rng(0)
    X, _ = VT.samples(mesh, 60_000)
    T = truth[0][truth[0][:, 2] > 3]
    few_x, few_t = X[rng.permutation(len(X))[:2500]], T[rng.permutation(len(T))[:2500]]
    cx, ct = few_x.mean(0), few_t.mean(0)
    s = math.sqrt(((few_t - ct) ** 2).sum() / ((few_x - cx) ** 2).sum())
    best = None
    for turn in range(0, 360, 15):
        c, d = math.cos(math.radians(turn)), math.sin(math.radians(turn))
        M = np.eye(4)
        M[:3, :3] = s * np.array([[c, -d, 0], [d, c, 0], [0, 0, 1]])
        M[:3, 3] = ct - M[:3, :3] @ cx
        M, far = icp(M, few_x, few_t, 25)
        if best is None or far < best[1]:
            best = (M, far)
    M, _ = icp(best[0], few_x, few_t, 200)  # докато спре: дълго тяло с наклонено "нагоре" се върти бавно
    return icp(M, X, T[rng.permutation(len(T))[:30_000]], 60)


def extra(mesh: trimesh.Trimesh, M: np.ndarray, truth: tuple) -> float:
    """Дял от повърхността на модела, на който точната форма няма нищо (повече от EXTRA % от нея)."""
    Q = VT.moved(M, VT.samples(mesh, 60_000)[0])
    d, _ = cKDTree(truth[0]).query(Q[Q[:, 2] > 3], workers=-1)
    return float((d > EXTRA).mean())


def one(data: Path, home: Path, which: str) -> None:
    name, scene_name = which.split("/", 1)
    scene = next(p for p in sorted((data / name).iterdir()) if p.name.startswith(scene_name) and (p / "video.mp4").exists())
    tag = f"{name}__{'-'.join(scene.name.split('-')[:3])}"
    job = home / "runs" / tag
    shutil.rmtree(job, ignore_errors=True)
    (job / "photos").mkdir(parents=True)
    shutil.copy(scene / "video.mp4", job / P.VIDEO)
    scan = trimesh.load(next((data / name / "3d_scan").glob("*.obj")), process=False, force="mesh")
    kept: dict = {}
    fused, texture, finish = P.fused_surface, P.photo_texture, P.finish

    def seen(work, dense, views, cloud, *more):
        kept["views"] = views
        (work / "dmaps").mkdir(exist_ok=True)  # приложението ги трие, а оценката на видимата част ги иска
        for p in dense.glob("depth*.dmap"):
            os.link(p, work / "dmaps" / p.name)
        mesh = fused(work, dense, views, cloud, *more)
        if mesh is not None:
            kept["fused"] = trimesh.Trimesh(mesh.vertices @ cloud.to_up, mesh.faces, process=False)
        return mesh

    def textured(job_, work, photos, best, out, cloud, *more):
        kept["final"] = trimesh.Trimesh(out.vertices @ cloud.to_up, out.faces, process=False)
        kept["up"] = cloud.to_up[2]
        return texture(job_, work, photos, best, out, cloud, *more)

    P.fused_surface, P.photo_texture, P.finish = seen, textured, lambda job_, mesh: {}
    began = time.time()
    try:
        report = AI.run(job, "single", True, lambda s: None, lambda step, argv: VT.tool(job, argv), lambda s: None)
    finally:
        P.fused_surface, P.photo_texture, P.finish = fused, texture, finish
    spent = time.time() - began
    if "final" not in kept:
        VT.say(f"{tag}: no model from all the frames ({report}), {spent:.0f} s; see {job / 'log.txt'}")
        return
    times = json.loads((job / MO.FRAME_TIMES).read_text())
    at, eyes = camera_path(scene)
    fps, views = frames_per_second(scene / "video.mp4"), kept["views"]
    index = np.array([times[n] * fps for n in views.names])
    ok = (index >= at[0]) & (index <= at[-1])
    real = np.stack([np.interp(index, at, eyes[:, k]) for k in range(3)], 1)
    S = VT.similarity(views.centers[ok], real[ok])
    N = upright(scan, S[:3, :3] @ kept["up"] / np.linalg.norm(S[:3, :3] @ kept["up"]))
    exact = trimesh.Trimesh(VT.moved(N, scan.vertices), scan.faces, process=False)
    truth = VT.samples(exact, 300_000)
    (job / "up.json").write_text(json.dumps(kept["up"].tolist()))
    away = np.median(np.linalg.norm(VT.moved(N @ S, views.centers[ok]) - VT.moved(N, real[ok]), axis=1))
    VT.say(f"{tag}: {spent:.0f} s, {report.get('photos_used')} of {report.get('photos_total')} frames, cameras off by "
           f"{away:.2f}% ({ok.sum()} compared), object {report.get('object_width')} of the frame")  # fmt: skip
    exact.export(job / "exact.ply")
    for label in ("fused", "final"):  # преди сравнението: при грешка в него моделът остава
        if label in kept:
            kept[label].export(job / f"{label}.ply")
    rate(job, truth, exact)


def rate(job: Path, truth: tuple | None = None, exact: trimesh.Trimesh | None = None) -> None:
    """Сравнението на записаните модели на пробата с точната форма."""
    if exact is None:
        exact = trimesh.load(job / "exact.ply", process=False)
        truth = VT.samples(exact, 300_000)
    rows = [("exact scan", exact)]
    final = trimesh.load(job / "final.ply", process=False)
    if (job / "up.json").exists():
        ups = [np.array(json.loads((job / "up.json").read_text()))]
    else:  # стара проба: по плоското дъно, но фигурка с крачета може да се окаже с тях нагоре
        ups = [base_up(final), -base_up(final)]
    turns = [np.asarray(P.M.rotation_to(up)) for up in ups]
    if len(turns) > 1:
        turns.sort(key=lambda R: aligned(trimesh.Trimesh(final.vertices @ R.T, final.faces, process=False), truth)[1])
    R = turns[0]
    for label in ("fused", "final"):
        if not (job / f"{label}.ply").exists():
            continue
        mesh = trimesh.load(job / f"{label}.ply", process=False)
        mesh.vertices = mesh.vertices @ R.T
        M, _ = aligned(mesh, truth)
        s = VT.score(mesh, M, truth)
        VT.say(f"{job.name} | {label:6} | off {s['off']:.3f}% | off90 {s['off90']:.2f}% | within0.5 {s['within']:.1%} | "
               f"turn {s['turn']:.2f} deg | extra {extra(mesh, M, truth):.1%} | {len(mesh.faces)} faces")  # fmt: skip
        rows.append((label, trimesh.Trimesh(VT.moved(M, mesh.vertices), mesh.faces, process=False)))
        np.savez(job / f"align_{label}.npz", M=M)
    SS.rate(job)
    VT.sheet(rows, job / "sheet.png")
    strip(job, sorted(p.name for p in (job / "photos").glob("*.jpg")))


def strip(job: Path, names: list[str], n: int = 620) -> None:
    """Три кадъра от видеото вляво от картинката с моделите."""
    frames = []
    for k in (0, len(names) // 3, 2 * len(names) // 3):
        with Image.open(job / "photos" / names[k]) as im:
            frames.append(np.asarray(ImageOps.pad(ImageOps.exif_transpose(im).convert("RGB"), (n, n))))
    models = np.asarray(Image.open(job / "sheet.png").convert("RGB"))
    Image.fromarray(np.hstack([np.vstack(frames), models])).save(job.parent / f"{job.name}.jpg", quality=88)


if __name__ == "__main__":
    data, home = (Path(p).resolve() for p in sys.argv[1:3])
    for which in sys.argv[3:]:
        try:
            if which.startswith("rate:"):  # само сравнението на вече направен модел
                rate(home / "runs" / which[5:])
                continue
            one(data, home, which)
        except Exception as e:  # noqa: BLE001 - следващото видео
            traceback.print_exc()
            VT.say(f"{which}: failed ({e!r})")
    VT.say("all done")
