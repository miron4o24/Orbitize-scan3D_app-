"""Проба на ИИ модела от видео върху предмети с известна точна форма (scripts/video-test.ps1 го пуска на сървъра).

За всеки предмет (Google Scanned Objects, CC BY 4.0): рисува на процесора 50 кадъра като от обиколка с телефон, пуска
истинската обработка на приложението (app/ai.py) върху тях и после пробва начини за по-остра форма върху същите
кадри. Всеки модел се сравнява с точната форма: колко далеч е (% от размера) и с колко градуса се различава посоката
на повърхността (това е детайлът: нос, коса, гънки). Нищо в приложението и в data не се променя.

python video_test.py <папка за пробата> <предмет>...
"""

import json
import os
import subprocess
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

W, H = 1080, 1920
FRAMES = 50
SS = 2  # всеки пиксел е осреднен от SS x SS
CLOTH = 520.0  # ширина на шарената кърпа (предметът е 100)
LIGHT = np.array([0.4, -0.5, 1.0]) / np.linalg.norm([0.4, -0.5, 1.0])
FILL = np.array([-0.8, 0.3, 0.5]) / np.linalg.norm([-0.8, 0.3, 0.5])
SHADOW, SHADOW_HALF = 1500, 130.0


# --- Рисуване -------------------------------------------------------------------------------------------------------


def raster(uvz: np.ndarray, faces: np.ndarray, w: int, h: int, cull: bool = True):
    """z-буфер: (стена или -1, барицентрични b1, b2 върху екрана) за всеки пиксел. uvz: (n, 3) пиксел и дълбочина;
    1/z е линейно по екрана."""
    inv = 1.0 / uvz[:, 2]
    depth = np.zeros((h, w), np.float32)
    face = np.full((h, w), -1, np.int32)
    b1s, b2s = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
    T = uvz[faces]
    e1, e2 = T[:, 1, :2] - T[:, 0, :2], T[:, 2, :2] - T[:, 0, :2]
    area = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    lo = np.floor(T[:, :, :2].min(1)).astype(int)
    hi = np.ceil(T[:, :, :2].max(1)).astype(int)
    lo, hi = np.maximum(lo, 0), np.minimum(hi, [w - 1, h - 1])
    # Гледаните отпред стени (y надолу: отрицателна площ) и с поне един пиксел.
    ok = (area < -1e-9 if cull else np.abs(area) > 1e-9) & (hi >= lo).all(1) & (T[:, :, 2] > 1e-6).all(1)
    for f in np.flatnonzero(ok):
        (x0, y0), (x1, y1) = lo[f], hi[f]
        x = np.arange(x0, x1 + 1) + 0.5 - T[f, 0, 0]
        y = (np.arange(y0, y1 + 1) + 0.5 - T[f, 0, 1])[:, None]
        b1 = (x * e2[f, 1] - y * e2[f, 0]) / area[f]
        b2 = (y * e1[f, 0] - x * e1[f, 1]) / area[f]
        a, b, c = inv[faces[f]]
        z = a + b1 * (b - a) + b2 * (c - a)
        part = np.s_[y0 : y1 + 1, x0 : x1 + 1]
        m = (b1 >= 0) & (b2 >= 0) & (b1 + b2 <= 1) & (z > depth[part])
        if m.any():
            depth[part][m], face[part][m] = z[m], f
            b1s[part][m], b2s[part][m] = b1[m], b2[m]
    return face, b1s, b2s, depth


def bilinear(img: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Стойностите на изображението в (x, y) пиксела, повтарящо се извън него."""
    h, w = img.shape[:2]
    x, y = x - 0.5, y - 0.5
    xi, yi = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    fx, fy = (x - xi)[:, None].astype(np.float32), (y - yi)[:, None].astype(np.float32)
    at = lambda i, j: img[(yi + j) % h, (xi + i) % w].astype(np.float32)  # noqa: E731
    return (at(0, 0) * (1 - fx) + at(1, 0) * fx) * (1 - fy) + (at(0, 1) * (1 - fx) + at(1, 1) * fx) * fy


def look(eye: np.ndarray, at: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(R, t) като в COLMAP: x надясно, y надолу, z напред."""
    f = (at - eye) / np.linalg.norm(at - eye)
    r = np.cross(f, [0, 0, 1.0])
    r /= np.linalg.norm(r)
    R = np.stack([r, np.cross(f, r), f])
    return R, -R @ eye


def cloth() -> np.ndarray:
    """Шарена кърпа: много петна с различен размер, за да се намират лесно общи точки."""
    rng, n = np.random.default_rng(1), 2048
    im = Image.new("RGB", (n, n), (205, 196, 180))
    d = ImageDraw.Draw(im)
    for r in (120, 60, 30, 14, 7):
        for _ in range(int(9e5 / r**2)):
            x, y = rng.integers(0, n, 2)
            q, p = r * rng.uniform(0.5, 1), rng.uniform(0.3, 1)
            draw = d.ellipse if rng.random() < 0.5 else d.rectangle
            draw([x - q, y - q * p, x + q, y + q * p], fill=tuple(int(v) for v in rng.integers(40, 235, 3)))
    return np.asarray(im)


def load_object(src: Path) -> dict:
    m = trimesh.load(src / "meshes" / "model.obj", process=False, force="mesh")
    V = np.array(m.vertices)
    V = (V - (V.min(0) + V.max(0)) / 2) * 100 / np.ptp(V, 0).max()
    V[:, 2] -= V[:, 2].min()
    F = np.array(m.faces)
    weld = trimesh.Trimesh(V, F, process=True)
    N = np.asarray(weld.vertex_normals)[cKDTree(weld.vertices).query(V)[1]]
    tex = np.asarray(Image.open(src / "materials" / "textures" / "texture.png").convert("RGB"))
    return {"V": V, "F": F, "N": N, "uv": np.asarray(m.visual.uv), "tex": tex}


def light_view(P: np.ndarray) -> np.ndarray:
    """Точки в картата на сянката: пиксел и дълбочина от светлината (успоредни лъчи)."""
    r = np.cross(LIGHT, [0, 0, 1.0])
    r /= np.linalg.norm(r)
    d = np.cross(-LIGHT, r)
    s = SHADOW / (2 * SHADOW_HALF)
    return np.stack([(P @ r + SHADOW_HALF) * s, (P @ d + SHADOW_HALF) * s, 1000 - P @ LIGHT], -1)


def shadow_map(o: dict) -> np.ndarray:
    face, b1, b2, _ = raster(light_view(o["V"]), o["F"], SHADOW, SHADOW, cull=False)
    z = light_view(o["V"])[:, 2][o["F"]]
    out = np.full(face.shape, np.inf, np.float32)
    m = face >= 0
    t = z[face[m]]
    out[m] = t[:, 0] + b1[m] * (t[:, 1] - t[:, 0]) + b2[m] * (t[:, 2] - t[:, 0])
    return out


def path(o: dict) -> list[tuple]:
    """Две обиколки (ниска и висока) с леко трептене на ръката: (R, t, K) за всеки кадър."""
    rng, n = np.random.default_rng(1), FRAMES
    wob = np.stack([np.convolve(w, np.ones(3) / 3, "same") for w in rng.normal(0, 1, (5, n))], 1)
    V, fx = o["V"], (W / 2) / np.tan(np.radians(37.4) / 2)
    ctr = np.array([0, 0, V[:, 2].max() * 0.47])
    r0 = max(np.ptp(V[:, :2], 0).max() * 1.05, V[:, 2].max() * 0.8) * fx / (0.52 * W)
    out = []
    for i in range(n):
        f = i / n
        az, el = 4 * np.pi * f, np.radians((50 if f >= 0.5 else 18) + 2 * wob[i, 0])
        r = r0 * (1 + 0.04 * wob[i, 1])
        eye = ctr + r * np.array([np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.sin(el)])
        out.append((*look(eye, ctr + wob[i, 2:] * 1.5), (fx, fx, W / 2, H / 2)))
    return out


def frame(o: dict, cam: tuple, sh: np.ndarray, floor: np.ndarray, seed: int, shiny: float = 0.25) -> np.ndarray:
    R, t, (fx, fy, cx, cy) = cam
    w, h = W * SS, H * SS
    V, F, eye = o["V"], o["F"], -R.T @ t
    X = V @ R.T + t
    uvz = np.stack([(fx * X[:, 0] / X[:, 2] + cx) * SS, (fy * X[:, 1] / X[:, 2] + cy) * SS, X[:, 2]], -1)
    face, b1, b2, inv = raster(uvz, F, w, h)
    img = np.full((h * w, 3), 0.33, np.float32)

    def shade(P, n, albedo, spec):
        q = light_view(P)
        lit = np.zeros(len(P), np.float32)
        for i in (-2, 0, 2):
            for j in (-2, 0, 2):
                a = np.clip((q[:, 0] + i).astype(int), 0, SHADOW - 1)
                b = np.clip((q[:, 1] + j).astype(int), 0, SHADOW - 1)
                lit += sh[b, a] > q[:, 2] - 1.2
        lit /= 9
        v = eye - P
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        dif = 0.38 * (0.6 + 0.4 * n[:, 2]) + 0.62 * np.maximum(n @ LIGHT, 0) * lit + 0.25 * np.maximum(n @ FILL, 0)
        col = (albedo / 255.0) ** 2.2 * dif[:, None]
        if spec:
            for l, k, p in ((LIGHT, 0.5 * lit, 40), (FILL, 0.25, 25)):
                half = l + v
                half /= np.linalg.norm(half, axis=1, keepdims=True)
                col = col + (spec * k * np.maximum((n * half).sum(1), 0) ** p)[:, None]
        return col

    face, b1, b2, inv = face.ravel(), b1.ravel(), b2.ravel(), inv.ravel()
    th, tw = o["tex"].shape[:2]
    for part in np.array_split(np.flatnonzero(face >= 0), 8):
        T = F[face[part]]
        # Барицентричните по екрана -> по повърхността (перспектива).
        iz = 1.0 / uvz[:, 2][T]
        g = np.stack([1 - b1[part] - b2[part], b1[part], b2[part]], 1) * iz
        g /= g.sum(1, keepdims=True)
        P, n, uv = ((a[T] * g[:, :, None]).sum(1) for a in (V, o["N"], o["uv"]))
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
        img[part] = shade(P, n, bilinear(o["tex"], uv[:, 0] * tw, (1 - uv[:, 1]) * th), shiny)
    for part in np.array_split(np.flatnonzero(face < 0), 12):
        px = np.stack([((part % w + 0.5) / SS - cx) / fx, ((part // w + 0.5) / SS - cy) / fy, np.ones(len(part))], 1)
        ray = px @ R
        down = ray[:, 2] < -1e-6
        part, ray = part[down], ray[down]
        P = eye + ray * (-eye[2] / ray[:, 2])[:, None]
        on = np.abs(P[:, :2]).max(1) < CLOTH / 2
        part, P = part[on], P[on]
        if len(part):
            n = np.tile([0, 0, 1.0], (len(P), 1))
            at = (P[:, :2] / CLOTH + 0.5) * len(floor)
            img[part] = shade(P, n, bilinear(floor, at[:, 0], at[:, 1]), 0)
    out = (np.clip(img, 0, 1) ** (1 / 2.2) * 255).reshape(H, SS, W, SS, 3).mean((1, 3))
    rng = np.random.default_rng(seed)
    out += rng.normal(0, 3, (H, W, 1)) + rng.normal(0, 1.5, (H, W, 3))
    return out.clip(0, 255).astype(np.uint8)


def draw(args) -> None:
    src, i, out = args
    o = load_object(src)
    with np.load(out.parent.parent / "scene.npz") as z:
        sh, floor = z["shadow"], z["floor"]
    Image.fromarray(frame(o, path(o)[i], sh, floor, i)).save(out, quality=93)


# --- Сравнение с точната форма --------------------------------------------------------------------------------------


def similarity(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """4 x 4: най-доброто мащабиране, завъртане и отместване на точките A върху B (Umeyama)."""
    a, b = A.mean(0), B.mean(0)
    U, S, Vt = np.linalg.svd((B - b).T @ (A - a) / len(A))
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / ((A - a) ** 2).sum(1).mean()
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = s * R, b - s * R @ a
    return M


def moved(M: np.ndarray, X: np.ndarray) -> np.ndarray:
    return X @ M[:3, :3].T + M[:3, 3]


def samples(mesh: trimesh.Trimesh, n: int = 200_000) -> tuple[np.ndarray, np.ndarray]:
    P, f = trimesh.sample.sample_surface(mesh, n, seed=0)
    return np.asarray(P), np.asarray(mesh.face_normals)[f]


def settle(M: np.ndarray, mesh: trimesh.Trimesh, truth: tuple) -> np.ndarray:
    """Подравняването, уточнено по повърхностите (ICP): камерите го дават само приблизително."""
    P, _ = samples(mesh, 40_000)
    tree = cKDTree(truth[0])
    for _ in range(40):
        Q = moved(M, P)
        d, i = tree.query(Q, workers=-1)
        ok = (d <= np.quantile(d, 0.85)) & (Q[:, 2] > 3)
        M = similarity(P[ok], truth[0][i[ok]])
    return M


def score(mesh: trimesh.Trimesh, M: np.ndarray, truth: tuple) -> dict:
    """off: медианното разстояние от точната форма до модела; off90: деветдесетият персентил; within: дял на точната
    форма до 0,5% от модела; turn: средната разлика в посоката на повърхността, в градуси. Без дъното (невидимо)."""
    P, n = samples(mesh, 1_500_000)  # гъсто: разстоянието между точките е под грешката, която се мери
    P, n = moved(M, P), n @ M[:3, :3].T
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    T, N = truth
    seen = T[:, 2] > 3
    d, i = cKDTree(P).query(T[seen], workers=-1)
    turn = np.degrees(np.arccos(np.clip((n[i] * N[seen]).sum(1), -1, 1)))
    return {"off": float(np.median(d)), "off90": float(np.quantile(d, 0.9)), "within": float((d < 0.5).mean()),
            "turn": float(turn.mean())}  # fmt: skip


def sheet(rows: list[tuple[str, trimesh.Trimesh]], out: Path, n: int = 620) -> None:
    """Всеки модел в сиво от три посоки, един до друг."""
    tiles = []
    for name, mesh in rows:
        V, F = np.asarray(mesh.vertices), np.asarray(mesh.faces)
        col = []
        for az, el in ((-60, 12), (30, 12), (150, 30)):
            a, e = np.radians(az), np.radians(el)
            f = -np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)])
            r = np.cross(f, [0, 0, 1.0])
            r /= np.linalg.norm(r)
            C = np.stack([r, np.cross(f, r), f])
            X = (V - [0, 0, 50]) @ C.T
            T = X[F]
            nn = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
            size = np.linalg.norm(nn, axis=1)
            shade = 40 + 200 * np.abs(nn @ np.array([-0.4, -0.5, -0.77])) / np.maximum(size, 1e-12)
            k = np.maximum(1, np.ceil(size / 2 * (n / 125) ** 2 * 5)).astype(int)
            at = np.repeat(np.arange(len(F)), k)
            u = np.random.default_rng(0).random((len(at), 2))
            s = np.sqrt(u[:, 0])
            g = np.stack([1 - s, s * (1 - u[:, 1]), s * u[:, 1]], 1)
            Q = (T[at] * g[:, :, None]).sum(1)
            x, y = (((Q[:, k] / 125 + 0.5) * n).astype(int).clip(0, n - 1) for k in (0, 1))
            order = np.argsort(-Q[:, 2])
            img = np.full(n * n, 255, np.uint8)
            img[(y * n + x)[order]] = shade[at][order].clip(0, 255)
            col.append(img.reshape(n, n))
        tile = Image.fromarray(np.vstack(col))
        ImageDraw.Draw(tile).text((8, 6), name, fill=0)
        tiles.append(np.asarray(tile))
    Image.fromarray(np.hstack(tiles)).save(out)


# --- Пробата --------------------------------------------------------------------------------------------------------


def say(text: str) -> None:
    print(f"RESULT {text}", flush=True)


LOW = {"creationflags": subprocess.BELOW_NORMAL_PRIORITY_CLASS} if os.name == "nt" else {}


def tool(job: Path, argv: list, limit: int = 3600) -> None:
    with open(job / "log.txt", "a", encoding="utf-8", errors="replace") as log:
        log.write(f"\n[{time.strftime('%H:%M:%S')}] $ {' '.join(map(str, argv))}\n")
        log.flush()
        rc = subprocess.run([str(a) for a in argv], stdout=log, stderr=subprocess.STDOUT, cwd=job, timeout=limit,
                            **LOW).returncode  # fmt: skip
    for f in job.rglob("*-*.log"):  # OpenMVS пише собствени дневници
        f.unlink(missing_ok=True)
    if rc:
        from app import pipeline as P

        raise P.Failed(f"exit code {rc}")


# Сливане с по-малко заглаждане: константите на app/fuse.py, сменени само за този процес.
SHARP_FUSE = """import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from app import fuse as F
F.BLUR, F.SMOOTH_PASSES = 0.8, 2
F.fuse(*map(Path, sys.argv[2:6]))
"""
# име: (от коя форма, още настройки на RefineMesh)
REFINE = {
    "refine half r0.2": ("now", ["--resolution-level", "1", "--max-views", "6", "--regularity-weight", "0.2"]),
    "refine half r0.1": ("now", ["--resolution-level", "1", "--max-views", "6", "--regularity-weight", "0.1"]),
    "refine full r0.2": ("now", ["--resolution-level", "0", "--max-views", "5", "--regularity-weight", "0.2"]),
    "refine full r0.4": ("now", ["--resolution-level", "0", "--max-views", "5", "--regularity-weight", "0.4"]),
    "less smooth + full r0.2": ("less smooth", ["--resolution-level", "0", "--max-views", "5",
                                                 "--regularity-weight", "0.2"]),  # fmt: skip
}


def one(home: Path, name: str) -> None:
    from app import ai as AI
    from app import pipeline as P

    src, job = home / "objects" / name, home / "runs" / name
    photos = job / "photos"
    photos.mkdir(parents=True, exist_ok=True)
    o = load_object(src)
    cams = path(o)
    began = time.time()
    names = [f"img_{i + 1:04d}.jpg" for i in range(FRAMES)]
    if len(list(photos.glob("*.jpg"))) < FRAMES:  # от предишно пускане: същите са
        np.savez(job / "scene.npz", shadow=shadow_map(o), floor=cloth())
        with ProcessPoolExecutor(5) as pool:
            list(pool.map(draw, [(src, i, photos / n) for i, n in enumerate(names)]))
        say(f"{name}: {FRAMES} frames drawn in {time.time() - began:.0f} s")

    truth_mesh = trimesh.Trimesh(o["V"], o["F"], process=False)
    truth = samples(truth_mesh, 300_000)
    shapes: dict[str, trimesh.Trimesh] = {}  # в координатите на камерите
    times: dict[str, float] = {}
    original = P.fused_surface

    def fused(work, dense, views, cloud, hull, sh, *more):
        t = time.time()
        mesh = original(work, dense, views, cloud, hull, sh, *more)
        times["fusing"] = time.time() - t
        if mesh is not None:
            shapes["now"] = trimesh.Trimesh(mesh.vertices @ cloud.to_up, mesh.faces, process=False)
            try:
                out = work / "sharp.ply"
                sh("fusing depth, less smooth", [sys.executable, "-c", SHARP_FUSE, ROOT, dense, work / "fuse_inputs.npz",
                                                  work / P.CROPS, out])  # fmt: skip
                m = trimesh.load(out, force="mesh")
                shapes["less smooth"] = trimesh.Trimesh(m.vertices @ cloud.to_up, m.faces, process=False)
            except Exception as e:
                say(f"{name}: less smooth failed ({e})")
        return mesh

    dense, kept = job / "work" / "dense", job / "shapes"
    kept.mkdir(exist_ok=True)
    if (dense / "dense.mvs").exists() and (kept / "now.ply").exists():  # от предишно пускане
        shapes = {f.stem: trimesh.load(f, force="mesh", process=False) for f in kept.glob("*.ply")}
        say(f"{name}: today's model from the previous run")
    else:
        finish = P.finish
        P.fused_surface = fused
        P.finish = lambda job, mesh: {}  # истинският изтрива work, а той трябва за пробите по-долу
        began = time.time()
        try:
            report = AI.run(job, "single", True, lambda s: None, lambda step, argv: tool(job, argv), lambda s: None)
        finally:
            P.fused_surface, P.finish = original, finish
        say(f"{name}: today's model in {time.time() - began:.0f} s (with the extra fusing), "
            f"{report.get('photos_used')} of {report.get('photos_total')} frames")  # fmt: skip
        if "now" not in shapes:
            say(f"{name}: no fused surface; see {job / 'log.txt'}")
            return
        for k, m in shapes.items():
            m.export(kept / f"{k}.ply")
    views = P.read_views(dense / "sparse")
    eyes = np.array([-cams[names.index(n)][0].T @ cams[names.index(n)][1] for n in views.names])
    M = similarity(views.centers, eyes)
    say(f"{name}: cameras off by {np.median(np.linalg.norm(moved(M, views.centers) - eyes, axis=1)):.3f}")
    M = settle(M, shapes["now"], truth)

    def tell(label: str) -> None:
        s = score(shapes[label], M, truth)
        say(f"{name} | {label:24} | off {s['off']:.3f}% | off90 {s['off90']:.2f}% | within0.5 {s['within']:.1%} | "
            f"turn {s['turn']:.2f} deg | {len(shapes[label].faces)} faces | {times.get(label, 0):.0f} s")  # fmt: skip

    for label in [k for k in ("now", "less smooth") if k in shapes]:
        tell(label)
    for label, (start, options) in REFINE.items():
        if start not in shapes:
            continue
        key = label.replace(" ", "_").replace("+", "and")
        began = time.time()
        try:
            shapes[start].export(dense / f"in_{key}.ply")
            tool(job, ["RefineMesh", "-w", dense, "-i", dense / "dense.mvs", "-m", dense / f"in_{key}.ply",
                       "-o", dense / f"out_{key}.ply", "--decimate", "1", "--close-holes", "0", *options], 2400)  # fmt: skip
            m = trimesh.load(dense / f"out_{key}.ply", force="mesh")
            if not np.isfinite(m.vertices).all():
                raise ValueError("vertices are not finite")
            shapes[label], times[label] = m, time.time() - began
            tell(label)
        except Exception as e:
            say(f"{name} | {label}: failed after {time.time() - began:.0f} s ({e!r})")
    rows = [("exact shape", truth_mesh)]
    rows += [(k, trimesh.Trimesh(moved(M, m.vertices), m.faces, process=False)) for k, m in shapes.items()]
    sheet(rows, home / f"{name}.png")
    say(f"{name}: picture in {home / (name + '.png')}")


def check(home: Path, name: str) -> None:
    """Бърза проверка преди дългата работа: рисуването съвпада ли с камерите и има ли RefineMesh."""
    import shutil

    from app import single3d

    if not shutil.which("RefineMesh"):
        raise SystemExit("RefineMesh is not next to DensifyPointCloud")
    if not single3d.ready():
        raise SystemExit("the AI model is not installed on this server (tools\\triposr)")
    began = time.time()
    o = load_object(home / "objects" / name)
    R, t, K = cam = path(o)[0]
    img = frame(o, cam, shadow_map(o), cloth(), 0)
    X = o["V"] @ R.T + t
    u, v = K[0] * X[:, 0] / X[:, 2] + K[2], K[1] * X[:, 1] / X[:, 2] + K[3]
    Image.fromarray(img).save(home / "check.jpg", quality=90)
    say(f"check: one frame in {time.time() - began:.0f} s, object {np.ptp(u):.0f} x {np.ptp(v):.0f} px of {W} x {H}, "
        f"inside: {((u > 0) & (u < W) & (v > 0) & (v < H)).mean():.0%}")  # fmt: skip


if __name__ == "__main__":
    home = Path(sys.argv[1]).resolve()
    began = time.time()
    check(home, sys.argv[2])
    for name in sys.argv[2:]:
        try:
            one(home, name)
        except Exception as e:
            traceback.print_exc()
            say(f"{name}: failed ({e!r})")
    say(f"all done in {(time.time() - began) / 60:.0f} min")
