"""Проба на инженерния режим върху сложни детайли с известна точна форма (само на сървъра, в tools/videotest).

За всеки детайл (CadQuery): шест снимки като с телефон (перспектива, меки сенки, дървена маса), истинското четене и
строене на приложението (app/cad/service.py) с измерени само трите общи размера и сравнение с точната форма: IoU е
общият обем към целия (1 е съвпадение), p95 - колко далеч е повърхността в 95% от точките (мм). "мерки": същото, но
всеки попитан размер е този на детайла, най-близък до оценката (както го дава шублерът).

python cad_bench.py <папка> draw|run|sheet [детайл...]
"""

import json
import math
import os
import shutil
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import video_test as VT  # noqa: E402  (слага и backend в пътя)

from app import guard  # noqa: E402

SHOTS = ("top", "front", "back", "right", "left", "bottom")
SIZE = (1500, 2000)
F35 = 26.0


# --- Детайлите ------------------------------------------------------------------------------------------------------


def parts() -> dict:
    """{име: (тяло, размерите му за шублера, цвят)}; лежи на Z = 0, началото е в ъгъла."""
    import cadquery as cq

    def at(x, y, z=0.0):
        return cq.Workplane("XY", origin=(x, y, z))

    out = {}

    b = at(40, 30).rect(80, 60).extrude(6).edges("|Z").fillet(4)
    b = b.union(at(40, 30).circle(12).extrude(20)).union(at(40, 30).rect(70, 4).extrude(14))
    b = b.cut(at(40, 30, -1).circle(6).extrude(30))
    b = b.cut(at(40, 30, -1).rect(66, 46, forConstruction=True).vertices().circle(2.5).extrude(10))
    out["boss_plate"] = (b, [80, 60, 20, 6, 24, 12, 5, 70, 4, 14, 8, 7, 5, 28], (200, 203, 208))

    b = at(45, 30).rect(90, 60).extrude(25).edges("|Z").fillet(5)
    b = b.cut(at(45, 30, 3).rect(85, 55).extrude(30).edges("|Z").fillet(2.5))
    for x in (12, 78):
        for y in (12, 48):
            b = b.union(at(x, y, 2).circle(3.5).extrude(7)).cut(at(x, y, 4).circle(1.5).extrude(10))
    b = b.union(at(55, 30, 2).rect(2, 56).extrude(13))
    b = b.cut(cq.Workplane("XY").box(12, 10, 6).translate((30, 0, 12)))
    out["enclosure"] = (b, [90, 60, 25, 22, 2.5, 7, 3, 12, 6, 13, 2, 85, 55, 9, 10, 54, 24, 5], (60, 62, 66))

    b = at(50, 15).rect(100, 30).extrude(12)
    b = b.union(cq.Workplane("XZ", origin=(50, 30, 30)).circle(25).extrude(30))
    b = b.union(at(50, 15).rect(50, 30).extrude(30))
    b = b.cut(cq.Workplane("XZ", origin=(50, 31, 30)).circle(12.5).extrude(32))
    b = b.cut(at(12, 15, -1).slot2D(14, 8).extrude(20)).cut(at(88, 15, -1).slot2D(14, 8).extrude(20))
    out["pillow_block"] = (b, [100, 30, 55, 12, 50, 25, 14, 8, 30, 5], (120, 128, 138))

    b = at(30, 25).rect(60, 50).extrude(5).union(at(2.5, 25).rect(5, 50).extrude(50))
    for y in (2, 48):
        g = cq.Workplane("XZ", origin=(0, y + 2, 0)).polyline([(5, 5), (45, 5), (5, 40)]).close().extrude(4)
        b = b.union(g)
    b = b.cut(cq.Workplane("YZ", origin=(-1, 25, 28)).circle(11).extrude(10))
    b = b.cut(cq.Workplane("YZ", origin=(-1, 25, 28)).rect(31, 31, forConstruction=True).vertices().circle(1.7).extrude(10))
    b = b.cut(at(35, 25, -1).rect(24, 26, forConstruction=True).vertices().circle(2.5).extrude(10))
    out["motor_bracket"] = (b, [60, 50, 5, 4, 45, 40, 22, 28, 3.4, 5, 9.5, 12.5, 24, 26, 23, 13, 12, 43.5], (226, 120, 40))

    b = at(40, 40).circle(40).extrude(8).union(at(40, 40).circle(20).extrude(25))
    b = b.cut(at(40, 40, -1).circle(10).extrude(30)).cut(at(40, 51, -1).rect(6, 4).extrude(30))
    b = b.cut(at(40, 40, -1).polarArray(30, 0, 360, 6).circle(3.3).extrude(12))
    b = b.cut(at(40, 40, 4).polarArray(30, 0, 360, 6).circle(5.5).extrude(4))
    out["flange_hub"] = (b, [80, 25, 8, 40, 20, 6.6, 11, 60, 4, 17, 6, 2, 21, 10, 14, 25, 55, 66, 70], (176, 180, 186))

    b = at(40, 25).rect(80, 50).extrude(30)
    b = b.cut(at(40, 25, 18).rect(44, 28).extrude(13).edges("|Z").fillet(5))
    b = b.cut(at(40, 25, 10).rect(20, 14).extrude(20).edges("|Z").fillet(3))
    b = b.cut(at(40, 25, -1).rect(66, 36, forConstruction=True).vertices().circle(2.75).extrude(40))
    b = b.cut(at(40, 25, 24).rect(66, 36, forConstruction=True).vertices().circle(4.75).extrude(10))
    b = b.cut(cq.Workplane("XZ", origin=(0, 10, 0)).pushPoints([(20, 15), (40, 15), (60, 15)]).circle(4).extrude(11))
    out["pocket_block"] = (b, [80, 50, 30, 12, 20, 44, 28, 14, 5, 3, 5.5, 9.5, 6, 8, 10, 7, 18, 11, 30, 15], (188, 190, 194))

    b = cq.Workplane("XY").box(45, 30, 30, centered=(False, False, False)).translate((30, 0, 0))
    b = b.intersect(cq.Workplane("XZ", origin=(0, 30, 0)).moveTo(0, 0).lineTo(60, 0).threePointArc((75, 15), (60, 30))
                    .lineTo(0, 30).close().extrude(30))
    b = b.cut(cq.Workplane("XY").box(35, 12, 40, centered=(False, True, False)).translate((40, 15, -1)))
    b = b.union(cq.Workplane("YZ", origin=(0, 15, 15)).circle(9).extrude(31))
    b = b.cut(cq.Workplane("XZ", origin=(60, 31, 15)).circle(5).extrude(32))
    out["clevis"] = (b, [75, 30, 18, 10, 15, 12, 35, 9, 6, 45], (150, 152, 158))

    n, r0, r1 = 24, 23.5, 28.0
    pts = []
    for k in range(n):
        a = 2 * math.pi * k / n
        for da, r in ((-0.30, r0), (-0.16, r1), (0.16, r1), (0.30, r0)):
            t = a + da * 2 * math.pi / n
            pts.append((28 + r * math.cos(t), 28 + r * math.sin(t)))
    b = cq.Workplane("XY").polyline(pts).close().extrude(10).union(at(28, 28).circle(12.5).extrude(20))
    b = b.cut(at(28, 28, -1).circle(5).extrude(30)).cut(at(28, 28, 7).circle(20).circle(12.5).extrude(5))
    out["gear_hub"] = (b, [56, 20, 10, 25, 40, 3, 13], (214, 214, 206))

    b = at(35, 25).rect(70, 50).extrude(5)
    for k in range(8):
        b = b.union(at(35, 1.25 + k * (47.5 / 7), 4).rect(70, 2.5).extrude(18))
    b = b.cut(at(35, 25, -1).rect(12, 60).extrude(4))
    out["heat_sink"] = (b, [70, 50, 22, 5, 17, 2.5, 6.79, 4.29, 12, 3, 9.29, 16.08, 22.87], (52, 54, 58))

    b = at(50, 35).rect(100, 70).extrude(8).edges("|Z").fillet(10)
    b = b.union(at(32, 38, 7).slot2D(40, 22, 90).extrude(10))
    b = b.union(at(72, 38, 7).circle(16).extrude(16)).cut(at(72, 38, 12).circle(12).extrude(20))
    b = b.union(at(72, 38, 11).circle(4).extrude(8)).cut(at(32, 38, 12).slot2D(28, 10, 90).extrude(20))
    b = b.cut(at(50, 35, -1).rect(84, 54, forConstruction=True).vertices().circle(3).extrude(20))
    b = b.cut(at(52, 8, 5).rect(30, 6).extrude(10))
    out["cover_plate"] = (b, [100, 70, 23, 8, 10, 40, 22, 9, 32, 24, 11, 15, 12, 28, 5, 6, 3, 30, 16, 38, 72, 21], (70, 104, 168))

    # Това, което хората най-често печатат: кутия за електроника с тънки стени, капак с по-тясна долна част, стойка за
    # телефон с наклонен гръб и скоба за кабел.
    b = at(50, 35).rect(100, 70).extrude(35).edges("|Z").fillet(3)
    b = b.cut(at(50, 35, 2).rect(96.8, 66.8).extrude(40).edges("|Z").fillet(1.4))
    for x in (7, 93):
        for y in (7, 63):
            b = b.union(at(x, y, 1).circle(3).extrude(27)).cut(at(x, y, 12).circle(1.25).extrude(30))
    b = b.cut(cq.Workplane("XY").box(8, 12, 6).translate((0, 35, 12)))
    b = b.cut(cq.Workplane("XZ", origin=(70, 75, 18)).circle(4).extrude(10))
    for k in range(5):
        b = b.cut(at(30 + 10 * k, 35, -1).slot2D(30, 3, 90).extrude(5))
    out["thin_box"] = (b, [100, 70, 35, 1.6, 2, 33, 96.8, 66.8, 6, 2.5, 7, 28, 16, 12, 9, 29, 8, 18, 30, 3, 10, 20], (228, 228, 224))

    b = at(40, 40, 18).rect(80, 80).extrude(6).edges("|Z").fillet(8).union(at(40, 40).rect(50, 50).extrude(19))
    b = b.cut(at(40, 40, -1).rect(42, 42).extrude(17)).union(at(40, 40, 4).rect(44, 3).extrude(15))
    b = b.cut(at(40, 40, -1).rect(62, 62, forConstruction=True).vertices().circle(2.75).extrude(40))
    b = b.cut(at(40, 40, 21).rect(62, 62, forConstruction=True).vertices().circle(5).extrude(10))
    out["cap"] = (b, [80, 24, 6, 18, 50, 42, 4, 16, 3, 20, 5.5, 10, 9, 62, 8, 15, 19, 12, 38.5], (206, 60, 48))

    b = cq.Workplane("XZ", origin=(0, 60, 0)).polyline([(0, 0), (80, 0), (80, 6), (47.7, 6), (24.4, 56), (18.9, 56), (42.2, 6), (12, 6), (12, 14),
                                                        (6, 14), (6, 6), (0, 6)]).close().extrude(60)  # fmt: skip
    b = b.cut(at(27, 30, -1).slot2D(24, 10, 90).extrude(10)).cut(at(66, 30, -1).circle(7).extrude(10))
    out["phone_stand"] = (b, [80, 60, 56, 6, 12, 14, 8, 5.5, 24, 10, 14, 27, 66, 18, 23, 42.2, 47.7, 18.9, 24.4], (66, 132, 88))

    b = at(30, 8).rect(60, 16).extrude(4).union(cq.Workplane("XZ", origin=(30, 16, 4)).circle(11).extrude(16))
    b = b.cut(at(30, 8, -20).rect(80, 40).extrude(20)).cut(cq.Workplane("XZ", origin=(30, 17, 4)).circle(8).extrude(20))
    b = b.cut(at(30, 8, -1).rect(16, 40).extrude(5)).cut(at(30, 8, -1).rect(46, 0.001, forConstruction=True).vertices().circle(2.25).extrude(10))
    out["cable_clip"] = (b, [60, 16, 15, 4, 22, 16, 3, 4.5, 7, 46, 8, 11, 19, 38], (238, 190, 60))
    return out


def mesh_of(solid) -> trimesh.Trimesh:
    vs, fs = solid.val().tessellate(0.03, 0.12)
    m = trimesh.Trimesh(np.array([(v.x, v.y, v.z) for v in vs]), np.array(fs), process=True)
    trimesh.repair.fix_normals(m)
    m.apply_translation(-m.bounds[0])
    return m


# --- Снимките -------------------------------------------------------------------------------------------------------


def lights(n: int = 14) -> list[tuple[np.ndarray, float]]:
    """Посоки на светлината: прозорец (няколко близки посоки, мека сянка) и небе от всички страни (по ъглите е тъмно)."""
    rng = np.random.default_rng(4)
    main = np.array([0.45, 0.35, 0.82])
    out = [(main + rng.normal(0, 0.09, 3), 0.52 / 6) for _ in range(6)]
    for k in range(n):
        a, z = 2.39996 * k, (k + 0.5) / n * 0.9 + 0.1
        r = math.sqrt(1 - z * z)
        out.append((np.array([r * math.cos(a), r * math.sin(a), z]), 0.62 / n))
    return [(d / np.linalg.norm(d), w) for d, w in out]


def lit(V: np.ndarray, F: np.ndarray, P: np.ndarray, N: np.ndarray, res: int = 700) -> np.ndarray:
    """Осветеността 0..1 на точките P с нормали N от детайла (V, F): сума по посоките, със сенките."""
    total = np.zeros(len(P), np.float32)
    c, half = V.mean(0), float(np.linalg.norm(np.ptp(V, 0))) * 0.62
    for d, w in lights():
        r = np.cross(d, [0, 0, 1.0]) if abs(d[2]) < 0.99 else np.array([1.0, 0, 0])
        r /= np.linalg.norm(r)
        u = np.cross(-d, r)
        s = res / (2 * half)

        def to(X, r=r, u=u, d=d, s=s):
            return np.stack([((X - c) @ r + half) * s, ((X - c) @ u + half) * s, 1e4 - (X - c) @ d], -1)

        uvz = to(V)
        face, b1, b2, _ = VT.raster(uvz, F, res, res, cull=False)
        zmap = np.full(face.shape, np.inf, np.float32)
        m = face >= 0
        t = uvz[:, 2][F[face[m]]]
        zmap[m] = t[:, 0] + b1[m] * (t[:, 1] - t[:, 0]) + b2[m] * (t[:, 2] - t[:, 0])
        q = to(P + 0.02 * half / 10 * N)
        xi, yi = np.clip(q[:, 0].astype(int), 0, res - 1), np.clip(q[:, 1].astype(int), 0, res - 1)
        out = (q[:, 0] < 0) | (q[:, 1] < 0) | (q[:, 0] >= res) | (q[:, 1] >= res)
        seen = out | (q[:, 2] <= zmap[yi, xi] + 0.012 * half)
        total += w * seen * np.maximum(0.0, N @ d) * 1.35
    return total


def pose(mesh: trimesh.Trimesh, name: str, seed: int, fill: float = 0.5) -> tuple:
    """Детайлът, обърнат за снимката `name`, и телефонът над него: (V, F, точките на снимката, eye, Rc, f, rng)."""
    from app.cad.photos import MOVE, rot

    rng = np.random.default_rng(seed)
    R = rot("z", float(rng.uniform(-6, 6))) @ MOVE[name]
    V = (mesh.vertices - mesh.bounds.mean(0)) @ R.T
    V[:, 2] -= V[:, 2].min()
    F = np.asarray(mesh.faces)
    W, H = SIZE
    f = F35 * math.hypot(W, H) / 43.27
    top, span = float(V[:, 2].max()), float(max(np.ptp(V[:, 0]) / W, np.ptp(V[:, 1]) / H * 0.9) * W)
    zc = top + max(span * f / (fill * W), 130.0)  # телефонът не слиза под 13 см (не може да фокусира)
    V[:, :2] += rng.uniform(-0.03, 0.03, 2) * W * zc / f
    tilt = np.radians(rng.normal(0, 0.8, 2))  # нивелирът пуска до около градус
    Rc = rot("x", math.degrees(tilt[0])) @ rot("y", math.degrees(tilt[1]))
    eye = np.array([0, 0, zc])
    C = (V - eye) @ Rc.T
    uvz = np.stack([W / 2 + f * C[:, 0] / -C[:, 2], H / 2 - f * C[:, 1] / -C[:, 2], -C[:, 2]], -1)
    return V, F, uvz, eye, Rc, f, rng


def true_heights(mesh: trimesh.Trimesh, name: str, seed: int) -> np.ndarray:
    """Височината над масата (мм) на всеки пиксел на снимката."""
    V, F, uvz, eye, Rc, f, _ = pose(mesh, name, seed)
    W, H = SIZE
    face, _, _, iz = VT.raster(uvz, F, W, H, cull=False)
    yy, xx = np.mgrid[0:H, 0:W]
    ray = np.stack([(xx + 0.5 - W / 2) / f, -(yy + 0.5 - H / 2) / f, -np.ones((H, W))], -1) @ Rc
    return np.where(face >= 0, eye[2] + ray[..., 2] / np.maximum(iz, 1e-9), 0.0).astype(np.float32)


def seed_of(part: str, shot: str) -> int:
    return SHOTS.index(shot) + 10 * len(part)


def snap(mesh: trimesh.Trimesh, name: str, color, seed: int) -> Image.Image:
    V, F, uvz, eye, Rc, f, rng = pose(mesh, name, seed)
    W, H = SIZE
    zc = eye[2]
    face, b1, b2, iz = VT.raster(uvz, F, W, H, cull=False)
    on = face >= 0
    yy, xx = np.mgrid[0:H, 0:W]
    ray = np.stack([(xx + 0.5 - W / 2) / f, -(yy + 0.5 - H / 2) / f, -np.ones((H, W))], -1) @ Rc
    P = np.where(on[..., None], eye + ray / np.maximum(iz, 1e-9)[..., None], eye + ray * (zc / -ray[..., 2:]))
    N = np.zeros((H, W, 3))
    N[...] = [0, 0, 1.0]
    vn = smooth_normals(V, F)
    k = face[on]
    n = vn[k, 0] * (1 - b1[on] - b2[on])[:, None] + vn[k, 1] * b1[on][:, None] + vn[k, 2] * b2[on][:, None]
    N[on] = n / np.maximum(np.linalg.norm(n, axis=1), 1e-9)[:, None]
    L = lit(V, F, P.reshape(-1, 3), N.reshape(-1, 3)).reshape(H, W)
    X = P[..., 0], P[..., 1]
    grain = np.sin(X[1] / 1.1 + np.sin(X[0] / 17.0) * 3) * 11 + np.sin(X[1] / 0.31 + X[0] / 60) * 5
    wood = np.array([168, 128, 92.0]) + grain[..., None] * np.array([1.0, 0.85, 0.7])
    h = (eye + 0 * P) - P
    h = h / np.linalg.norm(h, axis=2, keepdims=True) + np.array([0.45, 0.35, 0.82])
    h /= np.linalg.norm(h, axis=2, keepdims=True)
    spec = np.maximum(0, (N * h).sum(2)) ** 40 * 26 * on
    img = np.where(on[..., None], np.asarray(color, float), wood) * np.clip(L, 0.03, 1.2)[..., None] ** 0.8 + spec[..., None]
    img += rng.normal(0, 2.2, img.shape)
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.8))


def smooth_normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Нормалите на ъглите на всяка стена: средно само от стените под 30 градуса до нея (острите ръбове са остри)."""
    m = trimesh.Trimesh(V, F, process=False)
    fn, w = m.face_normals, m.area_faces
    out = np.repeat(fn[:, None], 3, 1)
    for v, faces in enumerate(m.vertex_faces):
        fs = faces[faces >= 0]
        near = fn[fs] @ fn[fs].T > 0.866
        avg = (near[..., None] * (fn[fs] * w[fs, None])[None]).sum(1)
        avg /= np.maximum(np.linalg.norm(avg, axis=1), 1e-9)[:, None]
        for f, a in zip(fs, avg):
            out[f, F[f] == v] = a
    return out


def draw(args) -> str:
    home, name = args
    solid, _, color = parts()[name]
    m = mesh_of(solid)
    job = home / name
    (job / "photos").mkdir(parents=True, exist_ok=True)
    m.export(job / "truth.stl")
    from tests.cad_photos import exif

    for s in SHOTS:
        snap(m, s, color, seed_of(name, s)).save(job / "photos" / f"{s}.jpg", quality=93, exif=exif(F35))
    return name


# --- Четене, строене, сравнение --------------------------------------------------------------------------------------


def solid_of(m: trimesh.Trimesh):
    from app.cad.relief import to_manifold

    return to_manifold(m.vertices, m.faces)


def compare(got: trimesh.Trimesh, truth: trimesh.Trimesh) -> dict:
    """Най-доброто от четирите завъртания, които пазят размерите (началото на осите е избор на четенето)."""
    from scipy.spatial import ConvexHull, cKDTree

    A, best = solid_of(truth), None
    c = truth.bounds.mean(0)
    turns = []
    if abs(truth.extents[0] / truth.extents[1] - 1) < 0.02:  # зъбно колело: как е завъртяно на масата е без значение
        if ConvexHull(truth.vertices[:, :2]).volume / np.prod(truth.extents[:2]) < 0.85:
            turns = list(range(2, 90, 2))

    def turn(t):
        return trimesh.transformations.rotation_matrix(math.radians(t), [0, 0, 1])[:3, :3]

    def tried(R):
        g = got.copy()
        g.vertices = g.vertices @ R.T
        g.vertices += c - g.bounds.mean(0)
        B = solid_of(g)
        return (A ^ B).volume() / max((A + B).volume(), 1e-9), g

    for R in (np.diag([1, 1, 1]), np.diag([-1, -1, 1]), np.diag([1, -1, -1]), np.diag([-1, 1, -1]), turn(90), turn(-90)):
        best = max(best, tried(R), key=lambda q: q[0]) if best else tried(R)
    if turns:
        most = max(turns, key=lambda t: tried(turn(t))[0])
        for t in np.arange(most - 1.6, most + 1.7, 0.4):
            best = max(best, tried(turn(t)), key=lambda q: q[0])
    i, g = best
    a, b = trimesh.sample.sample_surface(truth, 20000, seed=1)[0], trimesh.sample.sample_surface(g, 20000, seed=1)[0]
    d = np.r_[cKDTree(b).query(a)[0], cKDTree(a).query(b)[0]]
    return {"iou": round(float(i), 3), "p95": round(float(np.percentile(d, 95)), 2)}


def answer(d: dict, f: dict, truth: trimesh.Trimesh) -> float | None:
    """Отговорът на въпроса за дълбочината на елемента: от повърхността, от която се мери (design.depth_of)."""
    from app.cad import design as D

    deep, base = depth_of(d, f, truth), D.base_of(d, f)
    under = depth_of(d, base, truth) if base else 0.0
    if deep is None or under is None:
        return None
    if f.get("thick"):
        return D.total(d, f["axis"]) - deep
    return max(under - deep if f.get("up") else deep - under, 0.0)


def depth_of(d: dict, f: dict, truth: trimesh.Trimesh) -> float | None:
    """Колко под стената е детайлът в мястото на елемента (без издатините и джобовете в него)."""
    from shapely.geometry import Polygon

    from app.cad import design as D
    from app.cad import levels as LV

    size = {"x": D.total(d, "x"), "y": D.total(d, "y"), "z": D.total(d, "z")}
    axis = f["axis"]
    a, b = D.plane_axes(axis)
    if f["t"] == "layer":
        area = Polygon([(0, 0), (size[a], 0), (size[a], size[b]), (0, size[b])])
    else:
        area = LV.feature_polygon(d, f)
    on_it = [g["id"] for g in d["features"] if g.get("on") == f["id"] and not (g["t"] == "hole" and not g.get("depth"))]
    for i in {*(f.get("islands") or []), *on_it}:
        g = next((q for q in d["features"] if q["id"] == i), None)
        q = LV.feature_polygon(d, g) if g else None
        if area is not None and q is not None:
            area = area.difference(q.buffer(0.6))
    area = None if area is None else area.buffer(-0.5)
    if area is None or area.is_empty:
        return None
    rng = np.random.default_rng(1)
    x0, y0, x1, y1 = area.bounds
    from shapely.geometry import Point

    pts = [q for q in np.c_[rng.uniform(x0, x1, 900), rng.uniform(y0, y1, 900)] if area.contains(Point(q))][:200]
    if len(pts) < 5:
        return None
    k, ia, ib = "xyz".index(axis), "xyz".index(a), "xyz".index(b)
    up = f.get("side", "+") == "+"
    o = np.zeros((len(pts), 3))
    o[:, [ia, ib]] = pts
    o[:, k] = size[axis] + 5 if up else -5
    way = np.zeros((len(pts), 3))
    way[:, k] = -1 if up else 1
    hit, ray, _ = truth.ray.intersects_location(o, way, multiple_hits=False)
    if len(hit) < 0.3 * len(pts):
        return size[axis]
    depths = np.round(size[axis] - hit[:, k] if up else hit[:, k], 1)
    vals, n = np.unique(depths, return_counts=True)
    return float(vals[np.argmax(n)])


def area(d: dict, f: dict) -> float:
    from app.cad import levels as LV

    q = None if f["t"] == "layer" else LV.feature_polygon(d, f)
    return 1e9 if f["t"] == "layer" else (q.area if q is not None else 0.0)


def measured(d: dict, sizes: list[float], truth: trimesh.Trimesh) -> dict:
    """Въпросите, отговорени с шублер: най-близкият до оценката размер на детайла (до 12% или 1 мм), а
    дълбочините - както ги показва дълбокомерът."""
    from app.cad import design as D

    vals = {}
    for q in D.questions(d):
        if d["dims"][q["id"]].get("src") == "measured" or q["est"] is None:
            continue
        v = float(q["est"])
        t = min(sizes, key=lambda s: abs(s - v))
        vals[q["id"]] = t if abs(t - v) <= max(1.0, 0.12 * t) else None
    for f in sorted(d["features"], key=lambda f: area(d, f)):  # общ размер: мери се на най-голямото
        if isinstance(f.get("depth"), str) and f["depth"] in vals and not f.get("kind"):
            got = answer(d, f, truth)
            if got is not None:
                vals[f["depth"]] = got
    return D.set_values(d, vals)


def one(args) -> dict:
    home, name = args
    from app.cad import build as B
    from app.cad import service as S

    S.LEVELS = os.environ.get("BENCH_LEVELS") != "0"  # 0: без нивата, за сравнение
    job, row = home / name, {"name": name}
    _, sizes, _ = parts()[name]
    truth = trimesh.load(job / "truth.stl", force="mesh")
    L, W, H = (float(x) for x in truth.extents)
    t0 = time.time()
    try:
        S.shots(job)
        row["read_s"] = round(time.time() - t0)
        got = S.assemble(job, {"L": L, "W": W, "H": H})
        d = got["design"]
        row["s"] = round(time.time() - t0)
        row["questions"] = len(got["questions"])
        row["elements"] = [i["text"] for i in got["items"]]
        for key, dd in (("photo", d), ("measured", measured(d, sizes, truth))):
            out = job / "cad" / f"bench_{key}"
            shutil.rmtree(out, ignore_errors=True)
            try:
                S.isolated(B.clean(dd), out)  # като в приложението: отделен процес с граница за време и памет
                m = trimesh.load(out / "part.stl", force="mesh")
                row[key] = compare(m, truth)
            except Exception as e:  # noqa: BLE001 - следващият вариант
                row[key] = {"iou": 0.0, "p95": 99.0, "error": f"{type(e).__name__}: {e}"[:200]}
    except Exception as e:  # noqa: BLE001 - следващият детайл
        row["error"] = f"{type(e).__name__}: {e}"[:300]
        (job / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
    return row


def sheet(home: Path, names: list[str], key: str = "photo", tag: str = "") -> None:
    """Картинка: снимката отгоре, истинският детайл и построеният."""
    rows = []
    for n in names:
        job = home / n
        cells = [Image.open(job / "photos" / "top.jpg").resize((420, 560)).crop((0, 70, 420, 490))]
        for p in (job / "truth.stl", job / "cad" / f"bench_{key}" / "part.stl"):
            cells.append(view(trimesh.load(p, force="mesh")) if p.exists() else Image.new("RGB", (420, 420), "white"))
        row = Image.new("RGB", (1260, 420), "white")
        for i, c in enumerate(cells):
            row.paste(c, (420 * i, 0))
        rows.append(row)
    half = (len(rows) + 1) // 2
    im = Image.new("RGB", (2520, 420 * half), "white")
    for i, r in enumerate(rows):
        im.paste(r, (1260 * (i // half), 420 * (i % half)))
    im.save(home / f"sheet_{key}{tag}.jpg", quality=88)


def view(m: trimesh.Trimesh, n: int = 420) -> Image.Image:
    """Детайлът отпред отгоре под ъгъл, със сенки по нормалите."""
    V = m.vertices - m.bounds.mean(0)
    d = np.array([-0.45, -0.75, 0.75])
    d /= np.linalg.norm(d)
    r = np.cross([0, 0, 1.0], d)
    r /= np.linalg.norm(r)
    u = np.cross(d, r)
    s = 0.92 * n / max(np.ptp(V @ r), np.ptp(V @ u))
    uvz = np.stack([n / 2 + V @ r * s, n / 2 - V @ u * s, 1e4 - V @ d], -1)
    face, *_ = VT.raster(uvz, np.asarray(m.faces), n, n, cull=False)
    N = m.face_normals
    c = 0.35 + 0.4 * np.maximum(0, N @ np.array([-0.2, -0.5, 0.84])) + 0.25 * np.maximum(0, N @ np.array([-0.9, 0.1, 0.4]))
    img = np.full((n, n, 3), 255.0)
    on = face >= 0
    img[on] = c[face[on]][:, None] * np.array([215, 222, 235])
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


def main() -> None:
    """BENCH_GB и BENCH_S: най-много памет и време за процеса (guard.py)."""
    home, what = Path(sys.argv[1]), sys.argv[2]
    home.mkdir(parents=True, exist_ok=True)
    names = sys.argv[3:] or list(parts())
    if what == "draw":
        with ProcessPoolExecutor(min(6, len(names))) as pool:
            for n in pool.map(draw, [(home, n) for n in names]):
                print("drawn", n, flush=True)
        return
    if what == "sheet":
        sheet(home, names)
        return
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    if not guard.limit(float(os.environ.get("BENCH_GB", 2.5)), int(os.environ.get("BENCH_S", 240))):
        sys.exit("няма ограничение на паметта: не продължавам")
    rows = []
    for n in names:  # един по един: моделите държат няколко GB
        rows.append(one((home, n)))
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
    for key in ("photo", "measured"):
        v = [r[key]["iou"] for r in rows if key in r] + [0.0 for r in rows if key not in r]
        print(f"{key}: mean IoU {np.mean(v):.3f}, min {min(v):.3f}")
    tag = os.environ.get("BENCH_TAG", "")
    (home / f"results{tag}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    sheet(home, names, "photo", tag)
    sheet(home, names, "measured", tag)


if __name__ == "__main__":
    main()
