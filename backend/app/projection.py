"""Самата снимка върху модела от една снимка (app/photo3d.py). ИИ (TRELLIS, TripoSR) рисува цветовете наново, по
своята представа за предмета: надпис, който на снимката се чете ясно, излизаше размазан, а при TripoSR, с по един цвят
на връх, сиво петно. Тук всяка точка от повърхността, която камерата е видяла отпред, взима цвета си от снимката в
пълен размер; невидяното (гърбът) остава на ИИ, с цветовете, изравнени към снимката, за да няма шев.

1. Гледната точка (fit): завъртане и мащаб, при които силуетът на модела най-добре съвпада с предмета на снимката
   (ортографски: телефонът е далеч спрямо предмета). Без добро съвпадение снимката не се нанася.
2. Видимост: дълбочина от гледната точка (z-буфер), за да не се нанесе предната страна и върху гърба.
3. Тегло: от 0 при стени, гледани под ъгъл (там снимката е разтеглена), до 1 при стени, обърнати към камерата; само
   вътре в изрязания предмет, на няколко пиксела от ръба му (фонът не влиза)."""

from dataclasses import dataclass

import numpy as np
import trimesh
from PIL import Image
from scipy.ndimage import binary_erosion

from . import texture as TX

FIT_SIDE = 160  # пиксели на по-дългата страна на силуета при търсенето
FIT_FACES = 4000
YAWS = np.arange(-40.0, 40.1, 8.0)  # градуса около вертикалата
PITCHES = np.arange(-10.0, 45.1, 5.0)  # камерата над предмета е положителна
FINE = (-3.0, 0.0, 3.0)
MIN_IOU = 0.75  # по-малко: моделът не прилича на снимката достатъчно, за да се нанесе
FACING = (np.cos(np.radians(75)), np.cos(np.radians(45)))  # теглото расте от 0 до 1 между тези косинуси
EDGE = 0.006  # маската се свива с този дял от размера на снимката: ръбът ѝ хваща фон
DEPTH_TOL = 0.01  # видима точка: до този дял от размера зад най-близката повърхност
DEPTH_SIDE = 1024
MATCH = 0.8  # точки с тегло над това изравняват цветовете на ИИ към снимката
GAIN_PRIOR = 100.0  # (8-битови стойности)^2: разсейване на цветовете на ИИ, под което наклонът е около 1
ATLAS_SIDE = 2048


@dataclass
class View:
    """Ортографска камера: пиксел = scale * (R p) по x и -z + shift; дълбочина = (R p) по y (по-малко е по-близо)."""

    R: np.ndarray
    scale: float
    shift: np.ndarray
    iou: float = 0.0
    yaw: float = 0.0
    pitch: float = 0.0

    def pixels(self, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        q = p @ self.R.T
        return np.c_[q[:, 0], -q[:, 2]] * self.scale + self.shift, q[:, 1]

    def toward(self) -> np.ndarray:
        """Посоката към камерата в координатите на модела."""
        return self.R.T @ np.array([0.0, -1.0, 0.0])


def turn(yaw: float, pitch: float) -> np.ndarray:
    z = trimesh.transformations.rotation_matrix(np.radians(yaw), [0, 0, 1])[:3, :3]
    x = trimesh.transformations.rotation_matrix(np.radians(pitch), [1, 0, 0])[:3, :3]
    return x @ z


def raster(px: np.ndarray, faces: np.ndarray, W: int, H: int) -> tuple[np.ndarray, np.ndarray]:
    """Коя стена покрива всеки пиксел (px: пиксели на върховете, y надолу) и къде в нея."""
    uv = np.c_[px[:, 0] / W, 1 - px[:, 1] / H][faces]
    return TX.rasterize(uv, W, H, np.arange(len(faces)))


def outline(v: np.ndarray, f: np.ndarray, R: np.ndarray, small: np.ndarray) -> tuple[float, float, np.ndarray]:
    """Съвпадението (IoU) на силуета на модела, завъртян с R, с маската small, след като кутиите им се изравнят; и
    мащабът и отместването за това."""
    H, W = small.shape
    q = v @ R.T
    p = np.c_[q[:, 0], -q[:, 2]]
    lo, hi = p.min(0), p.max(0)
    s = float(np.sqrt(W / (hi[0] - lo[0]) * H / (hi[1] - lo[1])))
    shift = np.array([W, H]) / 2 - (lo + hi) / 2 * s
    _, owner, _ = zbuffer(p * s + shift, q[:, 1], f, W, H)
    sil = owner >= 0
    return float((sil & small).sum() / max(1, (sil | small).sum())), s, shift


def fit(verts: np.ndarray, faces: np.ndarray, mask: np.ndarray) -> View:
    """Гледната точка, от която моделът има силуета на маската (размерите на маската са тези на снимката)."""
    mesh = trimesh.Trimesh(verts, faces, process=False)
    if len(faces) > FIT_FACES:
        from . import mesh as M

        mesh = M.decimate(mesh, FIT_FACES, keep_closed=False)
    v, f = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    ys, xs = np.nonzero(mask)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    k = FIT_SIDE / max(x1 - x0, y1 - y0)
    W, H = max(8, round((x1 - x0) * k)), max(8, round((y1 - y0) * k))
    small = np.asarray(Image.fromarray(mask[y0:y1, x0:x1].astype(np.uint8) * 255).resize((W, H), Image.BILINEAR)) > 127
    best = max((outline(v, f, turn(y, p), small)[0], y, p) for y in YAWS for p in PITCHES)
    _, by, bp = best
    best = max((outline(v, f, turn(by + a, bp + b), small)[0], by + a, bp + b) for a in FINE for b in FINE)
    iou, by, bp = best
    R = turn(by, bp)
    _, s, shift = outline(v, f, R, small)
    # Към пикселите на цялата снимка.
    return View(R, s / k, shift / k + [x0, y0], iou, by, bp)


def zbuffer(px: np.ndarray, depth: np.ndarray, faces: np.ndarray, W: int, H: int,
            batch: int = 2_000_000) -> tuple[np.ndarray, np.ndarray, np.ndarray]:  # fmt: skip
    """Най-близката стена за всеки пиксел (px: пиксели на върховете, y надолу): дълбочина (inf: празно), стена (-1)
    и барицентрични тегла. texture.rasterize пази последната записана стена, а за видимост трябва най-близката."""
    tri = px[faces]
    lo = np.floor(tri.min(1) - 0.5).astype(np.int64)
    hi = np.ceil(tri.max(1) - 0.5).astype(np.int64)
    keep = np.flatnonzero((hi[:, 0] >= 0) & (lo[:, 0] < W) & (hi[:, 1] >= 0) & (lo[:, 1] < H))
    size = hi - lo + 1
    z = np.full(H * W, np.inf)
    owner = np.full(H * W, -1, np.int64)
    bary = np.zeros((H * W, 3), np.float32)
    order = keep[np.argsort(size[keep, 0] * size[keep, 1], kind="stable")]
    i = 0
    while i < len(order):
        bw, bh = size[order[i]]
        end = i + 1
        while end < len(order) and (end - i + 1) * size[order[end]].prod() <= batch:
            end += 1
        k = order[i:end]
        i = end
        bw, bh = size[k].max(0)
        X = np.broadcast_to(lo[k, 0][:, None, None] + np.arange(bw)[None, None, :], (len(k), bh, bw))
        Y = np.broadcast_to(lo[k, 1][:, None, None] + np.arange(bh)[None, :, None], (len(k), bh, bw))
        a, b, c = (tri[k, j][:, None, None, :] for j in range(3))
        v0, v1 = b - a, c - a
        den = v0[..., 0] * v1[..., 1] - v1[..., 0] * v0[..., 1]
        dx, dy = X + 0.5 - a[..., 0], Y + 0.5 - a[..., 1]
        with np.errstate(divide="ignore", invalid="ignore"):
            l1 = (dx * v1[..., 1] - v1[..., 0] * dy) / den
            l2 = (v0[..., 0] * dy - dx * v0[..., 1]) / den
        l0 = 1 - l1 - l2
        inside = (l0 >= -1e-6) & (l1 >= -1e-6) & (l2 >= -1e-6) & (X >= 0) & (X < W) & (Y >= 0) & (Y < H)
        f, yy, xx = np.nonzero(inside)
        if not len(f):
            continue
        w = np.stack([l0[f, yy, xx], l1[f, yy, xx], l2[f, yy, xx]], -1)
        d = (depth[faces[k[f]]] * w).sum(1)
        pix = Y[f, yy, xx] * W + X[f, yy, xx]
        # Най-близката от тази порция за всеки пиксел, после спрямо досегашната.
        o = np.lexsort((d, pix))
        first = np.ones(len(o), bool)
        first[1:] = pix[o][1:] != pix[o][:-1]
        o = o[first]
        better = d[o] < z[pix[o]]
        o = o[better]
        z[pix[o]] = d[o]
        owner[pix[o]] = k[f[o]]
        bary[pix[o]] = w[o]
    return z.reshape(H, W), owner.reshape(H, W), bary.reshape(H, W, 3)


def depth_buffer(view: View, verts: np.ndarray, faces: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, float]:
    """Дълбочината на най-близката повърхност за всеки пиксел (по-малка снимка: до DEPTH_SIDE) и мащабът ѝ."""
    W, H = size
    k = min(1.0, DEPTH_SIDE / max(W, H))
    w, h = max(1, round(W * k)), max(1, round(H * k))
    px, d = view.pixels(verts)
    z, _, _ = zbuffer(px * k, d, faces, w, h)
    return z, k


def sample(a: np.ndarray, px: np.ndarray) -> np.ndarray:
    """Билинейно: цветовете на изображението a (H, W, 3) в пикселите px."""
    H, W = a.shape[:2]
    x = np.clip(px[:, 0] - 0.5, 0, W - 1.001)
    y = np.clip(px[:, 1] - 0.5, 0, H - 1.001)
    x0, y0 = x.astype(int), y.astype(int)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    a = a.astype(np.float32)
    top = a[y0, x0] * (1 - fx) + a[y0, x0 + 1] * fx
    bottom = a[y0 + 1, x0] * (1 - fx) + a[y0 + 1, x0 + 1] * fx
    return top * (1 - fy) + bottom * fy


class Photo:
    """Снимката, маската и гледната точка, с буфера за видимост на модела."""

    def __init__(self, photo: Image.Image, mask: np.ndarray, view: View, verts: np.ndarray, faces: np.ndarray):
        self.a = np.asarray(photo.convert("RGB"))
        edge = max(1, round(EDGE * max(mask.shape)))
        self.mask = binary_erosion(mask, iterations=edge)
        self.view = view
        self.z, self.zk = depth_buffer(view, verts, faces, (mask.shape[1], mask.shape[0]))
        self.tol = DEPTH_TOL * float(np.ptp(verts, 0).max())

    def weights(self, points: np.ndarray, normals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Теглото на снимката за всяка точка (0-1) и цветът ѝ в снимката."""
        px, d = self.view.pixels(points)
        H, W = self.mask.shape
        ix = np.clip(px[:, 0].astype(int), 0, W - 1)
        iy = np.clip(px[:, 1].astype(int), 0, H - 1)
        zh, zw = self.z.shape
        zx = np.clip((px[:, 0] * self.zk).astype(int), 0, zw - 1)
        zy = np.clip((px[:, 1] * self.zk).astype(int), 0, zh - 1)
        seen = (d <= self.z[zy, zx] + self.tol) & self.mask[iy, ix]
        seen &= (px[:, 0] >= 0) & (px[:, 0] < W) & (px[:, 1] >= 0) & (px[:, 1] < H)
        lo, hi = FACING
        # Без знака: нормалите на TripoSR (marching cubes) сочат навътре и всичко излизаше "с гръб" към камерата;
        # гърбът отпада от дълбочината.
        t = np.clip((np.abs(normals @ self.view.toward()) - lo) / (hi - lo), 0, 1)
        return np.where(seen, t * t * (3 - 2 * t), 0.0), sample(self.a, px)

    def blend(self, points: np.ndarray, normals: np.ndarray, base: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Цветовете base (n, 3) с нанесена снимка и цветовата корекция на base (ИИ осветява и оцветява различно от
        телефона): за всеки канал a * base + b, напасната по точките, където снимката е сигурна."""
        w, photo = self.weights(points, normals)
        base = base.astype(np.float32)
        sure = w > MATCH
        if sure.sum() > 50:
            for c in range(3):
                b, p = base[sure, c], photo[sure, c]
                # Наклонът клони към 1, когато цветовете на ИИ почти не се менят там (едноцветен ИИ: само отместване).
                gain = float(np.clip((np.cov(b, p)[0, 1] + GAIN_PRIOR) / (b.var() + GAIN_PRIOR), 0.5, 2.0))
                base[:, c] = base[:, c] * gain + float(np.mean(p - gain * b))
        out = base * (1 - w[:, None]) + photo * w[:, None]
        return np.clip(out, 0, 255).astype(np.uint8), w


def surface(verts: np.ndarray, faces: np.ndarray, normals: np.ndarray, uv: np.ndarray, size: tuple[int, int]):
    """Точката и нормалата под всеки тексел (за uv по върховете): (покрити тексели (H, W), точки, нормали)."""
    W, H = size
    owner, bary = TX.rasterize(uv[faces], W, H, np.arange(len(faces)))
    on = owner >= 0
    f, b = faces[owner[on]], bary[on][..., None]
    points = (verts[f] * b).sum(1)
    n = (normals[f] * b).sum(1)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    return on, points, n, f, b


def paint_texture(photo: Photo, verts, faces, normals, uv, img: Image.Image) -> tuple[Image.Image, float]:
    """Текстурата img (uv по върховете, v нагоре) със снимката отгоре; и делът на повърхността, взет от снимката."""
    a = np.asarray(img.convert("RGB")).copy()
    H, W = a.shape[:2]
    on, points, n, _, _ = surface(verts, faces, normals, uv, (W, H))
    colors, w = photo.blend(points, n, a[on])
    a[on] = colors
    iy, ix = TX.nearest_covered(on)  # между частите: цветът на най-близката (старият, неизравнен, правеше шевове)
    return Image.fromarray(a[iy, ix]), float((w > 0.5).mean()) if len(w) else 0.0


def atlas(mesh: trimesh.Trimesh) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Image.Image]:
    """Текстура за модел с цветове по върховете (TripoSR): всяка стена в собствено квадратче (pymeshlab), с цветовете
    на върховете ѝ. Връща върхове (по три за стена), стени, гладките нормали, uv и изображението (празното между
    квадратчетата се запълва в paint_texture)."""
    import pymeshlab

    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(mesh.vertices, mesh.faces))
    ms.compute_texcoord_parametrization_triangle_trivial_per_wedge(textdim=ATLAS_SIDE, border=2)
    uv = ms.current_mesh().wedge_tex_coord_matrix().reshape(-1, 2)
    corner = np.asarray(mesh.faces).reshape(-1)
    verts = np.asarray(mesh.vertices)[corner]
    faces = np.arange(len(corner)).reshape(-1, 3)
    colors = np.asarray(mesh.visual.vertex_colors)[corner, :3].astype(np.float32)
    owner, bary = TX.rasterize(uv[faces], ATLAS_SIDE, ATLAS_SIDE, np.arange(len(faces)))
    a = np.zeros((ATLAS_SIDE, ATLAS_SIDE, 3), np.uint8)
    on = owner >= 0
    a[on] = np.clip((colors[faces[owner[on]]] * bary[on][..., None]).sum(1), 0, 255).astype(np.uint8)
    return verts, faces, mesh.vertex_normals[corner], uv, Image.fromarray(a)
