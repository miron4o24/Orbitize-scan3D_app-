"""Самата снимка върху модела от една снимка (app/photo3d.py). ИИ (TRELLIS, TripoSR) рисува цветовете наново, по
своята представа за предмета: надпис, който на снимката се чете ясно, излизаше размазан, а при TripoSR, с по един цвят
на връх, сиво петно. Тук всяка точка от повърхността, която камерата е видяла отпред, взима цвета си от снимката в
пълен размер; невидяното (гърбът) остава на ИИ, с цветовете, изравнени към снимката, за да няма шев.

1. Гледната точка (fit): завъртане, мащаб и перспектива, при които силуетът на модела най-добре съвпада с предмета на
   снимката. Без добро съвпадение снимката не се нанася. Без перспектива мустаците на фигура излизаха върху носа ѝ:
   телефонът е на две-три дължини от предмета и близкото е по-едро.
2. Видимост: дълбочина от гледната точка (z-буфер), за да не се нанесе предната страна и върху гърба.
3. Тегло: от 0 при стени, гледани под ъгъл (там снимката е разтеглена), до 1 при стени, обърнати към камерата; само
   вътре в изрязания предмет, на няколко пиксела от ръба му (фонът не влиза)."""

from dataclasses import dataclass

import numpy as np
import trimesh
from PIL import Image, ImageDraw
from scipy.ndimage import binary_erosion

from . import texture as TX

FIT_SIDE = 160  # пиксели на по-дългата страна на силуета при търсенето
FIT_FACES = 4000
YAWS = np.arange(-40.0, 40.1, 8.0)  # градуса около вертикалата
PITCHES = np.arange(-10.0, 45.1, 5.0)  # камерата над предмета е положителна
AROUND = np.arange(-180.0, 180.0, 12.0)  # ако отпред не съвпада: целият кръг
PERSP = (0.0, 0.4)  # начални перспективи: размерът на предмета спрямо разстоянието до телефона
MAX_PERSP = 1.0
STARTS = 3  # оттолкова най-добри начала (на поне START_APART градуса) се уточнява: високо гледане и перспектива си приличат
START_APART = 12.0
PITCH_LIMIT = (-15.0, 60.0)  # уточняването не излиза от ъглите, от които се снима (отгоре колона е кръг като топка)
ROLL_LIMIT = 12.0
FINE_SIDE = 320  # и пиксели при уточняването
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
    """Камера: q = R p; пиксел = scale * (q_x, -q_z) / (1 + persp * (q_y - mid)) + shift; дълбочина q_y (по-малко е
    по-близо). persp = 0: ортографска; 1 / persp е разстоянието до равнината q_y = mid."""

    R: np.ndarray
    scale: float
    shift: np.ndarray
    iou: float = 0.0
    yaw: float = 0.0
    pitch: float = 0.0
    persp: float = 0.0
    mid: float = 0.0

    def pixels(self, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        q = p @ self.R.T
        return flat(q, self.persp, self.mid) * self.scale + self.shift, q[:, 1]

    def toward(self) -> np.ndarray:
        """Посоката към камерата в координатите на модела."""
        return self.R.T @ np.array([0.0, -1.0, 0.0])


def flat(q: np.ndarray, persp: float, mid: float) -> np.ndarray:
    """Точките в координатите на камерата върху равнината на снимката (y надолу), преди мащаба."""
    return np.c_[q[:, 0], -q[:, 2]] / np.maximum(1 + persp * (q[:, 1] - mid), 0.05)[:, None]


def turn(yaw: float, pitch: float, roll: float = 0.0) -> np.ndarray:
    z = trimesh.transformations.rotation_matrix(np.radians(yaw), [0, 0, 1])[:3, :3]
    x = trimesh.transformations.rotation_matrix(np.radians(pitch), [1, 0, 0])[:3, :3]
    y = trimesh.transformations.rotation_matrix(np.radians(roll), [0, 1, 0])[:3, :3]
    return y @ x @ z


def raster(px: np.ndarray, faces: np.ndarray, W: int, H: int) -> tuple[np.ndarray, np.ndarray]:
    """Коя стена покрива всеки пиксел (px: пиксели на върховете, y надолу) и къде в нея."""
    uv = np.c_[px[:, 0] / W, 1 - px[:, 1] / H][faces]
    return TX.rasterize(uv, W, H, np.arange(len(faces)))


def silhouette(p: np.ndarray, f: np.ndarray, W: int, H: int) -> np.ndarray:
    im = Image.new("1", (W, H))
    draw = ImageDraw.Draw(im)
    for t in p[f].reshape(-1, 6).tolist():
        draw.polygon(t, fill=1)
    return np.asarray(im)


def outline(v: np.ndarray, f: np.ndarray, R: np.ndarray, small: np.ndarray, persp: float = 0.0,
            nudge=(0.0, 0.0, 0.0)) -> tuple[float, float, np.ndarray]:  # fmt: skip
    """Съвпадението (IoU) на силуета на модела, завъртян с R, с маската small, след като кутиите им се изравнят; и
    мащабът и отместването за това. nudge: поправка на изравняването (дял от мащаба, пиксели по x и y)."""
    H, W = small.shape
    q = v @ R.T
    p = flat(q, persp, (q[:, 1].min() + q[:, 1].max()) / 2)
    lo, hi = p.min(0), p.max(0)
    s = float(np.sqrt(W / (hi[0] - lo[0]) * H / (hi[1] - lo[1]))) * (1 + nudge[0])
    shift = np.array([W, H]) / 2 - (lo + hi) / 2 * s + np.asarray(nudge[1:])
    sil = silhouette(p * s + shift - 0.5, f, W, H)
    return float((sil & small).sum() / max(1, (sil | small).sum())), s, shift


def fit(verts: np.ndarray, faces: np.ndarray, mask: np.ndarray) -> View:
    """Гледната точка, от която моделът има силуета на маската (размерите на маската са тези на снимката)."""
    from scipy.optimize import minimize

    mesh = trimesh.Trimesh(verts, faces, process=False)
    if len(faces) > FIT_FACES:
        from . import mesh as M

        mesh = M.decimate(mesh, FIT_FACES, keep_closed=False)
    v, f = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    size = float(np.ptp(v, 0).max())
    ys, xs = np.nonzero(mask)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1

    def shrunk(side: int) -> tuple[np.ndarray, float]:
        k = side / max(x1 - x0, y1 - y0)
        to = max(8, round((x1 - x0) * k)), max(8, round((y1 - y0) * k))
        im = Image.fromarray(mask[y0:y1, x0:x1].astype(np.uint8) * 255).resize(to, Image.BILINEAR)
        return np.asarray(im) > 127, k

    small, _ = shrunk(FIT_SIDE)

    def tried(yaws) -> list[tuple]:
        return [(outline(v, f, turn(y, p), small, e / size)[0], y, p, e) for y in yaws for p in PITCHES for e in PERSP]

    found = sorted(tried(YAWS), reverse=True)
    if found[0][0] < MIN_IOU:
        found = sorted(found + tried(AROUND), reverse=True)
    starts: list[tuple] = []
    for t in found:
        if all(np.hypot(t[1] - o[1], t[2] - o[2]) >= START_APART or t[3] != o[3] for o in starts):
            starts.append(t)
        if len(starts) >= STARTS:
            break
    small, k = shrunk(FINE_SIDE)
    # Градуси (завъртане, височина, наклон), перспектива, % мащаб, пиксели.
    steps = np.diag([6, 6, 4, 0.3, 2, 3, 3.0])
    lo = np.array([-np.inf, PITCH_LIMIT[0], -ROLL_LIMIT, 0, -10, -20, -20])
    hi = np.array([np.inf, PITCH_LIMIT[1], ROLL_LIMIT, MAX_PERSP, 10, 20, 20])

    def off(x) -> float:
        x = np.clip(x, lo, hi)
        return -outline(v, f, turn(*x[:3]), small, x[3] / size, (x[4] / 100, x[5], x[6]))[0]

    ends = []
    for _, y, p, e in starts:
        x = np.array([y, p, 0, e, 0, 0, 0.0])
        ends.append(minimize(off, x, method="Nelder-Mead",
                             options={"initial_simplex": np.vstack([x, x + steps]), "maxfev": 250, "xatol": 0.05,
                                      "fatol": 1e-4}))  # fmt: skip
    x = np.clip(min(ends, key=lambda r: r.fun).x, lo, hi)
    persp = float(x[3]) / size
    R = turn(*x[:3])
    iou, s, shift = outline(v, f, R, small, persp, (x[4] / 100, x[5], x[6]))
    depth = v @ R[1]
    # Към пикселите на цялата снимка.
    return View(R, s / k, shift / k + [x0, y0], iou, float(x[0]), float(x[1]), persp, float(depth.min() + depth.max()) / 2)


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


SURE = 0.5  # тегло на снимката, над което цветът на върха е от нея
SPREAD_FROM, SPREAD_NEAR = 4000, 60  # от колко видени върха и колко от тях дават цвета на невидян
HOLD = 0.02  # колко невидяният връх държи на цвета на най-близкия видян спрямо съседите си: по-малко размива повече


def spread(photo: Photo, mesh: trimesh.Trimesh) -> np.ndarray:
    """Цветове (n, 4) за модел без свои (Direct3D-V3): видените върхове ги взимат от снимката, а невидените (гърбът)
    от най-близките видени, изгладени по повърхността (екраниран Поасон), за да няма рязка граница между петната."""
    from scipy import sparse
    from scipy.sparse.linalg import splu
    from scipy.spatial import cKDTree

    V = np.asarray(mesh.vertices)
    w, colors = photo.weights(V, mesh.vertex_normals)
    known = w > SURE
    if not known.any():
        plain = photo.a[photo.mask].mean(0) if photo.mask.any() else np.full(3, 180)  # един цвят: средният на предмета
        return np.tile(np.r_[plain, 255], (len(V), 1)).astype(np.uint8)
    rest = np.flatnonzero(~known)
    if len(rest):
        # Медианата на близките видени, не само най-близкият: иначе жълто копче до ръба оцветяваше половината гръб.
        some = np.flatnonzero(known)
        some = some[np.random.default_rng(0).permutation(len(some))[:SPREAD_FROM]]
        k = min(SPREAD_NEAR, len(some))
        at = cKDTree(V[some]).query(V[rest], k=k, workers=-1)[1].reshape(len(rest), k)
        near = np.median(colors[some][at], axis=1).astype(float)
        e = mesh.edges_unique
        one = np.ones(len(e))
        link = sparse.coo_matrix((np.r_[one, one], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])),
                                 shape=(len(V), len(V))).tocsr()  # fmt: skip
        degree = np.asarray(link.sum(1)).ravel()
        A = sparse.diags(degree[rest] + HOLD) - link[rest][:, rest]
        b = link[rest][:, np.flatnonzero(known)] @ colors[known].astype(float) + HOLD * near
        colors = colors.copy()
        colors[rest] = splu(A.tocsc()).solve(b)
    return np.c_[np.clip(colors, 0, 255), np.full(len(V), 255)].astype(np.uint8)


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
