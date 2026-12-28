"""Дребният релеф на гладък предмет, върнат от посоките на повърхността в отделните кадри (вика се от app/fuse.py).

Дълбочините на кадрите се разминават с части от процента и осреднени изтриват плитките неща: пръстените на джанта,
рамката на прозорец. Посоката на повърхността обаче не зависи от изместване на дълбочината, затова осреднените посоки
още ги имат. Едрото (над DETAIL от размера) остава каквото е в слетия модел, дребното идва от посоките, а върховете се
наместват така, че стените да застанат по тях, без да се отдалечават от мястото си.

Срещу точната форма: автобус 0,227% -> 0,221% от размера и 12,49 -> 12,40 градуса, трактор 0,497% -> 0,494% и
19,86 -> 19,29: пръстените на колелата и рамките на прозорците му пак се виждат. По козина и кожа е по-зле (лъв
0,224% -> 0,234%, динозавър 0,169% -> 0,189%): там нищо не е изглаждано и няма какво да се връща, затова е само за
гладки предмети. Известна грешка: AI дълбочината вижда и нарисуваното като релеф, прозорците на автобуса (само боя)
излизат като едва видими контури.
"""

import numpy as np
import trimesh
from scipy import ndimage, sparse
from scipy.sparse import linalg as splinalg

if __package__:
    from . import parallel as PAR
else:
    from app import parallel as PAR

FRAMES = 25  # толкова кадъра стигат
DETAIL = 0.04  # от размера: по-едрото от това е от слетия модел
SOFT = 1.2  # пиксели: заглаждане на дълбочината преди посоките
SAMPLES = 800_000  # точки по модела, нарисувани във всеки кадър
CELL = 3  # пиксели: на толкова едри клетки, за да няма дупки между точките
SAME = 0.004  # от разстоянието: толкова по-назад точка още е на видимата повърхност
SLANT = 0.2  # косинус между погледа и стената, под който кадърът не я вижда добре
ENOUGH = 1.5  # сбор от тегла, при който посоката се взима изцяло
STAY = 0.03  # от размера: на такова разстояние мястото на върховете тежи колкото посоката на стените
MOST = 0.005  # от размера: никой връх не се мести повече
WORKERS = 4


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def soft(a: np.ndarray, on: np.ndarray, sigma: float) -> np.ndarray:
    """Заглаждане само с пикселите в on."""
    w = np.maximum(ndimage.gaussian_filter(on.astype(np.float32), sigma), 1e-3)
    if a.ndim == 2:
        return ndimage.gaussian_filter(np.where(on, a, 0), sigma) / w
    return np.stack([ndimage.gaussian_filter(np.where(on, a[..., k], 0), sigma) / w for k in range(a.shape[2])], -1)


def direction(pose, box, depth: np.ndarray):
    """(поза, кутия, посоките на повърхността в кадъра като int8; нули, където ги няма)"""
    K, on = pose[2], depth > 0
    d = np.where(on, soft(depth, on, SOFT), 0).astype(np.float32)
    v, u = np.mgrid[0 : d.shape[0], 0 : d.shape[1]].astype(np.float32)
    P = np.stack([(u + box[0] - K[0, 2]) / K[0, 0] * d, (v + box[1] - K[1, 2]) / K[1, 1] * d, d], -1).astype(np.float32)
    du, dv = np.zeros_like(P), np.zeros_like(P)
    du[:, 1:-1], dv[1:-1] = P[:, 2:] - P[:, :-2], P[2:] - P[:-2]
    n = unit(np.cross(dv, du))
    n = np.where((n * P).sum(-1, keepdims=True) > 0, -n, n)
    n[~ndimage.binary_erosion(on, iterations=3)] = 0
    return pose, box, np.round(n * 127).astype(np.int8)


def directions(frames: list) -> list:
    """frames: (поза, кутия, дълбочина, ...), вече наместени една спрямо друга."""
    pick = np.unique(np.linspace(0, len(frames) - 1, min(FRAMES, len(frames))).round().astype(int))
    return PAR.each(lambda i: direction(*frames[i][:3]), pick, WORKERS)


def targets(mesh: trimesh.Trimesh, seen: list, turn: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Сборът от посоките за всяка стена и теглото му. turn: от координатите на мрежата към тези на камерите
    (ред @ turn)."""
    size = float(mesh.extents.max())
    P, face = trimesh.sample.sample_surface(mesh, SAMPLES, seed=0)
    back = np.asarray(turn, np.float32).T
    P, N = PAR.turned(np.asarray(P, np.float32), back), PAR.turned(np.asarray(mesh.face_normals, np.float32), back)
    middle = PAR.turned(np.asarray(mesh.triangles_center, np.float32), back)

    def one(item):
        (R, C, K), box, packed = item
        h, w = packed.shape[:2]
        gh, gw = (h + CELL - 1) // CELL, (w + CELL - 1) // CELL

        def pixels(x):
            z = np.maximum(x[:, 2], 1e-9)
            u, v = x[:, 0] / z * K[0, 0] + K[0, 2] - box[0], x[:, 1] / z * K[1, 1] + K[1, 2] - box[1]
            ok = (x[:, 2] > 1e-6) & (u > -0.5) & (v > -0.5) & (u < w - 0.5) & (v < h - 0.5)
            return np.where(ok, np.rint(v), 0).astype(int), np.where(ok, np.rint(u), 0).astype(int), ok

        R = np.asarray(R, np.float32)
        n = PAR.turned(N, R)
        x = PAR.turned(P - np.asarray(C, np.float32), R)
        v, u, ok = pixels(x)
        ok &= (n[face] * x).sum(1) < 0
        at, z, f = v[ok] // CELL * gw + u[ok] // CELL, x[ok, 2], face[ok]
        near = np.full(gh * gw, np.inf, np.float32)
        np.minimum.at(near, at, z)
        top = z < near[at] * (1 + 2 * SAME)
        ours = unit(np.stack([np.bincount(at[top], n[f[top], k], gh * gw) for k in range(3)], -1).reshape(gh, gw, 3))
        near = near.reshape(gh, gw)
        there = np.abs(packed).sum(-1) > 0
        theirs = unit(packed.astype(np.float32))
        full = np.pad(theirs, ((0, gh * CELL - h), (0, gw * CELL - w), (0, 0))).reshape(gh, CELL, gw, CELL, 3)
        full = unit(full.sum((1, 3)))
        on = np.isfinite(near) & (np.abs(full).sum(-1) > 0)
        if on.sum() < 50:
            return None
        sigma = DETAIL * size / float(np.median(near[on])) * K[0, 0] / CELL
        shift = soft(ours, on, sigma) - soft(full, on, sigma)  # едрото: от модела вместо от кадъра
        x = PAR.turned(middle - np.asarray(C, np.float32), R)
        v, u, ok = pixels(x)
        gv, gu = v // CELL, u // CELL
        facing = -(n * unit(x)).sum(1)
        ok &= (facing > SLANT) & there[v, u] & on[gv, gu] & (x[:, 2] < near[gv, gu] * (1 + 2 * SAME))
        weight = np.where(ok, facing**2, 0)
        return PAR.turned(unit(theirs[v, u] + shift[gv, gu]), R.T) * weight[:, None], weight

    total, weights = np.zeros((len(middle), 3)), np.zeros(len(middle))
    for k in range(0, len(seen), WORKERS):  # по няколко, за да не стоят всички сборове в паметта
        for got in PAR.each(one, seen[k : k + WORKERS], WORKERS):
            if got is not None:
                total += got[0]
                weights += got[1]
    return PAR.turned(total, np.asarray(turn, float)), weights


def bent(mesh: trimesh.Trimesh, want: np.ndarray, weights: np.ndarray, much: float = 1.0) -> trimesh.Trimesh:
    """Всяка стена се завърта към посоката си, после се търсят върховете, при които стените са най-близо до
    завъртените (Поасон с котангенсови тегла), а върховете не са далеч от местата си."""
    V, F, N = np.asarray(mesh.vertices, float), np.asarray(mesh.faces), np.asarray(mesh.face_normals)
    size, m = float(mesh.extents.max()), len(mesh.vertices)
    share = much * np.minimum(weights / ENOUGH, 1)[:, None]
    to = unit(np.where(weights[:, None] > 0, share * unit(want) + (1 - share) * N, N))
    axis, c = np.cross(N, to), np.clip((N * to).sum(1), -0.5, 1)[:, None, None]
    corner = V[F]
    E = corner - corner.mean(1, keepdims=True)
    E = E * c + np.cross(axis[:, None], E) + axis[:, None] * (E * axis[:, None]).sum(-1, keepdims=True) / (1 + c)
    rows, cols, vals, B = [], [], [], np.zeros((m, 3))
    for a in range(3):
        b, o = (a + 1) % 3, (a + 2) % 3
        i, j, e1, e2 = F[:, a], F[:, b], corner[:, a] - corner[:, o], corner[:, b] - corner[:, o]
        cot = (e1 * e2).sum(1) / np.maximum(np.linalg.norm(np.cross(e1, e2), axis=1), 1e-12)
        cot = np.clip(cot, 0.05, 5) / 2
        d = cot[:, None] * (E[:, a] - E[:, b])
        for k in range(3):
            B[:, k] += np.bincount(i, d[:, k], m) - np.bincount(j, d[:, k], m)
        rows += [i, j, i, j]
        cols += [i, j, j, i]
        vals += [cot, cot, -cot, -cot]
    L = sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(m, m))
    stay = np.maximum(np.bincount(F.ravel(), np.repeat(mesh.area_faces / 3, 3), m), 1e-12 * size**2) / (STAY * size) ** 2
    system = L + sparse.diags(stay)
    first = sparse.diags(1 / system.diagonal())
    B += stay[:, None] * V
    move = np.stack([splinalg.cg(system, B[:, k], x0=V[:, k], rtol=1e-6, maxiter=400, M=first)[0] for k in range(3)], 1) - V
    far = np.linalg.norm(move, axis=1, keepdims=True)
    move *= np.minimum(1, MOST * size / np.maximum(far, 1e-12))
    return trimesh.Trimesh(V + move, F, process=False)
