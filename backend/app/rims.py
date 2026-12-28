"""Ръбовете на слетия модел, наместени по очертанията на предмета в кадрите (вика се от app/fuse.py).

Дълбочината е размита: изпъкналите ръбове (покрив, калници, гриви, колела) излизат заоблени и по-навътре, а
вдлъбнатото до тях - запълнено. Очертанието в кадъра обаче е рязко и там се вижда точно къде свършва предметът. Затова
силуетът на модела се рисува във всеки кадър, мери се колко е по-навътре или по-навън от очертанието, и точките, които
са на самия силует, се местят по посоката си с медианата от кадрите. Мести се меко (съседите заедно) и не докрай:
очертанията сами грешат с около пиксел. Ако всички са с еднакво по-малки или по-големи от модела, това е от самите
тях (маските режат малко навътре) и се изважда: важни са само разликите от едно място до друго.

Срещу точната форма, само по видимата повърхност: лъв 0,211% -> 0,186% от размера, автобус 0,191% -> 0,185%, а до 0,5%
от нея са 85,8% -> 89,7% и 90,1% -> 92,4% от повърхността. С два прохода и цялото отместване лъвът е още малко по-добре,
но автобусът става по-зле (0,197%).
"""

import numpy as np
import trimesh
from scipy import ndimage, sparse
from scipy.sparse import linalg as splinalg

if __package__:
    from . import parallel as PAR
else:
    from app import parallel as PAR

FINER = 3  # толкова пъти по-едра от маската е картинката, на която се сравнява
SAMPLES = 2_000_000  # точки по модела, които рисуват силуета му
WORKERS = 3  # кадъра наведнъж: всеки държи проекциите на всички точки
ACROSS = 0.15  # синус между погледа и повърхността: до толкова точката е на самия силует
NEAR = 1.0  # пиксели на маската от края на силуета
SAME = 0.7  # косинус между посоките на двата ръба: иначе се гледа друг ръб
MOST = 0.03  # от размера: по-голяма разлика е грешно очертание, а не ръб
LEAST = 3  # кадри, които трябва да виждат точката на ръба
SPREAD = 0.008  # от размера: над 1,5 пъти толкова разногласие между кадрите думата им не се брои
STAY = 0.3  # колко държи старото място (очертанията тежат най-много 1)
STIFF = 5.0  # колко съседните точки се местят заедно


class View:
    """Един кадър: камерата му за изрязаната картинка и знаковото разстояние до очертанието (+ навътре), в пиксели."""

    def __init__(self, R: np.ndarray, C: np.ndarray, K: np.ndarray, mask: np.ndarray):
        self.R, self.C, self.K = R, C, K.copy()
        self.dist = None
        ys, xs = np.nonzero(mask > 127)
        if len(xs) < 50:
            return
        pad = 2 + int(0.08 * max(np.ptp(xs), np.ptp(ys)))
        x0, y0 = max(xs.min() - pad, 0), max(ys.min() - pad, 0)
        small = mask[y0 : ys.max() + 1 + pad, x0 : xs.max() + 1 + pad].astype(np.float32)
        self.inside = ndimage.zoom(small, FINER, order=1, grid_mode=True, mode="nearest") > 127
        d = ndimage.distance_transform_edt(self.inside) - ndimage.distance_transform_edt(~self.inside)
        self.dist = ndimage.gaussian_filter(d - np.sign(d) * 0.5, FINER).astype(np.float32)
        self.K[0, 2] -= x0
        self.K[1, 2] -= y0
        self.K[:2] *= FINER

    def pixels(self, X: np.ndarray):
        """Къде попадат точките X (центърът на пиксел е цяло число) и дълбочината им."""
        x = PAR.turned(X - self.C.astype(X.dtype), self.R.astype(X.dtype))
        z = np.maximum(x[:, 2], 1e-9)
        k = self.K.astype(X.dtype)
        return x[:, 0] / z * k[0, 0] + k[0, 2] - 0.5, x[:, 1] / z * k[1, 1] + k[1, 2] - 0.5, z

    def silhouette(self, cover: np.ndarray) -> np.ndarray:
        """Силуетът на повърхността с гъсти точки `cover` в кадъра."""
        h, w = self.dist.shape
        u, v, _ = self.pixels(cover)
        u, v = np.rint(u).astype(np.int32), np.rint(v).astype(np.int32)
        ok = (u >= 0) & (v >= 0) & (u < w) & (v < h)
        out = np.zeros((h, w), bool)
        out[v[ok], u[ok]] = True
        return ndimage.binary_closing(np.pad(out, 4), iterations=3)[4:-4, 4:-4]

    def gaps(self, V: np.ndarray, N: np.ndarray, cover: np.ndarray, size: float):
        """(кои точки V са на силуета, колко навън трябва да отидат, колко съвпадат силуетът и очертанието)."""
        shown = self.silhouette(cover)
        agree = float((shown & self.inside).sum() / max((shown | self.inside).sum(), 1))
        own = ndimage.distance_transform_edt(shown) - 0.5
        h, w = own.shape
        u, v, z = self.pixels(V)
        ray = V - self.C
        across = np.abs(np.einsum("ij,ij->i", N, ray)) / np.linalg.norm(ray, axis=1)
        edge = 4 * FINER  # до края на картинката очертанието може да е отрязано
        at = np.flatnonzero((across < ACROSS) & (u >= edge) & (v >= edge) & (u < w - edge - 1) & (v < h - edge - 1))
        c, r = np.rint(u[at]).astype(int), np.rint(v[at]).astype(int)
        on = own[r, c] <= NEAR * FINER
        at, c, r = at[on], c[on], r[on]
        gy, gx = (ndimage.sobel(self.dist, axis=k)[r, c] for k in (0, 1))
        n = PAR.turned(N[at], self.R)[:, :2]
        same = -(gx * n[:, 0] + gy * n[:, 1]) > SAME * np.hypot(gx, gy) * np.linalg.norm(n, axis=1)
        at, c, r = at[same], c[same], r[same]
        gap = (ndimage.map_coordinates(self.dist, [v[at], u[at]], order=1) - own[r, c]) * z[at] / self.K[0, 0]
        good = np.abs(gap) < MOST * size
        return at[good], gap[good].astype(np.float32), agree


def fitted(mesh: trimesh.Trimesh, views: list, to_up: np.ndarray, floor: float = np.nan) -> tuple[trimesh.Trimesh, dict]:
    """Моделът (в координатите на to_up) с ръбове по очертанията, и какво е направено. views: (R, C, K, маска) на
    кадрите, K за пикселите на маската. floor: височината на масата; точките върху нея остават на нея. Ако силуетите
    не станат по-близо до очертанията, моделът се връща какъвто е бил."""
    views = [v for v in PAR.each(lambda a: View(*a), views) if v.dist is not None]
    info = {"frames": len(views), "used": False}
    if len(views) < LEAST:
        return mesh, info
    size = float(mesh.extents.max())
    V, faces = np.asarray(mesh.vertices) @ to_up, np.asarray(mesh.faces)

    def look(points):
        m = trimesh.Trimesh(points, faces, process=False)
        cover = np.asarray(trimesh.sample.sample_surface(m, SAMPLES, seed=0)[0], np.float32)
        N = np.asarray(m.vertex_normals) * (1 if m.volume > 0 else -1)
        return N, PAR.each(lambda f: f.gaps(points, N, cover, size), views, WORKERS)

    N, seen = look(V)
    told = np.full((len(views), len(V)), np.nan, np.float32)
    for row, (at, gap, _) in zip(told, seen):
        row[at] = gap
    count = np.isfinite(told).sum(0)
    on = np.flatnonzero(count >= LEAST)
    info |= {"on": len(on) / len(V), "before": float(np.mean([s[2] for s in seen]))}
    if len(on) < 100:
        return mesh, info
    told = told[:, on]
    want = np.nanmedian(told, 0)
    spread = np.nanmedian(np.abs(told - want), 0)
    del told
    want = want - np.median(want)
    trust = np.clip(1.5 - spread / (SPREAD * size), 0, 1) * np.minimum(count[on], 6) / 6
    weight, target = np.zeros(len(V)), np.zeros(len(V))
    weight[on], target[on] = trust, trust * want
    e = np.r_[faces[:, :2], faces[:, 1:], faces[:, [2, 0]]]
    links = sparse.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(V), len(V))).tocsr()
    links = ((links + links.T) > 0).astype(float)
    pull = sparse.diags(weight + STAY + STIFF * np.asarray(links.sum(1)).ravel()) - STIFF * links
    move, _ = splinalg.cg(pull, target, rtol=1e-4, maxiter=1000)
    new = V + N * move[:, None]
    info |= {"moved": float(np.abs(move).mean() / size), "most": float(np.abs(move).max() / size),
             "after": float(np.mean([s[2] for s in look(new)[1]]))}  # fmt: skip
    if not np.isfinite(new).all() or info["after"] <= info["before"]:
        return mesh, info
    out = new @ to_up.T
    if np.isfinite(floor):
        low = mesh.vertices[:, 2] <= floor + 1e-3 * size
        out[low, 2] = mesh.vertices[low, 2]
        out[~low, 2] = np.maximum(out[~low, 2], floor)
    info["used"] = True
    return trimesh.Trimesh(out, faces, process=False), info
