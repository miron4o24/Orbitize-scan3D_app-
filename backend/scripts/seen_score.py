"""Оценка на модел от видео само по видимото: коя част от точната форма се вижда в поне три кадъра и колко далече от нея
е моделът. Дъното и вътрешността (кабината на камион) не се виждат на видеото и не казват нищо за точността му. По това
са числата на страницата „Колко точно е“.

python seen_score.py <папка на проба от navi_test.py>...
"""

import json
import sys
from pathlib import Path

import numpy as np
import trimesh
from scipy import ndimage
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import video_test as VT  # noqa: E402  (слага и backend в пътя)

from app import pipeline as P  # noqa: E402

LEAST = 3  # кадри, в които трябва да се вижда
GRID = 600  # клетки по кадъра за закриването на една част от друга
BEHIND = 0.006  # от размера: толкова по-назад от най-близкото точка още се вижда
FACING = 0.17  # косинус между погледа и повърхността: под около 80 градуса
FAR_TRUTH, FAR_MODEL = 0.93, 0.6  # дял от точките, по които се намества: без липсващото и без невидимото от модела


def unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def seen(surface: np.ndarray, points: np.ndarray, normals: np.ndarray, R, t, K) -> np.ndarray:
    """Кои от точките (с нормали навън) се виждат в поне LEAST кадъра. surface: гъсти точки по същата форма, които ги
    закриват. R, t: свят -> камера; K: fx, fy, cx, cy. Всичко в света на камерите."""
    size = np.ptp(surface, axis=0).max()
    count = np.zeros(len(points), int)
    for r, shift, k in zip(R, t, K):
        x = surface @ r.T + shift
        q = x[:, :2] / x[:, 2:] * k[:2]
        lo = q.min(0)
        scale = GRID / (q.max(0) - lo).max()

        def cell(q: np.ndarray, lo=lo, scale=scale) -> np.ndarray:
            c = np.floor((q - lo) * scale).astype(int).clip(0, GRID - 1)
            return c[:, 1] * GRID + c[:, 0]

        front = np.full(GRID * GRID, np.inf)
        np.minimum.at(front, cell(q), x[:, 2])
        front = ndimage.minimum_filter(front.reshape(GRID, GRID), 3).ravel()
        y = points @ r.T + shift
        count += (y[:, 2] <= front[cell(y[:, :2] / y[:, 2:] * k[:2])] + BEHIND * size) & (
            (unit(points + shift @ r) * normals).sum(1) < -FACING
        )
    return count >= LEAST


def fitted(X: np.ndarray, T: np.ndarray, M: np.ndarray, steps: int = 80) -> np.ndarray:
    """Наместването M на модела (точки X), уточнено само по видимите точки T."""
    tree = cKDTree(T)
    for _ in range(steps):
        Q = VT.moved(M, X)
        a, i = cKDTree(Q).query(T, workers=-1)
        b, j = tree.query(Q, workers=-1)
        p, q = a <= np.quantile(a, FAR_TRUTH), b <= np.quantile(b, FAR_MODEL)
        M = VT.similarity(np.r_[X[i[p]], X[q]], np.r_[T[p], T[j[q]]])
        if np.abs(VT.moved(M, X) - Q).max() < 0.002:
            break
    return M


def score(mesh: trimesh.Trimesh, M: np.ndarray, T: np.ndarray, N: np.ndarray) -> dict:
    """Моделът срещу видимите точки T с нормали N, в проценти от размера на предмета (точната форма е с размер 100)."""
    M = fitted(VT.samples(mesh, 60_000)[0], T[::7], M)
    X, n = VT.samples(mesh, 1_500_000)
    d, i = cKDTree(VT.moved(M, X)).query(T, workers=-1)
    turn = np.degrees(np.arccos(np.clip((unit(n @ M[:3, :3].T)[i] * N).sum(1), -1, 1)))
    return {"off": float(np.median(d)), "off90": float(np.quantile(d, 0.9)), "within": float((d < 0.5).mean()),
            "turn": float(turn.mean())}  # fmt: skip


def rate(job: Path) -> dict | None:
    """Оценката на готова проба или None, ако няма с какво да се сметне."""
    cameras = job / "work" / "depth_inputs.npz"
    if not cameras.exists() or not (job / "align_fused.npz").exists():
        return None
    exact = trimesh.load(job / "exact.ply", process=False)
    truth = VT.samples(exact, 300_000)
    up = np.asarray(P.M.rotation_to(np.array(json.loads((job / "up.json").read_text()))))
    back = np.linalg.inv(np.load(job / "align_fused.npz")["M"])  # точната форма в света на камерите
    z = np.load(cameras)
    normals = unit(truth[1] @ back[:3, :3].T) @ up
    see = seen(VT.moved(back, VT.samples(exact, 2_500_000)[0]) @ up, VT.moved(back, truth[0]) @ up, normals, z["R"],
               z["t"], z["K"])  # fmt: skip
    final = trimesh.load(job / "final.ply", process=False)
    final.vertices = final.vertices @ up.T
    s = score(final, np.load(job / "align_final.npz")["M"], truth[0][see], truth[1][see])
    VT.say(f"{job.name} | seen   | off {s['off']:.3f}% | off90 {s['off90']:.2f}% | within0.5 {s['within']:.1%} | turn "
           f"{s['turn']:.2f} deg | {see.mean():.0%} of the exact surface is in {LEAST}+ frames")  # fmt: skip
    return s


if __name__ == "__main__":
    for folder in sys.argv[1:]:
        if rate(Path(folder)) is None:
            VT.say(f"{folder}: no cameras or no merged model, nothing to compare")
