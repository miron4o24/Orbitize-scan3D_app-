"""Наместване на дълбочините една спрямо друга преди сливането (app/fuse.py).

Дълбочината на всеки кадър е напасната само към неговите си измерени точки, а те са изместени: по трактор от играчка
с 1-3% от размера, при всеки кадър в друга посока. Осреднени така, повърхностите стават на бучки и кратери. Тук всички
кадри се наместват заедно: обратната дълбочина на всеки получава малко отместване и два малки наклона, така че
повърхността, видяна от два кадъра, да е на едно място и в двата (най-малки квадрати за всички наведнъж, с изхвърляне
на несъгласните точки). Грешката на един кадър срещу точната форма: трактор 1,30% -> 0,85% от размера, автобус
0,66% -> 0,49%, цветя 0,44% -> 0,39% (без общото издуване; с него 0,52%), динозавър 0,48% -> 0,47%.

Камерите не се пипат. Пробвано е: кадрите се съгласуват също толкова добре, но очертанията на точната форма в тях се
разминават повече (97,1% -> 95,7% съвпадение) - камерата се завърта около предмета, за да скрие наклон на дълбочината,
и детайлът се размазва настрани.
"""

import numpy as np
from scipy import ndimage

if __package__:
    from . import parallel as PAR
else:
    from app import parallel as PAR

POINTS = 2000  # точки от кадър
SIDE = 640  # пиксели: сравняват се умалени дълбочини; 50 големи кадъра в цял размер искаха 2 GB и сливането спираше
PAIRS = 12  # съседни кадри, с които се сравнява всеки
WIDEST = 65.0  # градуса между погледите им, най-много
GATES = (0.04, 0.02, 0.012)  # от размера, по проходи: по-далечните двойки точки не са едно и също място
FACES = 0.7  # косинус между нормалите на двете точки, най-малко
NOISE = 0.004  # от размера: обичайното разминаване на две дълбочини, след наместването
COUNTS = 0.05  # съседните точки грешат заедно: толкова от тях се броят за отделни
# От размера: колко се очаква да е сбъркана дълбочината (отместване, и наклоните до края на предмета). Каишка: с 0,01
# кадрите се съгласяват, но всички заедно се отплесват от точната форма (автобус 0,47% -> 0,58%).
SHIFT = 0.002
N = 3


class Frame:
    """Дълбочината на един кадър (поза (R, C, K), кутия на изрязването) с поправката ѝ x: отместване и два наклона."""

    def __init__(self, pose, box, depth: np.ndarray, size: float, rng):
        self.R, self.C, self.K = np.asarray(pose[0], float), np.asarray(pose[1], float), np.asarray(pose[2], float)
        size = float(size)
        self.box, self.size, self.x = box, size, np.zeros(N)
        # Лъчът на пиксел: rx е само от колоната му, ry само от реда.
        self.rx = ((np.arange(depth.shape[1]) + box[0] - self.K[0, 2]) / self.K[0, 0]).astype(np.float32)[None]
        self.ry = ((np.arange(depth.shape[0]) + box[1] - self.K[1, 2]) / self.K[1, 1]).astype(np.float32)[:, None]
        on = depth > 0
        self.far = float(np.median(depth[on]))
        v, u = np.nonzero(on)
        self.at = float(np.median(self.rx[0, u])), float(np.median(self.ry[v, 0]))
        self.wide = size / self.far / 2
        soft = np.maximum(ndimage.uniform_filter(on.astype(np.float32), 5), 1e-6)
        soft = np.where(on, ndimage.uniform_filter(np.where(on, depth, 0).astype(np.float32), 5) / soft, 0)
        jump = ndimage.maximum_filter(np.where(on, depth, 0), 5) - ndimage.minimum_filter(np.where(on, depth, 1e9), 5)
        good = ndimage.binary_erosion(on, iterations=4) & (jump < 0.03 * size)
        self.step = k = max(1, int(np.ceil(max(depth.shape) / SIDE)))  # оттук нататък: всеки k-ти пиксел
        self.good, self.soft = good[::k, ::k].copy(), soft[::k, ::k].astype(np.float32)
        v, u = np.nonzero(self.good)
        pick = rng.permutation(len(u))[:POINTS]
        self.u, self.v = u[pick], v[pick]
        self.settle()

    def bent(self, depth: np.ndarray, step: int = 1) -> np.ndarray:
        """Поправената дълбочина (0 остава 0); step: през колко пиксела е. Без умножение на матрици: вика се и от нишки
        (вижте parallel.py)."""
        c, p, q = (float(x) * self.size / self.far**2 for x in self.x)
        by_column = c + p * (self.rx[:, ::step] - self.at[0]) / self.wide
        by_row = q * (self.ry[::step] - self.at[1]) / self.wide
        inv = 1 / np.maximum(depth, np.float32(1e-9)) + (by_column + by_row)
        return np.where(depth > 0, 1 / np.maximum(inv, 1e-9), 0).astype(np.float32)

    def settle(self) -> None:
        """Дълбочината и нормалите след сегашната поправка."""
        k = self.step
        self.z = np.where(self.good, self.bent(self.soft, k), 0)
        P = np.stack([self.rx[:, ::k] * self.z, self.ry[::k] * self.z, self.z], -1)
        du, dv = np.zeros_like(P), np.zeros_like(P)
        du[:, 2:-2], dv[2:-2] = P[:, 4:] - P[:, :-4], P[4:] - P[:-4]
        n = np.cross(dv, du)
        n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)
        self.normal = np.where((n * P).sum(-1, keepdims=True) > 0, -n, n)

    def done(self) -> "Frame":
        """Нататък трябва само bent."""
        self.good = self.soft = self.z = self.normal = self.u = self.v = None
        return self

    def world(self, u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Точките на тези пиксели (от умалената дълбочина), нормалите им и как се местят от трите числа (точки x 3 x N)."""
        z, rx, ry = self.z[v, u].astype(float), self.rx[0, u * self.step].astype(float), self.ry[v * self.step, 0].astype(float)
        ray = np.stack([rx, ry, np.ones(len(u))], 1)
        by = np.stack([np.ones(len(u)), (rx - self.at[0]) / self.wide, (ry - self.at[1]) / self.wide], 1)
        J = (ray @ self.R)[:, :, None] * (-(z**2) * self.size / self.far**2)[:, None, None] * by[:, None, :]
        return (ray * z[:, None]) @ self.R + self.C, self.normal[v, u] @ self.R, J


def meeting(a: Frame, b: Frame, gate: float):
    """Къде точките на a попадат върху повърхността на b: разликите по нормалата ѝ и производните им по поправките на
    двата кадъра (всичко в части от размера); None, когато няма достатъчно общо."""
    P, n, Ja = a.world(a.u, a.v)
    x = (P - b.C) @ b.R.T
    front = np.where(x[:, 2] > 1e-6, x[:, 2], np.inf)
    u = np.rint((x[:, 0] / front * b.K[0, 0] + b.K[0, 2] - b.box[0]) / b.step).astype(int)
    v = np.rint((x[:, 1] / front * b.K[1, 1] + b.K[1, 2] - b.box[1]) / b.step).astype(int)
    ok = np.isfinite(front) & (u >= 0) & (v >= 0) & (u < b.z.shape[1]) & (v < b.z.shape[0])
    ok[ok] &= b.z[v[ok], u[ok]] > 0
    Q, m, Jb = b.world(u[ok], v[ok])
    off = ((P[ok] - Q) * m).sum(1) / b.size
    keep = (np.abs(off) < gate) & ((n[ok] * m).sum(1) > FACES)
    if keep.sum() < 50:
        return None
    m = m[keep] / b.size
    return off[keep], np.einsum("ij,ijk->ik", m, Ja[ok][keep]), -np.einsum("ij,ijk->ik", m, Jb[keep])


def settled(frames: list, size: float, shift: float = SHIFT, say=lambda text: None) -> list:
    """frames: (поза (R, C, K), кутия, дълбочина). За всеки връща функция: негова дълбочина -> поправената."""
    rng = np.random.default_rng(0)
    F = [Frame(*f, size, rng) if (f[2] > 0).sum() > 2000 else None for f in frames]
    live = [i for i, f in enumerate(F) if f is not None and len(f.u) > 200]
    looks = np.array([np.asarray(f[0][0], float)[2] for f in frames])
    ang = np.degrees(np.arccos(np.clip(looks @ looks.T, -1, 1)))
    pairs = []
    for i in live:
        near = [j for j in sorted(live, key=lambda j: ang[i, j]) if j != i and ang[i, j] <= WIDEST]
        half = PAIRS // 2  # половината най-близки, другите през целия ъгъл: само с близките грешката се трупа наоколо
        rest = near[half:]
        pairs += [(i, j) for j in near[:half] + rest[:: max(1, len(rest) // half)][:half]]
    first = last = None
    for gate in GATES:
        H, g, offs = np.zeros((len(F) * N, len(F) * N)), np.zeros(len(F) * N), []
        for i, j in pairs:  # не в нишки: вътре се умножават матрици
            m = meeting(F[i], F[j], gate)
            if m is None:
                continue
            off, J = m[0], np.concatenate(m[1:], 1)
            weighted = J * (COUNTS / NOISE**2 * (1 - (off / gate) ** 2) ** 2)[:, None]  # далечните не дърпат (Тюки)
            at = np.r_[i * N : i * N + N, j * N : j * N + N]
            H[np.ix_(at, at)] += weighted.T @ J
            g[at] += weighted.T @ off
            offs.append(np.median(np.abs(off)))
        if not offs:
            break
        now = np.concatenate([np.zeros(N) if f is None else f.x for f in F])
        x = np.linalg.solve(H + np.eye(len(H)) / shift**2, H @ now - g)
        x = x.reshape(-1, N)
        x[live, 0] -= x[live, 0].mean()  # всички заедно не се приближават и не се отдалечават: предметът се издуваше
        for i in live:
            F[i].x = x[i]
        PAR.each(lambda i: F[i].settle(), live)
        last = float(np.mean(offs))
        first = last if first is None else first
    if first is not None:
        say(f"frames' depths settled together: surfaces seen by two frames {first:.2%} apart before, {last:.2%} after")
    return [(lambda d: d) if f is None else f.done().bent for f in F]
