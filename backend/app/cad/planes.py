"""Къде точно е всяка стена на детайла: по ръба ѝ на снимката, която го вижда най-отблизо.

Стена от очертанието отстрани е ръб и на снимката отгоре. На първата тя понякога се вижда само в далечния си край, под
десет сантиметра детайл, и един процент грешка в камерата е милиметър; на втората ръбът ѝ е горе, близо до телефона, и е
на мястото си до десета от милиметъра. Затова всяка равнина (стена на очертание, дъно на стъпало, връх на издатина) се
търси като права линия на всички снимки, които я гледат отстрани, и се взима средното, претеглено по точността."""

import math

import numpy as np
from scipy import ndimage

from . import design as D
from . import rounds as RO
from . import walls as WA

REACH = 0.03  # на толкова (дял от размера) от мястото ѝ се търси
REACH_MM = 1.2
SIDE_OFF = 0.01  # а страната на джоб или ребро, премерена по картата - с още толкова от размера на стената
MANY = 90  # точки по линията
FEW = 14  # толкова трябва да се виждат
CLEAR = 0.5  # и по толкова от тях да има ръб
CAMERA_OFF = 0.012  # грешката от камерата: дял от разстоянието до равнината на очертанието, по която е наместена
PIXEL_OFF = 1.0
MERGED = 5.0  # пиксела: двата ръба на една стена по-близо от толкова не се различават
STEEP = 3.0  # по-стръмен връх на стена е краят ѝ
AS_IS = (0.15, 0.012)  # с толкова греши сегашното място: мм; дял от дебелината на детайла по посоката на снимката му


def filled(occ: np.ndarray, size: np.ndarray, at: np.ndarray) -> np.ndarray:
    """Има ли материал в точките at [..., 3] (мм)."""
    k = np.floor(at / size * occ.shape).astype(int)
    ok = ((k >= 0) & (k < occ.shape)).all(-1)
    k = np.clip(k, 0, np.array(occ.shape) - 1)
    return occ[k[..., 0], k[..., 1], k[..., 2]] & ok


class Lines:
    """Правите ръбове на формата (levels.Model) на една снимка."""

    def __init__(self, model, m: dict, e: RO.Edges, sight):
        self.occ, self.h = model.occ, model.h
        self.size = np.array([model.size[a] for a in "xyz"])
        self.m, self.e, self.sight = m, e, sight
        self.i, self.j = ("xyz".index(a) for a in D.plane_axes(m["axis"]))
        self.k = "xyz".index(m["axis"])
        eye = sight.p
        self.eye = np.zeros(3)
        self.eye[[self.i, self.j, self.k]] = eye[0], eye[1], eye[2] if m["sign"] > 0 else self.size[self.k] - eye[2]

    def pixels(self, at: np.ndarray) -> np.ndarray:
        high = at[..., self.k] if self.m["sign"] > 0 else self.size[self.k] - at[..., self.k]
        q = np.stack([at[..., self.i], at[..., self.j], high], -1)
        return self.sight.pixels(q.reshape(-1, 3))[0].reshape(*at.shape[:-1], 2)

    def clear_way(self, at: np.ndarray) -> np.ndarray:
        """Вижда ли се точката: по пътя до телефона няма материал."""
        way = self.eye - at
        far = np.linalg.norm(way, axis=1)
        t = (np.arange(1, 260) * self.h * 0.9)[None, :] / far[:, None]
        return ~(filled(self.occ, self.size, at[:, None] + way[:, None] * np.minimum(t, 1)[..., None]) & (t < 1)).any(1)

    def crest(self, axis: int, value: float, inner: int, along: np.ndarray) -> np.ndarray:
        """Докъде към телефона стига стената axis=value (материалът ѝ е към inner: 1 или -1) при всяка точка along; nan:
        там я няма."""
        n = self.occ.shape
        i = int((value + inner * 1.6 * self.h) / self.size[axis] * n[axis])
        if not 0 <= i < n[axis]:
            return np.full(len(along), np.nan)
        third = 3 - axis - self.k
        rows = np.moveaxis(np.take(self.occ, i, axis), 0 if third < self.k else 1, 0)  # [третата ос, посоката на снимката]
        rows = rows[np.clip((along / self.size[third] * n[third]).astype(int), 0, n[third] - 1)]
        cell = self.size[self.k] / n[self.k]
        far = self.size[self.k] - np.argmax(rows[:, ::-1], 1) * cell if self.m["sign"] > 0 else np.argmax(rows, 1) * cell
        return np.where(rows.any(1), far, np.nan)

    def find(self, axis: int, value: float, coord: float, lo: float, hi: float, inner: int = 0) -> tuple[float, float] | None:
        """Ръбът на равнината axis=value при координата coord по посоката на снимката, от lo до hi по третата ос: (с колко
        мм е встрани на снимката, с колко може да греши това), или None. inner: ръбът е по самия връх на стената, който може
        да е и наклонен (ребро), а не на coord; накъде по axis е материалът ѝ."""
        along = 3 - axis - self.k
        at, slope = np.zeros((MANY, 3)), np.zeros(MANY)
        at[:, axis], at[:, self.k] = value, coord
        at[:, along] = lo + (np.arange(MANY) + 0.5) / MANY * (hi - lo)
        there = np.ones(MANY, bool)
        if inner:
            top, step = self.crest(axis, value, inner, at[:, along]), (hi - lo) / MANY
            there = ~np.isnan(top)
            if there.sum() < FEW:
                return None
            top = np.interp(np.arange(MANY), np.flatnonzero(there), top[there])
            even = ndimage.uniform_filter1d(top, 9, mode="nearest")  # кубчетата правят наклона на стълба
            slope = ndimage.uniform_filter1d(np.gradient(even, step), 5, mode="nearest")
            there &= (np.abs(even - top) < 2.5 * self.h) & (np.abs(slope) < STEEP)
            at[:, self.k] = even
        q = 2.6 * self.h
        quads = []
        for a in (-1, 1):
            for b in (-1, 1):
                p = at.copy()
                p[:, axis] += a * q
                p[:, self.k] += b * q
                quads.append(filled(self.occ, self.size, p))
        quads = np.array(quads)  # около ръб има материал в една или в три от четирите посоки
        n = quads.sum(0)
        out = np.where(n == 1, np.argmax(quads[::-1], 0), np.where(n == 3, np.argmin(quads, 0), -1))  # към празното
        ok = (out >= 0) & there
        if ok.sum() < FEW:
            return None
        start = at.copy()
        start[:, axis] += np.where(out >= 2, 1, -1) * 1.6 * self.h
        start[:, self.k] += np.where(out % 2 == 1, 1, -1) * 1.6 * self.h
        ok[ok] = self.clear_way(start[ok])
        if ok.sum() < FEW:
            return None
        at, out = at[ok], out[ok]
        side, ahead = np.zeros(3), np.zeros(at.shape)
        side[axis], ahead[:, along], ahead[:, self.k] = 0.2, 0.2, 0.2 * slope[ok]
        base = self.pixels(at)
        per = (self.pixels(at + side) - base) / 0.2  # пиксели на снимката за мм встрани
        way = WA.unit(self.pixels(at + ahead) - base)
        fine = float(np.median(np.abs(per[:, 0] * way[:, 1] - per[:, 1] * way[:, 0]))) * self.e.k
        if fine < 0.5:
            return None
        reach = max(REACH * self.size.max(), REACH_MM)
        s = np.arange(-reach, reach + 1e-9, 0.5 / fine)
        spots = base[:, None] + per[:, None] * s[:, None]
        go = np.repeat(way[:, None], len(s), 1)
        rough, exact = WA.edge(self.e, spots, go), WA.edge(self.e, spots, go, True)
        there = np.minimum(rough / (2 * self.e.least), 1.0)
        there = np.maximum(there, 0.5 * np.maximum(np.roll(there, 1, 1), np.roll(there, -1, 1)))
        line = there.mean(0)
        look, off = line * np.exp(-0.5 * (s / (0.6 * reach)) ** 2), PIXEL_OFF / fine
        far = self.other_end(axis, value, at, out)
        if far is not None:  # стената е обърната към телефона: на снимката има два ръба, горе и долу
            turned = np.where(np.abs(per[:, 0] * way[:, 1] - per[:, 1] * way[:, 0]) > 1e-9, per[:, 0] * way[:, 1] - per[:, 1] * way[:, 0], 1e-9)
            go2 = self.pixels(far) - base
            by = float(np.median((go2[:, 0] * way[:, 1] - go2[:, 1] * way[:, 0]) / turned))  # другият е с толкова мм встрани
            if abs(by) * fine > 1.5:
                loose = int(round((0.15 * abs(by) * fine + 1) / 0.5))
                near = ndimage.maximum_filter1d(line, 2 * loose + 1)
                look = look * (1 + np.interp(s + by, s, near, left=0.0, right=0.0))
                if abs(by) * fine < MERGED or np.interp(s[int(np.argmax(look))] + by, s, near, left=0.0, right=0.0) < CLEAR:
                    off = math.hypot(off, 0.5 * by)  # сливат се или се вижда само единият: не е ясно кой е
        i = int(np.argmax(look))
        if line[i] < CLEAR:
            return None
        for _ in range(3):  # точното му място: на цветовете, а не на логаритъма им
            a, b = max(i - 4, 0), min(i + 5, len(s))
            sharp = np.where(rough[:, a:b] > self.e.least, exact[:, a:b], 0.0)
            sharp = (sharp / np.maximum(sharp.max(1, keepdims=True), 1e-9)).sum(0)
            w = np.maximum(sharp - 0.5 * sharp.max(), 0)
            found = float((w * s[a:b]).sum() / max(w.sum(), 1e-9))
            i = int(np.argmin(np.abs(s - found)))
        coord = float(np.median(at[:, self.k]))
        deep = abs(self.size[self.k] - coord if self.m["sign"] > 0 else coord)  # колко е под горния край на детайла
        return found, math.hypot(off, CAMERA_OFF * deep)

    def other_end(self, axis: int, value: float, at: np.ndarray, out: np.ndarray) -> np.ndarray | None:
        """Другият край на стената axis=value под или над точките at, ако тя е обърната към телефона."""
        up = np.where(out % 2 == 1, 1.0, -1.0)  # накъде по посоката на снимката е стената
        k = np.arange(1, 260) * 0.9 * self.h
        spots = np.repeat(at[:, None], len(k), 1)
        spots[..., self.k] += up[:, None] * (k + 1.6 * self.h)
        plus, minus = spots.copy(), spots.copy()
        plus[..., axis] += 2.6 * self.h
        minus[..., axis] -= 2.6 * self.h
        a, b = filled(self.occ, self.size, plus), filled(self.occ, self.size, minus)
        faces = float(np.median(np.where(a[:, 0], -1.0, 1.0)))  # нормалата ѝ: към празното
        if faces * (self.eye[axis] - value) <= 0:
            return None
        ends = np.argmax(np.c_[(a == b) | (a != a[:, :1]), np.ones(len(a), bool)], 1)
        far = at.copy()
        far[:, self.k] = at[:, self.k] + up * float(np.median(k[np.minimum(ends, len(k) - 1)] + 0.7 * self.h))
        return far


def together(found: list[tuple[float, float]], own: float) -> float | None:
    """Средното отместване от няколко снимки; own: с колко може да греши сегашното място. None: няма съгласие."""
    if not found:
        return None
    go, off = np.array(found).T
    w = 1 / off**2
    for _ in range(4):
        mean = float((w * go).sum() / (w.sum() + 1 / own**2))
        w = 1 / off**2 / (1 + ((go - mean) / (2 * off)) ** 2)
    return mean if abs(mean) < 3 * own else None
