"""Проверка по снимките: какво трябва да се вижда на всяка снимка, ако детайлът е такъв, какъвто е сглобен досега.

Отблизо снимката не е чертеж: кръгла издатина изглежда по-ниска в краищата си, а по-далечното е по-малко. Очертание,
поправено с височините от мрежата, понякога има от това клинове, зъбци и крачета, които ги няма. Тук е обратното:
формата с кубчета (levels.Model) се гледа през камерата на снимката (looks), камерата се намества до съвпадение (Sight),
и само където снимката показва друго (wrong), в детайла липсва или е в повече нещо."""

import math

import numpy as np
from scipy import ndimage

RING = 300  # на толкова равни места очертанието на снимката се сравнява с това, което трябва да се вижда
MARGIN = 0.05  # поле около детайла (дял от размера)
LOOSE = (0.03, 0.012, 0.006)  # разлика над толкова (дял от размера) не дърпа камерата: там детайлът е друг
PRIOR = {"tilt": math.radians(4), "turn": math.radians(2), "focal": 0.03, "far": 0.25, "at": 0.25}
# колко може да е неточна камерата: наклонена, завъртяна, с друго фокусно разстояние, по-далеч и встрани (дял)
EVEN_FIT = 0.004  # грешка от толкова (дял от размера) тежи колкото едно от горните
WALL = 0.03  # стена се търси на снимката до толкова (дял от размера) от мястото си
STEADY = 0.01  # и е намерена, ако точките по нея се разминават най-много толкова
ACROSS = 15  # толкова са точките
BEHIND = 0.06  # толкова навътре (дял от размера) се гледа докъде стига стената на всяка височина
CAMERA = 190  # клетки по най-големия размер, докато се намества камерата
CELLS = 380  # и при сравняването
SHADE = (0.25, 0.12)  # тъмното до стената на канал, което на снимката минава за детайл: дял от ширината му, от височината


def slabs(occ: np.ndarray, T: float) -> list[tuple[np.ndarray, float, float]]:
    """occ[u, v, височина] като призми: (сечението, от, до) в мм; еднаквите слоеве са една."""
    nt = occ.shape[2]
    flat = occ.reshape(-1, nt)
    ends = [0, *(np.flatnonzero((flat[:, 1:] != flat[:, :-1]).any(0)) + 1).tolist(), nt]
    return [(occ[:, :, a], a / nt * T, b / nt * T) for a, b in zip(ends, ends[1:]) if occ[:, :, a].any()]


def looks(parts: list, size: tuple, eye: tuple, grid: tuple) -> tuple[np.ndarray, np.ndarray]:
    """(силуетът на призмите (slabs) за око в eye = (u, v, височина над масата), върху равнината на масата, без дупките
    в него; кое от него е само стена на канал, видяна отвътре). Тя е в сянка и на снимката ту е от детайла, ту не;
    стъпало, отворено навън, се вижда добре.
    grid: (начало u, начало v, клетка, брой u, брой v)."""
    U, V, _ = size
    cu, cv, zc = eye
    a0, b0, g, na, nb = grid
    A, B = a0 + (np.arange(na) + 0.5) * g, b0 + (np.arange(nb) + 0.5) * g
    out, top = np.zeros((na, nb), bool), np.zeros((na, nb), bool)
    reach = max(abs(cu), abs(U - cu), abs(cv), abs(V - cv))
    for k, (layer, h0, h1) in enumerate(parts):  # през колкото се мести с една клетка
        nu, nv = layer.shape
        s0, s1 = zc / (zc - h0), zc / (zc - h1)
        for s in np.linspace(s0, s1, 2 + int(reach * (s1 - s0) / g)):
            iu = np.floor((cu + (A - cu) / s) / U * nu).astype(int)
            iv = np.floor((cv + (B - cv) / s) / V * nv).astype(int)
            i0, i1 = np.searchsorted(iu, [0, nu])
            j0, j1 = np.searchsorted(iv, [0, nv])
            if i1 > i0 and j1 > j0:
                face = layer[iu[i0:i1]][:, iv[j0:j1]]
                out[i0:i1, j0:j1] |= face
        if i1 > i0 and j1 > j0:  # горната страна на призмата, където над нея няма друга
            over = k + 1 < len(parts) and parts[k + 1][1] <= h1 + 1e-9
            top[i0:i1, j0:j1] |= face & ~parts[k + 1][0][iu[i0:i1]][:, iv[j0:j1]] if over else face
    out, top = ndimage.binary_fill_holes(out), ndimage.binary_fill_holes(top)
    return out, out & ~top & (between(top) | between(top.T).T)


def between(mask: np.ndarray) -> np.ndarray:
    """Клетките, от двете страни на които по първата ос има от маската."""
    return np.logical_or.accumulate(mask, 0) & np.logical_or.accumulate(mask[::-1], 0)[::-1]


def fill(ring, nu: int, nv: int) -> np.ndarray:
    """Клетките [nu, nv], чиято среда е в многоъгълника ring (в клетки). PIL оцветява и допрените: всяка форма излизаше
    с до клетка по-широка."""
    p, v = np.asarray(ring, float), np.arange(nv) + 0.5
    q = np.roll(p, -1, 0)
    e, j = np.nonzero((p[:, 1, None] <= v) != (q[:, 1, None] <= v))
    u = p[e, 0] + (v[j] - p[e, 1]) / (q[e, 1] - p[e, 1]) * (q[e, 0] - p[e, 0])
    turns = np.zeros((nu + 1, nv), int)
    np.add.at(turns, (np.clip(np.ceil(u - 0.5), 0, nu).astype(int), j), 1)
    return np.cumsum(turns, 0)[:nu] % 2 == 1


def shaded(made: np.ndarray, most: float) -> np.ndarray:
    """Клетките на каналите покрай стените им (до most клетки): дъното там е в сянка и на снимката често изглежда част от
    детайла."""
    out = np.zeros(made.shape, bool)
    for m, o in ((made, out), (made.T, out.T)):
        gap, n, i = between(m) & ~m, len(m), np.arange(len(m))[:, None]
        a = i - np.maximum.accumulate(np.where(gap, -1, i), 0)  # колко е до стената от едната страна и от другата
        b = np.minimum.accumulate(np.where(gap, n, i)[::-1], 0)[::-1] - i
        o |= gap & (np.minimum(a, b) <= np.minimum(SHADE[0] * (a + b - 1), most))
    return out


def signed(mask: np.ndarray) -> np.ndarray:
    """Разстоянието до края на маската в клетки: + вътре, - вън."""
    return ndimage.distance_transform_edt(mask) - ndimage.distance_transform_edt(~mask)


def evenly(ring: np.ndarray, n: int) -> np.ndarray:
    q = np.r_[ring, ring[:1]]
    along = np.r_[0.0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
    t = np.arange(n) / n * along[-1]
    return np.c_[np.interp(t, along, q[:, 0]), np.interp(t, along, q[:, 1])]


def thick(mask: np.ndarray) -> float:
    """Дебелината в клетки на най-дебелото място."""
    return 2 * float(ndimage.distance_transform_edt(np.pad(mask, 1)).max()) if mask.any() else 0.0


class Sight:
    """Една снимка: лъчите до очертанието ѝ и камерата, от която е снимана."""

    def __init__(self, m: dict):
        cam, shot = m["cam"], m["shot"]
        w, h = shot["size"]
        px = np.asarray(shot["outer"], float)
        q = np.c_[px[:, 0] - w / 2, h / 2 - px[:, 1]] / cam["fpx"]
        self.name, self.axis, self.sign = m["name"], m["axis"], m["sign"]
        self.size = (m["U"], m["V"], m["T"])
        self.big = max(self.size[:2])
        self.rays = np.c_[q @ np.asarray(m["eu"], float), q @ np.asarray(m["ev"], float)]
        self.fpx, self.basis, self.photo = cam["fpx"], np.array([m["eu"], m["ev"]], float), np.array([w, h], float)
        self.start = np.array([-cam["a0"] * cam["su"], -cam["b0"] * cam["sv"], cam["zc"]])
        self.p = np.r_[self.start, np.zeros(4)]  # окото (u, v, височина), наклоните по u и v, завъртането, фокусното
        self.error = self.close = None
        self.held = False  # окото вече е намерено по отвесните стени (levels.plumb) и не се мести

    def parts(self, occ: np.ndarray, within: np.ndarray | None = None) -> list:
        """slabs на occ[x, y, z], както ги вижда снимката: [u, v, височина над масата]. within: само под това очертание
        [u, v], на по-ситна мрежа: ръбът му иначе се мести с до половин кубче и сравняването на две очертания е неточно."""
        v = np.moveaxis(occ, "xyz".index(self.axis), 2)
        out = slabs(v if self.sign > 0 else v[..., ::-1], self.size[2])
        if within is None:
            return out
        k = within.shape[0] // occ.shape["xyz".index(self.axis) == 0]
        return [(np.repeat(np.repeat(a, k, 0), k, 1) & within, lo, hi) for a, lo, hi in out]

    def grid(self, cells: int) -> tuple:
        g = self.big / cells
        pad = MARGIN * self.big + self.big * self.size[2] / (0.8 * self.start[2] - self.size[2])
        return -pad, -pad, g, int((self.size[0] + 2 * pad) / g) + 1, int((self.size[1] + 2 * pad) / g) + 1

    def ring(self, p: np.ndarray, rays: np.ndarray) -> np.ndarray:
        """Очертанието на снимката върху равнината на масата при камера p."""
        a, b, t, f = p[3:]
        x, y = rays.T * math.exp(f)
        x, y = x * math.cos(t) - y * math.sin(t), x * math.sin(t) + y * math.cos(t)
        x, k = (x * math.cos(a) + math.sin(a)), (math.cos(a) - x * math.sin(a))
        x, y = x / k, y / k
        y, k = (y * math.cos(b) + math.sin(b)), (math.cos(b) - y * math.sin(b))
        x, y = x / k, y / k
        return np.c_[p[0] + x * p[2], p[1] + y * p[2]]

    def pixels(self, at: np.ndarray, p: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """(пикселите на точките (u, v, височина) на снимката, разстоянието им до окото по отвеса към масата)."""
        p = self.p if p is None else p
        a, b, t, f = p[3:]
        far = p[2] - at[:, 2]
        x = np.c_[(at[:, :2] - p[:2]) / far[:, None], np.ones(len(at))]
        turn = np.array([[math.cos(t), -math.sin(t), 0], [math.sin(t), math.cos(t), 0], [0, 0, 1]])
        tilt_u = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
        tilt_v = np.array([[1, 0, 0], [0, math.cos(b), math.sin(b)], [0, -math.sin(b), math.cos(b)]])
        ray = x @ np.linalg.inv(tilt_v @ tilt_u @ turn @ np.diag([math.exp(f), math.exp(f), 1])).T
        q = ray[:, :2] / ray[:, 2:] @ self.basis
        return np.c_[self.photo[0] / 2 + q[:, 0] * self.fpx, self.photo[1] / 2 - q[:, 1] * self.fpx], far

    def fit(self, occ: np.ndarray, moves: int = 3, within: np.ndarray | None = None) -> float:
        """Намества камерата, докато силуетът на occ съвпадне с очертанието на снимката. Връща средната разлика (дял от
        размера) там, където съвпадат. Накланянето, завъртането и мащабът само местят очертанието и са почти без пари, а
        за всяко ново място на окото силуетът се рисува наново: moves пъти (0: окото остава, където е)."""
        parts = self.parts(occ, within)
        return self.settle(lambda eye, grid: looks(parts, self.size, eye, grid), 0 if self.held else moves)

    def settle(self, looks_from, moves: int) -> float:
        """fit за силует looks_from(око, мрежа) -> (силуетът, стените на канали в него)."""
        grid = self.grid(CAMERA)
        g = grid[2]
        rays = evenly(self.rays, RING)
        far = self.start[2]
        sure = np.array([PRIOR["at"] * self.big, PRIOR["at"] * self.big, PRIOR["far"] * far, PRIOR["tilt"], PRIOR["tilt"],
                         PRIOR["turn"], PRIOR["focal"]])  # fmt: skip
        step = np.array([0.02 * self.big, 0.02 * self.big, 0.04 * far, 0.002, 0.002, 0.002, 0.002])
        base = np.r_[self.start, np.zeros(4)]
        keep = 0.25 * len(rays) * EVEN_FIT**2  # колко тежи началната камера спрямо всичките точки

        def field(p) -> list[np.ndarray]:
            made, wall = looks_from(tuple(p[:3]), grid)
            return [signed(q) * g / self.big for q in ((made, made & ~wall) if wall.any() else (made,))]

        def off(p, f):
            q = self.ring(p, rays)
            at = [(q[:, 0] - grid[0]) / g - 0.5, (q[:, 1] - grid[1]) / g - 0.5]
            r = [ndimage.map_coordinates(x, at, order=1, mode="nearest") for x in f]
            return r[0] if len(r) == 1 else np.minimum(r[0], 0) + np.maximum(r[1], 0)  # навсякъде по стената съвпада

        def cost(r, p, loose):
            return (loose**2 * (1 - 1 / (1 + (r / loose) ** 2))).sum() + keep * (((p - base) / sure) ** 2).sum()

        def moved(p, f, r, loose, free) -> tuple | None:
            """Една стъпка по параметрите free (тези под 3 са на окото); None: вече няма по-добро."""
            J = np.zeros((len(r), 7))
            for i in free:
                q = p.copy()
                q[i] += step[i]
                J[:, i] = (off(q, field(q) if i < 3 else f) - r) / step[i]
            J = J[:, free]
            w = 1 / (1 + (r / loose) ** 2) ** 2
            H = (J * w[:, None]).T @ J + np.diag(keep / sure[free] ** 2)
            way = np.zeros(7)
            way[free] = np.linalg.solve(H, -(J * w[:, None]).T @ r - keep / sure[free] ** 2 * (p - base)[free])
            now = cost(r, p, loose)
            for k in (1.0, 0.3):
                q = p + k * way
                fq = field(q) if free[0] < 3 else f
                rq = off(q, fq)
                if cost(rq, q, loose) < now * (1 - 1e-4):
                    return q, fq, rq
            return None

        def settled(p, f, r, rounds) -> tuple:
            for loose in rounds:
                for _ in range(6):
                    got = moved(p, f, r, loose, [3, 4, 5, 6])
                    if got is None:
                        break
                    p, f, r = got
            return p, f, r

        p = self.p.copy()
        f = field(p)
        p, f, r = settled(p, f, off(p, f), LOOSE)
        for _ in range(moves):
            got = moved(p, f, r, LOOSE[1], [0, 1, 2, 3, 4, 5, 6])
            if got is None:
                break
            p, f, r = settled(*got, LOOSE[1:])
        self.p = p
        near = np.abs(r) < 3 * LOOSE[-1]
        self.error = float(np.abs(r[near]).mean()) if near.any() else 1.0
        self.close = float(near.mean())
        return self.error

    def seen(self, cells: int = CELLS) -> np.ndarray:
        """Силуетът на самата снимка върху равнината на масата."""
        grid = self.grid(cells)
        return fill((self.ring(self.p, self.rays) - grid[:2]) / grid[2], grid[3], grid[4])

    def made(self, occ: np.ndarray, cells: int = CELLS, within: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Силуетът, който трябва да се вижда при форма occ (looks)."""
        return looks(self.parts(occ, within), self.size, tuple(self.p[:3]), self.grid(cells))

    def wrong(self, occ: np.ndarray, within: np.ndarray | None = None, shade: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """(в повече, липсващо) върху равнината на масата: силуетът на occ спрямо очертанието на снимката. shade: сянката
        в каналите не е липсващо."""
        seen, (made, wall) = self.seen(), self.made(occ, within=within)
        less = seen & ~made
        return made & ~seen & ~wall, less & ~shaded(made, SHADE[1] * self.size[2] / self.big * CELLS) if shade else less

    def miss(self, occ: np.ndarray, within: np.ndarray | None = None) -> float:
        """Колко средно е разстоянието между двата силуета (дял от размера), с камерата, при която е най-малко."""
        p = self.p.copy()
        self.fit(occ, 0, within)
        more, less = self.wrong(occ, within, shade=True)
        self.p = p
        seen = self.seen()
        edge = seen & ~ndimage.binary_erosion(seen)
        return float(more.sum() + less.sum()) / max(float(edge.sum()), 1.0) / CELLS

    def walls(self, occ: np.ndarray, within: np.ndarray, lines: list) -> np.ndarray:
        """Колко по-навън (мм) са на снимката правите стени на силуета within. lines: [(начало, край, нормалата навън,
        сигурна ли е)] в мм: сигурните са по рамката (общият размер е измерен) и по тях се намества камерата. nan: стената
        не личи или рамката не личи и от двете ѝ страни."""
        kept = self.p.copy()
        self.fit(occ, 0, within)
        p, self.p = self.p, kept
        eye, zc, size = p[:2], p[2], np.array(self.size[:2])
        v = np.moveaxis(occ, "xyz".index(self.axis), 2)
        v = v if self.sign > 0 else v[..., ::-1]
        n, m = np.array(v.shape[:2]), np.array(within.shape)
        low = np.arange(v.shape[2]) / v.shape[2] * self.size[2]
        high, cell = low + self.size[2] / v.shape[2], self.big / CAMERA
        back = (np.arange(int(BEHIND * CAMERA)) + 0.5) * cell  # навътре от стената: заобленият край не е до нея навсякъде
        out = np.full(len(lines), np.nan)
        who, spots = [], []  # от коя стена е точката; къде трябва да е на снимката, нормалата, стената пред ръба, мащабите
        ahead = np.arange(1, 2 * CAMERA) * cell
        for k, (a, b, normal, sure) in enumerate(lines):
            for t in np.linspace(0.1, 0.9, ACROSS):
                x = a + (b - a) * t
                beyond = (x + normal * ahead[:, None]) / size
                beyond = beyond[((beyond >= 0) & (beyond < 1)).all(1)]
                canal = within[tuple((beyond * m).astype(int).T)].any()  # срещу нея има друга стена
                inside = (x - normal * back[:, None]) / size
                iu, iv = np.clip((inside * n).astype(int), 0, n - 1).T
                has = v[iu, iv] & within[tuple(np.clip((inside * m).astype(int), 0, m - 1).T)][:, None]
                on = has.any(0)
                if not on.any():
                    continue
                far = (x - eye) @ normal - np.argmax(has, 0) * cell  # докъде стига всеки слой
                s = zc / (zc - np.where(far > 0, high, low))  # навън от средата се вижда горният му ръб, иначе долният
                seen = np.where(on, far * s, -np.inf)
                i, top = int(np.argmax(seen)), int(np.flatnonzero(on)[-1])
                along = np.array([-normal[1], normal[0]])
                spots.append((*(eye + (x - eye) @ along * s[i] * along + seen[i] * normal), *normal,
                              seen[top] - seen[i] if canal and far[top] <= 0 else 0.0, s[i], s[top]))  # fmt: skip
                who.append(k)
        if not spots:
            return out
        who, spots = np.array(who), np.array(spots)
        at, normal, (band, s0, s1) = spots[:, :2], spots[:, 2:4], spots[:, 4:].T
        along = np.c_[-normal[:, 1], normal[:, 0]]
        rays, spot = self.rays, np.arange(len(at))
        q = self.ring(p, rays)
        if (q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1]).sum() < 0:
            rays = rays[::-1]

        def off(p: np.ndarray) -> np.ndarray:
            q = self.ring(p, rays)
            d, g = q @ along.T - (at * along).sum(1), q @ normal.T - (at * normal).sum(1)
            d1, g1 = np.roll(d, -1, 0), np.roll(g, -1, 0)
            cross = (d < 0) & (d1 >= 0)  # тук снимката излиза навън по нормалата
            w = np.where(cross, d / np.where(cross, d - d1, 1), 0)
            go = np.where(cross, (1 - w) * g + w * g1, np.inf)
            go = go[np.argmin(np.abs(go), 0), spot]
            go = np.where(go > 0, go / s0, np.where(go >= band, 0.0, (go - band) / s1))
            return np.where(np.abs(go) <= WALL * self.big, go, np.nan)

        sure = np.array([line[3] for line in lines])[who]
        prior = 0.25 * (EVEN_FIT * self.big / np.array([PRIOR["tilt"], PRIOR["tilt"], PRIOR["turn"], PRIOR["focal"]])) ** 2
        for loose in (LOOSE[0], LOOSE[0], LOOSE[1]):
            r = off(p)
            J = np.stack([(off(p + 0.002 * (np.arange(7) == i)) - r) / 0.002 for i in range(3, 7)], 1)
            ok = sure & ~np.isnan(r) & ~np.isnan(J).any(1)
            if ok.sum() < ACROSS:
                break
            w = 1 / (1 + (r[ok] / (loose * self.big)) ** 2) ** 2
            H = (J[ok] * w[:, None]).T @ J[ok] + np.diag(prior * ok.sum())
            p = p.copy()
            p[3:] -= np.linalg.solve(H, (J[ok] * w[:, None]).T @ r[ok] + prior * ok.sum() * p[3:])
        r = off(p)
        for k in range(len(lines)):
            found = r[(who == k) & ~np.isnan(r)]
            if len(found) >= 0.6 * ACROSS and np.subtract(*np.percentile(found, [75, 25])) <= STEADY * self.big:
                out[k] = float(np.median(found))
        rim = [line[2] for line, go in zip(lines, out) if line[3] and not np.isnan(go)]
        for k, line in enumerate(lines):
            if len({np.sign(round(float(n @ line[2]), 3)) for n in rim} - {0.0}) < 2:
                out[k] = np.nan
        return out

    def flat(self, occ: np.ndarray, n: int = 1600) -> np.ndarray:
        """Очертанието на снимката без перспективата, с височините от формата досега: всяка точка се връща на мястото си
        от слоя, чийто край се вижда там. Където формата още няма изреза, стената му е през целия детайл: вижда се
        предният ѝ край, ако гледа навън от средата на снимката, иначе задният."""
        v = np.moveaxis(occ, "xyz".index(self.axis), 2)
        v = v if self.sign > 0 else v[..., ::-1]
        nu, nv, nt = v.shape
        U, V, T = self.size
        q = evenly(self.ring(self.p, self.rays), n)
        area = float((q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1]).sum())
        t = ndimage.gaussian_filter1d(np.roll(q, -3, 0) - np.roll(q, 3, 0), 3, axis=0, mode="wrap")
        out = np.c_[t[:, 1], -t[:, 0]] * (1 if area > 0 else -1)
        out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)
        eye, zc = self.p[:2], self.p[2]
        hs = (np.arange(nt) + 0.5) / nt * T
        s = zc / (zc - hs)
        X = eye + (q - eye)[:, None, :] / s[None, :, None]  # [точка, слой]: къде е тя, ако е на този слой
        inside = X - out[:, None, :] * 0.012 * self.big  # малко навътре
        iu = np.clip((inside[..., 0] / U * nu).astype(int), 0, nu - 1)
        iv = np.clip((inside[..., 1] / V * nv).astype(int), 0, nv - 1)
        has = v[iu, iv, np.arange(nt)[None]]
        ahead = ((q - eye) * out).sum(1) > 0
        front = nt - 1 - np.argmax(has[:, ::-1], 1)
        back = np.argmax(has, 1)
        k = np.where(ahead, front, back)
        ok = has.any(1)
        if not ok.any():
            return q
        near = ndimage.distance_transform_edt(~ok, return_distances=False, return_indices=True)[0]
        h = np.where(ahead, hs[k] + T / nt / 2, hs[k] - T / nt / 2)[near]
        return eye + (q - eye) * ((zc - h) / zc)[:, None]
