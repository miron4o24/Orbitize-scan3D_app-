"""Проверка на построения детайл по самите снимки: ръбовете на готовото тяло, гледано през камерата на всяка снимка, се
рисуват върху нея и се мери колко встрани от него е очертанието ѝ. Верният модел ляга върху снимката; грешна мярка или
пропуснат изрез се виждат веднага (в червено), преди детайлът да е отпечатан.

python -m app.cad.check <папката на задачата> <къде>  ->  photos.json и check-<снимка>.jpg (service.check)"""

import json
import math
import sys
import traceback
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance
from scipy import ndimage

from . import design as D
from . import photos as P
from . import proof
from . import render as R

SIDE = 1200  # дългата страна на готовата картинка
SHARP = math.radians(22)  # ръб: стените му се чупят поне толкова (заобленията са от много по-малки стени)
OFF = (0.012, 0.7)  # разлика над толкова (дял от размера; мм) е място за проверка
RUN = 0.02  # ако е дълго поне толкова от обиколката
FINER = 4  # силуетът се рисува на толкова пъти по-ситна мрежа: ръбът на многоъгълника иначе е с половин клетка по-навън
SAME = 0.0015  # обърнатата снимка пасва също толкова добре: решават ръбовете вътре в детайла
WELL = 0.003  # толкова разлика между двата силуета (дял от размера) значи, че камерата е намерена
BETTER = 1.15  # ако личат на снимката толкова пъти повече, отколкото при прочетеното
GAP = 5  # пиксела между точките по ръбовете
REACH = 12  # на толкова пиксела от мястото си ръбът се търси на снимката
CLEAR = 0.12  # и е намерен, ако цветът се сменя поне толкова рязко (най-рязкото: 1)
LOOSE = 5.0  # разлика над толкова пиксела не дърпа камерата
SHADOW = 0.55  # толкова по-тъмно и от детайла, и от масата е сянка: там снимката не казва къде е ръбът
POINTS = 3_000_000  # най-много проби от повърхността на картинка
BAD = (225, 29, 72)


def silhouette(tris: np.ndarray, eye: tuple, grid: tuple) -> np.ndarray:
    """Силуетът на триъгълниците [n, 3, (u, v, височина)] за око в eye върху равнината на масата (proof.looks)."""
    a0, b0, g, na, nb = grid
    at = np.array(eye[:2])
    q = at + (tris[..., :2] - at) * (eye[2] / (eye[2] - tris[..., 2]))[..., None]
    q = (q - [a0, b0]) / g * FINER - 0.5
    im = Image.new("L", (na * FINER, nb * FINER))
    draw = ImageDraw.Draw(im)
    for t in q.reshape(-1, 6).tolist():
        draw.polygon(t, fill=1)
    big = np.asarray(im, np.uint8).reshape(nb, FINER, na, FINER).mean((1, 3)) >= 0.5
    return ndimage.binary_fill_holes(big.T)


class Look(proof.Sight):
    """Снимка на построения детайл: камерата ѝ се намества по силуета на самите му стени."""

    def __init__(self, m: dict, vertices: np.ndarray, faces: np.ndarray):
        super().__init__(m)
        i, j = (k for k in range(3) if k != "xyz".index(self.axis))
        h = vertices[:, "xyz".index(self.axis)]
        self.at = np.c_[vertices[:, i], vertices[:, j], h if self.sign > 0 else self.size[2] - h]  # (u, v, над масата)
        self.faces = faces
        a, b, c = np.moveaxis(self.at[faces], 1, 0)
        self.normal = np.cross(b - a, c - a)
        if (a * self.normal).sum() < 0:  # гледано отдолу или отзад координатите са огледални
            self.normal = -self.normal

    def front(self, p: np.ndarray) -> np.ndarray:
        """Кои стени са обърнати към окото: другите не се виждат."""
        return ((p[:3] - self.at[self.faces[:, 0]]) * self.normal).sum(1) > 0

    def meet(self, moves: int) -> float:
        """Намества камерата; връща разликата между двата силуета (по-голяма, ако и малко от тях съвпада)."""
        tris, none = self.at[self.faces], np.zeros((1, 1), bool)
        self.settle(lambda eye, grid: (silhouette(tris[self.front(np.array(eye))], eye, grid), none), moves)
        return self.error / max(self.close, 0.05)


def surface(xy: np.ndarray, far: np.ndarray, faces: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """1/разстоянието до най-близката стена за всеки пиксел (0: няма нищо)."""
    p, w = xy[faces], 1 / far[faces]
    e, f = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    area = 0.5 * np.abs(e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0])
    many = np.ceil(area * min(5.0, POINTS / max(area.sum(), 1.0))).astype(int) + 3
    who = np.repeat(np.arange(len(p)), many)
    k = np.arange(len(who))
    a, b = (k * 0.7548776662) % 1, (k * 0.5698402910) % 1  # равномерни точки в триъгълника
    a, b = np.where(a + b > 1, 1 - a, a), np.where(a + b > 1, 1 - b, b)
    c = np.c_[1 - a - b, a, b]
    at = np.einsum("ij,ijk->ik", c, p[who])
    near = (c * w[who]).sum(1)
    ix, iy = np.floor(at).astype(int).T
    ok = (ix >= 0) & (iy >= 0) & (ix < size[0]) & (iy < size[1])
    out = np.zeros((size[1], size[0]), np.float32)
    np.maximum.at(out, (iy[ok], ix[ok]), near[ok].astype(np.float32))
    return ndimage.grey_closing(out, 3)  # пиксел без проба от предната стена: там иначе прозира задната


def lines(mesh, at: np.ndarray, front: np.ndarray, xy: np.ndarray, far: np.ndarray,
          near: np.ndarray) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """Видимите части на острите ръбове и на края на заоблените стени: краищата им [n, 2, 2] в пиксели и [n, 2, 3] на
    детайла (at: върховете му, front: стените, обърнати към окото)."""
    a, b = np.asarray(mesh.face_adjacency).T
    drawn = (front[a] | front[b]) & ((mesh.face_adjacency_angles > SHARP) | (front[a] != front[b]))
    pairs = np.asarray(mesh.face_adjacency_edges)[drawn]
    behind = ndimage.minimum_filter(near, 3)  # ръб в подножието на стена: стига един съседен пиксел да не е пред него
    h, w = near.shape
    flat, solid = [], []
    for i, j in pairs:
        n = int(np.hypot(*(xy[j] - xy[i]))) + 2
        t = np.linspace(0, 1, n)
        q = xy[i] + (xy[j] - xy[i]) * t[:, None]
        inv = (1 - t) / far[i] + t / far[j]
        ix, iy = np.clip(q.astype(int), 0, [w - 1, h - 1]).T
        k = t / far[j] / inv  # същата точка по самия ръб: перспективата не го дели поравно
        for a, b in runs(inv >= behind[iy, ix] * (1 - 0.004)):
            if b - a > min(6, n - 1):
                flat.append((q[a], q[b - 1]))
                solid.append(at[i] + (at[j] - at[i]) * k[[a, b - 1]][:, None])
    return np.array(flat).reshape(-1, 2, 2), np.array(solid).reshape(-1, 2, 3)


def runs(flags: np.ndarray) -> list[tuple[int, int]]:
    ends = np.flatnonzero(np.diff(np.r_[False, flags, False].astype(int)))
    return list(zip(ends[::2].tolist(), ends[1::2].tolist()))


def ways(m: dict) -> list[dict]:
    """Снимката, както е прочетена, и обърната по всички начини: симетричният силует не казва кое е горе и кой край е."""
    eu, ev, c, U, V = np.asarray(m["eu"], float), np.asarray(m["ev"], float), m["cam"], m["U"], m["V"]
    u, v = -c["a0"] * c["su"], -c["b0"] * c["sv"]  # окото
    turns = [(eu, ev, u, v), (-eu, -ev, U - u, V - v), (-eu, ev, U - u, v), (eu, -ev, u, V - v)]
    if abs(U / V - 1) < 0.06:
        turns += [(ev, eu, v, u), (-ev, -eu, U - v, V - u), (-ev, eu, U - v, u), (ev, -eu, v, V - u)]
    out = []
    for a, b, x, y in turns:
        flip = (a[0] * b[1] - a[1] * b[0]) * (eu[0] * ev[1] - eu[1] * ev[0]) < 0
        out.append(m | {"eu": a, "ev": b, "sign": -m["sign"] if flip else m["sign"], "cam": c | {"a0": -x, "b0": -y, "su": 1.0, "sv": 1.0}})
    return out


def starts(shot: dict, o: dict, U: float, V: float, T: float) -> list[dict]:
    """Откъде може да е снимано, само по очертанието: ръбовете му са горе, по средата или на масата."""
    w, h = shot["size"]
    fpx = (shot.get("f35") or P.F35_DEFAULT) * math.hypot(w, h) / 43.27
    q = np.asarray(shot["outer"], float) * [1, -1] - [w / 2, -h / 2]
    a, b = q @ np.asarray(o["eu"], float), q @ np.asarray(o["ev"], float)
    r = math.sqrt(U * V / (np.ptp(a) * np.ptp(b)))
    return [{"fpx": fpx, "zc": fpx * r + up, "a0": a.min() * r, "b0": b.min() * r, "su": U / (np.ptp(a) * r), "sv": V / (np.ptp(b) * r)}
            for up in (T, T / 2, 0.0)]  # fmt: skip


class Picture:
    """Снимката около детайла и какво на нея трябва да се вижда."""

    def __init__(self, m: dict, photo: Image.Image):
        self.scale = photo.size[0] / m["shot"]["size"][0]
        outer = np.asarray(m["shot"]["outer"], float) * self.scale
        lo, hi = outer.min(0), outer.max(0)
        pad = 0.07 * (hi - lo).max()
        x0, y0 = np.maximum(np.floor(lo - pad), 0).astype(int)
        x1, y1 = np.minimum(np.ceil(hi + pad), photo.size).astype(int)
        self.k = SIDE / max(x1 - x0, y1 - y0)
        self.at = np.array([x0, y0])
        self.im = photo.crop((x0, y0, x1, y1)).resize((round((x1 - x0) * self.k), round((y1 - y0) * self.k)), Image.LANCZOS)
        self.ring = proof.evenly((outer - self.at) * self.k, 1200)
        im = Image.new("1", self.im.size)
        ImageDraw.Draw(im).polygon([tuple(q) for q in self.ring], fill=1)
        self.seen = np.asarray(im)
        self.away = proof.signed(self.seen)  # до очертанието на снимката: + вътре
        self.light = ndimage.gaussian_filter(np.asarray(self.im.convert("L"), float), 1.5)
        g = np.stack([ndimage.sobel(self.light, 1), ndimage.sobel(self.light, 0)])
        self.slope = g / max(float(np.percentile(np.hypot(*g), 98)), 1e-9)  # накъде и колко рязко се сменя цветът
        self.sharp = ndimage.maximum_filter(np.minimum(np.hypot(*self.slope), 1), 5)
        self.usual = float(self.sharp[self.seen].mean())

    def pixels(self, look: Look, at: np.ndarray, p: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        xy, far = look.pixels(at, p)
        return (xy * self.scale - self.at) * self.k, far

    def draw(self, look: Look, mesh) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(силуетът, краищата на видимите ръбове в пиксели и на детайла)."""
        xy, far = self.pixels(look, look.at)
        front = look.front(look.p)
        near = surface(xy, far, look.faces[front], self.im.size)
        return (ndimage.binary_fill_holes(near > 0), *lines(mesh, look.at, front, xy, far, near))

    def spots(self, mask: np.ndarray, flat: np.ndarray, solid: np.ndarray) -> tuple:
        """Точки по ръбовете: (на детайла, нормалата към ръба на снимката, по края на силуета ли е)."""
        way = flat[:, 1] - flat[:, 0]
        far = np.maximum(np.linalg.norm(way, axis=1), 1e-9)
        n = np.maximum(1, (far / GAP).astype(int))
        who = np.repeat(np.arange(len(n)), n)
        t = (np.arange(len(who)) - np.repeat(np.cumsum(n) - n, n) + 0.5) / n[who]
        xy = flat[who, 0] + way[who] * t[:, None]
        rim = np.abs(self.sample(proof.signed(mask), xy)) < 3
        return solid[who, 0] + (solid[who, 1] - solid[who, 0]) * t[:, None], np.c_[-way[:, 1], way[:, 0]][who] / far[who, None], rim

    @staticmethod
    def sample(img: np.ndarray, xy: np.ndarray) -> np.ndarray:
        return ndimage.map_coordinates(img, [xy[:, 1] - 0.5, xy[:, 0] - 0.5], order=1, mode="nearest")

    def beside(self, xy: np.ndarray, normal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(на колко пиксела по нормалата е ръбът на снимката, колко рязък е)."""
        s = np.arange(-REACH, REACH + 1)
        q = (xy[:, None] + s[None, :, None] * normal[:, None]).reshape(-1, 2)
        along = np.repeat(normal, len(s), 0)
        g = np.abs(self.sample(self.slope[0], q) * along[:, 0] + self.sample(self.slope[1], q) * along[:, 1]).reshape(len(xy), -1)
        k = np.argmax(g * (1 - 0.6 * np.abs(s) / REACH), 1)
        return s[k].astype(float), g[np.arange(len(xy)), k]

    def refine(self, look: Look, at: np.ndarray, normal: np.ndarray, rim: np.ndarray) -> None:
        """Камерата още веднъж, вече и по ръбовете вътре в детайла: силуетът на квадратно лице не казва откъде точно се
        гледа, а отворът и стъпалото в него - да."""
        base = np.r_[look.start, np.zeros(4)]
        far = look.start[2]
        sure = np.array([*[proof.PRIOR["at"] * look.big] * 2, proof.PRIOR["far"] * far, *[proof.PRIOR["tilt"]] * 2,
                         proof.PRIOR["turn"], proof.PRIOR["focal"]])  # fmt: skip
        step = np.array([1e-3 * far, 1e-3 * far, 1e-3 * far, 1e-3, 1e-3, 1e-3, 1e-3])
        gx, gy = np.gradient(self.away, axis=1), np.gradient(self.away, axis=0)
        for loose in (4 * LOOSE, 4 * LOOSE, 2 * LOOSE, 2 * LOOSE, 2 * LOOSE, LOOSE, LOOSE, LOOSE, LOOSE / 2, LOOSE / 2):
            xy, _ = self.pixels(look, at)
            go, clear = self.beside(xy, normal)
            r = np.where(rim, self.sample(self.away, xy), go)
            w = np.where(rim, 1.0, np.where((clear > CLEAR) & (np.abs(go) < REACH), np.minimum(clear / 0.4, 1), 0))
            w = w / (1 + (r / loose) ** 2) ** 2
            slope = np.where(rim[:, None], np.c_[self.sample(gx, xy), self.sample(gy, xy)], -normal)
            J = np.stack([((self.pixels(look, at, look.p + step * (np.arange(7) == i))[0] - xy) * slope).sum(1) / step[i]
                          for i in range(7)], 1)  # fmt: skip
            keep = 0.25 * w.sum() * (proof.EVEN_FIT * SIDE) ** 2 / sure**2
            H = (J * w[:, None]).T @ J + np.diag(keep + 1e-9)
            look.p = look.p - np.linalg.solve(H, (J * w[:, None]).T @ r + keep * (look.p - base))

    def proven(self, look: Look, at: np.ndarray, rim: np.ndarray) -> float:
        """Колко ръбове вътре в силуета личат на снимката на мястото си, без тези, които би трябвало, а не личат."""
        xy, _ = self.pixels(look, at[~rim])
        ok = self.sample(self.away, xy) > 0.012 * SIDE
        return float((self.sample(self.sharp, xy[ok]) - 1.3 * self.usual).sum()) if ok.any() else 0.0

    def judge(self, look: Look, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """За всяка точка от очертанието на снимката: (колко мм е от силуета, вярва ли ѝ се, трябва ли да се провери).
        Разликата е сбъркано изрязване на снимката, а не друг детайл, когато е в сянка или когато силуетът минава по
        по-ясен ръб от очертанието."""
        off = np.abs(self.sample(proof.signed(mask), self.ring)) * (look.p[2] - look.size[2] / 2) / (look.fpx * self.scale * self.k)
        bad = off > max(OFF[0] * max(look.size[:2]), OFF[1])
        both, none = mask & self.seen, ~ndimage.binary_dilation(mask | self.seen, iterations=round(0.02 * SIDE))
        dark = SHADOW * min(np.median(self.light[q]) if q.any() else 255.0 for q in (both, none))
        lab, count = ndimage.label(mask ^ self.seen)
        shade = np.r_[1.0, ndimage.median(self.light, lab, np.arange(1, count + 1))] < dark if count else np.zeros(1, bool)
        y, x = (np.clip((q - 0.5).round().astype(int), 0, n - 1) for q, n in zip(self.ring.T[::-1], mask.shape))
        iy, ix = ndimage.distance_transform_edt(lab == 0, return_distances=False, return_indices=True)[:, y, x]
        shade = shade[lab[iy, ix]]  # разликата, на чийто край е точката
        edge = mask ^ ndimage.binary_erosion(mask)
        iy, ix = ndimage.distance_transform_edt(~edge, return_distances=False, return_indices=True)[:, y, x]
        mine, theirs = self.sharp[iy, ix], self.sharp[y, x]
        n = len(bad)
        trust, check = ~(bad & shade), np.zeros(n, bool)
        bad &= trust
        first = 0 if bad.all() else int(np.argmin(bad))  # очертанието е затворено: започва се от място, което съвпада
        for a, b in runs(np.roll(bad, -first)):
            i = (np.arange(a, b) + first) % n
            if mine[i].mean() > theirs[i].mean():
                trust[i] = False
            elif b - a >= RUN * n:
                check[i] = True
        return off, trust, check


def one(mesh, m: dict, cams: list[dict], photo: Image.Image, sure: bool) -> tuple[dict, Image.Image]:
    """(мерките, картинката) за една снимка. cams: откъде може да е снимана; sure: коя стена е на нея, вече е ясно."""
    vertices, faces = np.asarray(mesh.vertices), np.asarray(mesh.faces)
    first = None
    for cam in cams:
        look = Look(m | {"cam": cam}, vertices, faces)
        error = look.meet(4)
        if first is None or error < first[0]:
            first = (error, look)
        if error < WELL:
            break
    met = [first]
    if not (sure and first[0] < 2 * WELL):
        eye = first[1].p[:3]
        known = m | {"cam": m["cam"] | {"fpx": first[1].fpx, "zc": eye[2], "a0": -eye[0], "b0": -eye[1], "su": 1.0, "sv": 1.0}}
        for q in ways(known)[1:]:
            look = Look(q, vertices, faces)
            if look.meet(0) < 3 * (first[0] + SAME):
                met.append((look.meet(3), look))
    least = min(e for e, _ in met)

    pic, best = Picture(m, photo), None
    for error, look in met:
        if error > least + SAME:
            continue
        mask, flat, solid = pic.draw(look, mesh)
        at, normal, rim = pic.spots(mask, flat, solid)
        pic.refine(look, at, normal, rim)
        proven = pic.proven(look, at, rim)
        if best is None or proven > BETTER * max(best[0], 0) + 5:
            best = (proven, look)
    look = best[1]
    mask, flat, _ = pic.draw(look, mesh)
    off, trust, check = pic.judge(look, mask)

    im = ImageEnhance.Color(pic.im).enhance(0.55)
    draw = ImageDraw.Draw(im, "RGBA")
    for width, colour in ((7, (20, 22, 28, 150)), (3, (*R.ACCENT, 255))):
        for a, b in flat:
            draw.line([tuple(a), tuple(b)], fill=colour, width=width)
    for a, b in runs(check):
        draw.line([tuple(q) for q in pic.ring[a:b]], fill=(*BAD, 235), width=8, joint="curve")
    size, sure = max(look.size[:2]), off[trust] if trust.any() else off
    return {"off": round(float(sure.mean()), 2), "within": round(float((sure <= max(0.01 * size, 0.5)).mean()), 3),
            "worst": round(float(np.percentile(sure, 98)), 2), "differs": bool(check.any()),
            "shown": round(float(trust.mean()), 3)}, im  # fmt: skip


def run(job: Path, to: Path) -> list[dict]:
    """Проверява детайла по всичките му снимки; картинките са в папката to. Празно за тяло на въртене."""
    import trimesh

    from . import service as S
    from .levels import placed
    from .vision import load

    out = job / "cad" / "out"
    d = json.loads((out / "design.json").read_text(encoding="utf-8"))
    if d.get("kind") != "block":
        return []
    mesh = trimesh.load(out / "part.stl", force="mesh")
    L, W, H = S.sizes(d)
    mesh.apply_translation(np.array([L, W, H]) / 2 - mesh.bounds.mean(0))
    sh = S.shots(job)
    orient = S.layout(job, sh, (L, W, H), S.sanitize_flips(d.get("flips")))["orient"]
    known = job / "cad" / "cameras.json"
    known = json.loads(known.read_text(encoding="utf-8")) if known.exists() else {}
    found = []
    for name in S.present(job):
        o = known.get(name) or orient.get(name)
        if name not in sh or not o or o["view"] not in D.VIEW_AXES:
            continue
        U, V = P.view_sizes(o["view"], L, W, H)
        T = {"top": H, "side": W, "end": L}[o["view"]]
        cams = ([o["cam"]] if o.get("cam") else []) + starts(sh[name], o, U, V, T)
        m = placed({"U": U, "V": V, "T": T, "cam": cams[0], "name": name}, o, sh[name], None, None)
        try:
            got, im = one(mesh, m, cams, load(S.photo_path(job, name)), name in known)
        except Exception:  # noqa: BLE001 - една снимка без проверка не спира другите
            traceback.print_exc()
            continue
        im.save(to / f"check-{name}.jpg", quality=88)
        found.append({"photo": name, "title": S.title(job, name)} | got)
    return found


if __name__ == "__main__":
    result = run(Path(sys.argv[1]), Path(sys.argv[2]))
    (Path(sys.argv[2]) / "photos.json").write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
