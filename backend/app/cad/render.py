"""Картинки на инженерния режим (PIL, без външни услуги):

- question: това, което трябва да се измери (размерна линия, отвор, заоблен ъгъл) в оранжево, нарисувано върху
  снимката на човека, ако изгледът има снимка, иначе върху чертеж на изгледа; overall: общите размери върху снимките,
  преди да има описание;
  дълбочина - с разрез под снимката: между кои две повърхности се мери;
- overlay: очертанието от описанието върху снимката (екранът "Какво виждам");
- drawing: чертеж с изгледите и всички размери (оценените със звездичка)."""

import math

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFont
from shapely import affinity
from shapely.geometry import LineString, MultiLineString, Polygon
from shapely.geometry import box as rectangle
from shapely.ops import unary_union

from . import circle
from . import design as D

FONTS = ("arial.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf")
BOLD = ("arialbd.ttf", "DejaVuSans-Bold.ttf", "LiberationSans-Bold.ttf")
INK = (38, 41, 48)
SOFT = (150, 156, 166)
FILL = (233, 236, 241)
ACCENT = (232, 93, 4)  # оранжево: това се мери
BLUE = (37, 99, 235)
PAPER = (252, 252, 253)
LOW = (243, 245, 248)  # дъното на джоб
VIEW_NORMAL = {"top": "z", "side": "y", "end": "x", "profile": "y"}


def font(px: int, bold: bool = False):
    for name in BOLD if bold else FONTS:
        try:
            return ImageFont.truetype(name, px)
        except OSError:
            pass
    return ImageFont.load_default(px)


def mm(v: float) -> str:
    return f"{v:.2f}".rstrip("0").rstrip(".").replace(".", ",")


# --- Геометрията на изглед от описанието -----------------------------------------------------------------------------


def arc_outline(pts: list[tuple[float, float, float]], steps: int = 10) -> np.ndarray:
    """Ъглите (u, v, r) -> начупена линия със заоблените ъгли като дъги (същото като outline() в part.py)."""
    return np.asarray(D.arc_points(pts, steps))


def view_size(d: dict, view: str) -> tuple[float, float]:
    if view == "profile":
        return D.total(d, "x"), D.value(d, "D")
    a, b = D.VIEW_AXES[view]
    return D.total(d, a), D.total(d, b)


def silhouette(d: dict, view: str) -> np.ndarray:
    """Очертанието на изгледа в мм (u, v), с дъгите."""
    if view == "profile":  # профилът (x, r) огледан около оста: горе R + r, долу R - r
        R = D.value(d, "D") / 2
        pts = arc_outline(D.outline(d, "profile"))  # с дъгите на заоблените ъгли
        top = Polygon(np.c_[pts[:, 0], R + pts[:, 1]]).buffer(0)
        bottom = Polygon(np.c_[pts[:, 0], R - pts[:, 1]]).buffer(0)
        shape = top.union(bottom)
        if shape.geom_type != "Polygon":
            shape = max(shape.geoms, key=lambda g: g.area)
        return np.asarray(shape.exterior.coords)[:-1]
    if d["views"].get(view, {}).get("round"):
        U, V = view_size(d, view)
        t = np.linspace(0, 2 * math.pi, 144, endpoint=False)
        return np.c_[U / 2 + U / 2 * np.cos(t), V / 2 + V / 2 * np.sin(t)]
    pts = arc_outline(D.outline(d, view))
    if stepped(d):
        pts = stepped_outline(d, view, pts)
    cuts = [p for f, p in features_in(d, view, channels=True) if f.get("open")]
    if not cuts:
        return pts
    shape = Polygon(pts).buffer(0)
    for c in cuts:  # каналът до стената е вдлъбнатина в очертанието
        shape = shape.difference(Polygon(c).buffer(0.01))
    if shape.is_empty:
        return pts
    if shape.geom_type != "Polygon":
        shape = max(shape.geoms, key=lambda g: g.area)
    return np.asarray(shape.exterior.coords)[:-1]


def stepped(d: dict) -> bool:
    """Има нива по стените: очертанията отстрани следват и от тях (плоча с втулка е записана като блок със стъпало)."""
    return any(f["t"] in ("layer", "turn") or f.get("islands") or f.get("over") for f in d["features"])


def stepped_outline(d: dict, view: str, pts: np.ndarray) -> np.ndarray:
    """Очертанието на изгледа след стъпалата и джобовете, срязани по другите две оси: детайлът е резени по оста на
    срязването и всеки се вижда отстрани колкото е широк."""
    shape = Polygon(pts).buffer(0)
    u, v = D.VIEW_AXES[view]
    for axis in (u, v):
        shape = shape.intersection(seen_across(d, axis, view)).buffer(0)
    for f in d["features"]:
        if f["t"] == "turn" and f["axis"] in (u, v) and D.present(d, f):
            shape = shape.intersection(turned_across(d, f, view)).buffer(0)
    if shape.is_empty:
        return pts
    if shape.geom_type != "Polygon":
        shape = max(shape.geoms, key=lambda g: g.area)
    return np.asarray(shape.exterior.coords)[:-1]


def turned_across(d: dict, f: dict, view: str):
    """Силуетът на кръглото тяло (turn.py) отстрани; на другите височини - целият изглед."""
    axis, T = f["axis"], D.total(d, f["axis"])
    a, b = D.plane_axes(axis)
    other = next(q for q in D.VIEW_AXES[view] if q != axis)
    wide, mean = D.total(d, other), (D.total(d, a) + D.total(d, b)) / 2
    c = f["c"][(a, b).index(other)] * wide

    def flat(pts):  # (напряко, по оста) -> осите на изгледа
        return Polygon(pts if D.VIEW_AXES[view][1] == axis else [(y, x) for x, y in pts]).buffer(0)

    out, free = [], 0.0
    for part in sorted(f["profile"]):
        line = [(h * T, r * mean) for h, r in part]
        out += [flat([(-wide, free), (2 * wide, free), (2 * wide, line[0][0]), (-wide, line[0][0])])] if line[0][0] > free else []
        out.append(flat([(c - r, h) for h, r in line] + [(c + r, h) for h, r in line[::-1]]))
        free = line[-1][0]
    out += [flat([(-wide, free), (2 * wide, free), (2 * wide, T), (-wide, T)])] if free < T else []
    return unary_union([q.buffer(1e-6) for q in out])


def removed(d: dict, axis: str) -> tuple:
    """(очертанието по axis, какво се маха от детайла по нея: [(от коя страна, колко под стената, площ, [(издатина,
    колко е върхът ѝ под стената)])])."""
    normal = next(k for k, n in VIEW_NORMAL.items() if n == axis and k != "profile")
    T = D.total(d, axis)
    outline = Polygon(plain_outline(d, normal)).buffer(0)
    shapes = {f["id"]: (f, Polygon(p).buffer(0)) for f, p in features_in(d, normal, channels=True)}
    whole = outline.buffer(10 * T)
    U, V = view_size(d, normal)

    def area(f: dict, poly):
        if f["t"] == "layer":
            return whole
        x0, y0, x1, y1 = poly.bounds  # елементът, който излиза през ръба
        over = f.get("over") or []
        more = [rectangle(-T, y0, x1, y1)] if "u-" in over else []
        more += [rectangle(x0, y0, U + T, y1)] if "u+" in over else []
        more += [rectangle(x0, -T, x1, y1)] if "v-" in over else []
        more += [rectangle(x0, y0, x1, V + T)] if "v+" in over else []
        return unary_union([poly, *more])

    cuts = []
    for f in d["features"]:
        if f.get("axis") != axis or f.get("keep") or f.get("boss") or not D.present(d, f):
            continue
        if f["t"] != "layer" and f["id"] not in shapes:
            continue
        deep = D.depth_of(d, f) if f.get("depth") else T + 1
        tops = [(shapes[i][1], min(D.tilt_of(d, shapes[i][0]) or (D.depth_of(d, shapes[i][0]),)))
                for i in f.get("islands") or [] if i in shapes]  # fmt: skip
        cuts.append((f.get("side", "+"), deep, area(f, shapes.get(f["id"], (None, None))[1]), tops))
    return outline, cuts


def plain_outline(d: dict, view: str) -> np.ndarray:
    """Очертанието на изгледа, както е в описанието (без стъпалата и каналите, които го променят)."""
    if (d["views"].get(view) or {}).get("round"):
        U, V = view_size(d, view)
        t = np.linspace(0, 2 * math.pi, 144, endpoint=False)
        return np.c_[U / 2 + U / 2 * np.cos(t), V / 2 + V / 2 * np.sin(t)]
    return arc_outline(D.outline(d, view))


def seen_across(d: dict, axis: str, view: str):
    """Какво се вижда в `view` от детайла, ако се гледат само очертанието и елементите по `axis` (ос на изгледа)."""
    T = D.total(d, axis)
    outline, cuts = removed(d, axis)
    at = {0.0, T}
    for side, deep, _, tops in cuts:
        at |= {T - x if side == "+" else x for x in [deep, *(t for _, t in tops)] if 0 < x < T}
    at = sorted(at)
    other = next(a for a in D.VIEW_AXES[view] if a != axis)
    k = D.plane_axes(axis).index(other)
    out = []
    for a, b in zip(at, at[1:]):
        mid, left = (a + b) / 2, outline
        for side, deep, where, tops in cuts:
            under = T - mid if side == "+" else mid
            if under >= deep:
                continue
            kept = [q for q, top in tops if under >= top]
            left = left.difference(where.difference(unary_union(kept)) if kept else where)
        for g in getattr(left, "geoms", [left]):
            if g.area < 1e-6:
                continue
            lo, hi = g.bounds[k], g.bounds[k + 2]
            first = D.VIEW_AXES[view][0] == axis
            out.append(rectangle(a - 1e-6, lo, b + 1e-6, hi) if first else rectangle(lo, a - 1e-6, hi, b + 1e-6))
    return unary_union(out)


def features_in(d: dict, view: str, channels: bool = False) -> list[tuple[dict, np.ndarray]]:
    """Елементите, които се виждат в изгледа като очертания: (елемент, точки в мм). Каналите до стената (вече
    изрязани от очертанието в silhouette) - само с channels, като правоъгълника в детайла."""
    normal = VIEW_NORMAL[view]
    out = []
    for f in d["features"]:
        if f["t"] not in ("hole", "rect", "slot") or (f.get("open") and not channels) or not D.present(d, f):
            continue  # размер 0: елементът го няма (отвор от отблясък, махнат с 0) - и не се рисува
        place = D.feature_place(d, f)
        if f["axis"] != normal:
            continue
        cu, cv = place["u"], place["v"]
        if f["t"] == "hole":
            r = D.value(d, f["d"]) / 2
            t = np.linspace(0, 2 * math.pi, 48)
            out.append((f, np.c_[cu + r * np.cos(t), cv + r * np.sin(t)]))
        elif f["t"] == "rect" and f.get("shape"):
            w, h = D.value(d, f["w"]), D.value(d, f["h"])
            out.append((f, np.array([(cu + (a - 0.5) * w, cv + (b - 0.5) * h) for a, b in f["shape"]])))
        elif f["t"] == "rect":
            w, h = D.value(d, f["w"]), D.value(d, f["h"])
            r = D.value(d, f["r"]) if f.get("r") else 0.0
            r = min(r, w / 2 - 1e-3, h / 2 - 1e-3)
            out.append((f, arc_outline([(cu - w / 2, cv - h / 2, r), (cu + w / 2, cv - h / 2, r),
                                        (cu + w / 2, cv + h / 2, r), (cu - w / 2, cv + h / 2, r)])))  # fmt: skip
        else:
            ln, w = D.value(d, f["len"]), D.value(d, f["w"])
            lu, lv = (ln, w) if f.get("angle", 0) == 0 else (w, ln)
            r = min(lu, lv) / 2 - 1e-3
            out.append((f, arc_outline([(cu - lu / 2, cv - lv / 2, r), (cu + lu / 2, cv - lv / 2, r),
                                        (cu + lu / 2, cv + lv / 2, r), (cu - lu / 2, cv + lv / 2, r)])))  # fmt: skip
    return out


# --- Рисуване --------------------------------------------------------------------------------------------------------


class Sheet:
    """Изглед в мм върху картинка: v нагоре, с поле за размерните линии."""

    halo = False  # бял кант под линиите (върху снимка)

    def __init__(self, im: Image.Image, box: tuple[int, int, int, int], U: float, V: float):
        self.im, self.draw = im, ImageDraw.Draw(im)
        x0, y0, x1, y1 = box
        self.s = min((x1 - x0) / U, (y1 - y0) / V)
        self.ox = x0 + ((x1 - x0) - U * self.s) / 2
        self.oy = y1 - ((y1 - y0) - V * self.s) / 2
        self.U, self.V = U, V

    def px(self, u: float, v: float) -> tuple[float, float]:
        return self.ox + u * self.s, self.oy - v * self.s

    def shift(self, a, offset) -> np.ndarray:
        """Точката a (мм), изместена с offset пиксела, както на изправен чертеж (x надясно, y надолу)."""
        return np.array(self.px(*a)) + np.asarray(offset, float)

    def stroke(self, xy: list, fill, width: int):
        if self.halo:
            self.draw.line(xy, fill=(255, 255, 255), width=width + 4, joint="curve")
        self.draw.line(xy, fill=fill, width=width, joint="curve")

    def poly(self, pts: np.ndarray, fill=None, outline=INK, width=3):
        xy = [self.px(u, v) for u, v in pts]
        self.draw.polygon(xy, fill=fill)
        self.draw.line(xy + [xy[0]], fill=outline, width=width, joint="curve")

    def line(self, a, b, fill=INK, width=2, dash: float | None = None):
        pa, pb = self.px(*a), self.px(*b)
        if not dash:
            self.stroke([pa, pb], fill, width)
            return
        n = max(1, int(math.dist(pa, pb) / dash))
        for k in range(0, n, 2):
            t0, t1 = k / n, min(1.0, (k + 1) / n)
            self.stroke([(pa[0] + (pb[0] - pa[0]) * t0, pa[1] + (pb[1] - pa[1]) * t0),
                         (pa[0] + (pb[0] - pa[0]) * t1, pa[1] + (pb[1] - pa[1]) * t1)], fill, width)  # fmt: skip

    def dimension(self, a, b, offset: tuple[float, float], text: str, color=ACCENT, width=4, size=30, ends=None):
        """Размерна линия от a до b (мм), изместена с offset (пиксели), с текста по средата. ends: точките (мм) на
        детайла, от които тръгват изводните линии (най-крайните му точки), вместо a и b."""
        pa, pb = np.array(self.px(*a)), np.array(self.px(*b))
        qa, qb = self.shift(a, offset), self.shift(b, offset)
        off = qa - pa
        n_off = max(float(np.linalg.norm(off)), 1.0)
        if ends is not None:
            pa, pb = (np.array(self.px(*p)) for p in ends)
        if np.linalg.norm(off) > 0:  # изводни линии
            for p, q in ((pa, qa), (pb, qb)):
                self.stroke([tuple(p), tuple(q + off / n_off * 8)], color, 2)
        if ends is not None:  # точките, между които се мери
            for p in (pa, pb):
                self.draw.ellipse([p[0] - 9, p[1] - 9, p[0] + 9, p[1] + 9], fill=(255, 255, 255))
                self.draw.ellipse([p[0] - 6, p[1] - 6, p[0] + 6, p[1] + 6], fill=color)
        self.stroke([tuple(qa), tuple(qb)], color, width)
        d = qb - qa
        n = np.linalg.norm(d)
        if n > 1:
            d = d / n
            for p, s in ((qa, 1), (qb, -1)):
                tip = p
                back = p + s * d * 18
                side = np.array([-d[1], d[0]]) * 8
                self.draw.polygon([tuple(tip), tuple(back + side), tuple(back - side)], fill=color)
        mid = (qa + qb) / 2 + (off / n_off) * 26
        label(self.draw, tuple(mid), text, color, size)


def upright_photo(photo: Image.Image, A: np.ndarray, U: float, V: float, size,
                  margin) -> tuple[Image.Image, np.ndarray]:  # fmt: skip
    """Снимката, завъртяна около детайла така, че осите на изгледа (u, v) да са хоризонтал и вертикал (с ъгъл до 45
    градуса: детайлът остава почти както е на снимката), и новото A. Линиите за мерене стават прави, а не под
    наклон: наклонената линия до завъртян детайл (кука под 20 градуса) не показваше откъде докъде се мери."""
    corners = np.array([[0, 0], [U, 0], [U, V], [0, V]], float) @ A[:, :2].T + A[:, 2]
    span = float(max(np.ptp(corners, 0))) * (1 + 2 * margin)
    f = int(span / size[0] / 2)  # смаляване преди завъртането (и за скорост, и без назъбване)
    if f >= 2:
        photo = photo.reduce(f)
        A = A / f
    a = A[:, 0]
    rot = math.degrees(math.atan2(a[1], a[0]))
    rot = -(((rot + 45) % 90) - 45)
    if abs(rot) < 0.5:
        return photo, A
    c, s = math.cos(math.radians(rot)), math.sin(math.radians(rot))
    R = np.array([[c, -s], [s, c]])
    ctr = A[:, :2] @ np.array([U / 2, V / 2]) + A[:, 2]
    off = ctr - R.T @ ctr  # входната точка за изходна p: R.T @ p + off
    photo = photo.convert("RGB")
    fill = tuple(int(x) for x in np.asarray(photo.resize((32, 32)), float).reshape(-1, 3).mean(0))  # не черни ъгли
    im = photo.transform(photo.size, Image.AFFINE, (c, s, off[0], -s, c, off[1]), resample=Image.BICUBIC,
                         fillcolor=fill)  # fmt: skip
    return im, np.c_[R @ A[:, :2], R @ (A[:, 2] - ctr) + ctr]


class PhotoSheet(Sheet):
    """Изглед в мм върху снимката: A (2 x 3) е от мм на изгледа към пиксели на снимката. Снимката се изрязва около
    детайла (с място за размерните линии), смалява се до `size` и леко се притъмнява, за да се виждат линиите."""

    halo = True

    def __init__(self, photo: Image.Image, A, U: float, V: float, size=(1000, 750), margin=0.42, dim: bool = True,
                 upright: bool = False):  # fmt: skip
        A = np.asarray(A, float)
        if upright:  # снимката завъртяна (с най-малкия ъгъл) така, че осите на изгледа да са хоризонтал и вертикал
            photo, A = upright_photo(photo, A, U, V, size, margin)
        corners = np.array([[0, 0], [U, 0], [U, V], [0, V]], float) @ A[:, :2].T + A[:, 2]
        lo, hi = corners.min(0), corners.max(0)
        span = float(max(hi - lo))
        lo, hi = lo - margin * span, hi + margin * span
        w, h = hi - lo
        aspect = size[0] / size[1]
        if w / h < aspect:
            lo[0] -= (h * aspect - w) / 2
            w = h * aspect
        else:
            lo[1] -= (w / aspect - h) / 2
            h = w / aspect
        k = size[0] / w
        box = (int(round(lo[0])), int(round(lo[1])), int(round(lo[0] + w)), int(round(lo[1] + h)))
        im = photo.convert("RGB").crop(box).resize(size, Image.LANCZOS)
        if dim:
            im = ImageEnhance.Brightness(ImageEnhance.Color(im).enhance(0.7)).enhance(0.88)
        self.im, self.draw = im, ImageDraw.Draw(im, "RGBA")
        k = size[0] / (box[2] - box[0])
        self.A = np.c_[A[:, :2] * k, (A[:, 2] - np.array([box[0], box[1]], float)) * k]
        self.U, self.V = U, V
        self.s = k * math.sqrt(abs(float(np.linalg.det(A[:, :2]))))

    def px(self, u: float, v: float) -> tuple[float, float]:
        p = self.A[:, :2] @ np.array([u, v], float) + self.A[:, 2]
        return float(p[0]), float(p[1])

    def shift(self, a, offset) -> np.ndarray:
        # Отместването е "навън" в осите на изгледа (мм), а не на екрана: снимката може да е завъртяна и огледална.
        off = np.array([offset[0], -offset[1]], float) / self.s
        return np.array(self.px(*(np.asarray(a, float) + off)))

    def poly(self, pts: np.ndarray, fill=None, outline=INK, width=3):
        xy = [self.px(u, v) for u, v in pts]
        if fill is not None and fill != PAPER:
            self.draw.polygon(xy, fill=ACCENT + (70,))
        self.stroke(xy + [xy[0]], outline, width)


def label(draw: ImageDraw.ImageDraw, at, text: str, color, size=30):
    f = font(size, bold=True)
    l, t, r, b = draw.textbbox((0, 0), text, font=f)
    w, h = r - l, b - t
    W, H = draw.im.size
    x = min(max(at[0] - w / 2, 14), W - w - 14)  # в рамките на картинката
    y = min(max(at[1] - h / 2, 12), H - h - 14)
    draw.rounded_rectangle([x - 10, y - 7, x + w + 10, y + h + 9], radius=10, fill=(255, 255, 255), outline=color,
                           width=3)  # fmt: skip
    draw.text((x - l, y - t), text, font=f, fill=color)


def base_view(d: dict, view: str, size=(1000, 640), margin=120) -> Sheet:
    U, V = view_size(d, view)
    im = Image.new("RGB", size, PAPER)
    sh = Sheet(im, (margin, margin, size[0] - margin, size[1] - margin), U, V)
    sh.poly(silhouette(d, view), fill=FILL, outline=INK, width=4)
    shapes = features_in(d, view)
    if stepped(d):  # първо големите: издатината е върху джоба, а отворът - в издатината
        shapes.sort(key=lambda q: -Polygon(q[1]).area)
    for f, pts in shapes:
        sh.poly(pts, fill=FILL if f.get("keep") else (LOW if stepped(d) and f.get("depth") else PAPER), outline=INK, width=3)
    for x0, x1 in split_lines(d, view):  # граница между части (капачка и тяло): отдолу x0, отгоре x1
        sh.line((x0, -V * 0.04), (x1, V * 1.04), BLUE, 3, dash=16)
    slant, sections = narrow_marks(d, view)
    for x0, x1 in slant:  # наклоненият край на тялото до по-тесния край
        sh.line((x0, 0), (x1, V), INK, 3)
    for pts in sections:  # сечението на по-тесния край
        sh.poly(pts, outline=INK, width=2)
    if view == "profile":  # оста и отворът по нея (скрит: пунктир)
        R = V / 2
        sh.line((-U * 0.04, R), (U * 1.04, R), SOFT, 2, dash=14)
        for f, _, c, r in end_holes(d):
            depth = D.value(d, f["depth"]) if f.get("depth") else U
            x0, x1 = (0, depth) if f.get("side") == "-" else (U - depth, U)
            for v in (c - r, c + r):
                sh.line((x0, v), (x1, v), INK, 2, dash=12)
    return sh


def split_lines(d: dict, view: str) -> list[tuple[float, float]]:
    """Границите между части в изглед, в който X е хоризонталата: (X долу, X горе) на изгледа. Отгоре се вижда
    горната страна; отпред (и в профила) границата може да е по диагонал от долната към горната страна."""
    if view not in ("top", "side", "profile"):
        return []
    out = []
    for f in d["features"]:
        if f["t"] == "split":
            try:
                top = D.coord(d, f["at"])
                low = D.coord(d, f["at2"]) if f.get("at2") else top
            except D.DesignError:
                continue
            out.append((top, top) if view == "top" else (low, top))
    return out


def view_for(d: dict, dim_id: str) -> str:
    dim = d["dims"][dim_id]
    show = dim.get("show") or {}
    if d["kind"] == "turned":
        for f in d["features"]:
            if f["id"] == show.get("feature") and f["t"] == "hole" and f["axis"] == "x":
                return "end"
        return "profile"
    if dim_id == "H":
        return "side"
    if show.get("view") in ("top", "side", "end"):
        return show["view"]
    if show.get("feature"):
        f = next((f for f in d["features"] if f["id"] == show["feature"]), None)
        if f and f.get("axis"):
            return {"z": "top", "y": "side", "x": "end"}[f["axis"]]
    if show.get("axis") == "z":
        return "side"
    return "top"


def value_text(dim: dict, star: bool = False) -> str:
    """Измереното число, иначе оценката с ≈ (на чертежа: числото със *)."""
    if dim.get("v") is not None and (dim["src"] in D.KNOWN or star):
        return mm(dim["v"]) + ("*" if star and dim["src"] not in D.KNOWN else "")
    return f"≈ {mm(dim['est'])}" if dim.get("est") else "?"


def annotate(sh: Sheet, d: dict, view: str, dim_id: str, text: str, color=ACCENT, slot: int = 0,
             highlight: bool = True, width: int = 4, size: int = 30) -> str:  # fmt: skip
    """Рисува размера `dim_id` в изгледа: размерна линия (общите размери и нивата, на ред `slot` встрани от
    детайла), Ø при отвор, R при заоблен ъгъл. highlight: и мястото в цвят (въпросът). Връща накъде отиде
    линията: "u" (над детайла), "v" (вдясно) или "" (до елемента)."""
    dim = d["dims"][dim_id]
    show = dim.get("show") or {}
    U, V = sh.U, sh.V
    a, b = ("x", "r") if view == "profile" else D.VIEW_AXES[view]
    feature = next((f for f in d["features"] if f["id"] == show.get("feature")), None)
    if show.get("pcd") and d["kind"] != "turned" and feature is not None and feature.get("polar"):
        ring_of_holes(sh, d, view, feature, text, color, highlight, width, size)
        return ""
    up = (0, -(60 + 56 * slot))
    right = (60 + 86 * slot, 0)
    if dim_id in ("L", "W", "H", "D"):
        if dim_id == "L":
            sh.dimension((0, 0), (U, 0), (0, 60), text, color, width, size)
            return ""
        sh.dimension((U, 0), (U, V), right, ("Ø " if dim_id == "D" else "") + text, color, width, size)
        return "v"
    if show.get("level") and show["level"] in d["levels"]:
        lvl = d["levels"][show["level"]]
        c = D.coord(d, show["level"])
        if lvl["axis"] == "r":  # диаметър на детайл от струг: на мястото, където го има
            xs = [u for u, r, _ in D.outline(d, "profile") if abs(r - c) < 1e-6]
            x = (min(xs) + max(xs)) / 2 if xs else U / 2
            sh.dimension((x, V / 2 - c), (x, V / 2 + c), (0, 0), "Ø " + text, color, width, size)
            return ""
        on_u = lvl["axis"] == a
        ref = 0.0 if lvl["from"] == "start" else (U if on_u else V)
        if on_u:
            if highlight:
                sh.line((c, -V * 0.08), (c, V * 1.08), color, 3, dash=12)
            sh.dimension((ref, V), (c, V), up, text, color, width, size)
            return "u"
        if highlight:
            sh.line((-U * 0.05, c), (U * 1.05, c), color, 3, dash=12)
        if lvl["from"] == "start":  # от долния (предния) ръб: вляво, за да не се трупа с другите вдясно
            sh.dimension((0, ref), (0, c), (-(60 + 86 * slot), 0), text, color, width, size)
            return "vl"
        sh.dimension((U, ref), (U, c), right, text, color, width, size)
        return "v"
    if feature is not None and feature["t"] in ("hole", "rect", "slot"):
        if highlight:
            for f, pts in features_in(d, view, channels=True):
                if f is feature or (f["t"] == "hole" and f.get("d") == dim_id):
                    sh.poly(pts, fill=(255, 237, 224), outline=color, width=5)
        place = D.feature_place(d, feature)
        cu, cv = place["u"], place["v"]
        key = next((k for k in ("d", "w", "h", "len", "depth", "r") if feature.get(k) == dim_id), None)
        if key == "d":
            r = D.value(d, feature["d"]) / 2
            if highlight:
                sh.dimension((cu - r, cv), (cu + r, cv), (0, -max(60, r * sh.s + 50)), "Ø " + text, color, width, size)
            else:
                x, y = sh.px(cu, cv + r)
                label(sh.draw, (x, y - 26), "Ø " + text, color, size)
        elif key in ("w", "h", "len"):
            along = show.get("along") or (a if key in ("w", "len") else b)
            if feature["t"] == "slot":
                along_u = (feature.get("angle", 0) == 0) == (key == "len")
                size_mm = D.value(d, feature["len"] if key == "len" else feature["w"])
            else:
                size_mm = D.value(d, feature[key])
                along_u = along == a
            if along_u:
                sh.dimension((cu - size_mm / 2, cv), (cu + size_mm / 2, cv), (0, -50), text, color, width, size)
            else:
                sh.dimension((cu, cv - size_mm / 2), (cu, cv + size_mm / 2), (50, 0), text, color, width, size)
        elif feature.get("tilt") and dim_id in (ends := [feature["tilt"][k] for k in ("lo", "hi")]):  # до самия край
            along, far = feature["tilt"]["along"], ends.index(dim_id) - 0.5
            half = D.value(d, feature["w" if along == "u" else "h"]) * 0.8 * far
            x, y = sh.px(cu + half * (along == "u"), cv + half * (along == "v"))
            label(sh.draw, (x, y), f"по-ниско с {text}", color, size)
        else:
            what = "R" if key != "depth" else "по-ниско с" if feature.get("keep") else "дълбочина"
            x, y = sh.px(cu, cv)
            label(sh.draw, (x, y + 40), f"{what} {text}", color, size)
        return ""
    if dim["kind"] == "radius" or show.get("radius"):
        rows = d["views"][view]["pts"]
        outline = D.outline(d, view)
        if view == "profile":  # профилът е (x, радиус): на изгледа горната половина е R + r, долната R - r
            halves = [[(u, V / 2 + r, rr) for u, r, rr in outline], [(u, V / 2 - r, rr) for u, r, rr in outline]]
        else:
            halves = [outline]
        done = False
        for pts in halves:
            for k, ((u, v, r), row) in enumerate(zip(pts, rows)):
                if row[2] != dim_id or done:
                    continue
                pu, pv, _ = pts[k - 1]
                nu, nv, _ = pts[(k + 1) % len(pts)]
                arc = arc_outline([(pu, pv, 0.0), (u, v, r), (nu, nv, 0.0)], steps=16)[1:-1]
                if len(arc) >= 2:
                    xy = [sh.px(q[0], q[1]) for q in arc]
                    if highlight:
                        sh.stroke(xy, color, 9)
                    mid = xy[len(xy) // 2]
                    label(sh.draw, (mid[0] + (40 if u > U / 2 else -40), mid[1] + (34 if v < V / 2 else -34)),
                          "R " + text, color, size)  # fmt: skip
                    done = not highlight
        return ""
    if feature is not None:  # заобляне или фаска
        label(sh.draw, (sh.im.width / 2, 40), f"{D.label(d, feature)}: {text}", color, size)
    return ""


def ring_of_holes(sh: Sheet, d: dict, view: str, f: dict, text: str, color, highlight: bool, width: int, size: int) -> None:
    """Отворите, наредени в кръг (circle.py): окръжността през центровете им и мярката - през центъра до срещуположния
    или, при нечетен брой, до съседния."""
    pol, (cu, cv) = f["polar"], circle.middle(d, f)
    r, t = circle.radius(d, pol), np.linspace(0, 2 * math.pi, 73)
    ring = [(cu + r * math.cos(x), cv + r * math.sin(x)) for x in t]
    for k in range(0, 72, 2):
        sh.line(ring[k], ring[k + 1], color if highlight else SOFT, 3)
    if highlight:
        for g, pts in features_in(d, view):
            if (g.get("polar") or {}).get("pcd") == pol["pcd"]:
                sh.poly(pts, fill=(255, 237, 224), outline=color, width=5)
    p = D.feature_place(d, f)
    sh.dimension((p["u"], p["v"]), circle.beside(d, f), (0, 0), ("" if pol.get("n") else "Ø ") + text, color, width, size)


# --- Дълбочина: разрезът ------------------------------------------------------------------------------------------------


def section(d: dict, normal: str, at: float):
    """Сечението на детайла с равнината normal = at (мм) в осите D.plane_axes(normal), без заоблените ръбове."""
    a, b = D.plane_axes(normal)

    def slab(axis: str, side: str, poly, lo: float, hi: float):
        """Тялото poly, изтеглено по axis от lo до hi мм под стената, в равнината на разреза."""
        T = D.total(d, axis)
        z0, z1 = (T - hi, T - lo) if side == "+" else (lo, hi)
        if poly.is_empty or axis == normal:
            return poly if z0 - 1e-6 <= at <= z1 + 1e-6 else Polygon()
        k = 1 if D.plane_axes(axis)[0] == normal else 0  # по коя ос на poly е правата на разреза
        far = 1e5
        line = LineString([(at, -far), (at, far)]) if k else LineString([(-far, at), (far, at)])
        got = poly.intersection(line)
        spans = [(g.bounds[k], g.bounds[k + 2]) for g in getattr(got, "geoms", [got]) if g.length > 1e-6]
        return unary_union([rectangle(z0, lo_, z1, hi_) if axis == a else rectangle(lo_, z0, hi_, z1) for lo_, hi_ in spans])

    body = rectangle(0, 0, D.total(d, a), D.total(d, b))
    for axis in "xyz":
        outline, cuts = removed(d, axis)
        body = body.intersection(slab(axis, "+", outline, 0.0, D.total(d, axis)))
        for side, deep, where, tops in cuts:
            gone = slab(axis, side, where, 0.0, deep)
            if tops:
                gone = gone.difference(unary_union([slab(axis, side, q, top, deep + 1) for q, top in tops]))
            body = body.difference(gone)
    return body.buffer(0)


def surface(body, along: int, side: str, s: float) -> float | None:
    """Най-горната (при side "-" най-долната) точка на сечението на място s; along: по коя ос на сечението е s."""
    x0, y0, x1, y1 = body.bounds
    line = LineString([(s, y0 - 1), (s, y1 + 1)]) if along == 0 else LineString([(x0 - 1, s), (x1 + 1, s)])
    got = body.intersection(line)
    if got.is_empty:
        return None
    k = 1 - along
    return got.bounds[k + 2] if side == "+" else got.bounds[k]


def depth_places(d: dict, f: dict) -> dict | None:
    """Къде в разрез се вижда дълбочината на елемента: равнината, повърхността на самия елемент и тази, от която се
    мери. None: не се виждат заедно в нито един от двата разреза през средата му."""
    axis, side = f["axis"], f.get("side", "+")
    T, own, base = D.total(d, axis), D.depth_of(d, f), D.base_of(d, f)
    ref = T if f.get("thick") else (D.depth_of(d, base) or 0.0) if base else 0.0
    level = lambda under: T - under if side == "+" else under  # noqa: E731
    plane = D.plane_axes(axis)
    if f["t"] == "layer":  # през средата на най-голямата издатина: там се вижда и стъпалото около нея
        view = next(k for k, n in VIEW_NORMAL.items() if n == axis and k != "profile")
        posts = [Polygon(p) for g, p in features_in(d, view) if g["id"] in (f.get("islands") or [])]
        mid = max(posts, key=lambda q: q.area).centroid.coords[0] if posts else [D.total(d, k) / 2 for k in plane]
        half = [D.total(d, k) for k in plane]
    else:
        p = D.feature_place(d, f)
        mid = (p["u"], p["v"])
        pts = next((q for g, q in features_in(d, {"z": "top", "y": "side", "x": "end"}[axis], channels=True) if g is f), None)
        if pts is None:
            return None
        half = [max(float(np.ptp(pts[:, k])) / 2, 0.1) for k in (0, 1)]
    best = None
    for k in (0, 1):  # разрезът върви по plane[k]
        normal = plane[1 - k]
        body = section(d, normal, mid[1 - k])
        if body.is_empty:
            continue
        along = D.plane_axes(normal).index(plane[k])
        S = D.total(d, plane[k])
        at = (np.arange(400) + 0.5) / 400 * S
        seen = [surface(body, along, side, s) for s in at]
        near = max(0.02 * T, 0.05)
        inside = np.abs(at - mid[k]) < half[k]
        mine = [s for s, z, i in zip(at, seen, inside) if z is not None and i and abs(z - level(own)) < near]
        if f.get("thick"):
            other = mine
        else:
            other = [s for s, z, i in zip(at, seen, inside) if z is not None and (f["t"] == "layer" or not i)
                     and abs(z - level(ref)) < near]  # fmt: skip
        if not mine or not other:
            continue
        if f.get("thick"):  # в края на детайла, където влизат челюстите
            s0 = s1 = min(mine, key=lambda s: min(s, S - s))
        else:
            s0, s1 = min(((p, q) for p in mine for q in other), key=lambda t: (round(abs(t[0] - t[1]), 3), abs(t[0] - mid[k])))
        cost = abs(s0 - s1) / S - 0.1 * (S / max(D.total(d, plane[1 - k]), 1e-9) > 1)  # при равни - по дългата страна
        if best is None or cost < best["cost"]:
            best = {"cost": cost, "normal": normal, "at": mid[1 - k], "body": body, "along": along, "S": S, "side": side,
                    "mine": level(own), "ref": level(ref), "s_mine": s0, "s_ref": s1, "sizes": (at, seen), "near": near}  # fmt: skip
    return best


def run_of(at: np.ndarray, seen: list, s: float, z: float, near: float) -> tuple[float, float]:
    """Равното място около s на височина z: от, до."""
    ok = np.array([q is not None and abs(q - z) < near for q in seen])
    i = j = int(np.argmin(np.abs(at - s)))
    while i > 0 and ok[i - 1]:
        i -= 1
    while j < len(at) - 1 and ok[j + 1]:
        j += 1
    step = (at[1] - at[0]) / 2
    return at[i] - step, at[j] + step


def depth_section(d: dict, f: dict, dim_id: str, size=(1000, 400)) -> tuple[Image.Image, dict] | None:
    """Разрез през елемента с двете повърхности в оранжево и разстоянието между тях, което се мери."""
    q = depth_places(d, f)
    if q is None:
        return None
    at, seen = q["sizes"]
    lo, hi = sorted((q["mine"], q["ref"]))
    mine = run_of(at, seen, q["s_mine"], q["mine"], q["near"])
    ref = run_of(at, seen, q["s_ref"], q["ref"], q["near"]) if not f.get("thick") else mine
    T = D.total(d, f["axis"])
    if f.get("thick"):
        s0, s1 = 0.0, q["S"]
        z0, z1 = 0.0, T
    else:  # отблизо: дълбок 4 мм отвор в плоча от 100 мм иначе е няколко пиксела
        wide = max(3.0 * (hi - lo), 1.6 * min(mine[1] - mine[0], 0.6 * q["S"]), 0.3 * q["S"])
        c = (q["s_mine"] + q["s_ref"]) / 2
        s0, s1 = max(0.0, c - wide / 2), min(q["S"], c + wide / 2)
        tall = max(2.2 * (hi - lo), 0.45 * (s1 - s0) * size[1] / size[0], 0.12 * T)
        z0, z1 = max(0.0, (lo + hi) / 2 - tall), min(T, (lo + hi) / 2 + tall)
    flat = q["along"] == 0  # правата на разреза е хоризонтална
    window = rectangle(s0, z0, s1, z1) if flat else rectangle(z0, s0, z1, s1)
    im = Image.new("RGB", size, PAPER)
    x0, y0, x1, y1 = window.bounds
    sh = Sheet(im, (110, 44, size[0] - 110, size[1] - 66), x1 - x0, y1 - y0)
    U, V = x1 - x0, y1 - y0
    body, frame = affinity.translate(q["body"], -x0, -y0), rectangle(0, 0, U, V)
    part = body.intersection(frame)
    for g in getattr(part, "geoms", [part]):
        if g.geom_type == "Polygon" and not g.is_empty:
            sh.draw.polygon([sh.px(*p) for p in g.exterior.coords], fill=FILL)
            for h in g.interiors:
                sh.draw.polygon([sh.px(*p) for p in h.coords], fill=PAPER)

    def strokes(geom, color, width):
        for g in getattr(geom, "geoms", [geom]):
            if g.geom_type == "LineString" and not g.is_empty:
                sh.stroke([sh.px(*p) for p in g.coords], color, width)

    step = 15 / sh.s
    strokes(MultiLineString([((c, 0), (c + V, V)) for c in np.arange(-V, U, step)]).intersection(part), SOFT, 2)
    strokes(body.boundary.intersection(frame), INK, 4)  # отрязаното от картинката място няма линия

    def point(s: float, z: float) -> tuple[float, float]:
        return (s - x0, z - y0) if flat else (z - x0, s - y0)

    for (a, b), z in ((mine, q["mine"]), ((0.0, q["S"]) if f.get("thick") else ref, q["ref"])):
        sh.stroke([sh.px(*point(max(a, s0), z)), sh.px(*point(min(b, s1), z))], ACCENT, 8)
    # Размерната линия е откъм по-ниската повърхност, до границата между двете; изводните стигат до нея от всяка.
    if f.get("thick"):
        s = 0.0 if mine[0] < 0.02 * q["S"] else (q["S"] if mine[1] > 0.98 * q["S"] else q["s_mine"])
        move = {0.0: -52, q["S"]: 52}.get(s, 0)
        runs = {q["mine"]: (s, s), q["ref"]: (s, s)}
        right = move >= 0
    else:
        deeper, higher = (mine, ref) if (q["mine"] < q["ref"]) == (q["side"] == "+") else (ref, mine)
        right = higher[0] < deeper[0]  # по-ниското е вдясно от по-високото
        edge = deeper[0] if right else deeper[1]
        room = min(deeper[1], s1) - max(deeper[0], s0)
        s, move = edge + (1 if right else -1) * min(room / 2, 34 / sh.s), 0
        runs = {q["mine"]: mine, q["ref"]: ref}
    a, b = (np.array(sh.px(*point(s, z))) + (np.array([move, 0.0]) if flat else np.array([0.0, move])) for z in (lo, hi))
    for z, p in ((lo, a), (hi, b)):
        start = np.array(sh.px(*point(min(max(s, runs[z][0]), runs[z][1]), z)))
        if np.linalg.norm(start - p) > 3:
            sh.stroke([tuple(start), tuple(p + (p - start) / np.linalg.norm(p - start) * 8)], ACCENT, 2)
    arrows(sh, a, b)
    text = value_text(d["dims"][dim_id])
    f_ = font(34, bold=True)
    tw = sh.draw.textlength(text, font=f_)
    mid = (a + b) / 2
    if flat:  # встрани от линията; при тясно място - над нея
        at_ = (mid[0] + (tw / 2 + 30) * (1 if right else -1), mid[1] if np.linalg.norm(b - a) > 60 else min(a[1], b[1]) - 46)
    else:
        at_ = (mid[0], mid[1] + (44 if move >= 0 else -44))
    label(sh.draw, at_, text, ACCENT, 34)
    return im, q


def arrows(sh: Sheet, a: np.ndarray, b: np.ndarray) -> None:
    """Размерна линия между a и b (пиксели); при малко място стрелките са отвън и сочат навътре."""
    n = float(np.linalg.norm(b - a))
    if n < 1:
        return
    d = (b - a) / n
    side = np.array([-d[1], d[0]]) * 9
    small = n < 52
    if small:
        sh.stroke([tuple(a - 44 * d), tuple(a)], ACCENT, 4)
        sh.stroke([tuple(b), tuple(b + 44 * d)], ACCENT, 4)
    else:
        sh.stroke([tuple(a), tuple(b)], ACCENT, 4)
    for tip, way in ((a, 1), (b, -1)):
        back = tip + (-way if small else way) * 20 * d
        sh.draw.polygon([tuple(tip), tuple(back + side), tuple(back - side)], fill=ACCENT)


def depth_question(d: dict, dim_id: str, view: str, src: dict | None) -> Image.Image | None:
    """Въпрос за дълбочина: горе - кой елемент е (снимката или изгледът), долу - разрезът с двете повърхности."""
    show = d["dims"][dim_id].get("show") or {}
    fs = [f for f in d["features"] if f.get("depth") == dim_id and not f.get("boss")]
    f = next((f for f in fs if f["id"] == show.get("feature")), fs[0] if fs else None)
    if f is None or d["kind"] == "turned" or f.get("axis") is None:
        return None
    got = depth_section(d, f, dim_id)
    if got is None:
        return None
    cut, q = got
    size = (1000, 350)
    U, V = view_size(d, view)
    if src is not None:
        sh = PhotoSheet(src["image"], src["A"], U, V, size=size, margin=0.1)
    else:
        sh = base_view(d, view, size=size, margin=34)
    shapes = {g["id"]: p for g, p in features_in(d, view, channels=True)}
    for g in fs:
        if g["t"] != "layer" and g["id"] in shapes:
            sh.poly(shapes[g["id"]], fill=(255, 237, 224), outline=ACCENT, width=6 if g is f else 3)
    k = D.VIEW_AXES[view].index(q["normal"])  # правата, по която е разрезът
    over = 0.06 * (V if k == 0 else U)
    ends = ((q["at"], -over), (q["at"], V + over)) if k == 0 else ((-over, q["at"]), (U + over, q["at"]))
    sh.line(*ends, BLUE, 4, dash=20)
    if src is not None:
        photo_caption(sh, src["name"])
    im = Image.new("RGB", (1000, 750), PAPER)
    im.paste(sh.im, (0, 0))
    im.paste(cut, (0, 350))
    draw = ImageDraw.Draw(im)
    draw.line([(0, 350), (1000, 350)], fill=SOFT, width=2)
    draw.text((24, 750 - 46), "Разрез по синята линия. Мери се между двете оранжеви повърхности.", font=font(26), fill=INK)
    return im


def question(d: dict, dim_id: str, photos: dict | None = None) -> Image.Image:
    """Картинката към въпроса за размера `dim_id`: върху снимката на изгледа, ако я има (photos: {изглед: {"image",
    "A", "name"}} от service), иначе върху чертеж на изгледа."""
    view = view_for(d, dim_id)
    photos = photos or {}
    if view == "end" and d["kind"] == "turned":
        face = dim_face(d, dim_id)
        key = "end:left" if face == "left" and "end:left" in photos else "end"
        if key in photos:
            Dm = D.value(d, "D")
            sh = PhotoSheet(photos[key]["image"], photos[key]["A"], Dm, Dm)
            turned_end_marks(sh, d, dim_id, face=photos[key].get("face"))
            photo_caption(sh, photos[key]["name"])
            return sh.im
        return turned_end(d, dim_id, face=face if d.get("upright") else None)
    src = photos.get("top" if view == "profile" else view)
    deep = depth_question(d, dim_id, view, src)
    if deep is not None:
        return deep
    if src is not None:
        U, V = view_size(d, view)
        sh = PhotoSheet(src["image"], src["A"], U, V)
        annotate(sh, d, view, dim_id, value_text(d["dims"][dim_id]))
        photo_caption(sh, src["name"])
        return sh.im
    sh = base_view(d, view)
    annotate(sh, d, view, dim_id, value_text(d["dims"][dim_id]))
    caption(sh, f"Изглед {D.VIEW_NAME[view]}")
    return sh.im


def photo_caption(sh: Sheet, name: str):
    from .photos import TITLE

    f = font(24, bold=True)
    text = f"Снимка {TITLE.get(name, name)}"
    l, t, r, b = sh.draw.textbbox((0, 0), text, font=f)
    label(sh.draw, (24 + (r - l) / 2 + 10, sh.im.height - 36), text, INK, 24)


def overall(photo: Image.Image | None, A, U: float, V: float, dim: str, along: str, name: str = "",
            known: str | None = None, outline=None) -> Image.Image:
    """Общ размер върху снимката (преди да има описание): линия по цялата дължина ("u") или височина ("v") на
    изгледа, а диаметърът през средата. Без снимка (височина без снимка отстрани): схема. Снимката е завъртяна, така
    че линията е хоризонтална или вертикална. outline: очертанието на детайла (мм на изгледа): изводните линии
    тръгват от двете му най-крайни точки по линията (с точки там), за да се вижда откъде докъде се мери."""
    text = "Ø ?" if dim == "D" else "?"
    if photo is None:
        im = Image.new("RGB", (1000, 750), PAPER)
        sh = Sheet(im, (170, 250, 830, 560), 3.0, 1.0)
        sh.poly(np.array([[0, 0], [3, 0], [3, 1], [0, 1]], float), fill=FILL, outline=INK, width=4)
        sh.line((-0.4, 0), (3.4, 0), SOFT, 3)
        sh.dimension((3, 0), (3, 1), (70, 0), text)
        caption(sh, "Отстрани: от масата до най-високата точка")
        return im
    sh = PhotoSheet(photo, A, U, V, upright=True)
    q = np.asarray(outline, float) if outline is not None and len(outline) >= 3 else None
    if dim == "D":
        sh.dimension((0, V / 2), (U, V / 2), (0, 0), text)
    elif along == "u":
        ends = (q[q[:, 0].argmin()], q[q[:, 0].argmax()]) if q is not None else None
        sh.dimension((0, 0), (U, 0), (0, 70), text, ends=ends)
    else:
        ends = (q[q[:, 1].argmin()], q[q[:, 1].argmax()]) if q is not None else None
        sh.dimension((U, 0), (U, V), (70, 0), text, ends=ends)
        if known:  # вече измереният размер напряко (ширината), сив: да не се сбърка с този
            sh.dimension((0, 0), (U, 0), (0, 70), KNOWN.get(known, known), SOFT, 3, 26)
    photo_caption(sh, name)
    return sh.im


KNOWN = {"W": "ширината (вече)", "L": "дължината (вече)", "D": "диаметъра (вече)"}


END_TITLE = {None: "Изглед отстрани", "right": "Отгоре (горният край)", "left": "Отдолу (дъното)"}


def end_holes(d: dict, face: str | None = None) -> list[tuple[dict, float, float, float]]:
    """Отворите по оста X (в краищата на тяло от струг) като (елемент, u, v, радиус) в мм на края: всички, или
    видимите от края `face` (проходните - от двата, глухите - от своя). Неизмерените (добавени, без оценка) - не."""
    out = []
    for f in d["features"]:
        if f["t"] != "hole" or f["axis"] != "x" or not D.present(d, f):
            continue
        if face and f.get("depth") and f.get("face", "left") != face:
            continue
        try:
            place = D.feature_place(d, f)
            out.append((f, place["u"], place["v"], D.value(d, f["d"]) / 2))
        except D.DesignError:
            continue
    return out


def dim_face(d: dict, dim_id: str) -> str | None:
    """Краят на отвора, към който е размерът (за снимката към въпроса), или None."""
    fid = (d["dims"][dim_id].get("show") or {}).get("feature")
    f = next((f for f in d["features"] if f["id"] == fid), None)
    return f.get("face") if f and f.get("axis") == "x" else None


def turned_end(d: dict, dim_id: str | None, star: bool = False, size=(1000, 640),
               face: str | None = None) -> Image.Image:  # fmt: skip
    """Детайл от струг откъм края: кръгът и отворите в него (face: на кой край - "right" горният, "left" дъното на
    изправен цилиндър; None: всички). star: за чертежа (синьо, всички размери)."""
    Dm = D.value(d, "D")
    im = Image.new("RGB", size, PAPER)
    m = round(size[1] * 0.16)
    sh = Sheet(im, (m, m, size[0] - m, size[1] - m), Dm, Dm)
    t = np.linspace(0, 2 * math.pi, 96)
    sh.poly(np.c_[Dm / 2 + Dm / 2 * np.cos(t), Dm / 2 + Dm / 2 * np.sin(t)], fill=FILL, outline=INK, width=4)
    turned_end_marks(sh, d, dim_id, star, face)
    caption(sh, END_TITLE.get(face, END_TITLE[None]) if d.get("upright") else END_TITLE[None])
    return im


def turned_end_marks(sh: Sheet, d: dict, dim_id: str | None, star: bool = False, face: str | None = None):
    """Отворите по оста в кръга на края; този с размера `dim_id` е оцветен и с размерна линия (диаметърът му,
    окръжността през центровете или дълбочината). star: на чертежа всички размери са надписани."""
    Dm = D.value(d, "D")
    color = BLUE if star else ACCENT
    t = np.linspace(0, 2 * math.pi, 96)
    labelled = set()
    for f, u, v, r in end_holes(d, face):
        pcd = (f.get("polar") or {}).get("pcd")
        hit = dim_id is not None and dim_id in (f["d"], pcd, f.get("depth"))
        mark = hit and not star
        sh.poly(np.c_[u + r * np.cos(t), v + r * np.sin(t)], fill=(255, 237, 224) if mark else PAPER,
                outline=ACCENT if mark else INK, width=5 if mark else 3)  # fmt: skip
        if star:
            if f["d"] not in labelled:
                labelled.add(f["d"])
                label(sh.draw, sh.shift((u, v + r), (0, -34)), "Ø " + value_text(d["dims"][f["d"]], True), BLUE, 24)
            if pcd and pcd not in labelled:
                labelled.add(pcd)
                pr = D.value(d, pcd) / 2
                sh.stroke([sh.px(Dm / 2 + pr * math.cos(a), Dm / 2 + pr * math.sin(a)) for a in t], SOFT, 2)
                label(sh.draw, sh.shift((Dm / 2, Dm / 2 - pr), (0, 30)), "окр. Ø " + value_text(d["dims"][pcd], True),
                      BLUE, 24)  # fmt: skip
            continue
        if not hit:
            continue
        dim = d["dims"][dim_id]
        value = value_text(dim, star)
        if dim_id == pcd:  # през оста до срещуположното място
            sh.dimension((u, v), (Dm - u, Dm - v), (0, 0), "Ø " + value, color)
        elif dim_id == f.get("depth"):
            label(sh.draw, sh.shift((u, v + r), (0, -40)), f"дълбочина {value}", color)
        else:
            off = (0, -(Dm - v) * sh.s - 40)
            sh.dimension((u - r, v), (u + r, v), off, "Ø " + value, color)


def caption(sh: Sheet, text: str):
    f = font(26)
    sh.draw.text((24, sh.im.height - 46), text, font=f, fill=SOFT)


# --- Върху снимката -------------------------------------------------------------------------------------------------


def overlay_shapes(d: dict, view: str, face: str | None = None) -> tuple[float, float, list]:
    """Какво се рисува върху снимката: размерите на изгледа и [(елемент или None за очертанието, точки в мм)].
    face: стената на снимката - глух отвор от другата стена не се вижда на нея."""
    if d["kind"] == "turned" and view == "end":
        Dm = D.value(d, "D")
        t = np.linspace(0, 2 * math.pi, 96)
        polys = [(None, np.c_[Dm / 2 + Dm / 2 * np.cos(t), Dm / 2 + Dm / 2 * np.sin(t)])]
        for f, u, v, r in end_holes(d, face if face in ("left", "right") else None):
            polys.append((f, np.c_[u + r * np.cos(t), v + r * np.sin(t)]))
        return Dm, Dm, polys
    shape_view = "profile" if d["kind"] == "turned" else view
    U, V = view_size(d, shape_view)
    polys = [(None, silhouette(d, shape_view))] + [(f, p) for f, p in features_in(d, shape_view)
                                                   if not (face and f.get("depth") and f.get("face") != face)]
    return U, V, polys + [(None, p) for p in narrow_marks(d, shape_view, face)[1]] + bosses_beside(d, shape_view)


def bosses_beside(d: dict, view: str) -> list:
    """Издатините по Z (камерата на телефон), видени отпред и отстрани: правоъгълникът на профила им."""
    if view not in ("side", "end"):
        return []
    out = []
    H = D.value(d, "H")
    for f in d["features"]:
        if not (f.get("boss") and f["axis"] == "z" and f.get("depth") and D.present(d, f)):
            continue
        try:
            place = D.feature_place(d, f)
            h = D.value(d, f["depth"])
            if f["t"] == "hole":
                du = dv = D.value(d, f["d"])
            elif f["t"] == "slot":
                ln, w = D.value(d, f["len"]), D.value(d, f["w"])
                du, dv = (ln, w) if f.get("angle", 0) == 0 else (w, ln)
            else:
                du, dv = D.value(d, f["w"]), D.value(d, f["h"])
        except D.DesignError:
            continue
        c, half = (place["u"], du / 2) if view == "side" else (place["v"], dv / 2)
        if f.get("outside"):
            z0, z1 = (H, H + h) if f["side"] == "+" else (-h, 0.0)
        else:
            z0, z1 = (H - h, H) if f["side"] == "+" else (0.0, h)
        out.append((f, np.array([(c - half, z0), (c + half, z0), (c + half, z1), (c - half, z1)])))
    return out


def narrow_marks(d: dict, view: str, face: str | None = None) -> tuple[list, list]:
    """По-тесните краища (D.narrow_ends) в изгледа: наклоненият край на тялото отпред [(x долу, x горе)] и
    сечението на по-тесния край отстрани [точки в мм] (само на снимката на неговия край, ако е дадена)."""
    lines, sections = [], []
    if d["kind"] != "block":
        return lines, sections
    for n in D.narrow_ends(d):
        try:
            xb, xt = D.coord(d, n["bottom"]), D.coord(d, n["top"])
            y0, y1, z0, z1 = (D.coord(d, n[k][i]) for k in ("y", "z") for i in (0, 1))
        except D.DesignError:
            continue
        if view == "side" and abs(xb - xt) > 1e-6:
            lines.append((xb, xt))
        if view == "end" and n["round"] and (face is None or face == ("right" if n["sign"] == "+" else "left")):
            W, H = view_size(d, "end")
            pts = silhouette(d, "end")
            sections.append(np.c_[y0 + pts[:, 0] * (y1 - y0) / W, z0 + pts[:, 1] * (z1 - z0) / H])
    return lines, sections


def overlay_sheet(d: dict, view: str, photo: Image.Image, A, side: int = 1100, face: str | None = None):
    U, V, polys = overlay_shapes(d, view, face)
    return PhotoSheet(photo, A, U, V, size=(side, round(side * 0.75)), margin=0.16, dim=False), U, V, polys


def overlay(d: dict, view: str, photo: Image.Image, A, side: int = 1100, face: str | None = None) -> Image.Image:
    """Снимката с очертанието и отворите от описанието (изгледът `view` на описанието, A: от мм към снимката)."""
    sh, U, V, polys = overlay_sheet(d, view, photo, A, side, face)
    for _, pts in polys:
        xy = [sh.px(u, v) for u, v in pts]
        sh.stroke(xy + [xy[0]], ACCENT, 4)
    if not (d["kind"] == "turned" and view == "end"):
        for x0, x1 in split_lines(d, "profile" if d["kind"] == "turned" else view):
            sh.line((x0, 0), (x1, V), ACCENT, 3, dash=14)
        for x0, x1 in narrow_marks(d, view)[0]:  # наклоненият край на тялото до по-тесния край
            sh.line((x0, 0), (x1, V), ACCENT, 3)
    return sh.im


TAP_NEAR = 0.035  # докосване до толкова от ширината на снимката от ръба на отвор е върху него (пръстът е груб)


def feature_at(d: dict, view: str, photo: Image.Image, A, x: float, y: float, face: str | None = None) -> str | None:
    """Елементът (отвор, джоб, канал), докоснат на снимката с очертанието (overlay) в x, y от 0 до 1: вътре в него
    или до TAP_NEAR от ръба му; от няколко - най-малкият (отвор в джоб). None: там няма елемент."""
    from shapely.geometry import Point

    sh, _, _, polys = overlay_sheet(d, view, photo, A, face=face)
    w, h = sh.im.size
    at = Point(x * w, y * h)
    best = None
    for f, pts in polys:
        if f is None or f.get("open"):
            continue  # каналът до стената е вдлъбнатина в очертанието: маха се от списъка
        shape = Polygon([sh.px(u, v) for u, v in pts]).buffer(0)
        if shape.is_empty or shape.distance(at) > TAP_NEAR * w:
            continue
        if best is None or shape.area < best[1]:
            best = (f["id"], shape.area)
    return best[0] if best else None


# --- Чертеж ---------------------------------------------------------------------------------------------------------


def drawing(d: dict) -> Image.Image:
    """Изгледите с всички размери по тях (оценените със *) и списъкът на размерите отдолу."""
    views = ["profile", "end"] if d["kind"] == "turned" else ["top", "side", "end"]
    if d.get("upright"):
        views = ["profile", "end:right", "end:left"]
    tiles = []
    TILE = (1100, 820)
    for view in views:
        if view.startswith("end") and d["kind"] == "turned":
            tile = turned_end(d, None, star=True, size=TILE, face=view[4:] or None)
        else:
            sh = base_view(d, view, size=TILE, margin=210)
            slots = {"u": 0, "v": 1, "vl": 0}
            for i in D.used_dims(d):
                dim = d["dims"][i]
                if dim.get("hidden"):
                    continue
                if i in ("L", "W", "H", "D"):
                    shown = {"L": ("top", "profile"), "W": ("top",), "H": ("side",), "D": ("profile",)}[i]
                    if view in shown:
                        annotate(sh, d, view, i, value_text(dim, star=True), BLUE, 0, False, 3, 24)
                    continue
                if view_for(d, i) != view:
                    continue
                side = level_side(d, view, i)
                went = annotate(sh, d, view, i, value_text(dim, star=True), BLUE, slots.get(side, 0), False, 3, 24)
                if went:
                    slots[went] = slots.get(went, 0) + 1
            caption(sh, "Отстрани: дъното вляво, горният край вдясно" if d.get("upright") and view == "profile"
                    else f"Изглед {D.VIEW_NAME[view]}")  # fmt: skip
            tile = sh.im
        tiles.append(tile)
    lines = ["Размери (мм); * = оценено от снимките, не измерено с шублер:"]
    for i in D.used_dims(d):
        dim = d["dims"][i]
        if dim.get("hidden"):
            continue
        star = "" if dim["src"] in D.KNOWN else " *"
        lines.append(f"{i:>5}  {dim['name']}: {mm(dim['v'])}{star}")
    for f in d["features"]:
        if f["t"] in ("fillet", "chamfer"):
            lines.append(f"       {D.label(d, f)}")
        if f.get("thread"):
            lines.append(f"       Резба {f['thread']} в отвор {f['id']}")
    f = font(24)
    text_h = 34 * len(lines) + 40
    cols = 2
    W = TILE[0] * cols
    rows = math.ceil(len(tiles) / cols)
    sheet = Image.new("RGB", (W, TILE[1] * rows + text_h), PAPER)
    for k, t in enumerate(tiles):
        sheet.paste(t, ((k % cols) * TILE[0], (k // cols) * TILE[1]))
    draw = ImageDraw.Draw(sheet)
    y = TILE[1] * rows + 20
    for k, line in enumerate(lines):
        draw.text((40, y + 34 * k), line, font=font(26, bold=True) if k == 0 else f, fill=INK)
    return sheet


def level_side(d: dict, view: str, dim_id: str) -> str:
    """Накъде отива размерната линия на ниво: "u" (над детайла), "v" (вдясно) или "" (диаметър)."""
    show = d["dims"][dim_id].get("show") or {}
    lvl = d["levels"].get(show.get("level") or "")
    if not lvl or lvl["axis"] == "r":
        return ""
    a = "x" if view == "profile" else D.VIEW_AXES[view][0]
    if lvl["axis"] == a:
        return "u"
    return "vl" if lvl["from"] == "start" else "v"
