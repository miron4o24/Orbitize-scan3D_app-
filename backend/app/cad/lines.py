"""Проекциите на построеното тяло за чертежа (sheet.py): видимите и скритите ръбове на всеки изглед от OpenCascade (HLR),
като прости линии, дъги и криви в мм. Чертежът е от самото тяло, а не от описанието: показва точно каквото е построено.

Линията е наредена двойка (вид, данни): ("line", p, q), ("circle", c, r), ("arc", c, r, от, до) - ъглите в градуси,
обратно на часовника - или ("poly", [точки]). Координатите на изгледа са проекциите на точката върху посоките му, без
отместване: координата от описанието отива на листа само със знака си."""

import math

import numpy as np
from shapely.geometry import LineString
from shapely.ops import unary_union

# Изгледите по европейския метод (първи ъгъл, БДС EN ISO 5456-2): (от детайла към гледащия, надясно на листа).
BLOCK = {
    "front": ((0, -1, 0), (1, 0, 0)),
    "top": ((0, 0, 1), (1, 0, 0)),
    "left": ((-1, 0, 0), (0, -1, 0)),
    "right": ((1, 0, 0), (0, 1, 0)),
    "bottom": ((0, 0, -1), (1, 0, 0)),
    "back": ((0, 1, 0), (-1, 0, 0)),
}
ISO = ((-1, -1, 1), (1, -1, 0))  # изометрията: отпред, отляво и отгоре
# Изправен цилиндър: оста му (X в описанието) е нагоре на листа, както стои на масата.
UPRIGHT = {"front": ((0, -1, 0), (0, 0, -1)), "top": ((1, 0, 0), (0, 0, -1)), "bottom": ((-1, 0, 0), (0, 0, -1))}
UPRIGHT_ISO = ((1, -1, 1), (0, -1, -1))


def up(normal: tuple, right: tuple) -> tuple:
    """Нагоре на листа: normal x right."""
    return tuple(int(x) if float(x).is_integer() else float(x) for x in np.cross(normal, right))


def points(p: tuple) -> np.ndarray:
    """Линията като точки (за сравняване и за рамката на изгледа)."""
    if p[0] == "line":
        return np.array([p[1], p[2]], float)
    if p[0] == "poly":
        return np.asarray(p[1], float)
    a0, a1 = (0.0, 360.0) if p[0] == "circle" else (p[3], p[3] + ((p[4] - p[3]) % 360 or 360.0))
    t = np.radians(np.linspace(a0, a1, max(4, int((a1 - a0) / 2)) + 1))
    return np.c_[p[1][0] + p[2] * np.cos(t), p[1][1] + p[2] * np.sin(t)]


def primitive(e, tol: float) -> tuple | None:
    """Ръб от проекцията (cadquery.Edge в равнината на листа) като линия."""
    kind = e.geomType()
    if kind == "LINE":
        a, b = e.startPoint(), e.endPoint()
        return ("line", (a.x, a.y), (b.x, b.y)) if math.dist((a.x, a.y), (b.x, b.y)) > tol / 10 else None
    if kind == "CIRCLE":
        c, r = e.arcCenter(), float(e.radius())
        if abs(e.Length() - 2 * math.pi * r) < 1e-3 * r:
            return ("circle", (c.x, c.y), r)
        at = [e.positionAt(t) for t in (0.0, 0.5, 1.0)]
        a, m, b = (math.degrees(math.atan2(q.y - c.y, q.x - c.x)) for q in at)
        return ("arc", (c.x, c.y), r, *((a, b) if (m - a) % 360 <= (b - a) % 360 else (b, a)))
    curve = e._geomAdaptor()  # параметърът на кривата не е от 0 до 1 (елипсата е по ъгъл)
    at = [curve.Value(t) for t in np.linspace(curve.FirstParameter(), curve.LastParameter(), 65)]
    line = LineString([(q.X(), q.Y()) for q in at])
    if line.length < tol / 10:
        return None
    xy = [tuple(q) for q in line.simplify(tol / 4).coords]
    return ("line", xy[0], xy[1]) if len(xy) == 2 else ("poly", xy)


def clean(seen: list, hidden: list, tol: float) -> tuple[list, list]:
    """Без повторените линии; скритите - без местата, където минава видима (тя е с предимство по БДС EN ISO 128)."""

    def once(lines: list, cover):
        out = []
        for p in sorted(lines, key=lambda p: -LineString(points(p)).length):
            line = LineString(points(p))
            rest = line if cover is None else line.difference(cover)
            if rest.length < max(2 * tol, 0.01 * line.length):
                continue
            if rest.length > line.length - 4 * tol:
                out.append(p)
            else:
                for g in getattr(rest, "geoms", [rest]):
                    if g.length > 2 * tol:
                        xy = list(g.coords)
                        out.append(("line", xy[0], xy[-1]) if p[0] == "line" else ("poly", xy))
            cover = line.buffer(tol) if cover is None else unary_union([cover, line.buffer(tol)])
        return out, cover

    seen, cover = once(seen, None)
    hidden, _ = once(hidden, cover)
    return seen, hidden


CROWD = 30  # скрити линии в изглед: при повече остават само дългите, иначе зъбите на колело са плътна пунктирана мрежа
SHORT = 0.25  # толкова (дял от изгледа) е дълга


def calm(hidden: list, seen: list) -> list:
    """Скритите линии на изгледа; ако са прекалено много - само дългите (дребното се вижда в другите изгледи)."""
    if len(hidden) <= CROWD:
        return hidden
    x0, y0, x1, y1 = bounds(seen + hidden)
    least = SHORT * min(x1 - x0, y1 - y0)
    long = [p for p in hidden if np.ptp(points(p), 0).max() >= least]
    return long if len(long) <= CROWD else []


def project(shape, normal: tuple, right: tuple) -> dict[str, list]:
    """Линиите на изгледа: {"seen" (видимите), "hidden" (скритите), "soft" (границите на заобленията)}."""
    import cadquery as cq
    from OCP.BRepLib import BRepLib
    from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt
    from OCP.HLRAlgo import HLRAlgo_Projector
    from OCP.HLRBRep import HLRBRep_Algo, HLRBRep_HLRToShape

    algo = HLRBRep_Algo()
    algo.Add(shape.wrapped)
    algo.Projector(HLRAlgo_Projector(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(*map(float, normal)), gp_Dir(*map(float, right)))))
    algo.Update()
    algo.Hide()
    got = HLRBRep_HLRToShape(algo)
    bb = shape.BoundingBox()
    tol = max(bb.xlen, bb.ylen, bb.zlen) / 4000

    def lines(*compounds) -> list:
        out = []
        for c in compounds:
            if c is None or c.IsNull():
                continue
            BRepLib.BuildCurves3d_s(c)  # без това кривите нямат точки в равнината
            out += [p for p in (primitive(e, tol) for e in cq.Shape.cast(c).Edges()) if p]
        return out

    seen, hidden = clean(lines(got.VCompound(), got.OutLineVCompound()), lines(got.HCompound(), got.OutLineHCompound()),
                         tol)  # fmt: skip
    return {"seen": seen, "hidden": calm(hidden, seen), "soft": lines(got.Rg1LineVCompound())}


def bounds(lines: list) -> tuple[float, float, float, float]:
    xy = np.concatenate([points(p) for p in lines])
    return (*map(float, xy.min(0)), *map(float, xy.max(0)))
