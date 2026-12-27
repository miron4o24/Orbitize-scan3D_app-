"""Разрезът А-А на чертежа (sheet.py), по БДС EN ISO 128: изглед, зад който са скрити джобове, глухи или стъпаловидни
отвори, става разрез през най-много от тях. Тялото се срязва с равнина, частта пред нея се маха, срязаното се щрихова,
а прекъснатите линии отпадат: вътрешността се чете направо. Къде минава равнината и накъде се гледа, показват двете
дебели черти със стрелки и букви на друг изглед.

ranked нарежда възможните разрези (кой изглед и къде минава равнината) по това колко показват, lines дава линиите и
срязаните места от самото тяло, honest проверява дали всеки размер в разреза още сочи нещо, което се вижда, а marks и
hatching ги рисуват на листа."""

import math
from dataclasses import dataclass

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon
from shapely.ops import polygonize, unary_union

from . import design as D
from . import lines as LN

LETTER = "А"
CENTRED = 0.02  # от размера: равнината минава през средата на елемента
BLIND, THROUGH, AGAIN = 3.0, 1.5, 0.1  # колко показва: глух отвор или джоб, проходен, още един като вече показан
SMALL = 0.5  # толкова от това за съвсем малък отвор: главният отвор се реже пред дупката за винт
MIDDLE = 1.5  # равнината е през средата на детайла
CHORD = -1.0  # отвор, срязан встрани от оста си, само обърква
RIB = -4.0  # ребро не се реже по дължината му (по стандарта не се щрихова)
GONE = -3.0  # издатина пред равнината, каквато няма зад нея, би изчезнала от чертежа
LEAST = 3.0  # с по-малко полза остава обикновен изглед
BORE = 0.2  # проходен отвор с поне такъв диаметър (дял от най-малкия размер в изгледа) сам заслужава разрез
MARK = (1.0, 5.0)  # мм от края на изгледа: дебелата черта на равнината (първият ред размери е на 10)
ARROW_LONG = 7.0
STEP = (1.2, 3.0)  # мм между линиите на щриховката


@dataclass(frozen=True)
class Cut:
    view: str  # изгледът, който става разрез
    axis: str  # оста на детайла, по която гледа
    at: float  # къде по нея минава равнината, мм
    toward: int  # накъде по оста се гледа: +1 или -1


def half_along(d: dict, f: dict, axis: str) -> float:
    """Половината размер на елемента по друга ос на стената му."""
    if f["t"] == "hole":
        return D.value(d, f["d"]) / 2
    first = D.plane_axes(f["axis"])[0] == axis
    if f["t"] == "slot":
        return D.value(d, f["len"] if (f.get("angle", 0) == 0) == first else f["w"]) / 2
    return D.value(d, f["w"] if first else f["h"]) / 2


def centre(d: dict, f: dict, axis: str) -> float:
    return D.feature_place(d, f)["uv"[D.plane_axes(f["axis"]).index(axis)]]


def same(d: dict, f: dict) -> tuple:
    sizes = (round(D.value(d, f[k]), 1) for k in ("d", "w", "h", "len", "depth") if f.get(k) in d["dims"])
    return (f["t"], bool(f.get("depth")), bool(f.get("keep") or f.get("boss")), *sizes)


def worth(d: dict, feats: list[dict], axis: str, at: float, toward: int) -> float:
    """Колко показва разрезът през at."""
    T, total, seen, middling = D.total(d, axis), 0.0, set(), 0.0
    raised = [f for f in feats if f.get("keep") or f.get("boss")]
    behind = {same(d, f) for f in raised if (centre(d, f, axis) - at) * toward > -CENTRED * T}
    for f in sorted(feats, key=lambda f: abs(centre(d, f, axis) - at)):
        off, half, key = centre(d, f, axis) - at, half_along(d, f, axis), same(d, f)
        up, middle = bool(f.get("keep") or f.get("boss")), abs(off) <= CENTRED * T
        if up and off * toward < -CENTRED * T and key not in behind:
            total += GONE
        if abs(off) >= half and not middle:
            continue
        other = next(a for a in D.plane_axes(f["axis"]) if a != axis)
        if up:
            thin = f["t"] != "hole" and half < 0.25 * half_along(d, f, other)
            total += RIB if thin else 0.0
            continue
        if not middle and f["t"] == "hole":
            total += CHORD
            continue
        size = SMALL + min(1.0, 4 * half_along(d, f, other) / max(D.total(d, a) for a in D.plane_axes(f["axis"])))
        total += AGAIN if key in seen else size * (BLIND if f.get("depth") else THROUGH)
        seen.add(key)
        if abs(at - T / 2) <= CENTRED * T:
            middling = MIDDLE
    return total + middling


def ranked(d: dict, ways: dict) -> list[Cut]:
    """Разрезите, които си струват, за чертеж с изгледите ways {името: (нормала, надясно)}: първо най-добрият."""
    feats = [f for f in d["features"] if f["t"] in ("hole", "rect", "slot") and D.present(d, f)]
    out = []
    for name in ("front", "left", "right"):
        if name not in ways:
            continue
        normal = ways[name][0]
        axis = next(a for a, n in zip("xyz", normal) if n)
        toward = -int(normal["xyz".index(axis)])
        side = "-" if toward > 0 else "+"
        if any(f["axis"] == axis and f.get("depth") and f.get("side", "+") == side for f in feats):
            continue  # на тази стена има глух отвор или джоб: изгледът е нужен отвън
        across = [f for f in feats if f["axis"] != axis and axis in D.plane_axes(f["axis"])]
        cuts = [f for f in across if not (f.get("keep") or f.get("boss"))]
        small = min(D.total(d, a) for a in "xyz")
        bore = any(f["t"] == "hole" and not f.get("depth") and D.value(d, f["d"]) >= BORE * small for f in cuts)
        for at in sorted({round(centre(d, f, axis), 2) for f in cuts}):
            if not 0.02 < at / D.total(d, axis) < 0.98:
                continue
            got = worth(d, across, axis, at, toward)
            removed = at if toward > 0 else D.total(d, axis) - at  # при равна полза: по-малко се маха
            if got >= (SMALL * THROUGH if bore else LEAST):
                out.append((got, -removed, Cut(name, axis, at, toward)))
    return [c for *_, c in sorted(out, key=lambda t: t[:2], reverse=True)]


def honest(v) -> bool:
    """Всеки размер в разреза v (sheet.View) сочи линия, която още се вижда: равнината не е махнала нищо измерено."""
    near = 2e-3 * max(v.box[2] - v.box[0], v.box[3] - v.box[1])
    points = [np.asarray(LN.points(p), float) for p in v.lines["seen"]]
    marks = [np.concatenate([[q[0], q[-1], q.min(0), q.max(0)] for q in points])]
    marks += [np.asarray([p[1]], float) for p in v.lines["seen"] if p[0] in ("circle", "arc")] + [np.asarray(a, float) for a in v.axes]
    at = np.concatenate(marks)
    if any(np.abs(at[:, "uv".index(q.along)] - x).min() > near for q in v.linear for span in q.spans for x in (span.lo, span.hi)):
        return False
    lines = shapely.union_all([LineString(q) for q in points if len(q) > 1])
    return all(any(end == "arrow" and lines.distance(shapely.Point(a, b)) < 5 * near for a, b, _, end in q.tips) for q in v.leaders)


def lines(shape, normal: tuple, right: tuple, cut: Cut) -> dict[str, list]:
    """Линиите на разреза и срязаните места ("cut": многоъгълници в координатите на изгледа)."""
    import cadquery as cq

    bb = shape.BoundingBox()
    big, k = 4 * bb.DiagonalLength, "xyz".index(cut.axis)
    at = cut.at
    for f in shape.Faces():  # стена точно в равнината: тя се мести съвсем малко към гледащия
        if f.geomType() == "PLANE" and abs(abs(f.normalAt().toTuple()[k]) - 1) < 1e-6 and abs(f.Center().toTuple()[k] - at) < 1e-3:
            at -= cut.toward * 2e-3 * bb.DiagonalLength
            break
    origin = [*bb.center.toTuple()]
    origin[k] = at
    front = cq.Workplane(cq.Plane(tuple(origin), xDir=tuple(map(float, right)), normal=tuple(map(float, normal)))).rect(big, big).extrude(big)
    rest = shape.cut(front.val())
    if rest.Volume() <= 0:
        raise ValueError("nothing is left behind the section plane")
    up, areas = LN.up(normal, right), []
    for f in rest.Faces():
        if f.geomType() != "PLANE" or np.dot(f.normalAt().toTuple(), normal) < 0.999 or abs(f.Center().toTuple()[k] - at) > 1e-4 * big:
            continue
        rings = [ring(w, right, up) for w in (f.outerWire(), *f.innerWires())]
        if rings[0] is not None:
            areas.append(rings[0].difference(unary_union([r for r in rings[1:] if r is not None])))
    got = LN.project(rest, normal, right)
    whole = unary_union(areas)
    return got | {"hidden": [], "cut": [g for g in getattr(whole, "geoms", [whole]) if isinstance(g, Polygon) and g.area > 1e-6 * big**2]}


def ring(wire, right: tuple, up: tuple) -> Polygon | None:
    """Затворената линия на стена като многоъгълник в координатите на изгледа."""
    parts = []
    for e in wire.Edges():
        n = 2 if e.geomType() == "LINE" else max(9, int(abs(e.Length()) / max(e.radius() * 0.07, 1e-3)) if e.geomType() == "CIRCLE" else 65)
        pts = [e.positionAt(t).toTuple() for t in np.linspace(0, 1, n)]
        parts.append(LineString([(np.dot(p, right), np.dot(p, up)) for p in pts]))
    found = list(polygonize(shapely.set_precision(unary_union(parts), 1e-5)))
    return max(found, key=lambda p: p.area) if found else None


def hatching(area: Polygon, step: float) -> list[tuple]:
    """Щриховката на срязано място (мм на листа): отсечки под 45 градуса през step мм, в една и съща мрежа навсякъде."""
    x0, y0, x1, y1 = area.bounds
    out, wide = [], step * math.sqrt(2)
    for k in range(math.ceil((y0 - x1) / wide), math.floor((y1 - x0) / wide) + 1):
        c = k * wide  # y = x + c
        got = LineString([(x0 - 1, x0 - 1 + c), (x1 + 1, x1 + 1 + c)]).intersection(area)
        out += [tuple(g.coords) for g in getattr(got, "geoms", [got]) if g.geom_type == "LineString" and g.length > 0.2]
    return out


def spacing(areas: list[Polygon]) -> float:
    """През колко мм са линиите: по-начесто в тънки стени, еднакво в целия разрез."""
    thick = min((2 * a.area / a.length for a in areas), default=STEP[1])
    return float(np.clip(0.8 * thick, *STEP))


def marked_on(ways: dict, cut: Cut) -> str | None:
    """Изгледът, на който се вижда къде минава равнината: в него тя е права линия."""
    return next((n for n in ("top", "front", "left", "right", "bottom") if n in ways and n != cut.view
                 and not ways[n][0]["xyz".index(cut.axis)]), None)


def marks(v, cut: Cut, h: float) -> tuple[list, list]:
    """Знаците на равнината върху изгледа v (sheet.View, вече на мястото си): (операциите, правоъгълниците им)."""
    along, sign = v.comp(cut.axis)  # по коя ос на листа се мести равнината; самата тя е линия по другата
    k = 0 if along == "u" else 1
    c, look = v.at[k] + sign * cut.at * v.s, sign * cut.toward
    lo, hi = (v.at[1 - k] + v.box[i] * v.s for i in ((1, 3) if k == 0 else (0, 2)))

    def at(along_line: float, across: float) -> tuple:
        return (c + across, along_line) if k == 0 else (along_line, c + across)

    ops, boxes = [("line", "plane", at(lo - MARK[0], 0), at(hi + MARK[0], 0))], []
    for edge, out in ((lo, -1), (hi, 1)):
        a, b, mid = edge + out * MARK[0], edge + out * MARK[1], edge + out * sum(MARK) / 2
        tail = -look * ARROW_LONG
        ops += [("line", "mark", at(a, 0), at(b, 0)), ("line", "thin", at(mid, tail), at(mid, -look * 2.0)),
                ("fill", "thin", [at(mid, 0), at(mid - 0.75, -look * 3.0), at(mid + 0.75, -look * 3.0)])]  # fmt: skip
        x, y = at(mid, tail - look * (h / 2 + 0.8))
        ops.append(("text", "text", (x, y - h / 2), LETTER, h, "center", 0, None))
        ends = np.array([at(a, 0.5 * look), at(b, tail - look * (h + 1.2))])
        boxes.append((*ends.min(0), *ends.max(0)))
    return ops, boxes
