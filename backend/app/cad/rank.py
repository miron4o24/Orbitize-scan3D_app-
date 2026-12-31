"""Кои мерки са главните: сложен детайл има десетки размери и никой не ги измерва всичките.

За всяка мярка се смята колко от обема на детайла се мести, ако оценката ѝ от снимките е сгрешена с обичайното (moved).
Първо се питат тези, които местят най-много, и отворите (те са за винт или ос: половин милиметър там значи, че детайлът
не става). Останалите са по желание: моделът вече може да се построи, а те са по снимката."""

import math

from shapely.geometry import Polygon

from . import design as D
from . import fit

ERROR = (0.4, 0.012)  # обичайната грешка на оценка от снимка: мм и дял от най-големия размер
MOST = 12  # най-много толкова главни
LEAST = (0.0004, 0.03)  # главната мести поне толкова от обема на кутията на детайла и от това, което мести първата
HOLE = 12.0  # толкова пъти по-важни са диаметърът и мястото на кръгъл отвор
FEW = 3  # останат ли до толкова, и те са главни


def shape_of(pts: list) -> Polygon:
    try:
        return Polygon(pts).buffer(0)
    except ValueError:
        return Polygon()


def parts(d: dict, i: str) -> list[tuple[str, Polygon, float, float]]:
    """Тези части на детайла, които зависят от размера i: (име, лицето им в изгледа, дебелината им, тежест)."""
    from . import render as R

    out = []
    uses = lambda row: any(x in d["levels"] and d["levels"][x]["dim"] == i for x in row[:2]) or row[2] == i  # noqa: E731
    for view, spec in d["views"].items():
        if not spec.get("off") and any(uses(row) for row in spec["pts"]):
            ring = D.outline(d, view)
            poly = shape_of([p[:2] for p in ring] if spec.get("curve") else fit.rounded(ring))
            out.append((view, poly, D.total(d, {"top": "z", "side": "y", "end": "x", "profile": "x"}[view]), 1.0))
    mine = [f for f in d["features"] if i in D.feature_dims(d, f)]
    for f in mine:
        if f["t"] == "layer":
            view = {"z": "top", "y": "side", "x": "end"}[f["axis"]]
            spec = d["views"].get(view)
            whole = shape_of([p[:2] for p in D.outline(d, view)]) if spec and not spec.get("off") else Polygon()
            out.append((f["id"], whole, D.value(d, f["depth"]) if f.get("depth") else 0.0, 1.0))
    cuts = [f for f in mine if f["t"] in ("hole", "rect", "slot")]
    if cuts:
        for view, axis in (("top", "z"), ("side", "y"), ("end", "x")):
            for f, pts in R.features_in(d | {"features": cuts}, view, channels=True):
                thick = sum(D.tilt_of(d, f)) / 2 if f.get("tilt") else D.value(d, f["depth"]) if f.get("depth") else D.total(d, axis)
                out.append((f["id"], shape_of(pts), thick, HOLE if f["t"] == "hole" and not f.get("keep") else 1.0))
    return out


def moved(d: dict, i: str) -> float:
    """Колко мм3 се местят, ако размерът i е с обичайната си грешка."""
    dim = d["dims"][i]
    v = dim["v"]
    if v is None:
        return math.inf  # няма оценка: без нея модел не се строи
    slack = max(ERROR[0], ERROR[1] * max(D.total(d, a) for a in ("x", "y", "z")))
    try:
        was = parts(d, i)
        dim["v"] = v + slack if dim["kind"] != "radius" else max(v - slack, 0.0)
        now = {(name, k): p for k, (name, *p) in enumerate(parts(d, i))}
        out = 0.0
        for k, (name, poly, thick, weight) in enumerate(was):
            other = now.get((name, k))
            if other:
                out += weight * (poly.symmetric_difference(other[0]).area * thick + poly.area * abs(other[1] - thick))
        return out
    except (D.DesignError, ValueError, KeyError):  # без оценка на съседен размер: не се знае, затова се пита
        return math.inf
    finally:
        dim["v"] = v


def questions(d: dict) -> list[dict]:
    """D.questions с "main": първо главните мерки (в реда, в който се мерят най-лесно), после останалите."""
    qs = D.questions(d)
    if d["kind"] != "block":  # на струг размерите са малко и всички са важни
        return [q | {"main": True} for q in qs]
    box = max(D.total(d, "x") * D.total(d, "y") * D.total(d, "z"), 1e-9)
    open_ = [q for q in qs if q["id"] not in D.OVERALL]
    share = {q["id"]: moved(d, q["id"]) / box for q in open_}
    known = [x for x in share.values() if math.isfinite(x)]
    least = max(LEAST[0], LEAST[1] * max(known, default=0.0))
    main = {i for i, _ in sorted(((i, x) for i, x in share.items() if x >= least), key=lambda t: -t[1])[:MOST]}
    main |= {i for i, x in share.items() if not math.isfinite(x)} | {q["id"] for q in open_ if q.get("unsure")}  # дъно, което не се вижда
    if len(open_) - len(main) <= FEW:
        main = set(share)
    qs = [q | {"main": q["id"] in D.OVERALL or q["id"] in main} for q in qs]
    return [q for q in qs if q["main"]] + [q for q in qs if not q["main"]]
