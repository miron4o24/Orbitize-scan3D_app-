"""Огледалните елементи на детайла са еднакви: четирите джоба в ъглите, двойките отвори, стойките за платка. На снимката те
излизат по малко различни (сянка, перспектива, винт в един от тях), а конструкторът ги е чертал с един размер. Тук липсващият
близнак се добавя, ако на огледалното му място снимката показва същия кръг (missing), а размерите на близнаците стават общи и
се мерят веднъж (equal). Работи върху levels.Reader, преди размерите да се уточнят по снимките: така ги дават всички близнаци."""

import math

import numpy as np

from . import design as D

NEAR = 0.025  # огледалното място е до толкова (дял от размера на стената)
RING = 0.12  # кръговете на близнаците се различават до толкова (дял от диаметъра)
LOOK = {"part": 0.3, "dark": 0.25, "table": 0.25}  # и вътре изглеждат еднакво до толкова
LIGHT = 0.25  # и са еднакво светли до толкова (дял)
SIZES = {"hole": 0.13, "slot": 0.2, "rect": 0.2}  # размерите на близнаците, прочетени от картата, са до толкова различни
DEEP = 1.5  # дълбочините им: най-голямата е до толкова пъти най-малката, ако са измерени, а не само познати от мрежата
HIGH = 0.1  # върховете на еднакви издатини се различават най-много с толкова (дял от размера)
POCKET = 0.12  # огледален близнак се търси на джоб, който е най-много такава част от стената
CLEARER = 0.15  # ръбът на единия близнак личи с толкова повече от ръба на другия
GONE = (0.7, 0.4)  # мястото вече е проходно или изрязано, ако е покрито поне толкова (отворът на дъното на джоб е по-малък)


def images(p: tuple, U: float, V: float) -> list[tuple]:
    """Огледалните образи на p спрямо средните линии на стената U x V."""
    return [(U - p[0], p[1]), (p[0], V - p[1]), (U - p[0], V - p[1])]


def twin(p: tuple, q: tuple, U: float, V: float) -> bool:
    return any(math.dist(q, at) < NEAR * max(U, V) for at in images(p, U, V))


def alike(a: dict, b: dict) -> bool:
    """Двата кръга от снимката изглеждат еднакво отвътре."""
    return all(abs(a[k] - b[k]) <= off for k, off in LOOK.items()) and abs(a["light"] / max(b["light"], 1e-3) - 1) <= LIGHT


def wide(ring: dict) -> float:
    return 2 * math.sqrt(ring["hole"].area / math.pi)


def middle(poly) -> tuple[float, float]:
    return poly.centroid.x, poly.centroid.y


def taken(r, m: dict, poly, much: float = 3.0) -> bool:
    """На това място стената вече е изрязана (от елемент до толкова пъти по-голям; в по-голям може да има и друг)."""
    from . import levels as LV

    def covers(q) -> float:
        return q.intersection(poly).area / poly.area

    if any(covers(t) > GONE[0] for t in r.through[m["axis"]]):
        return True
    cuts = [LV.feature_polygon(r.d, g) for g in r.new if g["t"] in ("hole", "rect", "slot") and g["axis"] == m["axis"]
            and not g.get("keep") and g["face"] == m["face"]]  # fmt: skip
    return any(c is not None and c.area < much * poly.area and covers(c) > GONE[1] for c in cuts)


def same_as(r, m: dict, f: dict, s: dict) -> None:
    """Още един елемент като f, на мястото s."""
    from . import levels as LV

    axis, deep = m["axis"], D.value(r.d, f["depth"]) if f.get("depth") else None
    g = r.add(m, s, deep)
    for key in ("d", "w", "h", "len", "r", "depth"):
        if f.get(key) in r.d["dims"] and g.get(key):
            g[key] = f[key]
    poly = LV.polygon_of(s)
    r.model.cut(axis, m["sign"] if deep is not None else 1, r.model.raster(axis, [poly.exterior.coords]), deep, g)
    if deep is None:
        r.through[axis].append(poly)


def missing(r) -> None:
    """Кръг на снимката, огледален и еднакъв на вид с кръга на отвор, който вече е намерен: и той е такъв отвор. Същото за
    правоъгълен джоб, чиито страни личат и на огледалното му място."""
    for m in r.maps.values():
        circles(r, m)
        pockets(r, m)


def pockets(r, m: dict) -> None:
    from shapely import affinity

    from . import levels as LV
    from . import rounds as RO

    d, e, U, V = r.d, r.photo(m), m["U"], m["V"]
    if e is None:
        return

    def look(poly) -> dict:
        return RO.within(e, LV.to_photo(m, np.asarray(poly.exterior.coords)[:-1], max(LV.depth_at(m, poly)[1], 1e-3)))

    # стъпало до края на детайла не е джоб: близнакът му щеше да личи и по очертанието
    for f in [f for f in r.new if f["t"] == "rect" and f["face"] == m["face"] and not (f.get("keep") or f.get("shape") or f.get("over"))]:
        poly = LV.feature_polygon(d, f)
        if poly is None or poly.area > POCKET * U * V:
            continue
        x0, y0, x1, y1 = poly.bounds
        like = {"t": "rect", "w": x1 - x0, "h": y1 - y0, "r": D.value(d, f["r"]) if f.get("r") else 0.0, "touch": []}
        own, at = look(poly), middle(poly)
        for to in images(at, U, V):
            there = affinity.translate(poly, to[0] - at[0], to[1] - at[1])
            if math.dist(to, at) < NEAR * max(U, V) or taken(r, m, there):
                continue
            s = r.square_at(m, there, like | {"u": to[0], "v": to[1]})
            if s is not None and math.dist((s["u"], s["v"]), to) < NEAR * max(U, V) and alike(look(LV.polygon_of(s)), own):
                same_as(r, m, f, s)


def circles(r, m: dict) -> None:
    from . import levels as LV

    d, axis, rings = r.d, m["axis"], r.rings(m)
    holes = [f for f in r.new if f["t"] == "hole" and not f.get("keep") and f["axis"] == axis and (f["face"] == m["face"] or not f.get("depth"))]
    for f in holes:
        poly, size = LV.feature_polygon(d, f), D.value(d, f["d"])
        same = [] if poly is None else [q for q in rings if math.dist(middle(q["hole"]), middle(poly)) < 0.15 * size and 0.8 < wide(q) / size < 1.25]
        if not same:
            continue
        own = min(same, key=lambda q, size=size: abs(math.log(wide(q) / size)))
        for q in rings:
            spot = middle(q["hole"])
            if abs(wide(q) / wide(own) - 1) > RING or not twin(middle(own["hole"]), spot, m["U"], m["V"]) or not alike(q, own):
                continue
            if not taken(r, m, q["hole"]):
                same_as(r, m, f, {"t": "hole", "u": spot[0], "v": spot[1], "d": size, "touch": []})


def groups(r) -> list[list[dict]]:
    """Елементите, които са огледални и почти еднакви."""
    from . import levels as LV

    d, rest, out = r.d, [], []
    for f in d["features"]:
        poly = LV.feature_polygon(d, f) if f["t"] in SIZES and f.get("face") in D.FACES else None
        if poly is not None:
            a, b = D.plane_axes(f["axis"])
            rest.append((f, middle(poly), (D.total(d, a), D.total(d, b)), poly))

    def like(p: tuple, q: tuple) -> bool:
        (f, at, wall, one), (g, to, _, two) = p, q
        if one.intersects(two):
            return False  # стъпалата на един отвор са в средата, а тя е огледална сама на себе си
        if any(f.get(k) != g.get(k) for k in ("t", "face", "keep", "angle")) or bool(f.get("depth")) != bool(g.get("depth")):
            return False
        if f.get("keep") and f.get("depth") and abs(D.value(d, f["depth"]) - D.value(d, g["depth"])) > HIGH * D.total(d, f["axis"]):
            return False  # клема и издатина с подобно очертание, но с различна височина
        for k in ("d", "w", "h", "len"):
            if (k in f) != (k in g):
                return False
            if k in f:
                a, b = (g[k] if g[k] in D.OVERALL else None, f[k] if f[k] in D.OVERALL else None)
                if a != b or a is None and abs(D.value(d, f[k]) - D.value(d, g[k])) > SIZES[f["t"]] * max(D.value(d, f[k]), D.value(d, g[k])):
                    return False
        return twin(at, to, *wall)

    while rest:
        group = [rest.pop(0)]
        for p in group:  # расте, докато има още близнаци
            found = [q for q in rest if like(p, q)]
            rest = [q for q in rest if not any(q is g for g in found)]
            group += found
        if len(group) > 1:
            out.append([f for f, *_ in group])
    return out


def clearer(r, fs: list[dict]) -> bool:
    """Близнак, чийто ръб не личи там, където е прочетен (стената на отвора е с цвета на детайла), взема размерите на
    най-ясния и мястото, на което личат. True: някой се е преместил."""
    from shapely import affinity

    from . import levels as LV

    m = next((m for m in r.maps.values() if m["face"] == fs[0]["face"]), None)
    polys = [LV.feature_polygon(r.d, f) for f in fs]
    if m is None or fs[0].get("keep") or any(f.get("shape") for f in fs) or any(p is None for p in polys):
        return False
    seen, moved = [r.rim_seen(m, p) for p in polys], False
    best = polys[int(np.argmax(seen))]
    a, b = best.bounds[2] - best.bounds[0], best.bounds[3] - best.bounds[1]
    size = {"t": "rect", "w": a, "h": b, "r": 0.499 * min(a, b) if fs[0]["t"] == "slot" else D.value(r.d, fs[0]["r"]) if fs[0].get("r") else 0.0}
    for f, poly, share in zip(fs, polys, seen):
        if share > max(seen) - CLEARER or max(seen) < LV.RIM_SEEN:
            continue
        to = min(images(middle(best), m["U"], m["V"]), key=lambda at, poly=poly: math.dist(at, middle(poly)))
        there = affinity.translate(best, to[0] - middle(best)[0], to[1] - middle(best)[1])
        s = r.square_at(m, there.union(poly).envelope, size)
        if s is not None:
            r.sized(f, np.array([s["u"] - a / 2, s["v"] - b / 2, s["u"] + a / 2, s["v"] + b / 2]), {})
            moved = True
    return moved


def equal(r) -> bool:
    """Размерите на близнаците стават общи. True: нещо се е променило."""
    from . import levels as LV

    d, changed = r.d, False
    for fs in groups(r):
        if fs[0]["t"] != "hole":
            changed |= clearer(r, fs)
        for key in ("d", "w", "h", "len", "r"):
            ids = {f.get(key) for f in fs}
            if len(ids) < 2 or not ids <= set(d["dims"]) or ids & set(D.OVERALL) or any(f.get("shape") for f in fs):
                continue
            LV.same_dim(d, fs, key, [(i, D.value(d, i)) for i in ids], float(np.median([D.value(d, f[key]) for f in fs])))
            changed = True
        dims = {f["depth"]: D.value(d, f["depth"]) for f in fs if f.get("depth")}
        if len(dims) < 2:
            continue
        sure = r.known | {i for i, _, now in r.told if now is not None}  # другите са само познати от мрежата
        told = [v for i, v in dims.items() if i in sure]
        if told and max(told) > DEEP * min(told):
            continue
        axis, side = D.FACES[fs[0]["face"]]
        deep, first = float(np.median(told or list(dims.values()))), next((i for i in dims if i in sure), next(iter(dims)))
        for i, v in dims.items():
            r.deeper(i, axis, side, v, deep)
        for f in fs:
            f["depth"] = first
        changed = True
    if changed:
        r.redraw()
    return changed
