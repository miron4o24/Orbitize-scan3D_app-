"""Изгледите в мм (photos.views_mm: вече в осите на детайла) -> описанието на детайла (design.py) с оценките от
снимките: стъпала и заоблени ъгли от очертанията, отвори, кръгли изгледи (цилиндър), детайл от струг."""

import math

import numpy as np
from shapely.geometry import Polygon

from . import design as D
from . import fit
from . import ports as PT
from . import repeat, trace

TURNED_SYM = 0.93  # очертание, огледално на себе си поне толкова (IoU), е от струг
TURNED_DIAM = 0.08  # W и H в рамките на 8%: кръгло сечение
RADIUS_GROUP = 0.12  # радиуси в рамките на 12%, заоблени в една посока, са един размер
DIAM_GROUP = 0.04


def mirror_iou(outer: np.ndarray, V: float) -> float:
    p = Polygon(outer).buffer(0)
    q = Polygon(np.c_[outer[:, 0], V - outer[:, 1]]).buffer(0)
    return p.intersection(q).area / max(p.union(q).area, 1e-9)


def is_turned(views: dict, L: float, W: float, H: float) -> bool:
    """Детайл от струг (вал, втулка, цилиндър легнал по дължината): кръгло сечение (W = H и снимката от края е кръг)
    и очертанието отгоре огледално спрямо оста. Без снимка от края: и отпред трябва да е същото като отгоре."""
    if abs(W - H) / max(W, H) > TURNED_DIAM or "top" not in views:
        return False
    top = views["top"]
    if mirror_iou(top["outer"], top["V"]) < TURNED_SYM:
        return False
    if "end" in views:
        _, _, _, rel = fit.circle_fit(views["end"]["outer"])
        if rel > 0.03:
            return False
        if "side" not in views:
            return True
    elif "side" not in views:
        return False
    side = views["side"]
    if mirror_iou(side["outer"], side["V"]) < TURNED_SYM:
        return False
    a, b = Polygon(top["outer"]).buffer(0), Polygon(side["outer"]).buffer(0)
    return a.intersection(b).area / max(a.union(b).area, 1e-9) > 0.9


def profile_corners(outer: np.ndarray, U: float, V: float,
                    cs: list | None = None) -> list[tuple[float, float, float]] | None:
    """Горната половина на очертанието на детайл от струг като ъгли (x, радиус, радиус на заобляне) отляво надясно,
    от същото разпознаване на прави и дъги като при другите изгледи (заоблените краища стават дъги, а не стъпала).
    cs: вече намерените ъгли (с по-тесните краища)."""
    cs = fit.corners(outer, U, V) if cs is None else cs
    if cs is None:
        return None
    R = V / 2
    up = [c[1] > R + 0.02 * V for c in cs]
    if sum(up) < 2 or all(up):
        return None
    n = len(cs)
    start = next(k for k in range(n) if up[k] and not up[k - 1])
    run = []
    k = start
    while up[k % n] and len(run) < n:
        run.append(cs[k % n])
        k += 1
    if len(run) != sum(up):
        return None  # горната страна не е едно парче
    return [(u, v - R, r) for u, v, r in reversed(run)]  # обратно на часовника горе е отдясно наляво


def assemble(views: dict, L: float, W: float, H: float, flat: bool = False) -> dict:
    """views: {"top"|"side"|"end": {"outer", "holes", "U", "V"}} в мм на изгледа, в осите на детайла. flat: плосък
    детайл (кука, пластина): само очертанието отгоре, с една дебелина навсякъде."""
    if flat:
        views = {k: v for k, v in views.items() if k == "top"}
    views = {k: {"outer": fit.unhide(np.asarray(v["outer"], float), v.get("hidden", []), v["U"], v["V"]),
                 "holes": [np.asarray(h, float) for h in v["holes"]],
                 "U": v["U"], "V": v["V"], "each": [np.asarray(e, float) for e in v.get("each", [])],
                 "blind": [(np.asarray(b["pts"], float), b["face"]) for b in v.get("blind", [])
                           if b.get("face") in D.FACES]}
             for k, v in views.items()}  # fmt: skip
    if is_turned(views, L, W, H):
        return turned(views, L, W, H)
    d = D.new("block", L, W, H)
    radius_dims: list[tuple[float, str, bool]] = []
    top_tabs: list[dict] = []
    for name in ("top", "side", "end"):
        if name not in views:
            continue
        v = views[name]
        a, b = D.VIEW_AXES[name]
        axis = {"top": "z", "side": "y", "end": "x"}[name]
        circle = fit.whole_round(v["outer"], v["U"], v["V"])  # по самата снимка: изравняването скрива малко плоско място
        v = v | {"outer": trace.even(v["outer"], v["U"], v["V"])}
        for h in v["holes"]:
            add_hole(d, h, axis, name, max(v["U"], v["V"]))
        for h, face in v["blind"]:
            add_hole(d, h, axis, name, max(v["U"], v["V"]), face)
        if not flat:  # каналите с прави стени: отделни елементи с мерки, очертанието е без тях
            outer, cuts = fit.notches(v["outer"], v["U"], v["V"], v["each"])
            for c in cuts:
                add_notch(d, c, axis, name)
            v = v | {"outer": outer}
        if circle:
            d["views"][name] = {"pts": D.box(a, b), "round": True}
            continue
        if gear := toothed_view(d, v["outer"], a, b, v["U"], v["V"]):
            d["views"][name] = gear
            continue
        cs = fit.corners(v["outer"], v["U"], v["V"], raw=True)
        if cs is not None:
            cs = fit.same_radii(fit.symmetric_round(cs, v["U"], v["V"]))
            if name in ("top", "side"):  # по-тесен/по-тънък край (флашка, химикалка): къси стъпала
                other = views.get("side" if name == "top" else "top")
                tabs = each_tabs(v, whole_tabs(other) if other is not None else None)
                cs = fit.apply_tabs(cs, tabs, v["U"], v["V"])
                if name == "top":
                    top_tabs = tabs
        # Без готови форми (кръг, елипса, заоблен правоъгълник на мястото на очертанието): каквото не е прави и дъги
        # по самата снимка, е очертанието от снимката (монета от 20 цента с 7 вдлъбнатини ставаше кръг).
        if cs is None or trace.apart(fit.rounded(cs), v["outer"], max(v["U"], v["V"])):
            fine = trace.tagged(trace.lined(v["outer"], v["U"], v["V"]))  # и малките стъпала и устни
            if fine:
                d["views"][name] = fine_view(d, fine, a, b, v["U"], v["V"], name, radius_dims)
                continue
        if cs is None:
            d["views"][name] = free_view(d, v, a, b, name)
            continue
        d["views"][name] = view_pts(d, cs, a, b, v["U"], v["V"], name, radius_dims)
    if top_tabs and "side" not in views and not flat:
        # По-тесният край обикновено е по-тънък със същото (без снимка отпред не се вижда): оценка, която се мери.
        tabs = [t | {"lo": min((t["lo"] + t["hi"]) / 2, 0.3 * H), "hi": min((t["lo"] + t["hi"]) / 2, 0.3 * H)}
                for t in top_tabs]  # fmt: skip
        cs = fit.apply_tabs([(0.0, 0.0, 0.0), (L, 0.0, 0.0), (L, H, 0.0), (0.0, H, 0.0)], tabs, L, H)
        d["views"]["side"] = view_pts(d, cs, "x", "z", L, H, "side", radius_dims)
    group_holes(d)
    repair(d)
    D.unused_cleanup(d)
    return d


MIN_RADIUS = 0.3  # мм: по-малка оценка за радиус, свита да се събере, е остър ъгъл


def fits(d: dict) -> bool:
    try:
        D.check(d)
        return True
    except D.DesignError:
        return False


def repair(d: dict) -> None:
    """Оценките от снимката, които не се събират, се поправят една по една, а не цялото на кутия: първо радиусите
    (заобляне, по-голямо от стената до него: оценка 3,6 мм на стена от 3 мм развали целия ъгъл-скоба), после само
    изгледите, които още не стават. Кутия е само последното."""
    if fits(d):
        return
    for name in ("top", "side", "end"):
        if d["views"].get(name, {}).get("pts") and not d["views"][name].get("round"):
            shrink_radii(d, name)
    for i, _, now in D.fit_radii(d):  # и застъпените дъги (външният радиус на извивка по-голям от вътрешния и стената)
        d["dims"][i]["est"] = now
    if fits(d):
        return
    boxed = []
    for name in ("end", "side", "top"):  # от по-малко сигурния изглед (краят е най-малък на снимката)
        if fits(d):
            break
        spec = d["views"].get(name, {})
        if spec.get("round") or not spec.get("pts"):
            continue
        a, b = D.VIEW_AXES[name]
        if spec["pts"] != D.box(a, b):
            d["views"][name] = {"pts": D.box(a, b)}
            boxed.append(D.VIEW_NAME[name])
    D.unused_cleanup(d)
    if not fits(d):  # например елемент извън детайла: махат се елементите, изгледите остават
        d["features"] = [f for f in d["features"] if f["t"] not in ("hole", "rect", "slot")]
        D.unused_cleanup(d)
    if boxed:
        d["notes"].append(f"Очертанието {' и '.join(boxed)} от снимките не се събра с другите: там е правоъгълник; "
                          "добавете стъпалата ръчно, ако има.")  # fmt: skip


def shrink_radii(d: dict, view: str) -> None:
    """Радиусите на изгледа, свити колкото да се съберат дъгите на всяка страна (с малко резерв); твърде малките
    стават остри ъгли. Общ размер за няколко ъгъла взема най-малката стойност."""
    import math

    pts = D.outline(d, view)
    rows = d["views"][view]["pts"]
    n = len(pts)
    if n < 3:
        return
    cut, tan = [], []
    for k, (u, v, r) in enumerate(pts):
        pu, pv, _ = pts[k - 1]
        nu, nv, _ = pts[(k + 1) % n]
        ang = D.corner_angle((pu, pv), (u, v), (nu, nv))
        t = math.tan(ang / 2) if 1e-3 < ang < math.pi - 1e-3 else 0.0
        tan.append(t)
        cut.append(r / t if r > 0 and t > 0 else (math.inf if r > 0 else 0.0))
    scale = [1.0] * n
    for k in range(n):
        if pts[k][2] <= 0:
            continue
        for j in (k - 1, k):  # двете страни на ъгъла: (k-1, k) и (k, k+1)
            a, b = j % n, (j + 1) % n
            side = math.dist(pts[a][:2], pts[b][:2])
            need = cut[a] + cut[b]
            if need > 0.95 * side:
                scale[k] = min(scale[k], 0.95 * side / need if math.isfinite(need) else 0.0)
    best: dict[str, float] = {}
    for k, row in enumerate(rows):
        rid = row[2]
        if rid:
            best[rid] = min(best.get(rid, math.inf), pts[k][2] * scale[k])
    for k, row in enumerate(rows):
        rid = row[2]
        if rid and best[rid] < MIN_RADIUS:
            row[2] = None
    for rid, r in best.items():
        if r >= MIN_RADIUS and r < D.value(d, rid):
            d["dims"][rid]["v"] = d["dims"][rid]["est"] = round(r, 2)


def whole_tabs(v: dict) -> set[int]:
    """Краищата, по-тесни на общото очертание на изгледа."""
    return {t["end"] for t in fit.end_tabs(v["outer"], v["U"], v["V"])}


def each_tabs(v: dict, other: set[int] | None = None) -> list[dict]:
    """По-тесните краища на изгледа: от общото очертание и от всяка снимка поотделно (на двете противоположни
    снимки стъпалото може да е от различни страни и обединението да го скрие). За всеки край - средното от
    снимките, които го показват. Когато има две снимки, край, който е по-тесен само на едната (а не на общото
    очертание), е от перспективата: по-високата част по средата (стената на Т-профил) е по-близо до телефона и
    изглежда по-дълга от основата, като щепсел. Истинският по-тесен край (флашка) е и на двете, а ако се е видял
    само на едната (сянка, пръсти), и в другия изглед (other: по-тесните краища отгоре за изгледа отпред и обратно;
    флашката е по-тясна и по-тънка в същия край, а стената на Т-профила изглежда по-дълга само отгоре)."""
    found: dict[int, list] = {}
    whole = {t["end"] for t in fit.end_tabs(v["outer"], v["U"], v["V"])}
    each = list(v.get("each", []))
    seen: dict[int, int] = {}
    for k, outline in enumerate([v["outer"]] + each):
        for t in fit.end_tabs(outline, v["U"], v["V"]):
            found.setdefault(t["end"], []).append(t)
            if k:
                seen[t["end"]] = seen.get(t["end"], 0) + 1
    out = []
    for end, ts in found.items():
        if len(each) >= 2 and end not in whole and seen.get(end, 0) < 2 and other is not None and end not in other:
            continue
        out.append({"end": end, **{k: float(np.mean([t[k] for t in ts])) for k in ("len", "lo", "hi")},
                    **{k: float(np.median([t.get(k, t["len"]) for t in ts])) for k in ("len_lo", "len_hi")}})
    return out


def view_pts(d: dict, cs: list, a: str, b: str, U: float, V: float, name: str, radius_dims: list) -> dict:
    """Ъглите (u, v, r) в мм -> изгледът на описанието: нива (стъпала) и размери за радиусите."""
    pts = []
    n = len(cs)
    cs = to_extremes(cs, U, V)
    for k, (u, w, r) in enumerate(cs):
        lu = D.level_for(d, a, clamp(u, U), step_name(a), step_what(a), view=name)
        lv = D.level_for(d, b, clamp(w, V), step_name(b), step_what(b), view=name)
        (pu, pw, _), (nu, nw, _) = cs[k - 1], cs[(k + 1) % n]
        outward = (u - pu) * (nw - w) - (w - pw) * (nu - u) > 0  # изпъкнал ъгъл (обратно на часовника)
        rid = radius_dim(d, radius_dims, r, name, outward) if r > 0 else None
        if pts and pts[-1][:2] == [lu, lv]:  # два ъгъла на едно място (под допуска): един
            continue
        pts.append([lu, lv, rid])
    if len(pts) >= 2 and pts[0][:2] == pts[-1][:2]:
        pts.pop()
    pts = tidy(pts)
    return {"pts": pts} if len(pts) >= 3 else {"pts": D.box(a, b)}


FINE_MERGE = 0.008  # нивата на точно очертание, по-близки от толкова (дял от най-големия размер), са едно
FINE_PLANE = 0.025  # и ниво до толкова от стена, която вече има размер (дъното на стъпало), е самата тя
ASK_LONG = 0.12  # стъпало, чиято стена е дълга поне толкова от страната, се мери; по-малките са по снимката
ASK_MOST = 10  # и най-много толкова на изглед (кои са главните мерки: rank.py)
FINE_TILT = 0.3  # наклон, при който краят на стената е още самата тя
FINE_RADIUS = 0.012  # радиус под толкова от размера е остър ъгъл


def fine_view(d: dict, cs: list, a: str, b: str, U: float, V: float, name: str, radius_dims: list,
              planes: list[tuple[str, float, str]] = ()) -> dict:
    """fine_levels, но нивата не бива да пресекат очертанието: тогава без вече известните стени, накрая и без нива."""
    if gear := toothed_view(d, [c[:2] for c in cs], a, b, U, V):
        return gear
    for near, most in ((planes, ASK_MOST), ((), ASK_MOST), ((), 0)):
        spec = fine_levels(d, cs, a, b, U, V, name, radius_dims, near, most)
        at = [(D.coord(d, p[0]), D.coord(d, p[1])) for p in spec["pts"]]
        if Polygon(at).is_valid:
            break
    if not spec.get("free"):  # нивата са закръглили страните: радиусите пак трябва да се събират на тях
        radii = [D.value(d, p[2]) if p[2] else 0.0 for p in spec["pts"]]
        for p, (_, _, r) in zip(spec["pts"], fit.fitting_arcs([(*q, r) for q, r in zip(at, radii)])):
            if p[2] and r < D.value(d, p[2]):
                d["dims"][p[2]]["v"] = d["dims"][p[2]]["est"] = math.floor(r * 100) / 100
    return spec


def fine_levels(d: dict, cs: list, a: str, b: str, U: float, V: float, name: str, radius_dims: list,
                planes: list[tuple[str, float, str]], most: int) -> dict:
    """Изгледът от точните ъгли (trace.tagged) с всички малки стъпала, устни и дъги. Мерят се само по-дългите стени, а
    останалите ъгли са по снимката (дял от общия размер, без въпрос). Еднаквите отстъпи от двата края са един размер.
    planes: (ос, координата, ниво) на стените, които вече имат размер."""
    size = max(U, V)
    big = max(D.total(d, x) for x in ("x", "y", "z"))
    tol = FINE_MERGE * big
    n = len(cs)
    walls: dict[str, list[list]] = {a: [], b: []}  # по оста: [координатата, дължината, кои ъгли са на нея]
    for k in range(n):
        j = (k + 1) % n
        for i, axis in ((0, a), (1, b)):
            if not cs[k][3] and cs[j][3] != "~" and abs(cs[k][i] - cs[j][i]) < 1e-6 < abs(cs[k][1 - i] - cs[j][1 - i]):
                walls[axis].append([cs[k][i], abs(cs[k][1 - i] - cs[j][1 - i]), {k, j}])
    lvl: dict[tuple[int, str], str] = {}  # (ъгъл, ос) -> ниво
    ways = []
    for axis, total, across in ((a, U, V), (b, V, U)):
        groups: list[list] = []
        for at, long, on in sorted(walls[axis], key=lambda w: w[0]):
            if groups and at - groups[-1][0] <= tol:
                g = groups[-1]
                g[0], g[1], g[2] = (g[0] * g[1] + at * long) / (g[1] + long), g[1] + long, g[2] | on
            else:
                groups.append([at, long, set(on)])
        for at, long, on in groups:
            near = [(abs(at - x), i) for ax, x, i in planes if ax == axis and abs(at - x) <= FINE_PLANE * big]
            side = min(at, total - at) <= 0.5 * tol
            got = (f"{axis}0" if at < total / 2 else D.end_level(axis)) if side else min(near)[1] if near else None
            if got is None:
                ways.append((long / across, axis, at, total, on))
            for k in on if got else ():
                lvl[k, axis] = got
    for k in range(n):  # почти хоризонталният край на стена с известна височина (от перспективата) е на нея
        j = (k + 1) % n
        for i, axis in ((0, a), (1, b)):
            along, across = abs(cs[k][1 - i] - cs[j][1 - i]), abs(cs[k][i] - cs[j][i])
            if cs[k][3] or cs[j][3] == "~" or not 0 < across <= FINE_TILT * along:
                continue
            for ax, x, lid in planes:
                if ax == axis and max(abs(cs[k][i] - x), abs(cs[j][i] - x)) <= FINE_PLANE * big:
                    lvl.setdefault((k, axis), lid)
                    lvl.setdefault((j, axis), lid)
    asked: dict[str, list] = {a: [], b: []}
    for share, axis, at, total, on in sorted(ways, key=lambda w: -w[0]):
        far, off = at > total / 2, min(at, total - at)
        twin = next((w for w in asked[axis] if w[1] != far and abs(w[0] - off) <= 1.5 * tol), None)
        if twin:  # същият отстъп от другия край: един размер
            got = f"{twin[2]}b"
            d["levels"][got] = {**d["levels"][twin[2]], "from": "end" if far else "start"}
            asked[axis].remove(twin)
        elif share >= ASK_LONG and sum(map(len, asked.values())) < most:
            got = D.level_for(d, axis, at, step_name(axis), step_what(axis), view=name, tol=0.5 * tol)
            if got in d["levels"]:
                asked[axis].append((off, far, got))
        else:
            got = D.frac_level(axis, at, total)
        for k in on:
            lvl[k, axis] = got
    pts: list[list] = []
    for k, (u, w, r, tag) in enumerate(cs):
        (pu, pw), (nu, nw) = cs[k - 1][:2], cs[(k + 1) % n][:2]
        outward = (u - pu) * (nw - w) - (w - pw) * (nu - u) > 0
        rid = radius_dim(d, radius_dims, r, name, outward) if r > FINE_RADIUS * size else None
        if rid and r < fit.SHARP * size:
            d["dims"][rid]["noask"] = True
        pts.append([lvl.get((k, a)) or D.frac_level(a, u, U), lvl.get((k, b)) or D.frac_level(b, w, V), rid, tag])
    pts = tidy(pts)
    if len(pts) < 3:
        return {"pts": D.box(a, b)}
    rows, tags = [p[:3] for p in pts], [p[3] for p in pts]
    if not any(tags):
        return {"pts": rows}
    return {"pts": rows, "free": True, "curve": True, "corners": [i for i, t in enumerate(tags) if t != "~"],
            "arcs": [i for i, t in enumerate(tags) if t == "arc"]}  # fmt: skip


EXTREME = 0.06  # най-крайните ъгли до толкова (от размера) от общия размер са на него


def to_extremes(cs: list, U: float, V: float) -> list:
    """Най-крайните ъгли по всяка ос са на общия размер (той е измерен с шублера): правата по ръба на снимката
    понякога е малко навътре (перспектива, издатина), и powerbank отпред получаваше стъпало от 0,49 мм под горната
    страна - въпрос за нещо, което го няма. Ъглите на същото ниво се местят с тях."""
    if not cs:
        return cs
    out = [list(c) for c in cs]
    for i, size in ((0, U), (1, V)):
        tol = D.MERGE_TOL * size
        lo, hi = min(c[i] for c in out), max(c[i] for c in out)
        if 0 < lo <= EXTREME * size:
            for c in out:
                if c[i] <= lo + tol:
                    c[i] = 0.0 if c[i] == lo else max(0.0, c[i] - lo)
        if size - EXTREME * size <= hi < size:
            for c in out:
                if c[i] >= hi - tol:
                    c[i] = size if c[i] == hi else min(size, c[i] + size - hi)
    return [tuple(c) for c in out]


def tidy(pts: list) -> list:
    """Маха ъглите, които не са ъгли: повторени точки и точки по средата на права по едно ниво (стъпало, по-малко
    от допуска, слято с ръба), докато не остане какво да се маха. Дъгите (четвъртият елемент, trace.tagged) остават."""
    tag = lambda p: p[3] if len(p) > 3 else ""  # noqa: E731
    changed = True
    while changed and len(pts) > 3:
        changed = False
        for k in range(len(pts)):
            p, c, n = pts[k - 1], pts[k], pts[(k + 1) % len(pts)]
            same = c[:2] == p[:2]
            straight = not tag(p) and not tag(c) and tag(n) != "~"
            on_line = straight and ((p[0] == c[0] == n[0]) or (p[1] == c[1] == n[1]))
            if same or (on_line and not c[2]):
                if same and tag(c) != "~" and len(p) > 3:  # оттук нататък е каквото е било след втората
                    p[3] = c[3]
                pts = pts[:k] + pts[k + 1 :]
                changed = True
                break
    return pts


def clamp(x: float, top: float) -> float:
    return min(max(x, 0.0), top)


def step_name(axis: str) -> str:
    return {"x": "Стъпало по дължината", "y": "Стъпало по ширината", "z": "Стъпало по височината",
            "r": "Диаметър"}[axis]  # fmt: skip


def step_what(axis: str) -> str:
    return {"x": "ръба на стъпалото", "y": "ръба на стъпалото", "z": "ръба на стъпалото", "r": ""}[axis]


def radius_dim(d: dict, known: list, r: float, view: str, outward: bool = True) -> str:
    """Размерът за заоблен ъгъл: близките радиуси в един изглед, заоблени в една посока, са един размер (едно
    мерене); в различните изгледи са различни ръбове (например ъглите отгоре и заоблените страни), а вътрешната и
    външната дъга на завой (кука) са различни радиуси, затова и различни размери."""
    for value, i, out in known:
        if (d["dims"][i]["show"].get("view") == view and out == outward
                and abs(value - r) <= RADIUS_GROUP * max(value, r)):  # fmt: skip
            return i
    i = D.add_dim(d, "r", r, "Радиус на заоблен ъгъл", "Радиус на заобления ъгъл",
                  "Сравнете с радиусомер или свредла; ако не можете да го измерите, оставете оценката.", "radius",
                  optional=True, show={"view": view, "radius": True})  # fmt: skip
    known.append((r, i, outward))
    return i


def toothed_view(d: dict, outer, a: str, b: str, U: float, V: float) -> dict | None:
    """Зъбно колело (repeat.teeth): само прави от ъгъл до ъгъл, които следват общите размери. Стъпалата между зъбите не
    се питат и не се наместват поотделно: така се местеха само няколко от тях."""
    pts, sharp = repeat.teeth(np.asarray(outer, float), U, V) or ([], False)
    if not sharp:
        return None
    rows = [[D.frac_level(a, u, U), D.frac_level(b, w, V), None] for u, w in pts]
    return {"pts": rows, "free": True, "curve": True, "corners": list(range(len(rows))), "arcs": [], "teeth": len(rows) // 4}


def free_view(d: dict, v: dict, a: str, b: str, view: str) -> dict:
    """Свободна форма (монета, кука, играчка): гладка крива през точки от снимката (fit.smooth_outline), прекъсната само
    в острите ѝ ъгли. Точките следват общите размери и не се питат."""
    pts, corners = fit.smooth_outline(v["outer"], v["U"], v["V"])
    rows = [[D.frac_level(a, u, v["U"]), D.frac_level(b, w, v["V"]), None] for u, w in pts]
    return {"pts": rows, "free": True, "curve": True, "corners": corners, "arcs": []}


FACE_OF = {("z", "+"): "top", ("z", "-"): "bottom", ("y", "-"): "front", ("y", "+"): "back", ("x", "-"): "left",
           ("x", "+"): "right"}  # fmt: skip


def add_notch(d: dict, c: dict, axis: str, view: str) -> None:
    """Канал по цялата дължина на оста `axis`, отворен към стена (fit.notches): правоъгълен изрез, който излиза
    извън детайла, с мерки за ширината и дълбочината му и за положението му."""
    a, b = D.plane_axes(axis)
    key, sign = c["open"]
    deep = a if key == "u" else b  # оста на дълбочината
    across = b if key == "u" else a
    face = FACE_OF[(deep, sign)]
    fid = D.new_feature_id(d, "rect")
    f = {"id": fid, "t": "rect", "axis": axis, "side": "+", "view": view, "face": face, "open": {key: sign}}
    width = (c["v1"] - c["v0"]) if key == "u" else (c["u1"] - c["u0"])
    depth = (c["u1"] - c["u0"]) if key == "u" else (c["v1"] - c["v0"])
    w = D.add_dim(d, "w", width, "Ширина на канала", f"Измерете ширината на канала в {D.face_name(d, face)}",
                  "С вътрешните челюсти на шублера.", show={"feature": fid, "along": across})  # fmt: skip
    t = D.add_dim(d, "h", depth, "Дълбочина на канала", f"Измерете дълбочината на канала от {D.face_name(d, face)}",
                  "С дълбокомера на шублера.", show={"feature": fid, "along": deep})  # fmt: skip
    f["w"], f["h"] = (t, w) if key == "u" else (w, t)
    f[key] = {"lvl": f"{deep}0", "anchor": "min"} if sign == "-" else {"lvl": D.end_level(deep), "anchor": "max"}
    other = "v" if key == "u" else "u"
    lo, hi = (c["v0"], c["v1"]) if other == "v" else (c["u0"], c["u1"])
    tot = D.total(d, across)
    mid = (lo + hi) / 2
    if abs(mid - tot / 2) <= D.CENTER_TOL * tot:
        f[other] = {"lvl": f"{across}c", "anchor": "center"}
    else:
        near_start = mid < tot / 2
        lvl = D.level_for(d, across, clamp(lo if near_start else hi, tot), "Положение на канала", "ръба на канала",
                          view=view, merge=False)  # fmt: skip
        f[other] = {"lvl": lvl, "anchor": "min" if near_start else "max"}
    d["features"].append(f)


BLIND_DEPTH = 1.5  # оценката за дълбочината на глух отвор: толкова пъти по-малкия му размер, до половината детайл


BOSS_NAMES = (("на отвора", "на издатината"), ("Отвор", "Издатина"), ("отвора", "издатината"),
              ("Дълбочина", "Височина"), ("дълбочината", "височината"), ("дълбокомера", "дълбокомера или челюстите"))


def add_boss(d: dict, found: dict, size: float) -> None:
    """Издатина на тънък детайл (камерата на телефон, service.bump): очертанието отгоре, на стената си, с
    височина. Като глух отвор (размерите и положението се питат), но стърчи навън: "outside" - извън измерената
    дебелина (тя е на тялото), иначе в нея (тялото е по-тънко около издатината)."""
    add_hole(d, np.asarray(found["pts"], float), "z", "top", size, blind=found["face"])
    f = d["features"][-1]
    f["boss"], f["outside"] = True, bool(found["outside"])
    dim = d["dims"][f["depth"]]
    dim["v"] = dim["est"] = round(float(found["height"]), 2)
    keys = [f[k] for k in ("d", "w", "h", "len", "r", "depth") if f.get(k)]
    keys += [d["levels"][p["lvl"]]["dim"] for p in (f["u"], f["v"]) if p["lvl"] in d["levels"]]
    for i in keys:
        for field in ("name", "ask", "hint"):
            for a, b in BOSS_NAMES:
                d["dims"][i][field] = d["dims"][i][field].replace(a, b)


DETAIL = {  # детайл по стената (app/cad/details.py): думата в размерите, оценката за дълбочината
    "port": ("порта", None), "panel": ("панела", 0.5), "button": ("бутона", 0.3), "dot": ("отворчето", 1.0),
}  # fmt: skip


def add_port(d: dict, pts: np.ndarray, axis: str, view: str, size: float, face: str, key: str, dirs: dict) -> None:
    """Стандартен порт (ports.identify): отворът и дълбочината по стандарта, с езичето вътре; размерите му не се
    питат (известни са), а положението му е от снимката (спрямо порта, чийто размер е известен) и също не се пита.
    dirs: посоките в мм на стената към езичето ("light") и към широката страна на micro-USB ("wide")."""
    spec = PT.PORTS[key]
    poly = Polygon(np.asarray(pts, float)).buffer(0)
    x0, y0, x1, y1 = poly.bounds
    turned = (y1 - y0) > (x1 - x0)  # дългата страна е по v
    w, h = (spec["h"], spec["w"]) if turned else (spec["w"], spec["h"])
    c = poly.centroid
    add_hole(d, pts, axis, view, size, blind=face, shape={"t": "rect", "u": c.x, "v": c.y, "w": w, "h": h})
    f = d["features"][-1]
    across = 0 if turned else 1
    toward = dirs.get("wide") if key == "micro_usb" and dirs.get("wide") is not None else dirs.get("light")
    flip = bool(toward is not None and float(toward[across]) < 0)
    depth = min(spec["depth"], max(1.0, D.total(d, axis) - 1.0))
    f.update({"kind": "port", "port": key, "turned": turned, "flip": flip, "seen": toward is not None,
              "seen_long": round(PT.sides(poly)[0], 3)})
    name = spec["name"]
    for k, val, title in (("w", w, "Ширина"), ("h", h, "Височина"), ("depth", depth, "Дълбочина")):
        dim = d["dims"][f[k]]
        dim.update({"v": round(val, 2), "est": round(val, 2), "src": "standard", "noask": True,
                    "name": f"{title} на {name} (по стандарта)"})  # fmt: skip
    for p in (f["u"], f["v"]):
        lvl = d["levels"].get(p["lvl"])
        if lvl:
            dim = d["dims"][lvl["dim"]]
            dim["noask"] = True
            dim["name"] = dim["name"].replace("отвора", name).replace("порта", name)


def same_port_sides(d: dict) -> None:
    """Еднаквите портове на една стена (двата USB-A на powerbank) са обърнати еднакво: езичето на порта, при който
    не се вижда, е от страната на тези, при които се вижда."""
    ports = [f for f in d["features"] if f.get("port")]
    for f in ports:
        if f.pop("seen", True):
            continue
        mates = [g["flip"] for g in ports if g is not f and g.get("seen", True) and g["port"] == f["port"]
                 and g.get("face") == f.get("face") and g["turned"] == f["turned"]]  # fmt: skip
        if mates:
            f["flip"] = max(set(mates), key=mates.count)
    for f in ports:
        f.pop("seen", None)


PORT_SCALE = 0.06  # портовете на снимката излизат с повече от толкова различни от стандарта: мярка е сгрешена


def port_check(d: dict) -> str | None:
    """Проверката на общите размери по портовете (размерът им е известен): по снимката, мащабирана с измерените
    общи размери, USB-A трябва да е около 12,9 мм. Маха временните "seen_long"."""
    found = [(f["port"], f.pop("seen_long")) for f in d["features"] if "seen_long" in f]
    k = PT.scale_check(found)
    if k is None or abs(k - 1) <= PORT_SCALE:
        return None
    names = ", ".join(sorted({PT.PORTS[key]["name"] for key, _ in found}))
    return (f"По {names} на снимките общите размери излизат с около {abs(k - 1) * 100:.0f}% "
            f"{'по-големи' if k > 1 else 'по-малки'}, отколкото са: проверете дължината, ширината и височината.")


def add_detail(d: dict, pts: np.ndarray, axis: str, view: str, size: float, face: str, kind: str,
               dirs: dict | None = None) -> None:
    """Детайл по стената, видян на снимката (екранът, порт, бутон, светодиод): глух елемент от стената с размерите
    и положението си и с дълбочина за мерене. Порт: дълбок колкото е дълъг (USB-A около 12 мм), до 45% от детайла;
    останалите - плитки (екранът е малко вдлъбнат, бутонът - с процеп). 0 за размер го маха."""
    if kind not in DETAIL:
        return
    key = PT.identify(pts) if kind == "port" else None
    if key:
        add_port(d, pts, axis, view, size, face, key, dirs or {})
        return
    add_hole(d, pts, axis, view, size, blind=face, shape=fit.shaped_hole(pts, size) or fit.detail_shape(pts))
    f = d["features"][-1]
    f["kind"] = kind
    word, depth = DETAIL[kind]
    if depth is None:
        long = max(d["dims"][f[k]]["v"] for k in ("d", "w", "h", "len") if f.get(k))
        depth = max(3.0, long)
    dim = d["dims"][f["depth"]]
    dim["v"] = dim["est"] = round(float(min(depth, 0.45 * D.total(d, axis))), 2)
    keys = [f[k] for k in ("d", "w", "h", "len", "r", "depth") if f.get(k)]
    keys += [d["levels"][p["lvl"]]["dim"] for p in (f["u"], f["v"]) if p["lvl"] in d["levels"]]
    for i in keys:
        for field in ("name", "ask", "hint"):
            d["dims"][i][field] = d["dims"][i][field].replace("отвора", word).replace("канала", word)


def add_hole(d: dict, pts: np.ndarray, axis: str, view: str, size: float, blind: str | None = None,
             shape: dict | None = None, tol: float | None = None) -> None:
    """Отвор (кръгъл, канал или правоъгълен) по оста `axis`: проходен, или глух от стената `blind` (с дълбочина за
    мерене; оценката е само приблизителна - отвътре отворът не се вижда). tol: ръб до толкова мм от края на детайла е
    самият край (без него: 3% от размера, а стената на кутия често е по-тънка)."""
    shape = shape or fit.hole_shape(pts, size, D.total(d, axis))
    a, b = D.plane_axes(axis)
    fid = D.new_feature_id(d, shape["t"])
    face = blind or {"z": "top", "y": "front", "x": "left"}[axis]
    f = {"id": fid, "t": shape["t"], "axis": axis, "side": D.FACES[face][1] if blind else "+", "view": view,
         "face": face}  # fmt: skip
    if blind:
        small = shape["d"] if shape["t"] == "hole" else min(shape.get("w", 0.0), shape.get("h") or shape["w"])
        f["depth"] = D.add_dim(d, "t", min(BLIND_DEPTH * small, D.total(d, axis) / 2), "Дълбочина на отвора",
                               f"Измерете дълбочината на отвора от {D.face_name(d, face)}", "С дълбокомера на шублера.",
                               show={"feature": fid})  # fmt: skip
    if shape["t"] == "hole":
        f["d"] = D.add_dim(d, "d", shape["d"], "Диаметър на отвора", "Измерете диаметъра на отвора",
                           "С горните (вътрешните) челюсти на шублера.", "diameter",
                           show={"feature": fid})  # fmt: skip
        sizes = (0.0, 0.0)
        what = "центъра на отвора"
    elif shape["t"] == "slot":
        f["len"] = D.add_dim(d, "s", shape["len"], "Дължина на канала", "Измерете канала по дължината му (с краищата)",
                             "С вътрешните челюсти.", show={"feature": fid})  # fmt: skip
        f["w"] = D.add_dim(d, "s", shape["w"], "Ширина на канала", "Измерете ширината на канала",
                           "С вътрешните челюсти.", show={"feature": fid})  # fmt: skip
        f["angle"] = shape["angle"]
        sizes = (shape["len"], shape["w"]) if shape["angle"] == 0 else (shape["w"], shape["len"])
        what = "ръба на канала"
    else:
        f["w"] = D.add_dim(d, "w", shape["w"], "Ширина на отвора", f"Измерете отвора по {D.axis_word(a)}",
                           "С вътрешните челюсти.", show={"feature": fid, "along": a})  # fmt: skip
        f["h"] = D.add_dim(d, "h", shape["h"], "Височина на отвора", f"Измерете отвора по {D.axis_word(b)}",
                           "С вътрешните челюсти.", show={"feature": fid, "along": b})  # fmt: skip
        if shape.get("shape"):  # по формата от снимката, вписана в ширината и височината
            f["shape"], f["corners"], f["arcs"] = shape["shape"], shape["corners"], shape.get("arcs") or []
        elif shape.get("r"):
            f["r"] = D.add_dim(d, "r", shape["r"], "Радиус в ъглите на отвора", "Радиус в ъглите на отвора",
                               "Ако не можете да го измерите, оставете оценката.", "radius", optional=True,
                               show={"feature": fid})  # fmt: skip
        sizes = (shape["w"], shape["h"])
        what = "ръба на отвора"
    for key, ax, c, s in (("u", a, shape["u"], sizes[0]), ("v", b, shape["v"], sizes[1])):
        tot = D.total(d, ax)
        if abs(c - tot / 2) <= D.CENTER_TOL * tot:
            f[key] = {"lvl": f"{ax}c", "anchor": "center"}
            continue
        if f["t"] == "hole":
            lvl = D.level_for(d, ax, c, "Положение на отвора", what, view=view, merge=False)
            f[key] = {"lvl": lvl, "anchor": "center"}
        else:  # ръбът по-близо до края на детайла се мери от него
            near_start = c < tot / 2
            edge = c - s / 2 if near_start else c + s / 2
            lvl = D.level_for(d, ax, clamp(edge, tot), "Положение на " + ("канала" if f["t"] == "slot" else "отвора"),
                              what, view=view, merge=False, tol=tol)  # fmt: skip
            f[key] = {"lvl": lvl, "anchor": "min" if near_start else "max"}
    d["features"].append(f)


def group_holes(d: dict) -> None:
    """Еднакви по диаметър отвори (до 4%) имат един размер: "4 отвора Ø"."""
    holes = [f for f in d["features"] if f["t"] == "hole"]
    groups: list[list[dict]] = []
    for f in holes:
        v = d["dims"][f["d"]]["v"]
        for g in groups:
            if abs(d["dims"][g[0]["d"]]["v"] - v) <= DIAM_GROUP * max(v, 1e-9):
                g.append(f)
                break
        else:
            groups.append([f])
    for g in groups:
        if len(g) < 2:
            continue
        keep = g[0]["d"]
        vals = [d["dims"][f["d"]]["v"] for f in g]
        d["dims"][keep]["v"] = d["dims"][keep]["est"] = round(float(np.mean(vals)), 2)
        d["dims"][keep]["name"] = f"Диаметър на отворите ({len(g)} бр.)"
        for f in g[1:]:
            f["d"] = keep


# --- Детайл от струг ------------------------------------------------------------------------------------------------


def turned(views: dict, L: float, W: float, H: float, upright: bool = False) -> dict:
    """Детайл от струг: профилът от изгледа отгоре (легнал) и отворите. upright: изправен цилиндър (cylinder.py) -
    оста е височината, от дъното (x0) до горния край (xL)."""
    d = D.new("turned", L, W, H)
    if upright:
        d["upright"] = True
        d["dims"]["L"] |= {"name": "Височина", "ask": "Измерете: височина",
                           "hint": "От дъното до горния край, по оста."}
    top = views["top"]
    cs = fit.corners(top["outer"], top["U"], top["V"])
    if cs is not None:  # по-тесен край (върхът на химикалка): късо стъпало, което разпознаването на прави пропуска
        cs = fit.apply_tabs(cs, each_tabs(top), top["U"], top["V"])
    prof = profile_corners(top["outer"], top["U"], top["V"], cs)
    if prof is None:  # профилът от снимката
        prof = [(x, r, 0.0) for x, r in fit.turned_profile(top["outer"], top["U"], top["V"])]
    Dm = D.value(d, "D")
    # Радиусите по групи: най-големият е D/2, другите са нови диаметри за измерване.
    radii: list[tuple[float, str]] = [(Dm / 2, "rD")]
    rounds: list[tuple[float, str, bool]] = []

    def r_level(r: float) -> str:
        for value, lvl in radii:
            if abs(value - r) <= 0.015 * Dm + 0.02 * max(value, r):
                return lvl
        k = len(radii) + 1
        dim = D.add_dim(d, "d", 2 * r, f"Диаметър {k}", "Измерете този диаметър",
                        "С външните челюсти на шублера.", "diameter", show={"view": "profile", "diameter": True})  # fmt: skip
        lid = f"L{dim}"
        d["levels"][lid] = {"axis": "r", "dim": dim, "from": "diameter"}
        d["dims"][dim]["show"]["level"] = lid
        radii.append((r, lid))
        return lid

    def round_dim(rad: float, at_r: float) -> str | None:
        if rad <= 0:
            return None
        if abs(rad - at_r) <= 0.07 * at_r:  # цял полукръг (заоблен край на капсула): точно половината диаметър
            rad = math.floor(at_r * 100) / 100
            for value, i, _ in rounds:
                if abs(value - rad) < 1e-6:
                    return i
            i = D.add_dim(d, "r", rad, "Радиус на заобления край", "Радиус на заобления край",
                          "Ако краят е полукръг, оставете оценката (половината диаметър).", "radius", optional=True,
                          show={"view": "profile", "radius": True})  # fmt: skip
            rounds.append((rad, i, True))
            return i
        return radius_dim(d, rounds, rad, "profile")

    upper = []
    for x, r, rad in prof:
        lx = D.level_for(d, "x", clamp(x, L), "Стъпало по височината" if upright else "Рамо по дължината",
                         "стъпалото" if upright else "рамото", view="profile")  # fmt: skip
        lr = r_level(r)
        rid = round_dim(rad, D.coord(d, lr))
        if upper and upper[-1][:2] == [lx, lr]:
            continue
        upper.append([lx, lr, rid])
    # Затворен профил: по оста от 0 до L, после горният ръб обратно.
    if not upper or upper[0][0] != "x0":
        upper.insert(0, ["x0", upper[0][1] if upper else "rD", None])
    if upper[-1][0] != "xL":
        upper.append(["xL", upper[-1][1], None])
    pts = [["x0", "r0", None], ["xL", "r0", None]] + [p for p in reversed(upper)]
    clean = []
    for p in pts:
        if not clean or clean[-1][:2] != p[:2]:
            clean.append(p)
    d["views"]["profile"] = {"pts": clean}
    if "end" in views:
        e = views["end"]
        cx, cy, _, _ = fit.circle_fit(e["outer"])
        for h in e["holes"]:
            c = fit.robust_circle(h)
            if c is None:
                continue
            hx, hy, hr = c
            if math.hypot(hx - cx, hy - cy) < 0.06 * Dm:
                fid = D.new_feature_id(d, "hole")
                dim = D.add_dim(d, "d", 2 * hr, "Диаметър на отвора по оста", "Измерете диаметъра на отвора по оста",
                                "С вътрешните челюсти.", "diameter", show={"feature": fid})  # fmt: skip
                d["features"].append({"id": fid, "t": "hole", "axis": "x", "side": "-", "face": "left",
                                      "view": "end", "d": dim, "u": {"lvl": "yc", "anchor": "center"},
                                      "v": {"lvl": "zc", "anchor": "center"}})  # fmt: skip
                d["notes"].append("Отворът по оста е взет като проходен. Ако не е, снимайте детайла и от двата края.")
    if "end" not in views:
        d["notes"].append("Няма снимка от края: приех, че сечението е кръгло. Ако не е, снимайте и края.")
    for k in ("top", "side"):
        if k not in views:
            continue
        for h in views[k]["holes"]:
            c = fit.robust_circle(h)
            if c is not None:
                hx, hy, hr = c
                fid = D.new_feature_id(d, "hole")
                dim = D.add_dim(d, "d", 2 * hr, "Диаметър на напречния отвор", "Измерете диаметъра на напречния отвор",
                                "С вътрешните челюсти.", "diameter", show={"feature": fid})  # fmt: skip
                lx = D.level_for(d, "x", hx, "Положение на напречния отвор", "центъра на отвора", view="profile",
                                 merge=False)  # fmt: skip
                d["features"].append({"id": fid, "t": "hole", "axis": "y", "side": "+", "face": "top", "view": k,
                                      "d": dim, "u": {"lvl": lx, "anchor": "center"},
                                      "v": {"lvl": "zc", "anchor": "center"}})  # fmt: skip
        if any(f["axis"] == "y" for f in d["features"]):
            break  # напречният отвор се вижда и в двата изгледа: веднъж
    group_holes(d)
    D.unused_cleanup(d)
    return d
