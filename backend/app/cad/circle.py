"""Отвори, подредени в кръг (фланец, главина, капак на двигател). Конструкторът ги чертае с една окръжност през
центровете им и равни ъгли между тях. Поотделно мястото на шест отвора са шест мерки, а подредбата им е толкова точна,
колкото е мерено; така е една мярка (както е и на чертежа им), а ъглите са точно равни."""

import math

import numpy as np

from . import design as D

VIEW = {"z": "top", "y": "side", "x": "end"}
LEAST = 3  # поне толкова отвора
OFF = (0.012, 0.5)  # всеки е до толкова от мястото си по кръга: дял от размера на стената и поне толкова мм
# Толкова различни разстояния до края трябва да отпаднат: четири отвора в ъглите на квадрат се мерят по-лесно от края му,
# а на кръгъл детайл няма прав край, от който да се мери.
SAVED, SAVED_ROUND = 3, 2
STRAIGHT = 15.0  # отворите са на кръгли ъгли (или симетрично на осите), когато от снимката са до толкова градуса от тях
STRAIGHT_NEAR = 1.0


def radius(d: dict, polar: dict) -> float:
    """Радиусът на окръжността: мери се през центъра, а при нечетен брой ("n") - между два съседни отвора."""
    v = D.value(d, polar["pcd"])
    return v / (2 * math.sin(math.pi / polar["n"])) if polar.get("n") else v / 2


def middle(d: dict, f: dict) -> tuple[float, float]:
    """Центърът на окръжността, по която е отворът."""
    p = D.feature_place(d, {k: v for k, v in f.items() if k != "polar"})
    return p["u"], p["v"]


def beside(d: dict, f: dict) -> tuple[float, float]:
    """Съседният отвор по кръга (при четен брой: срещуположният) - до него се мери."""
    (cu, cv), r = middle(d, f), radius(d, f["polar"])
    a = math.radians(float(f["polar"]["a"]) + (360 / f["polar"]["n"] if f["polar"].get("n") else 180))
    return cu + r * math.cos(a), cv + r * math.sin(a)


def fits(spots: np.ndarray, c: tuple[float, float], tol: float) -> tuple[float, float, float] | None:
    """(радиусът, ъгълът на първия отвор, най-голямото отместване), ако местата са на равни ъгли около c."""
    q = spots - c
    r = np.hypot(*q.T)
    n, mean = len(q), float(r.mean())
    if np.abs(r - mean).max() > tol or mean < 2 * tol:
        return None
    rel = np.sort(np.degrees(np.arctan2(q[:, 1], q[:, 0])) % 360) - 360 / n * np.arange(n)
    base = math.degrees(math.atan2(np.sin(np.radians(rel)).mean(), np.cos(np.radians(rel)).mean()))
    along = np.abs(np.radians((rel - base + 180) % 360 - 180)).max() * mean
    if along > tol:
        return None
    return mean, upright(base, 360 / n), max(float(np.abs(r - mean).max()), float(along))


def upright(base: float, step: float) -> float:
    """Ъгълът на първия отвор: ако някой от отворите е почти на ос (или осите минават по средата между два) - точно."""
    ways = [k * 90 + half for k in range(4) for half in (0, step / 2)]
    if abs(step / STRAIGHT - round(step / STRAIGHT)) < 1e-9:
        ways += [k * STRAIGHT for k in range(round(step / STRAIGHT))]
    off = min(((w - base + step / 2) % step - step / 2 for w in ways), key=abs)
    return (base + off if abs(off) <= STRAIGHT_NEAR else base) % step


def rows(spots: list[tuple], c: tuple[float, float], tol: float) -> list[list[int]]:
    """Местата по кръгове около c: [[кои са на еднакво разстояние от него]]."""
    far = sorted((math.dist(p, c), i) for i, p in enumerate(spots))
    out: list[list[int]] = []
    last = -math.inf
    for r, i in far:
        if r - last > tol:
            out.append([])
        out[-1].append(i)
        last = r
    return [g for g in out if len(g) >= LEAST]


def circles(d: dict) -> None:
    """Намира кръговете от еднакви отвори около друг кръгъл елемент или около средата на детайла."""
    if d["kind"] != "block":
        return
    for axis in "xyz":
        round_ = [f for f in d["features"] if f["t"] == "hole" and f["axis"] == axis and D.present(d, f)]
        places = {f["id"]: (p["u"], p["v"]) for f in round_ for p in [D.feature_place(d, f)]}
        free = [f for f in round_ if not (f.get("keep") or f.get("boss") or f.get("polar"))]
        a, b = D.plane_axes(axis)
        tol = max(OFF[0] * max(D.total(d, a), D.total(d, b)), OFF[1])
        same: dict[str, list[dict]] = {}
        for f in free:
            same.setdefault(f["d"], []).append(f)
        for fs in sorted(same.values(), key=len, reverse=True):
            ways = [(places[f["id"]], f["u"], f["v"]) for f in round_ if f not in fs and not f.get("polar")]
            ways.append(((D.total(d, a) / 2, D.total(d, b) / 2), *({"lvl": f"{ax}c", "anchor": "center"} for ax in (a, b))))
            while True:  # еднакви отвори може да има и на два кръга, един в друг
                spots, best = list(dict.fromkeys(places[f["id"]] for f in fs if not f.get("polar"))), None
                for c, u, v in ways:
                    for row in rows(spots, c, tol):
                        got = fits(np.array([spots[i] for i in row]), c, tol)
                        if got is not None and (best is None or (-len(row), got[2]) < best[0]):
                            best = ((-len(row), got[2]), [spots[i] for i in row], got, u, v)
                if best is None or not arrange(d, free, places, *best[1:], tol):
                    break
    D.unused_cleanup(d)


def arrange(d: dict, free: list[dict], places: dict, spots: list, got: tuple, u: dict, v: dict, tol: float) -> bool:
    """Отворите на местата spots (и зенкерите им, на същата ос) отиват на една окръжност с общ размер. False: мястото им се
    мери по-лесно, както е."""
    r, base, _ = got
    n, on = len(spots), {}
    for f in free:
        at = min(range(n), key=lambda i: math.dist(spots[i], places[f["id"]]))
        if not f.get("polar") and math.dist(spots[at], places[f["id"]]) < 0.5 * tol:
            on[f["id"]] = (f, at)
    lost = {i for f, _ in on.values() for i in place_dims(d, f)}
    lost -= {i for f in d["features"] if f["id"] not in on for i in D.feature_dims(d, f)}
    lost -= {d["levels"][x]["dim"] for s in d["views"].values() if s and not s.get("off") for p in s["pts"] for x in p[:2] if x in d["levels"]}
    axis_of = {spec["dim"]: spec["axis"] for spec in d["levels"].values()}
    far = {(axis_of[i], round(D.value(d, i) / tol)) for i in lost}
    first = next(iter(on.values()))[0]
    spec = d["views"].get(VIEW[first["axis"]]) or {}
    if len(far) < (SAVED_ROUND if spec.get("round") or spec.get("curve") else SAVED):
        return False
    first = first["id"]
    show = {"feature": first, "pcd": True}
    if n % 2:
        dim = D.add_dim(d, "p", 2 * r * math.sin(math.pi / n), f"Разстояние между съседните отвори ({n} бр. в кръг)",
                        "Измерете разстоянието между центровете на два съседни отвора",
                        "От левия ръб на единия отвор до левия ръб на съседния: толкова е и между центровете.", show=show)  # fmt: skip
    else:
        dim = D.add_dim(d, "p", 2 * r, f"Окръжност на отворите ({n} бр., през центровете)",
                        "Измерете разстоянието между центровете на два срещуположни отвора",
                        "От левия ръб на единия отвор до левия ръб на срещуположния: толкова е и между центровете.",
                        "diameter", show=show)  # fmt: skip
    cu, cv = (D.coord(d, p["lvl"]) for p in (u, v))
    for f, at in on.values():
        a = math.degrees(math.atan2(spots[at][1] - cv, spots[at][0] - cu))
        k = round((a - base) * n / 360)
        f["polar"] = {"pcd": dim, "a": round((base + 360 * k / n) % 360, 2)} | ({"n": n} if n % 2 else {})
        f["u"], f["v"] = dict(u), dict(v)
    return True


def place_dims(d: dict, f: dict) -> list[str]:
    return [d["levels"][p["lvl"]]["dim"] for p in (f["u"], f["v"]) if p["lvl"] in d["levels"]]
