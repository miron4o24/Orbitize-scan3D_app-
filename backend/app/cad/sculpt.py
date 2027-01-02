"""Извитата повърхност на детайл, който не е от прави изтегляния (ролетка, мишка, дръжка), направо от снимките.

Описанието (design.py) е от очертания, джобове и отвори: всяка стена е права по някоя ос. На ролетка с изпъкнал корпус,
щипка и бутон от това излизаше ъгловато блокче, макар че AI дълбочината (levels.py) вижда добре и корпуса, и щипката, и
дупките. Тук всички снимки се събират в едно тяло:

1. pixels, lift: всеки пиксел на детайла отива на мястото си в мм; дълбочината на мрежата е вярна до мащаб и отместване.
2. calibrate: мащабът, отместването и наклонът на всяка снимка са тези, при които най-високото по всеки ред е там, където
   го показва очертанието отстрани (то е от мярката), а точките от различните снимки съвпадат.
3. solve: снимките гласуват за всяко кубче колко е вътре или вън; гласът на тази, която гледа стената право, тежи повече.
   Каквото е извън очертанията, е празно. Повърхността е границата между двете.
4. chosen: остава се на описанието, освен ако то се разминава със снимките ясно повече от извитата повърхност: кутия,
   фланец и скоба са по-точни с прави стени.

Както релефът (relief.py), извитата повърхност влиза само в part.stl и в прегледа; STEP и part.py са по-простият детайл от
измерените очертания. Отделен процес: python -m app.cad.sculpt <заявка.json> с {"seen": файлът от save, "stl": построеното,
"out": път, "size": [L, W, H], "cuts": измерените отвори}. Отпечатва отчета като JSON."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage, optimize

from . import design as D
from . import levels as LV

GRID = 220  # кубчета по най-дългата страна
LOOSE = 1.3  # до толкова разминаване в пропорциите снимката още помага (levels.read)
FILE = "sculpt.npz"

BINS, SIGMA = 90, 0.015  # редове за сравнение с очертанието отстрани; грешката му (дял от височината)
SCALE = np.array([0.25, 0.12, 0.03, 0.03, 0.015, 0.015])  # очакваната поправка: маса, връх, наклони, отмествания
FREE = np.array([[-5, -4, -4, -4, -3, -3], [2.6, 4, 4, 4, 3, 3]], float)  # и най-многото в тези единици
POINTS, CROSS, ROUNDS, COARSE = 5000, 0.02, 3, 110  # съвпадането между снимките
DEEP = 1.0  # под най-ниското, проверено отстрани: наклонът на самата мрежа
WARP, WIDE = 0.06, 12.0  # плавното разминаване по редовете: до толкова от височината, изгладено на толкова реда
CREST, CRISP = 1.5, 3.0  # връх над очертанието се притиска със склона си (толкова пъти превишението)
OVER = 0.03  # още по-високото над очертанието не е от детайла (закопчалката на каишка)
STRAP = 0.03  # тежестта на снимка, от която е махната каишка: тя закрива стената
BLIND, LIP = 0.02, 0.03  # закритото от по-високо; до толкова (дял от размера) от ръба мрежата смесва детайла с масата
INSIDE = 2.0  # докъде навътре под повърхността важи гласът, че е пълно
SOFT, SMOOTH, LAST = 1.0, 1.5, 0.9  # изглаждане в кубчета: гласовете, очертанията, накрая
TIDY, FILL = 2.2, 3.0  # по-тънки люспи и по-тесни цепнатини от толкова кубчета са грешка
LIGHT = 0.0003  # олекотяване на мрежата: дял от размера

TILT = 15  # градуса
WORTH = 0.25  # извитото се пробва, ако построеното е наклонено различно от снимките на поне толкова от видяното
GAIN = 0.5  # и се взима, ако е поне два пъти по-близо до тях: иначе остава построеното от мерките


# --- Какво се пази от снимките -------------------------------------------------------------------------------------------


def save(path: Path, maps: dict, views: dict, size: tuple) -> None:
    """Картите и очертанията за отделния процес, който строи повърхността."""
    meta, data = {"size": [float(x) for x in size], "maps": {}, "views": []}, {}
    for name, m in maps.items():
        cam = {k: float(m["cam"][k]) for k in ("fpx", "zc", "a0", "b0", "su", "sv", "table", "high")}
        meta["maps"][name] = {"axis": m["axis"], "sign": int(m["sign"]), "crop": [int(x) for x in m["crop"]], "cam": cam,
                              "T": float(m["T"]), "U": float(m["U"]), "V": float(m["V"]), "size": list(m["shot"]["size"]),
                              "strap": bool(m["shot"].get("strap"))}  # fmt: skip
        data |= {f"{name}_disp": np.asarray(m["disp"], np.float32), f"{name}_outer": np.asarray(m["shot"]["outer"], float),
                 f"{name}_eu": np.asarray(m["eu"], float), f"{name}_ev": np.asarray(m["ev"], float)}  # fmt: skip
    for name in LV.AXIS:
        if name in views:
            meta["views"].append(name)
            data[f"view_{name}"] = np.asarray(views[name]["outer"], float)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, meta=np.array(json.dumps(meta)), **data)


def load(path: Path) -> dict:
    z = np.load(path)
    meta = json.loads(str(z["meta"]))
    maps = {n: m | {"disp": z[f"{n}_disp"], "outer": z[f"{n}_outer"], "eu": z[f"{n}_eu"], "ev": z[f"{n}_ev"]}
            for n, m in meta["maps"].items()}  # fmt: skip
    return {"size": tuple(meta["size"]), "maps": maps, "views": {n: z[f"view_{n}"] for n in meta["views"]}}


def packed(maps: dict, views: dict, size: tuple) -> dict:
    """Същото като load(save(...)), без файл."""
    return {"size": tuple(size), "views": {n: np.asarray(views[n]["outer"], float) for n in LV.AXIS if n in views},
            "maps": {n: m | {"outer": np.asarray(m["shot"]["outer"], float), "size": m["shot"]["size"],
                             "strap": bool(m["shot"].get("strap"))} for n, m in maps.items()}}  # fmt: skip


# --- Една снимка ------------------------------------------------------------------------------------------------------------


def pixels(m: dict) -> tuple:
    """Лъчите през пикселите на детайла (по u и по v) и колко близо е всеки: 0 е масата, 1 най-близкото."""
    cam, crop, d = m["cam"], m["crop"], m["disp"]
    ny, nx = d.shape
    kx, ky = (crop[2] - crop[0]) / nx, (crop[3] - crop[1]) / ny
    inside = LV.drawn(d.shape, [(m["outer"] - crop[:2]) / [kx, ky]])
    core = ndimage.distance_transform_edt(inside) > max(2, round(0.006 * max(d.shape)))
    if not core.any():
        raise ValueError("empty photo")
    iy, ix = ndimage.distance_transform_edt(~core, return_distances=False, return_indices=True)  # ръбът е размазан
    d = d[iy, ix]
    ys, xs = np.nonzero(inside)
    w, h = m["size"]
    q = np.c_[crop[0] + (xs + 0.5) * kx - w / 2, h / 2 - crop[1] - (ys + 0.5) * ky] / cam["fpx"]
    return q @ m["eu"], q @ m["ev"], (d[ys, xs] - cam["table"]) / (cam["high"] - cam["table"]), core[ys, xs]


def lift(m: dict, ray: tuple, p: np.ndarray, low: float | None = None) -> tuple:
    """(u, v, височина над далечната стена) на лъчите с поправката p (виж SCALE, дялове от размерите)."""
    cam, T, U, V = m["cam"], m["T"], m["U"], m["V"]
    a, b, s = ray[:3]
    far, near = 1 / (cam["zc"] - p[0] * T), 1 / (cam["zc"] - (1 + p[1]) * T)

    def at(s, far):
        return cam["zc"] - 1 / np.maximum(far + (near - far) * s, 1e-6)

    h = at(s, far)
    if low is not None and p[0] > 0:
        h = np.where(s < low, at(low, far) - DEEP * (at(low, 1 / cam["zc"]) - at(s, 1 / cam["zc"])), h)
    r = cam["zc"] - h
    u, v = (a * r - cam["a0"]) * cam["su"], (b * r - cam["b0"]) * cam["sv"]
    return u + p[4] * U, v + p[5] * V, h + p[2] * T * (2 * u / U - 1) + p[3] * T * (2 * v / V - 1)


def envelopes(m: dict, views: dict, n: int = BINS) -> dict:
    """{0 или 1 (по u, по v): докъде стига детайлът на всеки от n реда според очертанието отстрани}."""
    return {ax: LV.envelope(views[view], along, m["sign"], m["U"] if ax == 0 else m["V"], m["T"], n)
            for ax, (view, along) in enumerate(LV.OTHER[m["axis"]]) if view in views}  # fmt: skip


def tops(x: np.ndarray, h: np.ndarray, skip: float, least: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(редът на всяка точка, най-високото във всеки ред без дела skip от точките, коя точка е то); NaN: малко точки."""
    i = np.clip((x * BINS).astype(int), 0, BINS - 1)
    order, count = np.lexsort((h, i)), np.bincount(i, minlength=BINS)
    at = order[np.clip(np.cumsum(count) - 1 - (count * skip).astype(int), 0, len(order) - 1)]
    return i, np.where(count > least, h[at], np.nan), at


def calibrate(m: dict, views: dict, ray: tuple, start=None, near=None) -> tuple:
    """(поправката p, разминаването с очертанията отстрани (дял от височината), най-ниското проверено s)."""
    T, env = m["T"], envelopes(m, views)
    if not env:
        return np.zeros(6), np.zeros(1), None
    keep = np.flatnonzero(ray[3])
    keep = np.random.default_rng(0).choice(keep, min(len(keep), 25000), replace=False)
    few = [q[keep] for q in ray[:3]]

    def off(p):
        got, out, sure = lift(m, few, p), [], []
        for ax, e in env.items():
            _, top, at = tops(got[ax] / (m["U"], m["V"])[ax], got[2], 0.01, 15)
            r = (top - e) / T
            r[[0, 1, -2, -1]] = np.nan
            sure.append(few[2][at][np.isfinite(r) & (np.abs(r) < 0.04)])
            out.append(np.nan_to_num(r))
        return got, np.concatenate(out), np.concatenate(sure)

    def cost(x):
        got, r, _ = off((x - 1) * SCALE)
        more = [] if near is None else near(*(q[:POINTS] for q in got)) / (CROSS * np.sqrt(POINTS))
        return np.r_[r / SIGMA / np.sqrt(BINS), more, x - 1]

    x0 = np.ones(6) if start is None else 1 + np.asarray(start) / SCALE
    x0 = np.clip(x0, 1 + FREE[0] + 1e-6, 1 + FREE[1] - 1e-6)
    p = (optimize.least_squares(cost, x0, bounds=1 + FREE, loss="soft_l1", f_scale=0.15, diff_step=0.1, max_nfev=25).x - 1) * SCALE
    _, r, sure = off(p)
    return p, r, float(np.percentile(sure, 4)) if len(sure) > 10 else None


def level(m: dict, views: dict, got: tuple) -> tuple:
    """Точките без плавното разминаване с очертанията отстрани, а върховете над тях - притиснати заедно със склона си: така
    изпъкналото остава извито, а не отрязано."""
    u, v, h = got
    env, place = envelopes(m, views), (u / m["U"], v / m["V"])
    most = OVER * max(m["T"], m["U"], m["V"])
    for _ in range(3):
        fix = []
        for ax, e in env.items():
            _, top, _ = tops(place[ax], h, 0.004, 30)
            r = e - top
            ok = np.isfinite(r) & (np.abs(np.nan_to_num(r)) < WARP * m["T"])
            ok[[0, 1, -2, -1]] = False
            sums = ndimage.gaussian_filter1d(np.where(ok, r, 0), WIDE), ndimage.gaussian_filter1d(ok.astype(float), WIDE)
            fix.append(np.interp(place[ax] * BINS - 0.5, np.arange(BINS), sums[0] / np.maximum(sums[1], 0.15)))
        if fix:
            h = h + np.mean(fix, 0)
    for _ in range(2):
        for ax, e in env.items():
            _, top, _ = tops(place[ax], h, 0.002, 30)
            rise = np.nan_to_num(np.clip(top - e, 0, most))
            rise, top = (np.interp(place[ax] * BINS - 0.5, np.arange(BINS), ndimage.gaussian_filter1d(q, CRISP))
                         for q in (rise, np.nan_to_num(top)))  # fmt: skip
            h = h - rise * np.exp(-np.maximum(top - h, 0) / np.maximum(CREST * rise, 1e-6))
    return u, v, h


def under(m: dict, views: dict, got: tuple) -> np.ndarray:
    """Точките, които не са далеч над видяното отстрани."""
    ok, n = np.ones(len(got[2]), bool), 200
    for ax, e in envelopes(m, views, n).items():
        e = ndimage.maximum_filter1d(np.nan_to_num(e, nan=m["T"]), 7)
        i = np.clip((got[ax] / (m["U"], m["V"])[ax] * n).astype(int), 0, n - 1)
        ok &= got[2] <= e[i] + OVER * max(m["T"], m["U"], m["V"])
    return ok


def raster(m: dict, got: tuple, step: float) -> tuple:
    """(височините по мрежа, къде има детайл, къде наистина се вижда)."""
    nu, nv = (max(4, round(m[q] / step)) for q in "UV")
    iu, iv = np.floor(got[0] / m["U"] * nu).astype(int), np.floor(got[1] / m["V"] * nv).astype(int)
    ok = np.flatnonzero((iu >= 0) & (iv >= 0) & (iu < nu) & (iv < nv))
    ok = ok[np.argsort(got[2][ok], kind="stable")]  # по-високото накрая: то закрива по-ниското
    Z = np.full((nu, nv), np.nan, np.float32)
    Z[iu[ok], iv[ok]] = got[2][ok]
    seen = ndimage.binary_closing(np.pad(~np.isnan(Z), 3))[3:-3, 3:-3]
    return *LV.filled(Z, m["T"]), seen


# --- Снимките заедно ----------------------------------------------------------------------------------------------------------


def coarse(m: dict, got: tuple) -> tuple:
    Z, M, _ = raster(m, got, max(m["U"], m["V"]) / COARSE)
    Z = np.where(M, Z, 0)
    return ndimage.minimum_filter(Z, 3), ndimage.maximum_filter(Z, 3), ndimage.binary_erosion(M, iterations=2)


def agree(m: dict, others: list, size: dict):
    """Колко точките на тази снимка са извън видяното на останалите (дял от размера); закритите там не се броят."""
    most = max(size.values())

    def near(u, v, h):
        i, j = D.plane_axes(m["axis"])
        p = {i: u, j: v, m["axis"]: h if m["sign"] > 0 else size[m["axis"]] - h}
        out = np.zeros(len(u))
        for o, (lo, hi, M) in others:
            i, j = D.plane_axes(o["axis"])
            iu, iv = (np.clip((p[a] / o[q] * n).astype(int), 0, n - 1) for a, q, n in zip((i, j), "UV", lo.shape))
            t = p[o["axis"]] if o["sign"] > 0 else size[o["axis"]] - p[o["axis"]]
            low, high = lo[iu, iv], hi[iu, iv]
            r = np.where(t > high, high - t, np.where((t < low) & (low - t < 0.03 * most), low - t, 0)) / most
            out += np.where(M[iu, iv], np.clip(r, -0.06, 0.06), 0) ** 2
        return np.sqrt(out)

    return near


def surfaces(st: dict, rounds: int = ROUNDS) -> dict:
    """{снимка: {"got" (точките ѝ в мм), "ok", "sure" (тежестта ѝ), "core"}} след общото напасване."""
    maps, views, size = st["maps"], st["views"], dict(zip("xyz", st["size"]))
    rays = {k: pixels(m) for k, m in maps.items()}
    fits = {k: calibrate(m, views, rays[k]) for k, m in maps.items()}
    for _ in range(rounds):
        grids = {k: coarse(m, lift(m, rays[k], fits[k][0], fits[k][2])) for k, m in maps.items()}
        fits = {k: calibrate(m, views, rays[k], fits[k][0], agree(m, [(maps[o], grids[o]) for o in maps if maps[o]["axis"] != m["axis"]], size))
                for k, m in maps.items()}  # fmt: skip
    out = {}
    for k, m in maps.items():
        p, off, low = fits[k]
        got = level(m, views, lift(m, rays[k], p, low))
        off = np.abs(off)
        sure = 1 / (1 + (np.median(off) / 0.012) ** 2 + (np.percentile(off, 80) / 0.06) ** 2)
        out[k] = {"got": got, "ok": under(m, views, got), "core": rays[k][3], "sure": sure * (STRAP if m["strap"] else 1.0)}
    return out


def apart(maps: dict, views: dict, size: tuple) -> float:
    """Колко (% от размера) се разминават повърхностите, които снимките виждат, след като всяка е напасната: обърната
    наопаки снимка слага издатините си там, където другите виждат празно."""
    st = packed(maps, views, size)
    maps, seen, size, out = st["maps"], surfaces(st, 1), dict(zip("xyz", st["size"])), []
    grids = {k: coarse(m, seen[k]["got"]) for k, m in maps.items()}
    for k, m in maps.items():
        if m["strap"]:
            continue
        near = agree(m, [(maps[o], grids[o]) for o in maps if maps[o]["axis"] != m["axis"]], size)
        out.append(np.minimum(near(*(x[seen[k]["core"]][::29] for x in seen[k]["got"])), 0.06).mean())
    return 100 * float(np.mean(out)) if out else 0.0


def tidy(f: np.ndarray, h: float) -> np.ndarray:
    """Без трохите и тънките люспи (TIDY) и без тесните цепнатини между две стени (FILL)."""
    edt, pad = ndimage.distance_transform_edt, 8
    f = np.pad(f, pad, constant_values=f.min())
    full = f > 0
    core = edt(edt(edt(~full) <= FILL) > FILL) > TIDY
    parts, n = ndimage.label(core)
    if n:
        core = parts == 1 + int(np.argmax(np.bincount(parts.ravel())[1:]))
    keep = ndimage.binary_fill_holes(edt(~core) <= TIDY + 0.5)
    real = lambda q: edt(~(edt(q) > 1.0)) <= 1.0  # noqa: E731 - не и слой от едно кубче: прави стъпала по гладкото
    more, less = real(keep & ~full), real(full & ~keep) | (full & (edt(~keep) > 1.5))
    f = np.where(more, np.maximum(f, 0.3 * h), np.where(less, -0.3 * h, f))
    return ndimage.gaussian_filter(f, LAST)[pad:-pad, pad:-pad, pad:-pad]


def flat_distance(polys: list, n: tuple, h: float, pad: int) -> np.ndarray:
    """Разстоянието (мм) до ръба на многоъгълниците по мрежата на изгледа; вътре е положително."""
    k = 3
    mask = LV.drawn((n[1] * k, n[0] * k), [(np.asarray(q, float) / h + pad) * k for q in polys]).T
    edt = ndimage.distance_transform_edt
    return ((edt(mask) - edt(~mask)) * h / k).reshape(n[0], k, n[1], k).mean((1, 3))


def solve(st: dict, seen: dict, cuts: list = ()) -> tuple[np.ndarray, float, int]:
    """(поле: над 0 е вътре в детайла, кубчето в мм, полето около него). cuts: измерените отвори и джобове - {"axis", "side",
    "depth" (None: проходен; от стената около него, а с "thick" от най-високото), "pts"}: те са от шублера, а не от снимките."""
    size = dict(zip("xyz", st["size"]))
    h, pad = max(size.values()) / GRID, 3
    n = {a: round(size[a] / h) + 2 * pad for a in "xyz"}
    c = {a: (np.arange(n[a]) - pad + 0.5) * h for a in "xyz"}
    near = max(3 * h, 0.03 * min(size.values()))
    den = np.full([n[a] for a in "xyz"], 1e-3, np.float32)
    num = den * near
    for name, q in seen.items():
        m, i = st["maps"][name], "xyz".index(st["maps"][name]["axis"])
        Z, M, clear = raster(m, [x[q["ok"]] for x in q["got"]], h)
        iu, iv = ndimage.distance_transform_edt(~ndimage.binary_erosion(M), return_distances=False, return_indices=True)
        Z = Z[iu, iv]
        nu, nv = Z.shape
        steep = np.hypot(*np.gradient(ndimage.gaussian_filter(Z, 1.0), m["U"] / nu, m["V"] / nv))
        cos = 1 / np.sqrt(1 + steep**2)
        w = (cos**4 + 1e-3) * np.where(clear & M, 1, BLIND) * q["sure"]
        w = w * np.clip(ndimage.distance_transform_edt(M) * h / (LIP * max(m["U"], m["V"])), 0.05, 1)
        a, b = D.plane_axes(m["axis"])
        at = np.meshgrid(c[a] / m["U"] * nu - 0.5, c[b] / m["V"] * nv - 0.5, indexing="ij")
        Z, cos, w = (ndimage.map_coordinates(x.astype(np.float32), at, order=1, mode="nearest") for x in (Z, cos, w))
        t = c[m["axis"]] if m["sign"] > 0 else size[m["axis"]] - c[m["axis"]]
        d = ((Z[..., None] - t) * cos[..., None]).astype(np.float32)
        votes = (w[..., None] * np.exp(-np.maximum(d - near, 0) / (INSIDE * near))).astype(np.float32)
        num += np.moveaxis(votes * np.clip(d, -near, near), 2, i)
        den += np.moveaxis(votes, 2, i)
    f = ndimage.gaussian_filter(num, SOFT) / ndimage.gaussian_filter(den, SOFT)
    for view, outer in st["views"].items():
        a, b = D.plane_axes(LV.AXIS[view])
        edge = ndimage.gaussian_filter(flat_distance([outer], (n[a], n[b]), h, pad), SMOOTH)
        f = np.minimum(f, np.expand_dims(edge, "xyz".index(LV.AXIS[view])))
    for i, a in enumerate("xyz"):
        f = np.minimum(f, np.minimum(c[a], size[a] - c[a]).reshape([-1 if j == i else 1 for j in range(3)]))
    f = tidy(np.clip(f, -near, near), h)
    for cut in cuts:
        a, b = D.plane_axes(cut["axis"])
        hole = flat_distance([cut["pts"]], (n[a], n[b]), h, pad)[..., None]
        if cut["depth"] is not None:
            i, t = "xyz".index(cut["axis"]), c[cut["axis"]]
            t = size[cut["axis"]] - t if cut["side"] == "+" else t
            rim = (hole[..., 0] < 0) & (hole[..., 0] > -4 * h)
            solid = np.moveaxis(f, i, 2)[rim][:, np.argsort(t)] > 0  # дълбочината е измерена от самата стена около отвора
            solid = solid[solid.any(1)]
            start = 0.0 if cut.get("thick") or not len(solid) else float(np.median(np.sort(t)[np.argmax(solid, 1)]))
            hole = np.minimum(hole, start + cut["depth"] - t)
        f = np.minimum(f, -np.moveaxis(np.broadcast_to(hole, (n[a], n[b], n[cut["axis"]])), 2, "xyz".index(cut["axis"])))
    return f, h, pad


def mesh(f: np.ndarray, h: float, pad: int):
    """Затворено тяло (trimesh, мм) на границата на полето; None, ако не излиза."""
    import manifold3d as mf
    import trimesh
    from skimage import measure

    from .relief import closed_after_save, to_manifold

    v, t, _, _ = measure.marching_cubes(np.pad(f, 1, constant_values=-1.0), 0.0)
    whole = trimesh.Trimesh((v - 1 - pad + 0.5) * h, t[:, ::-1])
    parts = whole.split(only_watertight=True)
    if not len(parts):
        return None
    best = max(parts, key=lambda q: abs(q.volume))
    if best.volume < 0:
        best.invert()
    body = to_manifold(best.vertices, best.faces)
    if body.status() != mf.Error.NoError:
        return best if closed_after_save(best) else None
    for tol in (LIGHT, LIGHT / 4, 0.0):
        got = (body.simplify(tol * h * GRID) if tol else body).to_mesh()
        out = trimesh.Trimesh(np.asarray(got.vert_properties)[:, :3], np.asarray(got.tri_verts), process=False)
        if len(out.faces) and closed_after_save(out):
            return out
    return None


def measured(d: dict) -> list[dict]:
    """Отворите и джобовете, чийто размер човекът е измерил: те се режат и в извитата повърхност."""
    from . import render as R

    out = []
    for view, axis in LV.AXIS.items():
        for f, pts in R.features_in(d, view):
            known = lambda k: bool(f.get(k)) and d["dims"][f[k]]["src"] in D.KNOWN  # noqa: B023, E731
            if f.get("up") or len(pts) < 3 or not known("depth" if f.get("depth") else "d" if f.get("d") else "w"):
                continue
            deep = None if not f.get("depth") else D.value(d, f["depth"])
            if f.get("thick"):
                deep = D.total(d, axis) - deep
            out.append({"axis": axis, "side": f.get("side", "+"), "depth": deep, "thick": bool(f.get("thick")),
                        "pts": np.asarray(pts, float).tolist()})  # fmt: skip
    return out


# --- Кое от двете ---------------------------------------------------------------------------------------------------------------


def slopes(Z: np.ndarray, step: float) -> np.ndarray:
    """Посоката на стената (единична нормала) във всяка клетка на височините."""
    a, b = np.gradient(ndimage.gaussian_filter(Z, 1.5), step)
    return np.stack([-a, -b, np.ones_like(Z)], -1) / np.sqrt(1 + a**2 + b**2)[..., None]


def leaning(st: dict, seen: dict, parts: list) -> list[float]:
    """За всяко тяло: на каква част от видяното стената му е наклонена различно (над TILT градуса) от снимката. Наклонът, а
    не височината: мрежата греши плавно с няколко процента, но изпъкнало от плоско различава сигурно."""
    import trimesh

    size, step, bad = dict(zip("xyz", st["size"])), max(st["size"]) / 130, [[] for _ in parts]
    points = []
    for part in parts:
        n = int(min(3e6, max(2e5, 14 * part.area / step**2)))
        points.append(trimesh.sample.sample_surface(part, n, seed=0)[0] - part.bounds[0])
    for name, q in seen.items():
        m = st["maps"][name]
        if m["strap"]:
            continue
        Z, M, clear = raster(m, [x[q["ok"]] for x in q["got"]], step)
        ok, real = ndimage.binary_erosion(M & clear, iterations=3), slopes(Z, step)
        a, b, k = (*("xyz".index(x) for x in D.plane_axes(m["axis"])), "xyz".index(m["axis"]))
        for out, P in zip(bad, points):
            top = raster(m, (P[:, a], P[:, b], P[:, k] if m["sign"] > 0 else size[m["axis"]] - P[:, k]), step)[0]
            out.append((slopes(top, step) * real).sum(-1)[ok] < np.cos(np.radians(TILT)))
    return [float(np.mean(np.concatenate(x))) if x else 0.0 for x in bad]


def chosen(plain: float, curved: float) -> bool:
    return plain >= WORTH and curved < GAIN * plain


def run(req: dict) -> dict:
    """Извитата повърхност в req["out"], ако обяснява снимките ясно по-добре от построеното."""
    import trimesh

    st, size = load(Path(req["seen"])), np.asarray(req["size"], float)
    if len(st["maps"]) < 4 or len(st["views"]) < 3:
        return {"used": False, "why": "few photos"}
    part = trimesh.load(req["stl"], force="mesh")
    now = part.copy()
    now.vertices = (now.vertices - now.bounds[0]) * np.asarray(st["size"]) / size  # размерите може да са сменени после
    seen = surfaces(st)
    plain = leaning(st, seen, [now])[0]
    if plain < WORTH:
        return {"used": False, "plain": round(plain, 4)}
    k = np.asarray(st["size"]) / size
    cuts = []
    for c in req.get("cuts", []):
        i, j = ("xyz".index(a) for a in D.plane_axes(c["axis"]))
        deep = None if c["depth"] is None else c["depth"] * k["xyz".index(c["axis"])]
        cuts.append(c | {"pts": np.asarray(c["pts"], float) * k[[i, j]], "depth": deep})
    out = mesh(*solve(st, seen, cuts))
    if out is None:
        return {"used": False, "plain": round(plain, 4), "why": "not closed"}
    curved = leaning(st, seen, [out])[0]
    used = chosen(plain, curved)
    if used:
        out.vertices = out.vertices - out.bounds[0]
        out.apply_scale(size / out.extents)  # общите размери са от мярката
        out.export(req["out"])
    return {"used": used, "plain": round(plain, 4), "curved": round(curved, 4), "triangles": int(len(out.faces)),
            "volume_mm3": round(float(out.volume), 1)}


SCULPT_GB = 3.0

if __name__ == "__main__":
    from .. import guard

    guard.limit(SCULPT_GB)
    print(json.dumps(run(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))), ensure_ascii=False))
