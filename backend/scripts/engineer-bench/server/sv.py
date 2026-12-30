"""sv.py <part> <modes joined by .>: base, O (exact outlines), D (exact depth), OD (both), through today's code unchanged.
Exact = rendered from the true model with the camera of each photo. Then every wrong cell of the base result gets one cause."""
import json, math, os, shutil, sys, time, traceback
from pathlib import Path
import numpy as np
from app import guard
guard.limit(float(os.environ.get("BENCH_GB", 5)), 580)
import trimesh
from scipy import ndimage, optimize
from skimage import measure
from app.cad import service as S, levels as LV, build as B, design as D, photos as P
part, modes = sys.argv[1], sys.argv[2].split(".")
dev = Path(__file__).resolve().parent.parent; src = dev / "set4" / part; res = dev / "out" / "sv"; res.mkdir(parents=True, exist_ok=True)
truth = trimesh.load(src / "truth.stl", force="mesh"); ext = truth.extents; L, W, H = map(float, ext)
raw = json.loads((src / "cad/shots.json").read_text(encoding="utf-8"))
PTS, FI = trimesh.sample.sample_surface(truth, int(7e6), seed=0); PTS = PTS - truth.bounds[0]; NRM = truth.face_normals
CORN = np.asarray(truth.convex_hull.vertices) - truth.bounds[0]
def camera(name, shot):
    """The photo's camera: rotation known from the benchmark, position fitted to the edges of the read outline."""
    w, h = shot["size"]; f = shot["f35"] * math.hypot(w, h) / 43.27; Q = np.diag([1.0, -1, -1]) @ P.MOVE[name]
    X = CORN @ Q.T; o = np.asarray(shot["outer"], float); box = np.r_[o.min(0), o.max(0)]
    def off(t):
        c = X + t; p = f * c[:, :2] / c[:, 2:] + [w / 2, h / 2]; return np.r_[p.min(0), p.max(0)] - box
    size = np.ptp(X[:, :2], axis=0).max(); z0 = f * size / max(np.ptp(o, axis=0)) - X[:, 2].min()
    mid = (np.r_[box[0] + box[2], box[1] + box[3]] / 2 - [w / 2, h / 2]) * z0 / f - (X[:, :2].min(0) + X[:, :2].max(0)) / 2
    g = optimize.least_squares(off, np.r_[mid, z0], x_scale=[1, 1, 10]); k = 3; n = (h // k + 1, w // k + 1); some = PTS[::25] @ Q.T
    from PIL import Image, ImageDraw
    im = Image.new("L", n[::-1], 0); ImageDraw.Draw(im).polygon([tuple(q / k) for q in o], fill=1); want = np.asarray(im, bool)
    def miss(t):
        c = some + t; q = (f * c[:, :2] / c[:, 2:] + [w / 2, h / 2]) / k; a = np.zeros(n, bool); a[np.clip(q[:, 1].astype(int), 0, n[0] - 1), np.clip(q[:, 0].astype(int), 0, n[1] - 1)] = True
        a = ndimage.binary_closing(a, iterations=2); return 1 - (a & want).sum() / max(1, (a | want).sum())
    u = f / z0  # pixels per mm
    b = optimize.minimize(miss, g.x, method="Nelder-Mead", options={"initial_simplex": g.x + np.array([[0, 0, 0], [8 / u, 0, 0], [0, 8 / u, 0], [0, 0, 0.03 * z0]]), "xatol": 0.02, "fatol": 1e-5, "maxiter": 120}); return f, Q, b.x, float(np.abs(off(b.x)).max())
CAM = {}
def exact(name, shot):
    w, h = map(int, shot["size"]); f, Q, t, err = CAM[name] = camera(name, shot); near = np.full(w * h, np.inf, np.float32)
    for i in range(0, len(PTS), 1000000):
        c = PTS[i:i + 1000000] @ Q.T + t; x = np.floor(f * c[:, 0] / c[:, 2] + w / 2).astype(int); y = np.floor(f * c[:, 1] / c[:, 2] + h / 2).astype(int)
        ok = (x >= 0) & (y >= 0) & (x < w) & (y < h); np.minimum.at(near, y[ok] * w + x[ok], c[ok, 2].astype(np.float32))
    near = near.reshape(h, w); far = float((CORN @ Q.T + t)[:, 2].max()); disp = np.where(np.isfinite(near), 1 / near, 0)
    m = ndimage.binary_closing(np.pad(disp > 0, 4), iterations=2)[4:-4, 4:-4]; m = ndimage.binary_opening(m, iterations=1)
    d = ndimage.grey_closing(disp, 5); d = np.where(m, np.maximum(d, 1 / far), 1 / far)
    lab, n = ndimage.label(m); m = lab == 1 + int(np.argmax(ndimage.sum(m, lab, range(1, n + 1)))); cs = measure.find_contours(np.pad(m, 1).astype(float), 0.5)
    cs = sorted((c[:, ::-1] - 0.5 for c in cs), key=lambda c: -np.ptp(c[:, 0]) * np.ptp(c[:, 1])); area = lambda c: abs(np.dot(c[:-1, 0], c[1:, 1]) - np.dot(c[1:, 0], c[:-1, 1])) / 2
    outer = cs[0]; holes = [c for c in cs[1:] if area(c) > 0.0005 * area(outer)]
    old = P.Polygon(np.asarray(shot["outer"], float)).buffer(0); new = P.Polygon(outer).buffer(0)
    return {"outer": outer[:-1].tolist(), "holes": [c[:-1].tolist() for c in holes]}, d.astype(np.float32), round(old.intersection(new).area / old.union(new).area, 4), round(err, 1)
def crop_of(s):
    p = np.asarray(s["outer"], float); (x0, y0), (x1, y1) = p.min(0), p.max(0); pad = LV.PAD * max(x1 - x0, y1 - y0); w, h = s["size"]
    return int(max(0, x0 - pad)), int(max(0, y0 - pad)), int(min(w, x1 + pad)), int(min(h, y1 + pad))
t0 = time.time(); EX = {n: exact(n, s) for n, s in raw.items()}
print("camera check (read outline vs exact, px off)", {n: (e[2], e[3]) for n, e in EX.items()}, round(time.time() - t0), "s", flush=True)
def hull(s):
    f = np.ones(s.shape, bool)
    for ax in range(3): f &= np.maximum.accumulate(s, ax) & np.flip(np.maximum.accumulate(np.flip(s, ax), ax), ax)
    return f
def cells(pts, n):
    A = np.zeros(n, bool); A[tuple(np.clip((pts / ext * n).astype(int), 0, np.array(n) - 1).T)] = True; return hull(A)
def iou(a, b): return float((a & b).sum() / max(1, (a | b).sum()))
TURNS = {(): (), "z": (0, 1), "x": (1, 2), "y": (0, 2)}
def run(mode):
    job = dev / "out" / "sv" / f"{part}_{mode}"; shutil.rmtree(job, ignore_errors=True); (job / "cad").mkdir(parents=True); shutil.copytree(src / "photos", job / "photos")
    sh = json.loads(json.dumps(raw))
    if "O" in mode:
        for n in sh: sh[n].update(EX[n][0])
    def disparity(j, name, path, shot, load):
        if "D" in mode:
            c = crop_of(shot); return EX[name][1][c[1]:c[3], c[0]:c[2]].copy(), c
        z = np.load(next((src / "cad/levels").glob(f"{name}-*.npz"))); return z["disp"].astype(np.float32), tuple(int(v) for v in z["box"])
    LV.disparity = disparity; S.shots = lambda j: sh; kept = []
    real = LV.Reader.__init__
    def init(self, d, maps, views): real(self, d, maps, views); kept.append(self)
    LV.Reader.__init__ = init; said = []; tr = S.trusted
    def trusted(*a): k = tr(*a); said.append(k); return k
    S.trusted = trusted; row = {"part": part, "mode": mode}
    try:
        got = S.assemble(job, {"L": L, "W": W, "H": H}); S.isolated(B.clean(got["design"]), job / "cad/real")
        import cad_real_bench as RB
        built = trimesh.load(job / "cad/real/part.stl", force="mesh"); row |= RB.compare(built, truth)[0]
        r = kept[-1] if kept else None; row |= {"trusted": said[-1] if said else None, "notes": got["notes"], "features": len(got["design"]["features"])}
        if r is not None:
            n = r.model.occ.shape; b = trimesh.sample.sample_surface(built, int(4e6), seed=0)[0]; O = cells(b, n); T0 = cells(PTS, n)
            k = max(TURNS, key=lambda q: iou(O, np.flip(T0, TURNS[q]) if TURNS[q] else T0)); T = np.flip(T0, TURNS[k]) if TURNS[k] else T0
            row |= {"iou_cells": round(iou(O, T), 3), "read_shape": round(iou(r.model.occ, T), 3), "turn": str(k)}
            row["outlines_only"] = round(iou(flat(r, r.views), T), 3)
            row["photos"] = photos(r, T)
            if mode == "base": row["causes"] = causes(r, O, T, TURNS[k])
            row["app_projection_carving"] = round(iou(carved(r, True), T), 3); row["perfect_photo_carving"] = round(iou(direct(n, TURNS[k]), T), 3)
    except Exception as e: row["error"] = f"{type(e).__name__}: {e}"[:300]; traceback.print_exc()
    finally: LV.Reader.__init__ = real; S.trusted = tr
    print(json.dumps(row, ensure_ascii=False), flush=True); (res / f"{part}_{mode}.json").write_text(json.dumps(row, ensure_ascii=False), encoding="utf-8")
AX = {"top": "z", "side": "y", "end": "x"}
def spread(a, axis, n):
    i, j = [("xyz").index(q) for q in D.plane_axes(axis)]; return np.moveaxis(np.broadcast_to(a[..., None], (n[i], n[j], n["xyz".index(axis)])), 2, "xyz".index(axis))
def flat(r, views):
    f = np.ones(r.model.occ.shape, bool)
    for v, a in AX.items():
        if v in views: f &= spread(r.model.raster(a, [views[v]["outer"]]), a, f.shape)
    return f
def free(m, Z, M, n):
    """Cells that this map says are empty (more than the tolerance above its surface)."""
    axis = m["axis"]; k = "xyz".index(axis); i, j = [("xyz").index(q) for q in D.plane_axes(axis)]; z = LV.resized(np.nan_to_num(np.where(M, Z, 0)), (n[i], n[j]))
    h = (np.arange(n[k]) + 0.5) / n[k] * m["T"]; h = h if m["sign"] > 0 else h[::-1]; return np.moveaxis(h[None, None] > z[..., None] + TOL, 2, k)
TOL = 0.015 * max(L, W, H)
def exact_map(m):
    n = m["name"]; s = dict(raw[n], **EX[n][0]); c = crop_of(s); return LV.ortho(EX[n][1][c[1]:c[3], c[0]:c[2]].copy(), c, s, m["eu"], m["ev"], m["U"], m["V"], m["T"], skip=s["holes"])
def direct(n, turn, only=None):
    g = np.stack(np.meshgrid(*[(np.arange(k) + 0.5) / k * e for k, e in zip(n, ext)], indexing="ij"), -1).reshape(-1, 3); gone = np.zeros(len(g), bool)
    for name, s in raw.items():
        if only is not None and name not in only: continue
        f, Q, t, _ = CAM[name]; w, h = map(int, s["size"]); d = EX[name][1]; c = g @ Q.T + t; x = np.clip((f * c[:, 0] / c[:, 2] + w / 2).astype(int), 0, w - 1); y = np.clip((f * c[:, 1] / c[:, 2] + h / 2).astype(int), 0, h - 1)
        far = d[y, x] <= d.min() * 1.0001; gone |= far | (c[:, 2] < 1 / d[y, x] - TOL)
    keep = ~gone.reshape(n); return np.flip(keep, turn) if turn else keep
def carved(r, perfect):
    n = r.model.occ.shape; gone = np.zeros(n, bool)
    for m in (r.maps | r.false).values():
        q = exact_map(m) if perfect else m; gone |= free(m, q["Z"], q["M"], n)
    return ~gone
def photos(r, T):
    """Per photo: how far the read depth is from the true one, and whether another orientation of it would fit clearly better."""
    n = T.shape; out = {}
    for name, m in (r.maps | r.false).items():
        k = "xyz".index(m["axis"]); t = np.moveaxis(T, k, 2); near = {}
        for sg in (1, -1):
            q = t if sg > 0 else t[..., ::-1]; near[sg] = np.where(q.any(2), n[k] - np.argmax(q[..., ::-1], 2), 0) / n[k] * m["T"]
        def off(z, sg): return float(np.mean(np.minimum(np.abs(z - near[sg]), 0.3 * m["T"]))) / m["T"]
        z = LV.resized(np.nan_to_num(np.where(m["M"], m["Z"], 0)), near[1].shape); e = exact_map(m); x = LV.resized(np.nan_to_num(np.where(e["M"], e["Z"], 0)), near[1].shape)
        ways = {}
        for fu in (0, 1):
            for fv in (0, 1):
                f = lambda a: (a[::-1] if fu else a)[:, ::-1] if fv else (a[::-1] if fu else a)
                ways[f"{fu}{fv}"] = round(off(f(x), m["sign"] * (-1) ** (fu + fv)), 3)
        on = near[m["sign"]] > 0; out[name] = {"face": m["face"], "used": name in r.maps, "read_off": round(off(z, m["sign"]), 3), "bad_area": round(float((np.abs(z - near[m["sign"]])[on] > 0.05 * m["T"]).mean()), 2), "exact_ways": ways}
    return out
def causes(r, O, T, turn):
    n = O.shape; extra, less = O & ~T, T & ~O; wrong = extra | less; Mo = r.model.occ; total = max(1, int((O | T).sum()))
    net, best = ~carved(r, False), ~direct(n, turn); outs = {v: spread(r.model.raster(a, [r.views[v]["outer"]]), a, n) for v, a in AX.items() if v in r.views}
    true = {v: spread(T.any("xyz".index(a)), a, n) for v, a in AX.items()}
    skin = np.full(n, False); slant = np.full(n, False); at = np.clip((PTS / ext * n).astype(int), 0, np.array(n) - 1); s = np.abs(NRM[FI]).max(1) < 0.97
    cnt = np.zeros(n, np.int32); bad = cnt.copy(); np.add.at(cnt, tuple(at.T), 1); np.add.at(bad, tuple(at[s].T), 1)
    if turn: cnt, bad = np.flip(cnt, turn), np.flip(bad, turn)
    border = T & ~ndimage.binary_erosion(T, border_value=0); skin = border & (cnt > 0); idx = ndimage.distance_transform_edt(~skin, return_distances=False, return_indices=True); curved = (bad / np.maximum(cnt, 1) > 0.5)[tuple(idx)]
    left = wrong.copy(); out = {}; most = {}
    def take(name, where):
        most[name] = round((wrong & where).sum() / total, 4); c = left & where; out[name] = [int((c & extra).sum()), int((c & less).sum())]; left[c] = False
    grow = ndimage.binary_dilation; same = lambda a, b: ~grow(a ^ b, iterations=1)
    take("build_error", (O != Mo) & (Mo == T))
    in_read = np.logical_and.reduce(list(outs.values())); in_true = np.logical_and.reduce(list(true.values()))
    take("outline", (extra & ~in_true & in_read) | (less & ~in_read))
    take("outline_not_applied", extra & ~in_true)
    take("not_visible", extra & ~best)
    ph = photos(r, T); bad = [k for k, q in ph.items() if q["exact_ways"]["00"] - min(q["exact_ways"].values()) > 0.03]
    if bad:
        good = [k for k in raw if k not in bad]; by = np.zeros(n, bool); ok = by.copy()
        for k, m in (r.maps | r.false).items(): (by if k in bad else ok)[free(m, m["Z"], m["M"], n)] = True
        take("photo_on_wrong_wall", (extra & ~net & ~direct(n, turn, bad) & direct(n, turn, good)) | (less & by & ~ok))
    take("depth", (extra & ~net) | (less & net))
    take("swept_straight", curved)
    take("seen_not_built", extra); take("cut_too_much", less)
    thin = wrong & ~ndimage.binary_opening(wrong, np.ones((3, 3, 3)))
    return {"of_union": round(wrong.sum() / total, 4), "extra": round(extra.sum() / total, 4), "missing": round(less.sum() / total, 4), "thin_share": round(float(thin.sum() / max(1, wrong.sum())), 3), "most": most, "causes": {k: [round(a / total, 4), round(b / total, 4)] for k, (a, b) in out.items()}}
for m in modes: run(m)
