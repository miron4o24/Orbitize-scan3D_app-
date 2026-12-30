"""tr4.py <part_mode> [quiet]: with_levels from a saved input, IoU/missing/extra after every step of the reading, then build and score both ways."""
import copy, json, os, pickle, shutil, sys, time
from pathlib import Path
import numpy as np
from app import guard; guard.limit(float(os.environ.get("BENCH_GB", 5)), 580)
import trimesh
from app.cad import service as S, levels as LV, build as B, design as D
import bench4
from app.cad import rounds as RO
name = sys.argv[1]; quiet = "quiet" in sys.argv; dev = Path(__file__).resolve().parent.parent; d, maps, views, part, size = pickle.load(open(dev / "out/st" / f"{name}.pkl", "rb"))
truth = trimesh.load(dev / ("set4" if part.startswith("tless") else "drawn") / part / "truth.stl", force="mesh"); truth.apply_translation(-truth.bounds[0]); ext = truth.extents
P0 = trimesh.sample.sample_surface(truth, int(4e6), seed=0)[0]
def hull(s):
    f = np.ones(s.shape, bool)
    for ax in range(3): f &= np.maximum.accumulate(s, ax) & np.flip(np.maximum.accumulate(np.flip(s, ax), ax), ax)
    return f
memo = {}
def score(occ):
    n = occ.shape
    if n not in memo: a = np.zeros(n, bool); a[tuple(np.clip((P0 / ext * n).astype(int), 0, np.array(n) - 1).T)] = True; a = hull(a); memo[n] = [a, np.flip(a, (0, 1)), np.flip(a, (1, 2)), np.flip(a, (0, 2))]
    return max((round(float((t & occ).sum() / (t | occ).sum()), 3), round(float((t & ~occ).mean()), 3), round(float((occ & ~t).mean()), 3), k) for k, t in enumerate(memo[n]))
last, seen, deep = [None], [set()], {}
def wrap(fn, n):
    def go(self, *a, **k):
        out = fn(self, *a, **k); v = float(self.model.occ.mean()); fs = {f["id"]: f for f in self.d["features"]}; ids = set(fs)
        if v != last[0] or ids != seen[0]:
            def num(f, q):
                try: return round(D.value(self.d, f[q]), 1)
                except Exception: return "?"
            print(f"  {n:9} {a[0]['name'] + '>' + a[0]['face'] if a and isinstance(a[0], dict) and 'face' in a[0] else '':14} iou miss extra {score(self.model.occ)[:3]}", "new", [(i, fs[i]["t"], fs[i].get("face"), "keep" if fs[i].get("keep") else "", {q: num(fs[i], q) for q in ("d", "w", "h", "len", "depth") if fs[i].get(q)}) for i in sorted(ids - seen[0])], "gone", sorted(seen[0] - ids), flush=True)
        now = {f["id"]: (f["depth"], round(D.value(self.d, f["depth"]), 1)) for f in self.d["features"] if f.get("depth") in self.d["dims"]}
        for i, (dim, x) in now.items():
            if i in deep and abs(deep[i][1] - x) > 0.7: print(f"      {n}: {i} depth {deep[i]} -> {(dim, x)}", flush=True)
        deep.clear(); deep.update(now)
        last[0], seen[0] = v, ids; return out
    return go
TOLD = {}
bt = LV.Reader.bottoms
def bottoms(self):
    out = bt(self)
    for dim, guess, now in self.told:
        for f in self.new:
            if f.get("depth") == dim: TOLD.setdefault((id(self), f["id"]), []).append((dim, guess, now))
    return out
LV.Reader.bottoms = bottoms
if not quiet:
    for n in ("face", "settle", "missed", "fourth", "unseen", "even", "nested", "blind", "floors", "exact", "bottoms", "plumb", "skirts", "drawn", "plain_top", "lined", "spare", "walled_in", "idle", "adrift", "complete", "beside", "sound", "windows"):
        if hasattr(LV.Reader, n): setattr(LV.Reader, n, wrap(getattr(LV.Reader, n), n))
    run = LV.Reader.run
    def first(self): print("== reading, turn:", [f["profile"] for f in self.d["features"] if f["t"] == "turn"]); last[0] = None; got = run(self); print("  END", score(self.model.occ)[:3], "false", list(self.false)); carve(self); cuts(self); return got
    LV.Reader.run = first
def carve(r):
    """What the read depth maps alone would leave, and what they would still take from the read shape."""
    n = r.model.occ.shape; big = max(r.model.size.values())
    for tol in (0.015, 0.03, 0.06):
        gone = np.zeros(n, bool); votes = np.zeros(n, np.int8)
        for m in r.maps.values():
            k = "xyz".index(m["axis"]); i, j = ["xyz".index(q) for q in D.plane_axes(m["axis"])]; z = LV.resized(np.nan_to_num(np.where(m["M"], m["Z"], 0)), (n[i], n[j]))
            h = (np.arange(n[k]) + 0.5) / n[k] * m["T"]; h = h if m["sign"] > 0 else h[::-1]; g = np.moveaxis(h[None, None] > z[..., None] + tol * big, 2, k); gone |= g; votes += g
        print(f"    carve tol {tol}: maps alone {score(~gone)[:3]}  read shape & maps {score(r.model.occ & ~gone)[:3]}  taken by 2+ maps {score(r.model.occ & (votes < 2))[:3]}")
def cuts(r):
    """Every cut: what the depth map said, what the perspective said, what was kept, what is true (10/50/90%)."""
    occ = r.model.occ; k = score(occ)[3]; t = memo[occ.shape][k]; told = {dim: v[-1] for (i, dim), v in TOLD.items() if i == id(r)}
    for f in r.new:
        if f.get("keep") or f["t"] == "layer" or f.get("face") not in D.FACES: continue
        axis, side = D.FACES[f["face"]]; poly = LV.feature_polygon(r.d, f)
        if poly is None: continue
        n = "xyz".index(axis); v = np.moveaxis(t, n, 2); v = v[..., ::-1] if side == "+" else v; mask = r.model.raster(axis, [poly.exterior.coords])
        if not mask.any(): continue
        q = v[mask]; q = np.where(q.any(1), np.argmax(q, 1), q.shape[1]) * r.model.size[axis] / v.shape[2]; b = poly.bounds
        now = D.value(r.d, f["depth"]) if f.get("depth") else None; g = told.get(f["id"])
        look = []
        for m in r.maps.values():
            if m["axis"] != axis: continue
            from shapely import affinity
            best = max(r.rings(m), key=lambda q: LV.overlap(q["hole"], poly), default=None); own = "own" if m["face"] == f["face"] else "far"; a, c = LV.depth_at(m, poly); e = r.photo(m); cam = m["cam"]; o = (-cam["a0"] * cam["su"], -cam["b0"] * cam["sv"]); far = affinity.scale(poly, (cam["zc"] - m["T"]) / cam["zc"], (cam["zc"] - m["T"]) / cam["zc"], origin=(o[0], o[1])); both = far.intersection(poly); vis = both.area / max(far.area, 1e-9); z = m["T"] - LV.depth_at(m, both)[0] if both.geom_type == "Polygon" and both.area > 1 else -1; w = {} if e is None else RO.within(e, LV.to_photo(m, np.asarray(poly.exterior.coords)[:-1], c))
            look.append(f"{own}: vis {vis:.2f} z {z:.1f} map {m['T'] - a:.1f}/{m['T'] - c:.1f}" + "".join(f" {x}{w.get(x, 0):.2f}" for x in ("part", "dark", "table", "light")) + ("" if best is None or LV.overlap(best["hole"], poly) < 0.5 else f" ring {best['part']:.2f} {best['dark']:.2f} {best['table']:.2f}"))
        look = " | ".join(look)
        print(f"    cut {f['id']:7}{f['face']:7}{b[2] - b[0]:6.1f} x{b[3] - b[1]:6.1f} vol {100 * mask.mean() * ((now or r.model.size[axis]) / r.model.size[axis]):5.1f}%  map {'' if not g else round(g[1], 1)} persp {'' if not g or g[2] is None else round(g[2], 1)} kept {'THROUGH' if now is None else round(now, 1)}  TRUE {np.percentile(q, [10, 50, 90]).round(1).tolist()}  {look}")
job = dev / "out" / "tr" / f"{name}_{Path.cwd().name}"; shutil.rmtree(job, ignore_errors=True); (job / "cad").mkdir(parents=True); shutil.copytree(dev / ("set4" if part.startswith("tless") else "drawn") / part / "photos", job / "photos")
ok = []; tr = S.trusted
def trusted(*a): k = tr(*a); ok.append(k); return k
S.trusted = trusted; t0 = time.time()
if "read" in sys.argv: S.trusted = lambda *a: True
got = S.with_levels(job, d, maps, views)
if "read" in sys.argv: sys.exit()
S.isolated(B.clean(got), job / "cad/real"); (job / "cad/real/design.json").write_text(json.dumps(got, ensure_ascii=False), encoding="utf-8")
built = trimesh.load(job / "cad/real/part.stl", force="mesh"); row, g = bench4.compare(built, truth); g.export(job / "ours.stl")
print("RESULT", name, Path.cwd().name, json.dumps(row), "trusted", ok, "features", [(f["id"], f["t"], f.get("face")) for f in got["features"]], round(time.time() - t0), "s")
