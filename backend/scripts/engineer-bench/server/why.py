"""why.py <part>: which test of turn.py stops the round section, per axis and per piece; read and exact inputs."""
import sys
black = len(sys.argv) > 2; part = sys.argv[1]; sys.argv = ["sv.py", part, ""]
from pathlib import Path
code = (Path(__file__).parent / "sv.py").read_text(encoding="utf-8").rsplit("for m in modes: run(m)", 1)[0]
if black: code = code.replace('"real2" if', '"real" if')
exec(compile(code, "sv", "exec"))
from app.cad import turn as TN, assemble as AS
from shapely.geometry import Point, Polygon
import copy
def look(tag, sh, exact_depth):
    def disparity(j, name, path, shot, load):
        if exact_depth: c = crop_of(shot); return EX[name][1][c[1]:c[3], c[0]:c[2]].copy(), c
        z = np.load(next((src / "cad/levels").glob(f"{name}-*.npz"))); return z["disp"].astype(np.float32), tuple(int(v) for v in z["box"])
    LV.disparity = disparity; job = dev / "out" / "sv" / f"{part}_why"; shutil.rmtree(job, ignore_errors=True); (job / "cad").mkdir(parents=True); shutil.copytree(src / "photos", job / "photos")
    lay, views, w, maps = S.read_photos(job, sh, (L, W, H), S.sanitize_flips(None), False); views = LV.better_views(views, maps); maps = LV.reframed(maps, views)
    size = {"x": L, "y": W, "z": H}; print("\n#####", tag)
    for axis in "zxy":
        a, b = TN.D.plane_axes(axis); (l1, h1, s1), (l2, h2, s2) = (TN.widths(views[v]["outer"], views[v]["U"], views[v]["V"], k) for v, k in TN.VIEWS[axis])
        r1, r2, c1, c2 = (h1 - l1) / 2, (h2 - l2) / 2, (h1 + l1) / 2, (h2 + l2) / 2; same = np.abs(r1 - r2) <= TN.SAME * np.maximum(r1, r2); on = s1 & s2 & same
        print(f"\naxis {axis}: solid {np.mean(s1):.2f}/{np.mean(s2):.2f} same width {same.mean():.2f} both {on.mean():.2f}")
        if on.any():
            c = float(np.median(c1[on])), float(np.median(c2[on])); ax = (np.abs(c1 - c[0]) <= TN.AXIS * size[a]) & (np.abs(c2 - c[1]) <= TN.AXIS * size[b]); print(f"  on axis {ax.mean():.2f}, all {np.mean(on & ax):.2f}")
            face = Polygon(np.asarray(views[TN.ACROSS[axis]]["outer"])).buffer(0); disc = Point(c).buffer(math.sqrt(face.area / math.pi), 64); print("  face is a circle", round(face.intersection(disc).area / face.union(disc).area, 3), "need", TN.CIRCLE)
        for k in range(0, 300, 15): print(f"  {k / 300:.2f} r {r1[k + 7]:6.1f} {r2[k + 7]:6.1f} c {c1[k + 7]:6.1f} {c2[k + 7]:6.1f} {'solid' if s1[k + 7] and s2[k + 7] else 'gap'} {'same' if same[k + 7] else 'DIFF'}", {n: (None if (q := TN.bend(m, 1 - TN.D.plane_axes(m['axis']).index(axis), k / 300, (k + 9) / 300)) is None else round(q, 2)) for n, m in maps.items() if m["axis"] != axis})
        real = TN.curved
        def said(*q): r = real(*q); print(f"  piece {q[2]:.2f}-{q[3]:.2f} bends like a circle: {r}"); return r
        TN.curved = said; got = TN.along(views, maps, axis, size); TN.curved = real; print("  RESULT", got and (round(got[0], 3), got[1]["profile"]))
    d = AS.assemble(views, L, W, H); f = TN.find(views, maps, L, W, H)
    if f:
        r = LV.Reader(copy.deepcopy(d), copy.deepcopy(maps), copy.deepcopy(views)); r.run(); n = TN.needed(f, r.model); v, (a, b) = r.model.view(f["axis"]), TN.D.plane_axes(f["axis"]); q = v.shape; sz = r.model.size
        x, y = ((np.arange(k) + 0.5) / k * sz[z] - c * sz[z] for k, z, c in zip(q[:2], (a, b), f["c"])); far = np.hypot(x[:, None], y[None])[..., None]; at = (np.arange(q[2]) + 0.5) / q[2]
        for pt in f["profile"]:
            ra = TN.radius(pt, (sz[a] + sz[b]) / 2, at); on = ra > 0; box = np.maximum(4 * ra**2, 1e-9) / (sz[a] * sz[b]) * q[0] * q[1]; sh_ = ((v & (far > TN.CORNER[0] * ra)).sum((0, 1)) / box)[on]
            print(f"  piece {pt[0][0]:.2f}-{pt[-1][0]:.2f}: corner share by height (needs > {TN.CORNER[1]}) quartiles", np.percentile(sh_, [10, 50, 90]).round(3), "rows that pass", round(float((sh_ > TN.CORNER[1]).sum() / q[2]), 3), "need", TN.SHORT, "volume outside the circle", round(float((v & (far > ra) & on).mean()), 4), "need", TN.LEAST)
        print("needed:", n and n["profile"])
look("read from the photos", json.loads(json.dumps(raw)), False)
if black: sys.exit()
sh = json.loads(json.dumps(raw)); [sh[n].update(EX[n][0]) for n in sh]; look("exact outlines and depth", sh, True)
