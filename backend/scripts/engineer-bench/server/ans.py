"""ans.py <run folder in out/tr>...: the same design with the true depth answered for just the unsure questions; and how many questions there are."""
import copy, json, sys
from pathlib import Path
from app import guard
guard.limit(4, 580)
import numpy as np, shapely, trimesh
import bench4, cad_real_bench as RB
from app.cad import build as B, design as D, levels as LV, rank, service as S
dev = Path(__file__).resolve().parent.parent
def turned(got, truth):
    step = float(truth.extents.max()) / RB.CELL; shape = tuple(np.ceil(np.maximum(truth.extents, got.extents) / step).astype(int) + 1); A = RB.solid(truth, step, shape); c = truth.bounds.mean(0); best = (-1, None)
    for Q in (np.diag([1, 1, 1]), np.diag([-1, -1, 1]), np.diag([1, -1, -1]), np.diag([-1, 1, -1])):
        h = got.copy(); h.vertices = (h.vertices - truth.extents / 2) @ Q.T + c; G = RB.solid(h, step, shape); v = float((A & G).sum() / max((A | G).sum(), 1)); best = (v, Q) if v > best[0] else best
    own = truth.copy(); own.vertices = (own.vertices - c) @ best[1] + truth.extents / 2; return own
for name in sys.argv[1:]:
    job = dev / "out/tr" / name; part = next(q.name for k in ("set4", "drawn") for q in (dev / k).iterdir() if name.startswith(q.name + "_")); kind = "set4" if part.startswith("tless") else "drawn"
    d = B.clean(json.loads((job / "cad/real/design.json").read_text(encoding="utf-8"))); truth = trimesh.load(dev / kind / part / "truth.stl", force="mesh"); got = trimesh.load(job / "cad/real/part.stl", force="mesh")
    off = copy.deepcopy(d); [x.pop("unsure", None) for x in off["dims"].values()]; now, was = ({q["id"] for q in rank.questions(x) if q["main"]} for x in (d, off)); un = [i for i in D.used_dims(d) if d["dims"][i].get("unsure")]
    row0 = bench4.compare(got, truth)[0]; info = f"questions {len(D.questions(d))} main {len(now)} unsure {len(un)} extra main {len(now - was)}"
    if not un: print("ANS", name, "no answers", row0["iou"], row0["placed"], "| with answers = same |", info, flush=True); continue
    own = turned(got, truth); vals = {}; note = []
    for i in un:
        f = max((f for f in d["features"] if f.get("depth") == i), key=lambda f: LV.feature_polygon(d, f).area); q = LV.feature_polygon(d, f); inner = [LV.feature_polygon(d, g) for g in d["features"] if g["id"] in (f.get("islands") or []) or (g is not f and g.get("face") == f["face"] and g["t"] in ("hole", "rect", "slot") and LV.feature_polygon(d, g) is not None and LV.feature_polygon(d, g).area < .8 * q.area and LV.overlap(LV.feature_polygon(d, g), q) > .8)]
        face = q.buffer(-0.1 * (q.area / np.pi) ** .5).difference(shapely.unary_union([p for p in inner if p is not None])); face = face if face.area > 0.05 * q.area else q; ax = "xyz".index(f["axis"]); oth = [k for k in range(3) if k != ax]; tot = D.total(d, f["axis"]); x0, y0, x1, y1 = face.bounds
        pts = np.array([(u, v) for u in np.linspace(x0, x1, 40) for v in np.linspace(y0, y1, 40)]); pts = pts[shapely.contains_xy(face, pts[:, 0], pts[:, 1])]; plus = f.get("side", "+") == "+"
        o = np.zeros((len(pts), 3)); o[:, oth] = pts; o[:, ax] = tot + 50 if plus else -50; way = np.zeros_like(o); way[:, ax] = -1 if plus else 1; loc, ray, _ = own.ray.intersects_location(o, way, multiple_hits=False)
        dep = np.full(len(o), tot); dep[ray] = (tot - loc[:, ax]) if plus else loc[:, ax]; true = float(np.median(dep)); under = D.depth_of(d, f) - D.value(d, i); vals[i] = max(round(true - under, 2), 0.0); note.append(f"{f['id']} {f['face']} wide {2 * (q.area / np.pi) ** .5:.0f}: photo {D.value(d, i):.1f} true {vals[i]:.1f} ({d['dims'][i]['hint'][:12]}...)")
    ans = D.set_values(d, vals); to = job / "ans"
    try: S.isolated(B.clean(ans), to); row = bench4.compare(trimesh.load(to / "part.stl", force="mesh"), truth)[0]; res = f"{row['iou']} {row['placed']}"
    except Exception as e: res = f"BUILD FAILED {e!r}"[:160]
    print("ANS", name, "no answers", row0["iou"], row0["placed"], "| with answers", res, "|", info, "|", "; ".join(note), flush=True)
