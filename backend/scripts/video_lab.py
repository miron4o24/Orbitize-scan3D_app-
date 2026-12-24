"""Бързи опити върху готовите кадри от video_test.py: само сливането (app/fuse.py) с други константи, за около минута
и половина всеки, срещу точната форма. Първо показва коя стъпка внася грешката.

python video_lab.py <папка за пробата> <предмет> <файл с опити .json: {"име": {"КОНСТАНТА": стойност, ...}}> [diag]
Особени ключове: "voxel" (мрежата), "poisson" (дълбочина на Поасон върху измерените точки, вместо сливането).
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import video_test as VT  # noqa: E402  (слага и backend в пътя)

from app import fuse as F  # noqa: E402
from app import pipeline as P  # noqa: E402

RUN = """import json, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from app import fuse as F
for k, v in json.loads(sys.argv[6]).items():
    assert hasattr(F, k), k
    setattr(F, k, v)
F.fuse(*map(Path, sys.argv[2:6]))
"""


def depth_maps(job: Path, dense: Path) -> None:
    """Измерените карти на дълбочината отново: обработката ги трие след сливането."""
    if not list(dense.glob("depth*.dmap")):
        began = time.time()
        VT.tool(job, ["DensifyPointCloud", "-w", dense, "-i", dense / "scene.mvs", "-o", dense / "lab.mvs",
                      "--view-neighbors-file", dense / "neighbors.txt", "--mask-path", job / "work" / "dense_masks",
                      "--ignore-mask-label", "0", "--resolution-level", "0", "--max-resolution", "1920",
                      "--number-views", "4", "--geometric-iters", "1", "--estimate-roi", "0", "--crop-to-roi", "0",
                      "--remove-dmaps", "0", "--max-threads", P.THREADS])  # fmt: skip
        VT.say(f"depth maps again in {time.time() - began:.0f} s")


def where_the_error_is(work: Path, dense: Path, truth: trimesh.Trimesh, M: np.ndarray, every: int = 6) -> None:
    """Грешката на всеки източник на дълбочина в кадрите, по лъча, в % от размера: измерената, AI върху същите
    пиксели и AI, където няма измерена."""
    back = np.linalg.inv(M)
    V = VT.moved(back, truth.vertices)
    unit = np.linalg.norm(back[:3, 0])  # 1% от размера в координатите на камерите
    maps = {}
    for p in dense.glob("depth*.dmap"):
        dm = F.at_image_size(F.read_dmap(p))
        maps[dm.image] = dm
    z = np.load(work / "fuse_inputs.npz")
    hull = trimesh.Trimesh(z["hull_v"] @ z["to_up"], z["hull_f"], process=False)
    size = float(hull.extents.max())
    inside = trimesh.sample.sample_surface(hull, 400_000, seed=0)[0]
    got = {"measured": [], "AI on the same pixels": [], "AI where nothing is measured": []}
    cover = []
    with np.load(work / P.CROPS) as crops:
        for i, name in list(enumerate([str(n) for n in z["names"]]))[::every]:
            if f"disp_{i}" not in crops or name not in maps:
                continue
            dm, box = maps[name], tuple(int(v) for v in crops[f"box_{i}"])
            x0, y0, x1, y1 = box
            X = (V - dm.C) @ dm.R.T
            uvz = np.stack([dm.K[0, 0] * X[:, 0] / X[:, 2] + dm.K[0, 2] - x0,
                            dm.K[1, 1] * X[:, 1] / X[:, 2] + dm.K[1, 2] - y0, X[:, 2]], -1)  # fmt: skip
            _, _, _, inv = VT.raster(uvz, np.asarray(truth.faces), x1 - x0, y1 - y0)
            real = np.where(inv > 0, 1 / np.maximum(inv, 1e-12), 0)
            allowed, core, tight = F.hull_view(inside, size / 300, dm, box)
            tone = crops[f"tone_{i}"] if f"tone_{i}" in crops else None
            out = F.completed(dm, crops[f"disp_{i}"], box, crops[f"inner_{i}"], allowed, core, tone, tight, 0.0)
            if out is None:
                continue
            ai = out[0]
            dep = dm.depth[y0:y1, x0:x1]
            conf = dm.conf[y0:y1, x0:x1] if dm.conf is not None else np.ones_like(dep)
            seen = real > 0
            measured = (dep > 0) & (conf >= F.MIN_CONF) & seen
            cover.append(measured.sum() / seen.sum())
            got["measured"].append(((dep - real) / unit)[measured])
            got["AI on the same pixels"].append(((ai - real) / unit)[measured & (ai > 0)])
            got["AI where nothing is measured"].append(((ai - real) / unit)[~measured & seen & (ai > 0)])
    VT.say(f"diag: measured depth covers {np.mean(cover):.0%} of the object in a frame")
    for k, e in got.items():
        e = np.concatenate(e)
        a = np.abs(e)
        VT.say(f"diag: {k:29} | off {np.median(a):.3f}% | off90 {np.quantile(a, 0.9):.2f}% | within0.5 "
               f"{(a < 0.5).mean():.1%} | bias {np.median(e):+.3f}% | {len(e)} px")  # fmt: skip


def main() -> None:
    home, name = Path(sys.argv[1]).resolve(), sys.argv[2]
    trials = json.loads(Path(sys.argv[3]).read_text(encoding="utf-8"))
    job = home / "runs" / name
    work = job / "work"
    dense = work / "dense"
    out = job / "lab"
    out.mkdir(exist_ok=True)
    o = VT.load_object(home / "objects" / name)
    truth_mesh = trimesh.Trimesh(o["V"], o["F"], process=False)
    truth = VT.samples(truth_mesh, 300_000)
    depth_maps(job, dense)
    views = P.read_views(dense / "sparse")
    cams = VT.path(o)
    at = [int(Path(n).stem.split("_")[1]) - 1 for n in views.names]
    eyes = np.array([-cams[i][0].T @ cams[i][1] for i in at])
    now = trimesh.load(job / "shapes" / "now.ply", force="mesh", process=False)
    M = VT.settle(VT.similarity(views.centers, eyes), now, truth)
    if "diag" in sys.argv[4:]:
        where_the_error_is(work, dense, truth_mesh, M)
    z = dict(np.load(work / "fuse_inputs.npz"))
    rows = [("exact shape", truth_mesh), ("now", trimesh.Trimesh(VT.moved(M, now.vertices), now.faces, process=False))]
    for label, change in trials.items():
        began = time.time()
        key = "".join(c if c.isalnum() else "_" for c in label)
        ply = out / f"{key}.ply"
        change = dict(change)
        try:
            depth = change.pop("poisson", None)
            if depth:
                import pymeshlab

                ms = pymeshlab.MeshSet()
                ms.load_new_mesh(str(dense / "dense.ply"))
                pts = ms.current_mesh().vertex_matrix()
                keep = cKDTree(now.vertices).query(pts, workers=-1)[0] < 0.03 * now.extents.max()
                n = ms.current_mesh().vertex_normal_matrix()
                ms.add_mesh(pymeshlab.Mesh(pts[keep], v_normals_matrix=n[keep]))
                ms.generate_surface_reconstruction_screened_poisson(depth=depth, preclean=True)
                m = ms.current_mesh()
                mesh = trimesh.Trimesh(m.vertex_matrix(), m.face_matrix(), process=False)
            else:
                inputs = out / f"{key}.npz"
                np.savez(inputs, **(z | ({"voxel": change.pop("voxel")} if "voxel" in change else {})))
                VT.tool(job, [sys.executable, "-c", RUN, VT.ROOT, dense, inputs, work / P.CROPS, ply, json.dumps(change)])
                mesh = trimesh.load(ply, force="mesh", process=False)
                mesh = trimesh.Trimesh(mesh.vertices @ z["to_up"], mesh.faces, process=False)
            s = VT.score(mesh, M, truth)
            VT.say(f"{name[:18]} | {label:28} | off {s['off']:.3f}% | off90 {s['off90']:.2f}% | within0.5 "
                   f"{s['within']:.1%} | turn {s['turn']:.2f} | {time.time() - began:.0f} s")  # fmt: skip
            rows.append((label, trimesh.Trimesh(VT.moved(M, mesh.vertices), mesh.faces, process=False)))
        except Exception as e:
            VT.say(f"{name[:18]} | {label}: failed ({e!r})")
        VT.sheet(rows, out / f"{Path(sys.argv[3]).stem}.png")
    VT.say(f"lab done: {name}")


if __name__ == "__main__":
    main()
