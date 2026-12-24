"""Проба на моделите от една снимка: един нарисуван кадър от предмет с известна точна форма (video_test.py) отива към
всеки безплатен ИИ през кода на приложението, а моделът се мери срещу точната форма.

python photo_test.py make <папка за пробата> <предмет> <кадър> <ИИ> [<ИИ> ...]   (по един модел от всеки)
python photo_test.py score <папка за пробата> <предмет>                          (числа и картинка за готовите)
python photo_test.py finish <папка за пробата> <предмет> <кадър> <ИИ>            (готовият GLB през целия път до
    модела за печат и цветна картинка; "live": с истинска заявка към безплатната видеокарта)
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

from app import photo3d as PH  # noqa: E402
from app import pipeline as P  # noqa: E402

STUDIO = "victor/pixal3d-studio"
VOXEL = "townbox/Direct3D-V3"


def waited(job, limit: float = 600):
    began = time.time()
    while not job.done():
        if time.time() - began > limit:
            job.cancel()
            raise PH.Unavailable("no answer in time")
        time.sleep(1)
    return job.result()


def direct3d(image: Path, work: Path, resolution: str, steps: int = 10) -> bytes:
    from gradio_client import handle_file

    out = waited(PH.connect(VOXEL, work).submit(image=handle_file(str(image)), resolution=resolution, seed=0, steps=steps,
                                                target_faces=500_000, remove_background=False, api_name="/generate"))  # fmt: skip
    print("  ", out[1], flush=True)
    return PH.glb_of(out[0])


def pixal3d(image: Path, work: Path) -> bytes:
    import urllib.request

    from gradio_client import handle_file

    out = json.loads(waited(PH.connect(STUDIO, work).submit(
        image=handle_file(str(image)), prompt="", seed=0, resolution=1024, quality="balanced", manual_fov=33.0,
        share_to_community=False, api_name="/generate_fast")))  # fmt: skip
    if not out.get("ok"):
        raise PH.Unavailable(str(out.get("error"))[:300])
    print("  ", json.dumps(out.get("timings"))[:600], flush=True)
    print("  ", {k: str(v)[:120] for k, v in out["asset"].items()}, flush=True)
    url = out["asset"].get("model_url") or out["asset"].get("glb_url")
    url = url if url.startswith("http") else f"https://victor-pixal3d-studio.hf.space/{url.lstrip('/')}"
    with urllib.request.urlopen(url, timeout=120) as r:
        return r.read()


def make(home: Path, name: str, shot: int, kinds: list[str]) -> None:
    out = home / "photo" / name
    out.mkdir(parents=True, exist_ok=True)
    im, mask, by = PH.cutout(home / "runs" / name / "photos" / f"img_{shot:04d}.jpg")
    sent = out / "sent.png"
    PH.framed(im, mask).save(sent)
    VT.say(f"{name[:12]}: frame {shot}, cut out by {by}, {0 if mask is None else mask.mean():.1%} of the photo; "
           f"key: {'yes' if PH.key() else 'no'}")  # fmt: skip
    for kind in kinds:
        began = time.time()
        try:
            if kind.startswith("direct3d"):
                size, _, steps = kind.removeprefix("direct3d").partition("s")  # direct3d1024s6: 6 стъпки
                glb = direct3d(sent, out, size or "1024", int(steps or 10))
            elif kind == "pixal3d":
                glb = pixal3d(sent, out)
            elif kind == "triposr":
                mesh = PH.by_triposr(out, im, mask, lambda _, argv: VT.tool(out, argv))
                glb = mesh.export(file_type="glb")
            else:
                space, call = {"trellis2": (PH.TRELLIS2_SPACES[0], PH.trellis2),
                               "trellis2b": (PH.TRELLIS2_SPACES[1], PH.trellis2),
                               "trellis": (PH.SPACE, PH.trellis1)}[kind]  # fmt: skip
                glb = call(sent, lambda s: None, PH.connect(space, out))
            (out / f"{kind}.glb").write_bytes(glb)
            VT.say(f"{name[:12]} | {kind:12} | made in {time.time() - began:.0f} s, {len(glb) / 1e6:.1f} MB")
        except Exception as e:  # noqa: BLE001 - следващият ИИ пак се пробва
            VT.say(f"{name[:12]} | {kind:12} | NOT made after {time.time() - began:.0f} s: {repr(e)[:400]}")


def fit(mesh: trimesh.Trimesh, truth) -> np.ndarray:
    """Моделът върху точната форма: посоката му не се знае (около оста и наклонът на камерата), затова се пробват
    много начала, а най-добрите се наместват с мащаба си."""
    P, _ = VT.samples(mesh, 4000)
    T = truth[0][:: max(1, len(truth[0]) // 6000)]
    tree = cKDTree(T)
    tries = []
    for pitch in (-35, -20, 0, 20, 35):
        for yaw in range(0, 360, 15):
            R = (trimesh.transformations.rotation_matrix(np.radians(pitch), [1, 0, 0])
                 @ trimesh.transformations.rotation_matrix(np.radians(yaw), [0, 0, 1]))[:3, :3]  # fmt: skip
            M = np.eye(4)
            Q = P @ R.T
            k = np.linalg.norm(T - T.mean(0), axis=1).mean() / np.linalg.norm(Q - Q.mean(0), axis=1).mean()
            M[:3, :3], M[:3, 3] = R * k, T.mean(0) - k * Q.mean(0)
            for _ in range(12):
                X = VT.moved(M, P)
                d, i = tree.query(X)
                back = cKDTree(X).query(T)[1]
                M = VT.similarity(np.r_[P, P[back]], np.r_[T[i], T])
            X = VT.moved(M, P)
            tries.append((tree.query(X)[0].mean() + cKDTree(X).query(T)[0].mean(), M))
    tries.sort(key=lambda t: t[0])
    return min((VT.settle(M, mesh, truth) for _, M in tries[:3]),
               key=lambda M: cKDTree(VT.moved(M, P)).query(T)[0].mean())  # fmt: skip


def score(home: Path, name: str) -> None:
    out = home / "photo" / name
    o = VT.load_object(home / "objects" / name)
    real = trimesh.Trimesh(o["V"], o["F"], process=False)
    truth = VT.samples(real, 300_000)
    rows = [("exact shape", real)]
    for glb in sorted(out.glob("*.glb")):
        raw = PH.textured_mesh(glb.read_bytes())
        mesh = trimesh.Trimesh(raw.vertices, raw.faces, process=False)
        M = fit(mesh, truth)
        s = VT.score(mesh, M, truth)
        VT.say(f"{name[:12]} | {glb.stem:12} | off {s['off']:.2f}% | off90 {s['off90']:.2f}% | within0.5 "
               f"{s['within']:.0%} | turn {s['turn']:.1f} | {len(raw.faces)} faces | texture "
               f"{getattr(PH.texture_image(raw), 'size', None)}")  # fmt: skip
        rows.append((glb.stem, trimesh.Trimesh(VT.moved(M, mesh.vertices), mesh.faces, process=False)))
    VT.sheet(rows, out / "sheet.png")


def colour_view(V, F, uv, img, az: float, el: float, n: int = 700) -> np.ndarray:
    from app import projection as PR

    view = PR.View(PR.turn(-az, el), 0.8 * n / float(np.ptp(V, 0).max()), np.array([n / 2, n / 2]))
    ctr = (V.max(0) + V.min(0)) / 2
    px, d = view.pixels(V - ctr)
    _, owner, bary = PR.zbuffer(px, d, F, n, n)
    out, on = np.full((n, n, 3), 255, np.uint8), owner >= 0
    at = (uv[F[owner[on]]] * bary[on][..., None]).sum(1)
    H, W = img.shape[:2]
    out[on] = img[((1 - at[:, 1]) * (H - 1)).clip(0, H - 1).astype(int), (at[:, 0] * (W - 1)).clip(0, W - 1).astype(int)]
    return out


def finish(home: Path, name: str, shot: int, kind: str) -> None:
    import io
    import shutil
    import subprocess

    from PIL import Image

    from app import texture as TX

    job = home / "photo" / name / "job"
    shutil.rmtree(job, ignore_errors=True)
    (job / "photos").mkdir(parents=True)
    shutil.copy(home / "runs" / name / "photos" / f"img_{shot:04d}.jpg", job / "photos" / "photo.jpg")
    if kind == "live":
        real = PH.glb_of
        PH.glb_of = lambda path: ((home / "photo" / name / f"live{int(time.time())}.glb").write_bytes(real(path)), real(path))[1]
    else:
        data = (home / "photo" / name / f"{kind}.glb").read_bytes()
        PH.free_model = lambda *a, **k: (data, "direct3d" if kind.startswith("direct3d") else kind)
    began, marks = time.time(), []
    report = PH.run(job, False, lambda s: None, lambda s: marks.append((round(time.time() - began), s)),
                    lambda step, argv: subprocess.run([str(a) for a in argv], check=True),
                    only="direct3d" if kind == "live" else None)  # fmt: skip
    VT.say(f"{name[:12]} | finish {kind}: by {report['photo_by']}, {time.time() - began:.0f} s {marks[:1] + marks[-3:]}, "
           f"watertight {report['watertight']}")  # fmt: skip
    print((job / "log.txt").read_text(encoding="utf-8"), flush=True)
    part = TX.load(job)[0]
    img = np.asarray(Image.open(io.BytesIO(part["jpeg"])).convert("RGB"))
    tiles = [colour_view(np.asarray(part["vertices"], float), np.asarray(part["faces"]), np.asarray(part["uv"]), img, az, 10)
             for az in (0, 60, 180, 270)]  # fmt: skip
    Image.fromarray(np.hstack(tiles)).save(job.parent / f"colour_{kind}.jpg", quality=90)


if __name__ == "__main__":
    what, home, name = sys.argv[1], Path(sys.argv[2]).resolve(), sys.argv[3]
    if what == "make":
        make(home, name, int(sys.argv[4]), sys.argv[5:])
    elif what == "finish":
        finish(home, name, int(sys.argv[4]), sys.argv[5])
    else:
        score(home, name)
