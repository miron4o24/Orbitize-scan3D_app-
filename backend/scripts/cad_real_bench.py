"""Проба на инженерния режим върху истински снимки на истински детайли с точен CAD модел: T-LESS (30 електрически
детайла, CC BY 4.0, Hodan и др., WACV 2017, http://cmp.felk.cvut.cz/t-less). За всеки детайл се взимат само шестте
снимки, гледани най-точно откъм страните му, и се завъртат така, сякаш телефонът е успоредно на масата, но малко
встрани (както се получава и с истински телефон). Снимани са на черно, където тъмна главичка на винт изглежда като
отвор до масата: детайлът се изрязва по точния модел и се слага на маса (дърво, подложка или бяло бюро) с мека сянка.
После: истинското четене и строене на приложението (app/cad/service.py) с измерени само трите общи размера и сравнение
с точния модел.

python cad_real_bench.py <папка> fetch [номер...]   (от целия архив се теглят само нужните снимки)
python cad_real_bench.py <папка> run [номер...]
"""

import io
import json
import math
import os
import re
import shutil
import sys
import time
import traceback
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

URL = "http://ptak.felk.cvut.cz/darwin/t-less/v2/t-less_v2_"
SHOTS = ("top", "front", "back", "right", "left", "bottom")
SIZE = (1500, 2000)
FILL = 0.55  # дял от ширината на снимката, който детайлът заема
CELL = 100  # клетки по най-дългата страна при сравнението


# --- Снимките -------------------------------------------------------------------------------------------------------


class Remote(io.RawIOBase):
    """Файл в мрежата, четен на части (HTTP Range): от zip за 300 MB се теглят само нужните няколко снимки."""

    BLOCK = 1 << 18

    def __init__(self, url: str):
        self.url, self.at, self.blocks = url, 0, {}
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=30) as r:
            self.size = int(r.headers["Content-Length"])

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.at

    def seek(self, n: int, how: int = 0) -> int:
        self.at = (0, self.at, self.size)[how] + n
        return self.at

    def block(self, k: int) -> bytes:
        if k not in self.blocks:
            a, b = k * self.BLOCK, min((k + 1) * self.BLOCK, self.size) - 1
            for attempt in range(4):
                try:
                    ask = urllib.request.Request(self.url, headers={"Range": f"bytes={a}-{b}"})
                    with urllib.request.urlopen(ask, timeout=60) as r:
                        self.blocks[k] = r.read()
                    break
                except OSError:
                    if attempt == 3:
                        raise
                    time.sleep(2)
        return self.blocks[k]

    def read(self, n: int = -1) -> bytes:
        n = self.size - self.at if n < 0 else min(n, self.size - self.at)
        out = b""
        while n > 0:
            k, o = divmod(self.at, self.BLOCK)
            part = self.block(k)[o : o + n]
            out += part
            self.at += len(part)
            n -= len(part)
        return out

    def readinto(self, b) -> int:
        part = self.read(len(b))
        b[: len(part)] = part
        return len(part)


def numbers(text: str) -> np.ndarray:
    return np.array([float(x) for x in text.split(",")])


def poses(info: str, gt: str) -> dict[int, tuple]:
    """{снимка: (K, R, t)} (модел -> камера) от info.yml и gt.yml."""
    K = {int(m[1]): numbers(m[2]).reshape(3, 3) for m in re.finditer(r"(?m)^(\d+):\s*\n\s+cam_K: \[(.*?)\]", info)}
    out = {}
    for m in re.finditer(r"(?m)^(\d+):\s*\n- cam_R_m2c: \[(.*?)\]\s*\n\s+cam_t_m2c: \[(.*?)\]", gt):
        out[int(m[1])] = (K[int(m[1])], numbers(m[2]).reshape(3, 3), numbers(m[3]))
    return out


def straight(V: np.ndarray) -> np.ndarray:
    """Завъртането около вертикалата, при което детайлът е по осите (най-малкият правоъгълник отгоре), дългата по X."""
    from scipy.spatial import ConvexHull

    h = V[ConvexHull(V[:, :2]).vertices, :2]
    best = min(np.radians(np.arange(0, 90, 0.5)), key=lambda a: np.prod(np.ptp(h @ turn2(a).T, 0)))
    if np.ptp(h @ turn2(best).T, 0) @ [1, -1] < 0:
        best += math.pi / 2
    A = np.eye(3)
    A[:2, :2] = turn2(best)
    return A


def turn2(a: float) -> np.ndarray:
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


def fetch(home: Path, number: int) -> str:
    import trimesh

    from app.cad.photos import MOVE
    from tests.cad_photos import exif

    job = home / f"tless_{number:02d}"
    (job / "photos").mkdir(parents=True, exist_ok=True)
    cad = home / "models_cad.zip"
    if not cad.exists():
        urllib.request.urlretrieve(URL + "models_cad.zip", cad)
    with zipfile.ZipFile(cad) as z:
        ply = next(n for n in z.namelist() if n.endswith(f"obj_{number:02d}.ply"))
        mesh = trimesh.load(io.BytesIO(z.read(ply)), file_type="ply", force="mesh", process=False)
    V = np.asarray(mesh.vertices)
    A = straight(V)
    with zipfile.ZipFile(Remote(f"{URL}train_canon_{number:02d}.zip")) as z:
        d = f"{number:02d}"
        cams = poses(z.read(f"{d}/info.yml").decode(), z.read(f"{d}/gt.yml").decode())
        off = {}
        (job / "raw").mkdir(exist_ok=True)
        for name in SHOTS:
            want = np.diag([1.0, -1, -1]) @ MOVE[name] @ A  # модел -> камерата на телефон, успореден на масата
            i = max(cams, key=lambda k: float(cams[k][1][2] @ want[2]))
            K, R, t = cams[i]
            off[name] = round(math.degrees(math.acos(min(1.0, float(R[2] @ want[2])))), 1)
            fix = want @ R.T  # само въртене на камерата: точна хомография
            C = V @ want.T + fix @ t
            u = C[:, :2] / C[:, 2:]
            W, H = SIZE
            f = min(FILL * W / max(np.ptp(u[:, 0]), 0.75 * np.ptp(u[:, 1])), (W / 2 - 60) / np.abs(u[:, 0]).max(),
                    (H / 2 - 60) / np.abs(u[:, 1]).max())  # fmt: skip
            f35 = max(1, int(f * 43.27 / math.hypot(W, H)))  # EXIF го пази като цяло число
            f = f35 * math.hypot(W, H) / 43.27
            M = K @ fix.T @ np.linalg.inv(np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]]))
            M /= M[2, 2]
            im = Image.open(io.BytesIO(z.read(f"{d}/rgb/{i:04d}.jpg"))).convert("RGB")
            im = im.transform(SIZE, Image.Transform.PERSPECTIVE, M.ravel()[:8].tolist(), Image.Resampling.BICUBIC)
            im.save(job / "raw" / f"{name}.jpg", quality=95)
            im = on_table(im, V @ want.T + fix @ t, np.asarray(mesh.faces), f, number)
            im.save(job / "photos" / f"{name}.jpg", quality=95, exif=exif(f35))
    truth = trimesh.Trimesh(V @ A.T, mesh.faces, process=True)
    truth.apply_translation(-truth.bounds[0])
    truth.export(job / "truth.stl")
    (job / "off.json").write_text(json.dumps(off))
    shutil.rmtree(job / "cad", ignore_errors=True)  # прочетеното от предишните снимки
    return f"{job.name}: {np.round(truth.extents, 1).tolist()} mm, camera off by {off} deg"


def ground(kind: int, X: np.ndarray, Y: np.ndarray, rng) -> np.ndarray:
    """Цветът на масата в точките X, Y (мм): 0 дърво, 1 сива подложка, 2 бяло бюро, 3 тъмно дърво."""
    grain = np.sin(Y / 1.3 + np.sin(X / 19.0) * 3) * 9 + np.sin(Y / 0.37 + X / 60) * 4 + np.sin(Y / 23.0 + X / 90.0) * 8
    if kind in (0, 3):
        base = np.array([172, 130, 92.0]) if kind == 0 else np.array([96, 64, 44.0])
        out = base + grain[..., None] * np.array([1.0, 0.85, 0.7]) * (1.0 if kind == 0 else 0.6)
    elif kind == 1:
        weave = np.sin(X * 4.2) * np.sin(Y * 4.2) * 7
        out = np.array([112, 116, 122.0]) + weave[..., None]
    else:
        out = np.array([214, 212, 206.0]) + 0 * X[..., None]
    return out + rng.normal(0, 2.5, X.shape)[..., None]


def on_table(raw: Image.Image, C: np.ndarray, F: np.ndarray, f: float, number: int) -> Image.Image:
    """Снимката на черен фон (C: върховете пред камерата, мм) с маса под детайла: изрязан е по проекцията на точния
    модел, а по ръба (до 6 пиксела грешка на позата) - по яркостта. През отворите се вижда масата."""
    import video_test as VT
    from scipy import ndimage

    W, H = SIZE
    face = VT.raster(np.stack([W / 2 + f * C[:, 0] / C[:, 2], H / 2 + f * C[:, 1] / C[:, 2], C[:, 2]], -1), F, W, H,
                     cull=False)[0]  # fmt: skip
    M = ndimage.binary_closing(np.pad(face >= 0, 8), iterations=2)[8:-8, 8:-8]
    im = np.asarray(raw, np.float32)
    light = im.max(2)
    core = ndimage.binary_erosion(M, iterations=7)
    rim = core & ~ndimage.binary_erosion(core, iterations=8)
    level = 0.45 * float(np.median(light[rim if rim.any() else M]))
    alpha = core | (ndimage.binary_dilation(M, iterations=6) & (light > max(level, 14)))
    alpha = ndimage.binary_opening(ndimage.binary_closing(alpha, iterations=2), iterations=2) | core
    a = ndimage.gaussian_filter(alpha.astype(np.float32), 1.0)[..., None]
    rng = np.random.default_rng(number)
    yy, xx = np.mgrid[0:H, 0:W]
    far = float(np.percentile(C[:, 2], 99.5))  # масата е под детайла
    bg = ground(number % 4, (xx - W / 2) * far / f, (yy - H / 2) * far / f, rng)
    high = max(6.0, float(np.ptp(C[:, 2])) * f / far)  # височината на детайла в пиксели: колко се простира сянката
    soft = ndimage.gaussian_filter(np.roll(alpha, (int(0.10 * high), int(-0.14 * high)), (0, 1)).astype(np.float32), 0.16 * high)
    near = ndimage.gaussian_filter(alpha.astype(np.float32), 9)
    bg *= (1 - 0.42 * soft - 0.30 * near)[..., None]
    return Image.fromarray(np.clip(a * im + (1 - a) * bg, 0, 255).astype(np.uint8))


# --- Четене, строене, сравнение --------------------------------------------------------------------------------------


def solid(mesh, step: float, shape: tuple) -> np.ndarray:
    """Клетките на детайла: всичко без видимото празно откъм шестте стени. Моделите на T-LESS не са затворени тела, а
    скритото отвътре така или иначе не се вижда на снимките."""
    import trimesh

    n = int(min(8e6, 14 * mesh.area / step**2))
    P = trimesh.sample.sample_surface(mesh, max(n, 1000), seed=0)[0]
    skin = np.zeros(tuple(shape), bool)
    at = np.clip(np.floor(P / step).astype(int), 0, np.array(shape) - 1)
    skin[at[:, 0], at[:, 1], at[:, 2]] = True
    full = np.ones(tuple(shape), bool)
    for ax in range(3):  # до първата повърхност от двете страни е празно
        full &= np.maximum.accumulate(skin, ax) & np.flip(np.maximum.accumulate(np.flip(skin, ax), ax), ax)
    return full


def compare(got, truth) -> dict:
    """IoU на обемите (клетки) при най-доброто от четирите завъртания, които пазят размерите."""
    step = float(truth.extents.max()) / CELL
    shape = tuple(np.ceil(np.maximum(truth.extents, got.extents) / step).astype(int) + 1)
    A = solid(truth, step, shape)
    best = (0.0, None)
    c = truth.bounds.mean(0)
    for D in (np.diag([1, 1, 1]), np.diag([-1, -1, 1]), np.diag([1, -1, -1]), np.diag([-1, 1, -1])):
        g = got.copy()
        g.vertices = (g.vertices - g.bounds.mean(0)) @ D.T + c
        B = solid(g, step, shape)
        best = max(best, ((A & B).sum() / max((A | B).sum(), 1), g), key=lambda q: q[0])
    return {"iou": round(float(best[0]), 3)}, best[1]


def one(home: Path, name: str) -> dict:
    import trimesh

    from app.cad import build as B
    from app.cad import service as S

    job, row = home / name, {"name": name}
    S.LEVELS = os.environ.get("BENCH_LEVELS") != "0"
    truth = trimesh.load(job / "truth.stl", force="mesh")
    L, W, H = (float(x) for x in truth.extents)
    t0 = time.time()
    try:
        S.shots(job)
        got = S.assemble(job, {"L": L, "W": W, "H": H})
        row |= {"s": round(time.time() - t0), "questions": len(got["questions"]), "warnings": got["warnings"],
                "elements": [i["text"] for i in got["items"]]}  # fmt: skip
        out = job / "cad" / "real"
        shutil.rmtree(out, ignore_errors=True)
        S.isolated(B.clean(got["design"]), out)
        score, g = compare(trimesh.load(out / "part.stl", force="mesh"), truth)
        g.export(job / "ours.stl")
        row |= score
    except Exception as e:  # noqa: BLE001 - следващият детайл
        row["error"] = f"{type(e).__name__}: {e}"[:300]
        (job / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
    return row


def sheet(home: Path, name: str, row: dict) -> Image.Image:
    """Снимките отгоре, отпред и отдясно, точният детайл и нашият."""
    import trimesh

    import cad_bench as CB

    job, n = home / name, 420
    cells = [Image.open(job / "photos" / f"{s}.jpg").resize((n, n * 4 // 3)).crop((0, n // 6, n, n + n // 6))
             for s in ("top", "front", "right")]  # fmt: skip
    for p in (job / "truth.stl", job / "ours.stl"):
        cells.append(CB.view(trimesh.load(p, force="mesh"), n) if p.exists() else Image.new("RGB", (n, n), "white"))
    im = Image.new("RGB", (n * len(cells), n), "white")
    for i, c in enumerate(cells):
        im.paste(c, (n * i, 0))
    text = f"{name}  IoU {row.get('iou', 0):.2f}  {row.get('error', '')[:120]}"
    ImageDraw.Draw(im).text((n * 3 + 8, 6), text, fill=(200, 30, 30))
    return im


def main() -> None:
    home, what = Path(sys.argv[1]), sys.argv[2]
    home.mkdir(parents=True, exist_ok=True)
    ids = [int(a) for a in sys.argv[3:]] or list(range(1, 31))
    if what == "fetch":
        for k in ids:
            print(fetch(home, k), flush=True)
        return
    from app import guard

    if not guard.limit(float(os.environ.get("BENCH_GB", 5)), int(os.environ.get("BENCH_S", 600))):
        sys.exit("няма ограничение на паметта: не продължавам")
    rows = []
    for k in ids:
        name = f"tless_{k:02d}"
        rows.append(one(home, name))
        print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
        sheet(home, name, rows[-1]).save(home / name / "sheet.jpg", quality=88)
    print(f"mean IoU {np.mean([r.get('iou', 0.0) for r in rows]):.3f}")
    tag = os.environ.get("BENCH_TAG", "")
    (home / f"results{tag}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
