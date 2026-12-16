"""3D модел от една снимка, безплатно: предметът се изрязва от снимката (изрязването на инженерния режим,
cad/vision.segment) и ИИ изгражда целия предмет, като предполага невидимия гръб.

1. TRELLIS (Microsoft, MIT) на безплатните видеокарти на Hugging Face (ZeroGPU, демото trellis-community/TRELLIS,
   през gradio_client): модел с текстура за около 35 с. Безплатната квота е малка: всяко изграждане запазва 2 минути
   видеокарта, а без профил след едно изграждане адресът чака до 24 часа; с безплатен ключ HF_TOKEN (backend/.env)
   стига за около 2 на ден. Hunyuan3D-2 не се ползва: лицензът му изключва ЕС. TRELLIS.2 иска 6 минути видеокарта,
   повече от позволеното без платен профил.
2. Когато квотата свърши, демото е заето или спряно, или няма връзка: TripoSR (app/single3d.py, MIT) на процесора на
   сървъра, без ограничение, с цветове по върховете вместо текстура и по-груб гръб.

Моделът за печат (model.ply) минава през mesh.make_printable като всеки AI модел (плоска основа по желание,
затворен, най-дълга страна 100); текстурата на TRELLIS е върху същата повърхност (texture.load)."""

import io
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np
import trimesh
from PIL import Image
from scipy.spatial import cKDTree

from . import mesh as M
from . import pipeline as P
from . import single3d
from . import texture as TX

SPACE = "trellis-community/TRELLIS"
ENDPOINT = "/generate_and_extract_glb"
KEY_NAME = "HF_TOKEN"  # по желание: повече безплатна квота (huggingface.co/settings/tokens, само за четене)
ENV_FILE = Path(__file__).resolve().parents[1] / ".env"
SEND_SIDE = 1024  # пиксели на изпратената снимка
MARGIN = 0.12  # празно около предмета, като дял от по-дългата му страна
TRIPOSR_MARGIN = (1 / single3d.FOREGROUND - 1) / 2
POLL_S = 1.0
WAIT_S = 6 * 60  # опашка + изграждане (обикновено под минута); после TripoSR
SIMPLIFY = 0.9  # най-малкото олекотяване, което демото позволява (0.9-0.98)
TEXTURE_SIDE = 2048
TEXTURE_FACES = 200_000


class PhotoError(P.Failed):
    pass


class Unavailable(Exception):
    """Безплатната видеокарта не даде модел: квота, заето или спряно демо, мрежа. Тогава TripoSR."""


def key() -> str:
    """Ключът за Hugging Face от средата на процеса, иначе от backend/.env; "" без ключ (пак работи, с по-малка
    квота)."""
    if v := os.environ.get(KEY_NAME, "").strip():
        return v
    try:
        for line in ENV_FILE.read_text(encoding="utf-8-sig").splitlines():
            m = re.match(rf"^\s*{KEY_NAME}\s*=\s*(.*?)\s*$", line)
            if m:
                return m.group(1).strip().strip('"').strip("'")
    except OSError:
        pass
    return ""


def ready() -> bool:
    """Винаги, когато TripoSR е на сървъра: безплатната видеокарта е само по-добрият начин."""
    return single3d.ready()


# --- Снимката -------------------------------------------------------------------------------------------------------


def framed(im: Image.Image, mask: np.ndarray | None) -> Image.Image:
    """Предметът върху прозрачен фон (RGBA, както го иска TRELLIS) в средата на квадрат, с MARGIN празно около
    него; без маска: цялата снимка (RGB, демото само маха фона)."""
    if mask is None or not mask.any():
        out = im.convert("RGB")
        out.thumbnail((SEND_SIDE, SEND_SIDE), Image.LANCZOS)
        return out
    cut = im.convert("RGBA")
    cut.putalpha(Image.fromarray(mask.astype(np.uint8) * 255))
    ys, xs = np.nonzero(mask)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    side = max(x1 - x0, y1 - y0) * (1 + 2 * MARGIN)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    box = [round(cx - side / 2), round(cy - side / 2), round(cx + side / 2), round(cy + side / 2)]
    square = Image.new("RGBA", (box[2] - box[0], box[3] - box[1]), (0, 0, 0, 0))
    square.paste(cut, (-box[0], -box[1]))  # извън снимката остава прозрачно
    return square.resize((SEND_SIDE, SEND_SIDE), Image.LANCZOS) if square.width > SEND_SIDE else square


FULL_SIDE = 2048  # снимката: маската е от смалена до 1024, а ИИ получава детайла


def cutout(photo: Path) -> tuple[Image.Image, np.ndarray | None, str]:
    """Снимката (до FULL_SIDE), маската на предмета в нея и как е изрязан. IS-Net (app/segment.py) намира целия
    главен предмет; изрязването на инженерния режим (Florence-2 и SAM 2.1) търси един детайл и отрязваше главата на
    фигурка. Без предмет: без маска, тогава се изпраща цялата снимка."""
    from PIL import ImageOps

    from . import segment as SEG

    with Image.open(photo) as raw:
        im = ImageOps.exif_transpose(raw).convert("RGB")
    im.thumbnail((FULL_SIDE, FULL_SIDE), Image.LANCZOS)
    try:
        small = im.copy()
        small.thumbnail((SEG.SIZE, SEG.SIZE), Image.LANCZOS)
        m = SEG.predict(SEG.session(), small, small.size)
        part = SEG.central_part(m, m.shape[1] / 2, m.shape[0] / 2)
    except (SystemExit, OSError, ValueError) as e:
        return im, None, f"whole photo ({e})"
    if part is None or part.mean() < 0.005:
        return im, None, "whole photo (no object found)"
    full = Image.fromarray(part.astype(np.uint8) * 255).resize(im.size, Image.BILINEAR)
    return im, np.asarray(full) > 127, "isnet"


# --- TRELLIS на безплатната видеокарта -----------------------------------------------------------------------------


def free_model(image: Path, work: Path, step: Callable[[str], None], client=None) -> bytes:
    """GLB от TRELLIS или Unavailable. step: показва стъпката и хвърля Cancelled при отказ (тогава заявката се
    отказва и в демото). client: за тестовете."""
    try:
        if client is None:
            from gradio_client import Client

            client = Client(SPACE, key() or None, verbose=False, download_files=str(work))  # 2. аргумент: ключът (по желание)
        from gradio_client import handle_file

        client.predict(api_name="/start_session")
        prompt = client.predict(handle_file(str(image)), api_name="/preprocess_image")  # изрязва и центрира като TRELLIS
        job = client.submit(image=handle_file(prompt), multiimages=[], seed=0, ss_guidance_strength=7.5,
                            ss_sampling_steps=12, slat_guidance_strength=3.0, slat_sampling_steps=12,
                            multiimage_algo="stochastic", mesh_simplify=SIMPLIFY, texture_size=TEXTURE_SIDE,
                            api_name=ENDPOINT)  # fmt: skip
    except Exception as e:  # noqa: BLE001 - няма връзка, демото е спряно или с друг API
        raise Unavailable(f"start: {e}") from e
    started = time.time()
    try:
        while not job.done():
            step("ai modelling")
            if time.time() - started > WAIT_S:
                raise Unavailable("no answer in time")
            time.sleep(POLL_S)
    except BaseException:
        job.cancel()
        raise
    try:
        out = job.result()
        data = Path(out[2]).read_bytes()
    except Exception as e:  # noqa: BLE001 - квотата, грешка в демото
        raise Unavailable(str(e)[:300]) from e
    if data[:4] != b"glTF":
        raise Unavailable("not a GLB")
    return data


# --- Към модела на задачата -----------------------------------------------------------------------------------------

# glTF е с y нагоре и лицето към +z (и TRELLIS го пише така); моделите тук са с z нагоре (mesh.Y_UP е обратното).
Z_UP = np.linalg.inv(M.Y_UP)


def textured_mesh(glb: bytes) -> trimesh.Trimesh:
    """Мрежата от GLB (най-голямата част), z нагоре."""
    scene = trimesh.load(io.BytesIO(glb), file_type="glb", process=False)
    meshes = [g for g in (scene.dump() if isinstance(scene, trimesh.Scene) else [scene]) if len(g.faces)]
    if not meshes:
        raise PhotoError("Услугата върна празен модел. Опитайте с друга снимка.")
    mesh = max(meshes, key=lambda g: len(g.faces)) if len(meshes) > 1 else meshes[0]
    mesh.apply_transform(Z_UP)
    return mesh


def texture_image(mesh: trimesh.Trimesh) -> Image.Image | None:
    mat = getattr(mesh.visual, "material", None)
    img = getattr(mat, "baseColorTexture", None) or getattr(mat, "image", None)
    return img.convert("RGB") if img is not None else None


def vertex_colors(mesh: trimesh.Trimesh, img: Image.Image | None) -> np.ndarray:
    """Цветът на всеки връх от текстурата (за STL/OBJ с цветове и резервния преглед)."""
    if img is None or mesh.visual.uv is None:
        return np.full((len(mesh.vertices), 4), 180, np.uint8)
    a = np.asarray(img)
    uv = np.asarray(mesh.visual.uv) % 1.0
    x = np.clip((uv[:, 0] * (a.shape[1] - 1)).round().astype(int), 0, a.shape[1] - 1)
    y = np.clip(((1 - uv[:, 1]) * (a.shape[0] - 1)).round().astype(int), 0, a.shape[0] - 1)
    return np.c_[a[y, x], np.full(len(x), 255)].astype(np.uint8)


def save_texture(job: Path, raw: trimesh.Trimesh, img: Image.Image, model: trimesh.Trimesh) -> None:
    """Текстурата като texture.load: повърхността от GLB в координатите за печат (model.metadata["to_print"]),
    олекотена до TEXTURE_FACES стени, с нормалите на най-близките точки на модела."""
    from .ar import textured_part

    buf = io.BytesIO()
    side = min(max(img.size), TX.MAX_TEXTURE)
    if max(img.size) > side:
        img = img.copy()
        img.thumbnail((side, side), Image.LANCZOS)
    img.save(buf, "JPEG", quality=92)
    verts = trimesh.transform_points(raw.vertices, model.metadata["to_print"])
    part = {"vertices": verts, "normals": raw.vertex_normals, "uv": np.asarray(raw.visual.uv, float),
            "faces": raw.faces, "jpeg": buf.getvalue(), "size": img.size}  # fmt: skip
    part = textured_part(part, TEXTURE_FACES) if len(raw.faces) > TEXTURE_FACES else part
    _, near = cKDTree(model.vertices).query(part["vertices"])
    TX.clear(job)
    (job / "texture_0.jpg").write_bytes(part["jpeg"])
    np.savez_compressed(job / TX.NPZ, count=1, vertices_0=np.asarray(part["vertices"], np.float32),
                        normals_0=model.vertex_normals[near].astype(np.float32),
                        uv_0=np.asarray(part["uv"], np.float32), faces_0=np.asarray(part["faces"], np.uint32))  # fmt: skip


def by_triposr(work: Path, im: Image.Image, mask: np.ndarray | None, sh: Callable[[str, list], None]) -> trimesh.Trimesh:
    """TripoSR на процесора, като за кадър от видео (single3d избира кадъра и го изрязва по маската)."""
    pick = work / "single"
    pick.mkdir(parents=True, exist_ok=True)
    im.save(pick / "photo.jpg", quality=95)
    on = mask if mask is not None and mask.any() else np.ones((im.height, im.width), bool)
    np.savez_compressed(work / "single_masks.npz", **{"photo.jpg": on.astype(np.uint8) * 255})
    out = work / "single.ply"
    sh("ai modelling", [sys.executable, single3d.__file__, pick, work / "single_masks.npz", out])
    model = trimesh.load(out, force="mesh")
    # TripoSR гледа предмета от +x; лицето се обръща към -y, както при TRELLIS (и прегледа в приложението).
    model.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [0, 0, 1]))
    return model


def run(job: Path, flat_base: bool, set_state: Callable[[str], None], step: Callable[[str], None],
        sh: Callable[[str, list], None], client=None) -> dict:  # fmt: skip
    photos = sorted((job / "photos").glob("*.jp*g"))
    if not photos:
        raise PhotoError("Няма снимка. Опитайте отново.")
    work = job / "work"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    TX.clear(job)
    set_state("reconstructing")
    step("finding the object")
    im, mask, by = cutout(photos[0])
    sent = work / "sent.png"
    framed(im, mask).save(sent)
    raw = img = None
    try:
        raw = textured_mesh(free_model(sent, work, step, client))
        img = texture_image(raw)
        made_by = "trellis"
    except Unavailable as e:
        P.note(job, f"photo to 3D: free GPU (TRELLIS) not available ({e}); TripoSR on the server")
        made_by = "triposr"
    P.note(job, f"photo to 3D: {made_by}, object cut out by {by}")
    if raw is None:
        model = by_triposr(work, im, mask, sh)
    else:
        model = trimesh.Trimesh(raw.vertices, raw.faces, vertex_colors=vertex_colors(raw, img))
    set_state("cleaning")
    printable = M.make_printable(model, float(model.bounds[0, 2]), flat_base)
    if raw is not None and img is not None and raw.visual.uv is not None:
        try:
            save_texture(job, raw, img, printable)
        except Exception as e:  # noqa: BLE001 - тогава моделът е с цветовете на върховете
            TX.clear(job)
            P.note(job, f"photo to 3D: texture not kept ({e!r})")
    return P.finish(job, printable) | {"photos_used": 1, "photos_total": 1, "ai": "photo", "object": "",
                                       "suitable": True, "real_mm": None, "photo_by": made_by}  # fmt: skip
