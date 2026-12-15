"""3D модел от една снимка: предметът се изрязва от снимката (изрязването на инженерния режим, cad/vision.segment), на
бял фон, и Hunyuan3D v3.1 Pro на Tencent (през fal.ai) изгражда целия предмет с текстура, като предполага невидимия
гръб. Избран от сравненията през 12.2026: най-чистите и затворени мрежи и най-високата оценка за форма сред моделите
с API (SAM 3D Objects на Meta е по-евтин и е за снимки със заобикаляща обстановка, но мрежите му са по-груби; ние
така или иначе изрязваме предмета). Цена: около 0,375 USD за модел (fal.ai, без PBR и без собствен брой стени).

Моделът за печат (model.ply) минава през mesh.make_printable като всеки AI модел (плоска основа по желание,
затворен, най-дълга страна 100); текстурата е тази на Hunyuan, върху същата повърхност (texture.load), олекотена до
TEXTURE_FACES стени за телефона. Ключът е FAL_KEY от средата на процеса или от backend/.env, никога в git; без ключ
режимът е изключен."""

import base64
import io
import json
import os
import re
import time
from pathlib import Path
from typing import Callable

import numpy as np
import trimesh
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree

from . import mesh as M
from . import pipeline as P
from . import texture as TX

ENDPOINT = "fal-ai/hunyuan-3d/v3.1/pro/image-to-3d"
QUEUE = "https://queue.fal.run"
KEY_NAME = "FAL_KEY"
ENV_FILE = Path(__file__).resolve().parents[1] / ".env"
SEND_SIDE = 1024  # пиксели на изпратената снимка (Hunyuan приема 128-5000)
MARGIN = 0.12  # празно около предмета, като дял от по-дългата му страна
POLL_S = 3.0
WAIT_S = 15 * 60  # опашка + изграждане; обикновено 1-3 минути
TEXTURE_FACES = 200_000  # Hunyuan дава около 500 хил. стени: толкова за прегледа на телефона
DOWNLOAD_MAX = 200 * 1024 * 1024


class PhotoError(P.Failed):
    pass


def key() -> str:
    """Ключът от средата на процеса, иначе от backend/.env; "" без ключ."""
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
    return bool(key())


# --- Снимката -------------------------------------------------------------------------------------------------------


def framed(im: Image.Image, mask: np.ndarray | None) -> Image.Image:
    """Предметът на бял фон в средата на квадрат, с MARGIN празно около него; без маска: цялата снимка."""
    if mask is None or not mask.any():
        out = im.convert("RGB")
        out.thumbnail((SEND_SIDE, SEND_SIDE), Image.LANCZOS)
        return out
    white = Image.new("RGB", im.size, (255, 255, 255))
    cut = Image.composite(im.convert("RGB"), white, Image.fromarray(mask.astype(np.uint8) * 255))
    ys, xs = np.nonzero(mask)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    side = max(x1 - x0, y1 - y0) * (1 + 2 * MARGIN)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    box = [round(cx - side / 2), round(cy - side / 2), round(cx + side / 2), round(cy + side / 2)]
    square = Image.new("RGB", (box[2] - box[0], box[3] - box[1]), (255, 255, 255))
    square.paste(cut, (-box[0], -box[1]))  # извън снимката остава бяло
    return square.resize((SEND_SIDE, SEND_SIDE), Image.LANCZOS) if square.width > SEND_SIDE else square


FULL_SIDE = 2048  # снимката за изрязването: очертанието е от смалената (vision.load), а Hunyuan получава детайла


def outline_mask(seg: dict, size: tuple[int, int]) -> np.ndarray:
    """Очертанието (в пикселите на смалената снимка) като маска с размер `size`."""
    k = size[0] / seg["size"][0]
    m = Image.new("L", size, 0)
    d = ImageDraw.Draw(m)
    d.polygon([(x * k, y * k) for x, y in seg["outer"]], fill=255)
    for hole in seg["holes"]:
        d.polygon([(x * k, y * k) for x, y in hole], fill=0)
    return np.asarray(m) > 127


def cutout(photo: Path) -> tuple[Image.Image, str]:
    """Снимката за Hunyuan и как е изрязан предметът. Ако изрязването не успее (предметът стига до ръба на
    снимката, няма модел), се изпраща цялата снимка: Hunyuan сам маха простия фон."""
    from .cad import service as CAD
    from .cad import vision as VI

    from PIL import ImageOps

    with Image.open(photo) as raw:
        im = ImageOps.exif_transpose(raw).convert("RGB")
    im.thumbnail((FULL_SIDE, FULL_SIDE), Image.LANCZOS)
    try:
        with CAD._busy:
            seg = VI.segment(CAD.session(), photo)
        return framed(im, outline_mask(seg, im.size)), seg.get("by", "")
    except (ValueError, SystemExit, OSError) as e:
        return framed(im, None), f"whole photo ({e})"


# --- fal.ai ---------------------------------------------------------------------------------------------------------


def generate(image: Image.Image, step: Callable[[str], None], http=None) -> tuple[bytes, dict]:
    """GLB от Hunyuan3D и сведенията за заявката. step: показва стъпката и хвърля Cancelled при отказ. http: за
    тестовете (requests)."""
    k = key()
    if not k:
        raise PhotoError("Моделът от снимка още не е включен на сървъра.")
    if http is None:
        import requests as http
    buf = io.BytesIO()
    image.save(buf, "JPEG", quality=93)
    body = {"input_image_url": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode(),
            "generate_type": "Normal", "enable_pbr": False}  # fmt: skip
    auth = {"Authorization": f"Key {k}"}
    step("ai modelling")
    r = http.post(f"{QUEUE}/{ENDPOINT}", headers=auth, json=body, timeout=60)
    if r.status_code == 402 or (r.status_code in (401, 403) and "balance" in r.text.lower()):
        raise PhotoError("Кредитът на услугата за модел от снимка свърши.")
    if r.status_code in (401, 403):
        raise PhotoError("Услугата за модел от снимка отказа ключа на сървъра.")
    if r.status_code >= 400:
        raise PhotoError(f"Услугата за модел от снимка не прие заявката ({r.status_code}). Опитайте отново.")
    sub = r.json()
    status_url, response_url = sub["status_url"], sub["response_url"]
    started = time.time()
    while True:
        step("ai modelling")
        s = http.get(status_url, headers=auth, timeout=30)
        state = s.json().get("status") if s.status_code < 400 else None
        if state == "COMPLETED":
            break
        if time.time() - started > WAIT_S:
            raise PhotoError("Услугата за модел от снимка не отговори навреме. Опитайте отново.")
        time.sleep(POLL_S)
    out = http.get(response_url, headers=auth, timeout=60)
    data = out.json() if out.status_code < 400 else {}
    url = ((data.get("model_glb") or {}).get("url")) or (((data.get("model_urls") or {}).get("glb") or {}).get("url"))
    if not url:
        detail = data.get("detail") or out.text[:200]
        raise PhotoError(f"Услугата не можа да направи модел от тази снимка: {detail}")
    step("downloading the model")
    glb = http.get(url, timeout=300)
    if glb.status_code >= 400 or len(glb.content) > DOWNLOAD_MAX or glb.content[:4] != b"glTF":
        raise PhotoError("Моделът не се изтегли от услугата. Опитайте отново.")
    return glb.content, {"request": sub.get("request_id"), "seconds": round(time.time() - started), "seed": data.get("seed")}


# --- Към модела на задачата -----------------------------------------------------------------------------------------

# glTF е с y нагоре и лицето към +z; моделите тук са с z нагоре (mesh.Y_UP е обратното на това).
Z_UP = np.linalg.inv(M.Y_UP)


def textured_mesh(glb: bytes) -> trimesh.Trimesh:
    """Мрежата от GLB на Hunyuan (една или няколко части, слети), z нагоре."""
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
    """Текстурата като texture.load: повърхността на Hunyuan в координатите за печат (model.metadata["to_print"]),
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


def run(job: Path, flat_base: bool, set_state: Callable[[str], None], step: Callable[[str], None], http=None) -> dict:
    photos = sorted((job / "photos").glob("*.jp*g"))
    if not photos:
        raise PhotoError("Няма снимка. Опитайте отново.")
    set_state("reconstructing")
    step("finding the object")
    image, by = cutout(photos[0])
    image.save(job / "sent.jpg", quality=90)  # какво е видял Hunyuan: за отстраняване на грешки
    glb, info = generate(image, step, http)
    P.note(job, f"photo to 3D: Hunyuan3D v3.1 Pro via fal.ai, cut out by {by}, {json.dumps(info)}")
    set_state("cleaning")
    raw = textured_mesh(glb)
    img = texture_image(raw)
    plain = trimesh.Trimesh(raw.vertices, raw.faces, vertex_colors=vertex_colors(raw, img))
    model = M.make_printable(plain, float(plain.bounds[0, 2]), flat_base)
    if img is not None and raw.visual.uv is not None:
        try:
            save_texture(job, raw, img, model)
        except Exception as e:  # noqa: BLE001 - тогава моделът е с цветовете на върховете
            TX.clear(job)
            P.note(job, f"photo to 3D: texture not kept ({e!r})")
    return P.finish(job, model) | {"photos_used": 1, "photos_total": 1, "ai": "photo", "object": "", "suitable": True,
                                   "real_mm": None}  # fmt: skip
