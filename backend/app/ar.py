"""Моделът в добавена реалност, в реалния му размер. Един файл за двата пътя: (1) публичният линк и QR кодът: страницата
ar.html на уебсайта (website/ar.html), която всеки телефон отваря в браузъра, без приложение и без профил. Бутонът ѝ
отваря Scene Viewer на Google под Android и Quick Look под iPhone (USDZ се прави от GLB в самия браузър). (2) AR в
приложението (main.ar_link): приложението отваря направо Scene Viewer с подписан линк към същия файл, а страницата е
резервният път. Сървърът дава за страницата само данните (info) и файла; старите линкове към страница на сървъра
(/s/<номер>, /ar/.../view) пренасочват към уебсайта.

Файлът: метри, основата е на пода в началото на координатите, най-много FACES триъгълника и текстури до TEXTURE px.
Scene Viewer иска най-много около 100 000 триъгълника (идеално 30-50 хил.), текстури до 2048 x 2048 и около 10 MB, а
едно сканиране има до 250 000 триъгълника и текстури до 4096 px (дрелка: 189 хил. триъгълника, 10 MB). Сканиранията са
неосветени (mesh.UNLIT: цветовете от снимките вече съдържат светлината), детайлите от инженерния режим са осветени (сив
детайл без светлина би бил плосък силует). Изпраща се без gzip: Scene Viewer тегли файла сам. Пази се в задачата
(ar_v2_<хил. триъгълника>k_<десети от мм>.glb) и се прави наново, когато моделът е по-нов."""

import io
import json
import logging
import math
import os
import struct
import tempfile
import threading
from pathlib import Path
from urllib.parse import urlencode

import numpy as np
import pymeshlab
import trimesh
from PIL import Image

from . import mesh as M
from . import texture as TX

FACES = 60_000
TEXTURE = 2048
# Адресите на уебсайта, от които браузърът може да вика API-то (main.py); първият е този на страницата за AR.
WEB_ORIGINS = [o.strip().rstrip("/") for o in os.environ.get("WEB_ORIGINS", "https://orbitize.bg046.com").split(",") if o.strip()]
log = logging.getLogger("uvicorn.error")


def small_texture(jpeg: bytes, size: tuple[int, int]) -> tuple[bytes, tuple[int, int]]:
    if max(size) <= TEXTURE:
        return jpeg, size
    with Image.open(io.BytesIO(jpeg)) as im:
        im = im.convert("RGB")
        im.thumbnail((TEXTURE, TEXTURE), Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=88)
        return buf.getvalue(), im.size


def textured_part(p: dict, faces: int) -> dict:
    """Една част с текстура (texture.load) с най-много `faces` триъгълника и текстурата на мястото ѝ. Първо се сливат
    копията на точка по шевовете, така че повърхността да се опрости като едно цяло, с координати на текстурата за
    всеки ъгъл."""
    jpeg, size = small_texture(p["jpeg"], p["size"])
    p = p | {"jpeg": jpeg, "size": size}
    if len(p["faces"]) <= faces:
        return p
    points, weld = np.unique(p["vertices"], axis=0, return_inverse=True)
    f = weld.reshape(-1)[p["faces"].astype(np.int64)]
    # Чрез файл OBJ: мрежа, подадена като масиви, няма текстура за ъглите си и филтърът я отказва.
    ms = pymeshlab.MeshSet()
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "m.mtl").write_text("newmtl t\nmap_Kd t.jpg\n")
        with open(Path(d) / "m.obj", "w") as fh:
            fh.write("mtllib m.mtl\n")
            np.savetxt(fh, points, "v %.6f %.6f %.6f")
            np.savetxt(fh, p["uv"][p["faces"]].reshape(-1, 2), "vt %.7f %.7f")
            fh.write("usemtl t\n")
            corners = np.arange(1, f.size + 1).reshape(-1, 3)
            np.savetxt(fh, np.stack([f + 1, corners], -1).reshape(-1, 6), "f %d/%d %d/%d %d/%d")
        ms.load_new_mesh(str(Path(d) / "m.obj"))
    ms.meshing_decimation_quadric_edge_collapse_with_texture(targetfacenum=faces, preservenormal=True, planarquadric=True)
    m = ms.current_mesh()
    points, f, uv = m.vertex_matrix(), m.face_matrix(), m.wedge_tex_coord_matrix()
    normals = trimesh.Trimesh(points, f, process=False).vertex_normals
    # Разделяне отново: по един връх за всяка различна двойка (точка, uv), защото glTF има координати на текстурата за
    # всеки връх.
    corner = f.reshape(-1)
    _, first, inverse = np.unique(np.c_[corner, np.round(uv * 1e6)], axis=0, return_index=True, return_inverse=True)
    return p | {"vertices": points[corner[first]], "normals": normals[corner[first]], "uv": uv[first],
                "faces": inverse.reshape(-1, 3)}  # fmt: skip


def is_cad(job: Path) -> bool:
    return (job / "cad" / "out" / "display.ply").exists()


CELL = 4  # тексели на страна от квадрата на един триъгълник при изпичане на цветовете


def baked(mesh: trimesh.Trimesh) -> dict:
    """Цветовете на върховете като текстура (част като texture.load): Scene Viewer отказва GLB с цветове на върховете
    (COLOR_0 е грешка по спецификацията му) и показваше празен екран. Всеки триъгълник получава собствен квадрат от
    CELL x CELL тексела в атласа, с цветовете на ъглите си, смесени по него; ъглите му са в центровете на крайните
    тексели, така че филтрирането не взема от съседния квадрат. Върховете се разделят (по три на триъгълник), с
    нормалите си от мрежата: острите ръбове на детайл от инженерния режим остават остри."""
    f = mesh.faces
    n = len(f)
    side = math.ceil(math.sqrt(n))
    cell = max(2, min(CELL, TEXTURE // side))
    rows = math.ceil(n / side)
    w, h = side * cell, rows * cell
    colors = mesh.visual.vertex_colors[:, :3].astype(np.float32)[f]  # (n, 3 ъгъла, 3)
    t = np.arange(cell) / (cell - 1)
    u, v = np.meshgrid(t, t)  # u надясно (към ъгъл 1), v надолу (към ъгъл 2)
    scale = np.maximum(u + v, 1.0)  # извън триъгълника: най-близкият цвят по ръба му
    u, v = u / scale, v / scale
    weights = np.stack([1 - u - v, u, v], -1)  # (cell, cell, 3)
    texels = np.einsum("yxk,nkc->nyxc", weights, colors)
    image = np.zeros((rows * cell, side * cell, 3), np.float32)
    i = np.arange(n)
    cx, cy = i % side, i // side
    image.reshape(rows, cell, side, cell, 3)[cy, :, cx, :] = texels
    corner = np.array([[0.5, 0.5], [cell - 0.5, 0.5], [0.5, cell - 0.5]])  # в тексели от горния ляв ъгъл на квадрата
    px = np.stack([cx, cy], -1)[:, None, :] * cell + corner[None]  # (n, 3, 2)
    uv = np.stack([px[..., 0] / w, 1 - px[..., 1] / h], -1).reshape(-1, 2)  # texture.load: v отдолу нагоре
    buf = io.BytesIO()
    Image.fromarray(image.clip(0, 255).astype(np.uint8)).save(buf, "JPEG", quality=95, subsampling=0)
    return {"vertices": mesh.vertices[f].reshape(-1, 3), "normals": mesh.vertex_normals[f].reshape(-1, 3), "uv": uv,
            "faces": np.arange(3 * n).reshape(-1, 3), "jpeg": buf.getvalue(), "size": (w, h)}  # fmt: skip


def make(job: Path, longest_mm: float) -> bytes:
    """GLB за AR: основата е на пода в началото на координатите, най-дълга страна longest_mm, в метри, без цветове на
    върховете (вижте baked)."""
    cad = is_cad(job)
    # Детайл от инженерния режим: острите ръбове са нарочно с разделени върхове (main.result).
    mesh = trimesh.load(job / "model.ply", force="mesh", process=not cad)
    textured = None if cad else TX.load(job)
    if textured:
        total = sum(len(p["faces"]) for p in textured)
        try:
            textured = [textured_part(p, max(500, FACES * len(p["faces"]) // total)) for p in textured]
        except Exception as e:  # цветовете на върховете тогава, вместо да няма AR
            log.warning("AR file for %s without the texture: %s", job.name, e)
            textured = None
    if not textured and len(mesh.faces) > FACES:
        if cad:  # върховете по ръбовете се сливат, за да се опрости като едно цяло; острите ръбове се връщат после
            mesh.merge_vertices(merge_tex=True, merge_norm=True)
        mesh = M.decimate(mesh, FACES, keep_closed=False)
        if cad:
            mesh = trimesh.graph.smooth_shade(mesh, angle=math.radians(30), facet_minarea=None)
    if (job / "box" / "box.json").exists() or (job / "shelf" / "shelf.json").exists():  # кутия и поставка: остри ръбове
        mesh = trimesh.graph.smooth_shade(mesh, angle=math.radians(30), facet_minarea=None)
        return M.export(mesh, "glb", longest_mm / 1000)
    if not textured and mesh.visual.kind == "vertex":
        textured = [baked(mesh)]
    return M.export(mesh, "glb", longest_mm / 1000, textured, unlit=not cad)


_making = threading.Lock()


def cached(job: Path, tenths: int) -> Path:
    """Запазеният файл за този размер (в десети от мм), създаден наново, когато моделът е по-нов (повторно обработено
    сканиране). По един наведнъж: двойно натискане не бива да записва същия файл два пъти едновременно."""
    with _making:
        path = job / f"ar_v2_{FACES // 1000}k_{tenths}.glb"  # v2: и детайлите от инженерния режим са до FACES
        sources = [job / "model.ply", job / TX.NPZ]
        newest = max((s.stat().st_mtime for s in sources if s.exists()), default=0)
        if path.exists() and path.stat().st_mtime >= newest:
            return path
        for old in job.glob("ar_*.glb*"):  # пази се един размер: всяка промяна на размера създава нов файл
            old.unlink(missing_ok=True)
        tmp = path.with_name(path.name + ".part")
        tmp.write_bytes(make(job, tenths / 10))
        tmp.replace(path)
        return path


def tenths_of(mm: float) -> int:
    return max(1, round(mm * 10))


def lit(glb: bytes) -> bytes:
    """Същият GLB, но осветен (без KHR_materials_unlit), за страницата: неосветен модел няма сенки и детайлите му не се
    виждат, а браузърът прави USDZ за iPhone само от осветени материали (неосветен модел излизаше празен)."""
    n = struct.unpack("<I", glb[12:16])[0]
    doc, rest = json.loads(glb[20 : 20 + n]), glb[20 + n :]
    for m in doc.get("materials", []):
        if (m.get("extensions") or {}).pop("KHR_materials_unlit", None) is not None and not m["extensions"]:
            del m["extensions"]
    used = [e for e in doc.pop("extensionsUsed", []) if e != "KHR_materials_unlit"]
    if used:
        doc["extensionsUsed"] = used
    js = json.dumps(doc, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    return glb[:8] + struct.pack("<I", 20 + len(js) + len(rest)) + struct.pack("<I4s", len(js), b"JSON") + js + rest


def site_page(**params: str) -> str:
    """Адресът на страницата за AR на уебсайта."""
    site = WEB_ORIGINS[0] if WEB_ORIGINS else "https://orbitize.bg046.com"
    return f"{site}/ar.html?{urlencode({k: v for k, v in params.items() if v})}"


def size_mm(dims_mm: list[float] | None, longest_mm: float) -> list[float]:
    """Реалните размери: от отчета (пропорциите при най-дълга страна 100) при дадената най-дълга страна; без отчет само
    най-дългата страна."""
    if not dims_mm:
        return [round(longest_mm, 1)]
    k = longest_mm / max(dims_mm)
    return [round(d * k, 1) for d in dims_mm]
