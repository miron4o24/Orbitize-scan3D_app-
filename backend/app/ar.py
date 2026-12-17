"""Моделът в добавена реалност, в реалния му размер. Един файл и една страница за двата пътя: (1) публичният линк и QR
кодът (accounts.share_page, /s/<номер>): страница с model-viewer на Google, която всеки телефон отваря в браузъра, без
приложение и без профил; бутонът ѝ поставя модела на пода или масата (WebXR в Chrome или Scene Viewer на Google под
Android, Quick Look под iPhone, като USDZ се прави от GLB в самия браузър). (2) AR в приложението (main.ar_link):
приложението отваря направо Scene Viewer на Google с подписан линк към същия файл, а страницата е резервният път.

Файлът: метри, основата е на пода в началото на координатите, най-много FACES триъгълника и текстури до TEXTURE px.
Scene Viewer иска най-много около 100 000 триъгълника (идеално 30-50 хил.), текстури до 2048 x 2048 и около 10 MB, а
едно сканиране има до 250 000 триъгълника и текстури до 4096 px (дрелка: 189 хил. триъгълника, 10 MB). Сканиранията са
неосветени (mesh.UNLIT: цветовете от снимките вече съдържат светлината), детайлите от инженерния режим са осветени (сив
детайл без светлина би бил плосък силует). Изпраща се без gzip: Scene Viewer тегли файла сам. Пази се в задачата
(ar_<хил. триъгълника>k_<десети от мм>.glb) и се прави наново, когато моделът е по-нов."""

import html
import io
import logging
import math
import tempfile
import threading
from pathlib import Path

import numpy as np
import pymeshlab
import trimesh
from PIL import Image

from . import mesh as M
from . import texture as TX

FACES = 60_000
TEXTURE = 2048
MODEL_VIEWER = "https://cdn.jsdelivr.net/npm/@google/model-viewer@4.4.0/dist/model-viewer.min.js"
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
    if not textured and len(mesh.faces) > FACES and not cad:
        mesh = M.decimate(mesh, FACES, keep_closed=False)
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
        path = job / f"ar_{FACES // 1000}k_{tenths}.glb"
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


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title} · Orbitize</title>
{meta}
<script type="module" nonce="{nonce}" src="{model_viewer}"></script>
<style>
  :root {{ color-scheme: light; --bg: #f5f7fb; --card: #fff; --text: #0f172a; --muted: #64748b; --accent: #2563eb;
          --danger: #b91c1c; }}
  html, body {{ margin: 0; height: 100%; background: var(--bg); color: var(--text);
               font: 16px/1.45 system-ui, -apple-system, Segoe UI, Roboto, sans-serif; }}
  main {{ display: flex; flex-direction: column; height: 100%; max-width: 960px; margin: 0 auto; }}
  model-viewer {{ flex: 1; width: 100%; min-height: 0; background: linear-gradient(#ffffff, #e9edf3);
                  --progress-bar-color: var(--accent); }}
  .panel {{ display: grid; gap: 8px; padding: 18px 16px 22px; background: var(--card); border-radius: 22px 22px 0 0;
           box-shadow: 0 -6px 24px rgba(15, 23, 42, .08); }}
  h1 {{ margin: 0; font-size: 20px; }}
  p {{ margin: 0; color: var(--muted); font-size: 14px; }}
  p.error {{ color: var(--danger); }}
  button {{ appearance: none; border: 0; border-radius: 14px; padding: 16px; width: 100%; background: var(--accent);
           color: #fff; font: 600 17px system-ui, -apple-system, Roboto, sans-serif; margin-top: 6px; }}
  button[disabled] {{ opacity: .45; }}
</style></head>
<body><main>
  <model-viewer id="mv" src="{src}" alt="{title}" camera-controls touch-action="pan-y" auto-rotate
      shadow-intensity="1" interaction-prompt="none" ar ar-modes="webxr scene-viewer quick-look" ar-placement="floor"
      ar-scale="fixed">
    <span slot="ar-button"></span>
  </model-viewer>
  <div class="panel">
    <h1>{title}</h1>
    <p>{byline}</p>
    <p>{size}</p>
    <p id="msg">Loading the model…</p>
    <button id="ar" disabled>View in your room</button>
  </div>
</main>
<script type="module" nonce="{nonce}">
const mv = document.getElementById('mv'), button = document.getElementById('ar'), msg = document.getElementById('msg');
const say = (text, error) => {{ msg.textContent = text; msg.className = error ? 'error' : ''; }};
mv.addEventListener('error', () => say('The model could not be loaded. Check the connection and reload the page.', true));
mv.addEventListener('load', () => {{
  // canActivateAR settles a moment after loading (the browser answers whether this phone does AR).
  setTimeout(() => {{
    if (mv.canActivateAR) {{
      button.disabled = false;
      say('Drag to turn it. Tap the button, then point the phone at a floor or table and move it slowly.');
    }} else {{
      say('Drag to turn it, pinch to zoom. AR needs a phone: Chrome on Android with "Google Play Services for AR", ' +
          'or Safari on iPhone.');
    }}
  }}, 600);
}});
mv.addEventListener('ar-status', (e) => {{
  if (e.detail.status === 'object-placed') say('It stands there in its real size. Drag to move it, twist to turn it.');
  if (e.detail.status === 'failed')
    say('AR did not start. On Android install or update "Google Play Services for AR" from the Play Store.', true);
}});
button.addEventListener('click', () => mv.activateAR());
</script></body></html>"""


CSP = ("default-src 'none'; script-src 'nonce-{nonce}' https://cdn.jsdelivr.net 'wasm-unsafe-eval'; "
       "style-src 'unsafe-inline'; img-src 'self' data: blob:; media-src 'self' blob:; "
       "connect-src 'self' blob: data: https://www.gstatic.com; worker-src blob:; base-uri 'none'; form-action 'none'; "
       "frame-ancestors 'none'")


# Като main.SECURITY_HEADERS, но без забраната на камерата: AR в браузъра (WebXR) я използва.
PERMISSIONS = "microphone=(), geolocation=(), payment=(), usb=(), xr-spatial-tracking=(self)"


def size_text(dims_mm: list[float] | None, longest_mm: float) -> str:
    """Реалните размери с думи: от отчета (пропорциите при най-дълга страна 100) при дадената най-дълга страна."""
    if not dims_mm:
        return f"Real size: {longest_mm:g} mm on its longest side"
    k = longest_mm / max(dims_mm)
    return "Real size: " + " × ".join(f"{d * k:.0f}" if d * k >= 10 else f"{d * k:.1f}" for d in dims_mm) + " mm"


def page(title: str, src: str, size: str, nonce: str, byline: str = "", meta: str = "") -> str:
    """meta: готови (вече екранирани) редове за <head>, например прегледа на линка."""
    return PAGE.format(title=html.escape(title or "3D model"), src=html.escape(src), size=html.escape(size),
                       byline=html.escape(byline), meta=meta, nonce=nonce, model_viewer=MODEL_VIEWER)  # fmt: skip
