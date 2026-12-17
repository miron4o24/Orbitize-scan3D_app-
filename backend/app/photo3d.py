"""3D модел от една снимка, безплатно: предметът се изрязва от снимката (изрязването на инженерния режим,
cad/vision.segment) и ИИ изгражда целия предмет, като предполага невидимия гръб.

1. TRELLIS (Microsoft, MIT) на безплатните видеокарти на Hugging Face (ZeroGPU, демото trellis-community/TRELLIS,
   през gradio_client): модел с текстура за около 35 с. Безплатната квота е малка: всяко изграждане запазва 2 минути
   видеокарта, а без профил след едно изграждане адресът чака до 24 часа; с безплатен ключ HF_TOKEN (backend/.env)
   стига за около 2 на ден. Hunyuan3D-2 не се ползва: лицензът му изключва ЕС. TRELLIS.2 иска 6 минути видеокарта,
   повече от позволеното без платен профил.
2. Когато квотата свърши, демото е заето или спряно, или няма връзка: TripoSR (app/single3d.py, MIT) на процесора на
   сървъра, без ограничение, с цветове по върховете вместо текстура и по-груб гръб.

Предмет, сниман наклонен (шише, легнало на масата), се изправя върху плоската си основа (standing). Моделът за печат
(model.ply) минава през mesh.make_printable като всеки AI модел (плоска основа по желание,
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
from . import projection as PR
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
# TRELLIS.2 (Microsoft, MIT, декември 2025): 1024 вокселa на страна вместо 64 на TRELLIS, около 300 000 стени вместо
# десетина хиляди. Демото на Microsoft иска 6 минути видеокарта наведнъж (повече от безплатния профил), а тези копия
# на същото демо искат по 2-3 минути за генерирането и отделно за GLB.
TRELLIS2_SPACES = ("cpuai/TRELLIS-2", "RookieML/TRELLIS.2ModelCreator")
RESOLUTION = "1024"
DECIMATE = 300_000  # стени в GLB (демото позволява 100 000-500 000)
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


def connect(space: str, work: Path):
    from gradio_client import Client

    return Client(space, key() or None, verbose=False, download_files=str(work))  # 2. аргумент: ключът (по желание)


def waited(job, step: Callable[[str], None], started: float):
    """Резултатът на заявка към демото; step показва стъпката и хвърля Cancelled при отказ (тогава заявката се отказва
    и в демото)."""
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
        return job.result()
    except Exception as e:  # noqa: BLE001 - квотата, грешка в демото
        raise Unavailable(str(e)[:300]) from e


def glb_of(path) -> bytes:
    try:
        data = Path(path[0] if isinstance(path, (list, tuple)) else path).read_bytes()
    except (TypeError, IndexError, OSError) as e:
        raise Unavailable(f"no GLB: {e}"[:300]) from e
    if data[:4] != b"glTF":
        raise Unavailable("not a GLB")
    return data


def trellis2(image: Path, step: Callable[[str], None], client) -> bytes:
    """TRELLIS.2: генериране (запазва състоянието в сесията на демото), после GLB от него."""
    from gradio_client import handle_file

    try:
        client.predict(api_name="/start_session")
        prompt = client.predict(handle_file(str(image)), api_name="/preprocess_image")  # изрязва и центрира
        job = client.submit(image=handle_file(prompt), seed=0, resolution=RESOLUTION, api_name="/image_to_3d")
    except Exception as e:  # noqa: BLE001 - няма връзка, демото е спряно или с друг API
        raise Unavailable(f"start: {e}") from e
    started = time.time()
    waited(job, step, started)
    try:
        job = client.submit(decimation_target=DECIMATE, texture_size=TEXTURE_SIDE, api_name="/extract_glb")
    except Exception as e:  # noqa: BLE001
        raise Unavailable(f"glb: {e}") from e
    return glb_of(waited(job, step, started))


def trellis1(image: Path, step: Callable[[str], None], client) -> bytes:
    from gradio_client import handle_file

    try:
        client.predict(api_name="/start_session")
        prompt = client.predict(handle_file(str(image)), api_name="/preprocess_image")  # изрязва и центрира като TRELLIS
        job = client.submit(image=handle_file(prompt), multiimages=[], seed=0, ss_guidance_strength=7.5,
                            ss_sampling_steps=12, slat_guidance_strength=3.0, slat_sampling_steps=12,
                            multiimage_algo="stochastic", mesh_simplify=SIMPLIFY, texture_size=TEXTURE_SIDE,
                            api_name=ENDPOINT)  # fmt: skip
    except Exception as e:  # noqa: BLE001 - няма връзка, демото е спряно или с друг API
        raise Unavailable(f"start: {e}") from e
    out = waited(job, step, time.time())
    return glb_of(out[2] if isinstance(out, (list, tuple)) and len(out) > 2 else None)


def free_model(image: Path, work: Path, step: Callable[[str], None], client=None,
               note: Callable[[str], None] = lambda s: None, only: str | None = None) -> tuple[bytes, str]:  # fmt: skip
    """GLB и кой го е направил: TRELLIS.2 от някое от демата му, иначе TRELLIS, иначе Unavailable. only: само този
    ("trellis2" или "trellis"). client: за тестовете (едно подправено демо за всички)."""
    tries = [(space, trellis2, "trellis2") for space in TRELLIS2_SPACES] + [(SPACE, trellis1, "trellis")]
    tries = [t for t in tries if only is None or t[2] == only]
    why = []
    for space, make, name in tries:
        try:
            c = client or connect(space, work)
        except Exception as e:  # noqa: BLE001 - няма връзка, демото е спряно или изтрито
            c, err = None, e
        if c is not None:
            try:
                return make(image, step, c), name  # отказът (Cancelled от step) минава нагоре
            except Unavailable as e:
                err = e
        why.append(f"{space}: {err}")
        note(f"photo to 3D: {space} not available ({why[-1][len(space) + 2:][:200]})")
    raise Unavailable("; ".join(why)[:600])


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


STAND_TILT = 60.0  # най-много градуса изправяне: повече обръщаше фигурка с плосък гръб по гръб
STAND_SLAB = 0.02  # дебелина на допира като дял от размера (колкото make_printable срязва за плоска основа)
STAND_FACING = 20.0  # стена от допира гледа надолу с до толкова градуса
STAND_SETTLE = 6  # намествания на посоката
STAND_GAIN = 1.5  # колко пъти по-голям допир от сегашния, за да се завърти
STAND_MIN = 0.02  # най-малката основа като дял от цялата повърхност: точките под краката на фигурка не са основа
STAND_NEAR = 0.5  # основа с поне толкова от площта на най-голямата е добра: от добрите се взима най-малкото завъртане


def layer(mesh: trimesh.Trimesh, down: np.ndarray) -> np.ndarray:
    """Стените в най-долния слой, ако down е надолу, гледащи надолу."""
    reach = mesh.vertices @ down
    slab = STAND_SLAB * float(reach.max() - reach.min())
    return (mesh.triangles_center @ down > reach.max() - slab) & (
        mesh.face_normals @ down > np.cos(np.radians(STAND_FACING))
    )


def contact(mesh: trimesh.Trimesh, down: np.ndarray, com: np.ndarray, settle: int = 0) -> tuple[float, np.ndarray]:
    """Площта на истинската повърхност, на която предметът ляга, и посоката ѝ, наместена settle пъти към средната
    посока на стените ѝ (посока между дъното и страната на шише иначе хващаше половината дъно и оставяше 10° наклон). 0, ако
    центърът на тежестта не е над нея (предметът би паднал). Стената на изпъкналата обвивка от главата до петата на
    фигурка е голяма, но фигурката я докосва в две точки: затова се мери самата повърхност."""
    for _ in range(settle):
        on = layer(mesh, down)
        if not on.any():
            return 0.0, down
        mean = (mesh.face_normals[on] * mesh.area_faces[on, None]).sum(0)
        settled = mean / np.linalg.norm(mean)
        if settled @ down > np.cos(np.radians(0.5)):
            break
        down = settled
    on = layer(mesh, down)
    if not on.any():
        return 0.0, down
    a, b = np.linalg.svd(np.eye(3) - np.outer(down, down))[0][:, :2].T  # две посоки в равнината на пода
    pts = mesh.vertices[mesh.faces[on]].reshape(-1, 3)
    from shapely.geometry import MultiPoint, Point

    if not MultiPoint(np.c_[pts @ a, pts @ b]).convex_hull.contains(Point(com @ a, com @ b)):
        return 0.0, down
    return float(mesh.area_faces[on].sum()), down


def standing(mesh: trimesh.Trimesh) -> np.ndarray:
    """Завъртане (4x4), което изправя предмета върху най-добрата му плоска основа до STAND_TILT градуса от сегашното
    долу. ИИ строи предмета, както е на снимката: шише, снимано легнало на масата или с наклонен телефон, излизаше
    наклонено с 35° и стоеше на ръба на дъното си. Без по-добра основа: без завъртане."""
    down = np.array([0.0, 0.0, -1.0])
    hull = mesh.convex_hull
    com = hull.center_mass
    now, _ = contact(mesh, np.array([0.0, 0.0, -1.0]), com)
    # Посоките на стените на обвивката (по-големите първо), събрани през 5°.
    normals = hull.face_normals[np.argsort(-hull.area_faces)]
    normals = normals[normals @ down > np.cos(np.radians(STAND_TILT))]
    picked: list[np.ndarray] = []
    for n in normals:
        if all(n @ p < np.cos(np.radians(5)) for p in picked):
            picked.append(n)
        if len(picked) >= 60:
            break
    # Извитата страна на шише също събира площ в слоя на допира: легнало шише с наклон 55° биеше дъното с наклон 35°.
    # Затова от достатъчно големите основи печели най-близката до сегашното долу, а не най-голямата.
    limit = np.cos(np.radians(STAND_TILT))
    found = [(d, a) for a, d in (contact(mesh, n, com, STAND_SETTLE) for n in picked) if d @ down > limit]
    top = max([a for _, a in found] + [0.0])
    good = [(n, a) for n, a in found if a >= STAND_NEAR * top and a >= STAND_MIN * mesh.area]
    if not good:
        return np.eye(4)
    best, area = max(good, key=lambda f: f[0] @ down)
    if area <= STAND_GAIN * now or best @ down > np.cos(np.radians(2)):
        return np.eye(4)
    axis = np.cross(best, down)
    angle = float(np.arccos(np.clip(best @ down, -1, 1)))
    return trimesh.transformations.rotation_matrix(angle, axis / np.linalg.norm(axis))


def on_photo(model: trimesh.Trimesh, raw: trimesh.Trimesh | None, img: Image.Image | None, im: Image.Image,
             mask: np.ndarray) -> tuple[trimesh.Trimesh | None, Image.Image | None, str]:  # fmt: skip
    """Самата снимка върху видяната страна на модела (app/projection.py): в текстурата на TRELLIS, а за TripoSR в
    нова текстура (иначе с по един цвят на връх надписите са петна), и в цветовете на върховете. Връща текстурираната
    мрежа, текстурата и бележка за дневника."""
    view = PR.fit(np.asarray(model.vertices), np.asarray(model.faces), mask)
    if view.iou < PR.MIN_IOU:
        return raw, img, f"photo to 3D: the model's outline matches the photo only {view.iou:.2f}, photo not painted on"
    photo = PR.Photo(im, mask, view, np.asarray(model.vertices), np.asarray(model.faces))
    if raw is None or img is None or raw.visual.uv is None:
        verts, faces, normals, uv, img = PR.atlas(model)
    else:
        verts, faces, normals, uv = raw.vertices, raw.faces, raw.vertex_normals, np.asarray(raw.visual.uv)
    img, share = PR.paint_texture(photo, np.asarray(verts), np.asarray(faces), np.asarray(normals), uv, img)
    raw = trimesh.Trimesh(verts, faces, visual=trimesh.visual.TextureVisuals(uv=uv, image=img), process=False)
    base = model.visual.vertex_colors[:, :3] if model.visual.kind == "vertex" else np.full((len(model.vertices), 3), 180)
    colors, _ = photo.blend(np.asarray(model.vertices), model.vertex_normals, base)
    model.visual.vertex_colors = np.c_[colors, np.full(len(colors), 255)].astype(np.uint8)
    return raw, img, f"photo to 3D: photo painted on {share:.0%} of the texture (outline match {view.iou:.2f})"


NAMES = {"trellis2": "TRELLIS.2", "trellis": "TRELLIS", "triposr": "TripoSR"}


def run(job: Path, flat_base: bool, set_state: Callable[[str], None], step: Callable[[str], None],
        sh: Callable[[str, list], None], client=None, only: str | None = None) -> dict:  # fmt: skip
    """only: избраният ИИ (собственикът, за сравнения); без него първият достъпен. Избран, но недостъпен: грешка."""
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
    made_by = "triposr"
    if only == "triposr":
        P.note(job, "photo to 3D: TripoSR chosen")
    else:
        try:
            glb, made_by = free_model(sent, work, step, client, lambda s: P.note(job, s), only)
            raw = textured_mesh(glb)
            img = texture_image(raw)
        except Unavailable as e:
            if only:
                why = "квотата за деня на безплатната видеокарта е изчерпана" if "quota" in str(e).lower() else "услугата не отговаря"
                raise PhotoError(f"{NAMES[only]} не е достъпен сега ({why}). Опитайте по-късно или с друг модел.") from e
            P.note(job, f"photo to 3D: free GPU (TRELLIS) not available ({e}); TripoSR on the server")
    P.note(job, f"photo to 3D: {made_by}, object cut out by {by}")
    if raw is None:
        model = by_triposr(work, im, mask, sh)
    else:
        model = trimesh.Trimesh(raw.vertices, raw.faces, vertex_colors=vertex_colors(raw, img))
    set_state("cleaning")
    up = standing(model)
    if not np.allclose(up, np.eye(4)):
        tilt = np.degrees(np.arccos(np.clip(up[2, 2], -1, 1)))
        P.note(job, f"photo to 3D: stood upright on its base ({tilt:.0f} degrees)")
        model.apply_transform(up)
        if raw is not None:
            raw.apply_transform(up)
    # Снимката след изправянето: предметът стои на масата като на снимката и камерата е в обичайните ъгли
    # (projection.PITCHES); ИИ понякога го дава наклонен и тогава гледната точка не се намираше.
    if mask is not None:
        try:
            raw, img, note = on_photo(model, raw, img, im, mask)
            P.note(job, note)
        except Exception as e:  # noqa: BLE001 - тогава цветовете на ИИ, както бяха
            P.note(job, f"photo to 3D: photo not painted on ({e!r})")
    printable = M.make_printable(model, float(model.bounds[0, 2]), flat_base)
    if raw is not None and img is not None and raw.visual.uv is not None:
        try:
            save_texture(job, raw, img, printable)
        except Exception as e:  # noqa: BLE001 - тогава моделът е с цветовете на върховете
            TX.clear(job)
            P.note(job, f"photo to 3D: texture not kept ({e!r})")
    return P.finish(job, printable) | {"photos_used": 1, "photos_total": 1, "ai": "photo", "object": "",
                                       "suitable": True, "real_mm": None, "photo_by": made_by}  # fmt: skip
