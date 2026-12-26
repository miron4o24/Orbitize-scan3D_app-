"""AI дълбочина за предмета във всеки кадър (Depth Anything V2 Small, ONNX на процесора) за издълбаване на обвивката
от очертанията. Очертанията дават форма, която никога не е твърде малка, но не могат да покажат вдлъбнатина
(решетка на колонка, потънала в ръба ѝ) и оставят купол над плосък връх, виждан само отгоре. Невронна мрежа за
дълбочина от един кадър вижда и двете с точност до неизвестен мащаб и отместване за всеки кадър, които се напасват
към известни 3D точки (гъсти точки или стените на обвивката). Точка от обвивката е празна, когато кадрите, които я
виждат, виждат повърхността зад нея средно с повече от CARVE_MARGIN. При осредняване малките грешки на кадрите се
компенсират; като точки, натрупани от 80 кадъра (както беше преди), те даваха груби, раирани повърхности с ръбове и
кутия излизаше с една трета по-плоска. Работи като собствен процес (стъпка "estimating depth"): python depth.py
<папка с изображения> <inputs.npz> <out.npz> [<crops.npz> [light]] (light: с най-малко памет, за втори опит).
inputs.npz: R (n,3,3), t (n,3), K (n,4) fx fy cx cy,
names (n,), masks_<i> (uint8, всякакъв размер), refs (m,3) световни точки върху повърхността на предмета,
ref_weights (m,), probes (k,3) световни точки вътре в обвивката, margin (световни единици), agree (нивото на
обвивката). out.npz: limit (k,) най-големият дял на обвивката за всяка проба (вижте mesh.visual_hull), fits:
напаснати кадри, used: дали това стига за издълбаване (иначе limit е изцяло 1). crops.npz (незадължително):
изрязването с дълбочина на всеки кадър за app/fuse.py: disp_<i>, box_<i> (x0, y0, x1, y1), inner_<i>, tone_<i>
(сивото на изрязването)."""

import gc
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

if __package__:
    from . import multiview as MV
    from . import parallel as PAR
else:  # изпълнение като скрипт (fuse.py и motion.py го импортират като част от пакета)
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from app import multiview as MV
    from app import parallel as PAR

# Най-добрият изтеглен: Depth Anything V2 Large, Base, Small. Small прави боята релеф: черните нарисувани очи на
# фигурка излизаха ясни вдлъбнатини с ръб, печатът по метал - изпъкнал; при Base лицето е почти гладко, а косата и
# стойката - по-чисти (около 3 пъти по-бавен, 390 MB). Large вижда дребния релеф, който Base размазва: на монета от 2
# евро лицето, брадата и надписите излизат изпъкнали, а при Base - едно петно; портовете на външна батерия са с ясни
# стени (2026-12-09). Още около 3 пъти по-бавен (13 с на изрязване на лаптопа) и 1,3 GB. Лицензът на Base и Large е
# CC BY-NC 4.0 (нетърговска употреба), на Small - Apache 2.0. Облачният Depth Anything 3 на Roboflow не става:
# закръгля дълбочината до 1/49 (24-95 нива на кадър).
MODELS = Path(__file__).resolve().parent.parent / "tools" / "depth"
CHOICES = [MODELS / f"depth_anything_v2_{size}.onnx" for size in ("large", "base", "small")]
MODEL = Path(os.environ.get("DEPTH_MODEL") or next((p for p in CHOICES if p.exists()), CHOICES[-1]))
MODEL_URL = "https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model.onnx"
# Дългата страна на изрязването на предмета, подадено на мрежата. Обучена е на 518, но приема всякакво кратно на 14:
# при 784 листата по основата на Фродо, стъпалата и ръбът на меча излизат по-ситни, а слятата повърхност - малко
# по-ясна около краката, без нищо да се влоши; на лаптопа около 10% по-бавно на изрязване (2026-11-17). 1036 не добави
# видимо повече за 6 пъти времето. Недостиг на памет: parallel.each_model минава на един модел наведнъж.
SIZE = 784
MAX_SIDE = 1920  # кадрите първо се смаляват до това (вижте predict)
MAX_ERROR = 0.05  # медианна относителна грешка на дълбочината при напасване на кадър; по-лошите кадри отпадат
# От размера на предмета: колко зад точка кадрите трябва да виждат повърхността средно, за да я издълбаят.
# Напасванията се разминават с няколко десети от процента от разстоянието (0,2-1% при кутия).
CARVE_MARGIN = 0.03
MAX_CARVE = 0.3  # дял от обема на обвивката, който издълбаването може да премахне; повече означава грешно напасване
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])


def session():
    import onnxruntime as ort

    if not MODEL.exists():
        raise SystemExit(f"Depth model missing: {MODEL}. Run the setup again (it downloads {MODEL_URL}).")
    return ort.InferenceSession(str(MODEL), PAR.onnx_options(), providers=["CPUExecutionProvider"])


def disparity(sess, crop: Image.Image, size: int = SIZE) -> np.ndarray:
    """Относителна обратна дълбочина (по-голямо = по-близо) при размера на изрязването; size: колко едро го вижда
    моделът (по-малко: по-малко памет)."""
    w, h = crop.size
    s = size / max(w, h)
    iw, ih = max(14, round(w * s / 14) * 14), max(14, round(h * s / 14) * 14)
    a = (np.asarray(crop.convert("RGB").resize((iw, ih), Image.BICUBIC), np.float32) / 255 - MEAN) / STD
    d = sess.run(None, {sess.get_inputs()[0].name: a.transpose(2, 0, 1)[None].astype(np.float32)})[0][0]
    return np.asarray(Image.fromarray(d.astype(np.float32)).resize((w, h), Image.BILINEAR))


def front_depths(Xc: np.ndarray, w: np.ndarray, fx, fy, cx, cy, box, cell=6):
    """Проектира точки в пространството на камерата; за всеки квадрат от `cell` пиксела пази само най-близката
    (видимата повърхност). Връща u, v, z и теглото на запазените точки в кутията (x0, y0, x1, y1)."""
    x0, y0, x1, y1 = box
    z = Xc[:, 2]
    ok = z > 1e-9
    u = fx * Xc[ok, 0] / z[ok] + cx
    v = fy * Xc[ok, 1] / z[ok] + cy
    z, w = z[ok], w[ok]
    inside = (u >= x0) & (v >= y0) & (u < x1) & (v < y1)
    u, v, z, w = u[inside], v[inside], z[inside], w[inside]
    if len(z) == 0:
        return u, v, z, w
    key = (v // cell).astype(np.int64) * 100_000 + (u // cell).astype(np.int64)
    order = np.lexsort((z, key))
    first = np.r_[True, key[order][1:] != key[order][:-1]]
    zmin = np.minimum.reduceat(z[order], np.flatnonzero(first))
    zmin_per_point = np.empty(len(z))
    zmin_per_point[order] = np.repeat(zmin, np.diff(np.r_[np.flatnonzero(first), len(z)]))
    near = z <= zmin_per_point * 1.01
    return u[near], v[near], z[near], w[near]


def fit_scale(d: np.ndarray, inv_z: np.ndarray, w: np.ndarray):
    """inv_z ~ a d + b, устойчиво (итеративно отпадат най-лошите 30%). Връща (a, b) и медианната относителна грешка на
    дълбочината. (Пробван беше наклон през изрязването: по-гладки слоеве, но точките пасваха по-зле на очертанията.)
    Най-малките квадрати са написани изрично, защото това работи върху много кадри наведнъж (app/parallel.py)."""
    d, inv_z, w = np.asarray(d, np.float64), np.asarray(inv_z, np.float64), np.asarray(w, np.float64)
    keep = np.ones(len(d), bool)
    coef = np.zeros(2)
    for _ in range(6):
        dk, yk, wk = d[keep], inv_z[keep], w[keep]
        s, sd, sy = wk.sum(), (wk * dk).sum(), (wk * yk).sum()
        sdd, sdy = (wk * dk * dk).sum(), (wk * dk * yk).sum()
        det = s * sdd - sd * sd
        # Всичко е с еднаква дълбочина: няма наклон за намиране (a <= 0 значи за извикващите, че няма напасване).
        if det > 1e-12 * s * sdd:
            coef = np.array([(s * sdy - sd * sy) / det, (sdd * sy - sd * sdy) / det])
        else:
            coef = np.array([0.0, sy / max(s, 1e-12)])
        r = np.abs(coef[0] * d + coef[1] - inv_z)
        keep = r <= np.percentile(r, 70)
    pred = coef[0] * d[keep] + coef[1]
    rel = np.abs(1 / np.maximum(pred, 1e-12) - 1 / inv_z[keep]) * inv_z[keep]
    return coef, float(np.median(rel)) if len(rel) else 1.0


@dataclass
class Frame:
    """Изрязването на предмета от един кадър: какво вижда мрежата и какво връща. Масивите покриват само кутията."""

    box: tuple[int, int, int, int]  # x0, y0, x1, y1 в изображението
    disp: np.ndarray  # (h, w) изход на мрежата
    inner: np.ndarray  # (h, w) пиксели на предмета доста навътре от очертанието
    R: np.ndarray
    t: np.ndarray
    K: np.ndarray
    tone: np.ndarray | None = None  # (h, w) сивото на изрязването, 0-255 (за app/fuse.py: вижте FIELD_TONES там)
    tight: tuple[int, int, int, int] | None = None  # кутията на самия предмет, без полето около нея


def predict(sess, image: Image.Image, mask: np.ndarray, R, t, K) -> Frame | None:
    # Кадри над MAX_SIDE (4K видео, пазено за текстурата) се смаляват заедно с камерата си: мрежата така или иначе
    # вижда SIZE пиксела, а изрязването на всеки напаснат кадър остава в паметта.
    s = MAX_SIDE / max(image.size)
    if s < 1:
        image = image.resize((max(1, round(image.size[0] * s)), max(1, round(image.size[1] * s))), Image.BILINEAR)
        K = np.asarray(K, float) * s  # fx fy cx cy
    W, H = image.size
    m = np.asarray(Image.fromarray(mask).resize((W, H), Image.BILINEAR)) > 127
    if m.sum() < 400:
        return None
    ys, xs = np.nonzero(m)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    pad = int(0.2 * max(x1 - x0, y1 - y0))
    bx0, by0, bx1, by1 = box = (max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad))
    # Ръбовете на дълбочината се размазват към фона: използват се само пиксели доста навътре от очертанието.
    erode = max(2, int(0.02 * max(x1 - x0, y1 - y0)))
    inner = ndimage.binary_erosion(m[by0:by1, bx0:bx1], iterations=erode)
    crop = image.crop(box)
    disp = disparity(sess, crop) if sess is not None else None  # None: идва после, от всички кадри (app/multiview.py)
    tight = tuple(int(v) for v in (x0, y0, x1, y1))
    return Frame(box, disp, inner, R, t, K, np.asarray(crop.convert("L")), tight)


def together(photos: list[Path], masks: list, R, t, K, most: int = MV.GROUP) -> list | None:
    """Изрязванията на всички кадри (None, където няма предмет) с дълбочина от Depth Anything 3, или None: няма го или
    не е успял (тогава Depth Anything V2, кадър по кадър). most: кадрите наведнъж; при недостиг на памет - по-малко."""
    if not MV.ready() or len(photos) < 3:
        return None

    def load(i):
        with Image.open(photos[i]) as im:
            s = MAX_SIDE / max(im.size)
            im = im.convert("RGB")
            if s < 1:
                im = im.resize((max(1, round(im.size[0] * s)), max(1, round(im.size[1] * s))), Image.BILINEAR)
            return np.asarray(im)

    def one(i):
        with Image.open(photos[i]) as im:
            return predict(None, im, masks[i], R[i], t[i], K[i])

    frames = PAR.each(one, range(len(photos)))
    on = [i for i, f in enumerate(frames) if f is not None]
    if len(on) < 3:
        return None
    got = None
    while got is None:
        try:
            got = MV.disparities(lambda k: load(on[k]), [frames[i].tight for i in on], [frames[i].box for i in on],
                                 [np.asarray(frames[i].R) for i in on], [np.asarray(frames[i].t) for i in on],
                                 [frames[i].K for i in on], most)  # fmt: skip
        except Exception as e:  # noqa: BLE001 (без него сканирането продължава с другия модел)
            less = (most + 1) // 2 if PAR.out_of_memory(e) else 0
            print(f"Depth Anything 3 failed with {most} frames together ({e!r}): "
                  + ("again with fewer" if less >= MV.FEWEST else "one frame at a time with Depth Anything V2"), flush=True)  # fmt: skip
        gc.collect()  # извън except: дотук грешката държеше мрежата и за следващия опит нямаше памет
        if got is None:
            if less < MV.FEWEST:
                return None
            most = less
    for i, d in zip(on, got):
        frames[i].disp = d
    return frames


def fit(f: Frame, refs: np.ndarray, ref_w: np.ndarray):
    """(a, b) на кадъра от опорните точки, които вижда. None, ако не пасват."""
    fx, fy, cx, cy = f.K
    x0, y0, _, _ = f.box
    u, v, z, w = front_depths(PAR.turned(refs, f.R) + f.t, ref_w, fx, fy, cx, cy, f.box)
    r, c = v.astype(int) - y0, u.astype(int) - x0
    on = f.inner[r, c] if len(u) else np.zeros(0, bool)
    if on.sum() < 50:
        return None, f"{int(on.sum())} reference points"
    coef, err = fit_scale(f.disp[r[on], c[on]], 1 / z[on], w[on])
    if coef[0] <= 0 or err > MAX_ERROR:
        return None, f"poor fit (error {err:.1%})"
    return coef, f"error {err:.1%}"


def fit_frames(photos: list[Path], masks: list, R, t, K, refs: np.ndarray, ref_w: np.ndarray,
               seen: dict | None = None, frames: list | None = None):  # fmt: skip
    """Изрязването с дълбочина на всеки кадър и мащабът му (a, b), напаснат към известните точки, за напаснатите
    кадри. seen: ако е дадено, получава изрязването на всеки кадър с предмет по индекс (напаснат или не).
    frames: изрязванията, ако вече са готови (вижте together)."""

    def one(sess, i):
        p = photos[i]
        if frames is not None:
            f = frames[i]
        else:
            with Image.open(p) as im:
                f = predict(sess, im, masks[i], R[i], t[i], K[i])
        if f is None:
            print(f"{i + 1}/{len(photos)} {p.name}: no object", flush=True)
            return None, None
        coef, msg = fit(f, refs, ref_w)
        print(f"{i + 1}/{len(photos)} {p.name}: {msg}", flush=True)
        return f, coef

    fits = []
    todo = range(len(photos))
    done = PAR.each(lambda i: one(None, i), todo) if frames is not None else PAR.each_model(session, one, todo)
    for i, (f, coef) in enumerate(done):
        if f is not None and seen is not None:
            seen[i] = f
        if coef is not None:
            fits.append((f, coef))
    print(f"depth fits {len(fits)} of {len(photos)} frames", flush=True)
    return fits


def enough(fits: list, n_frames: int) -> bool:
    """Дали дълбочината пасва на достатъчно кадри, за да ѝ се вярва (истинска колонка: 79 от 80; едноцветни изкуствени
    изображения: 14)."""
    return len(fits) >= max(3, n_frames / 2)


def carve_limit(fits: list, points: np.ndarray, margin: float, agree: float) -> np.ndarray:
    """За световни точки в обвивката: най-големият им дял в нея. Определя се от това колко зад всяка точка кадрите,
    които я виждат (доста навътре от очертанието), виждат повърхността средно, всеки ограничен до 2 граници, за да
    не може един лош кадър да издълбае сам: `agree` (нивото на обвивката) при границата, плътно пред нея и спадане
    до празно отвъд нея. Гласуват и кадрите, виждащи повърхността пред точка (за разлика от измерените точки на
    mesh.free_space_limit): AI дълбочината е твърде груба, за да се издълбава само с гледащите кадри, което
    разваляше вътрешността на чаша. Точки, видени от под 3 кадъра, запазват 1. Гладко между точките, така че и
    издълбаната повърхност е гладка (да/не за всеки воксел оставяше тераси)."""
    seen = np.zeros(len(points), np.int32)
    behind = np.zeros(len(points))
    for f, (a, b) in fits:
        fx, fy, cx, cy = f.K
        x0, y0, x1, y1 = f.box
        Xc = points @ f.R.T + f.t
        z = Xc[:, 2]
        ok = np.flatnonzero(z > 1e-9)
        c = np.floor(fx * Xc[ok, 0] / z[ok] + cx - x0).astype(np.int64)
        r = np.floor(fy * Xc[ok, 1] / z[ok] + cy - y0).astype(np.int64)
        inb = (c >= 0) & (r >= 0) & (c < x1 - x0) & (r < y1 - y0)
        ok, c, r = ok[inb], c[inb], r[inb]
        on = f.inner[r, c]
        ok, c, r = ok[on], c[on], r[on]
        inv = a * f.disp[r, c] + b
        seen[ok] += 1
        far = 1 / np.maximum(inv, 1e-9) - z[ok]  # колко отвъд точката този кадър вижда повърхността
        behind[ok] += np.where(inv > 1e-9, np.clip(far, -2 * margin, 2 * margin), 2 * margin)
    mean = behind / np.maximum(seen, 1)
    share = agree + (margin - mean) * (1 - agree) / (0.2 * margin)
    return np.where(seen >= 3, np.clip(share, 0, 1), 1.0)


def save_crops(path: Path, seen: dict, prior: bool = False) -> None:
    """Изрязванията с дълбочина на кадрите за app/fuse.py (който ги напасва към картите на дълбочината на OpenMVS).
    prior: дълбочината е от всички кадри заедно и измереното се проверява по нея (fuse.PRIOR_NEAR)."""
    arrays = {"prior": np.array(prior)}
    for i, f in seen.items():
        arrays |= {f"disp_{i}": f.disp.astype(np.float32), f"box_{i}": np.array(f.box), f"inner_{i}": f.inner}
        if f.tone is not None:
            arrays[f"tone_{i}"] = f.tone
    np.savez(path, **arrays)


def main(images: Path, inputs: Path, out: Path, crops: Path | None = None, light: bool = False):
    z = np.load(inputs)
    names = [str(n) for n in z["names"]]
    masks = [z[f"masks_{i}"] for i in range(len(names))]
    seen = {} if crops is not None else None
    photos = [images / n for n in names]
    if light:
        PAR.MODELS = 1
    frames = together(photos, masks, z["R"], z["t"], z["K"], MV.FEWEST if light else MV.GROUP)
    fits = fit_frames(photos, masks, z["R"], z["t"], z["K"], z["refs"], z["ref_weights"], seen, frames)
    if crops is not None:
        save_crops(crops, seen, frames is not None)
    used = enough(fits, len(names))
    probes = z["probes"]
    limit = carve_limit(fits, probes, float(z["margin"]), float(z["agree"])) if used else np.ones(len(probes))
    np.savez(out, limit=limit.astype(np.float32), fits=len(fits), used=used)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:5]), light="light" in sys.argv[5:])
