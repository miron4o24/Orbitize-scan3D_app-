"""Релефът по плоските горно и долно лице на детайла (портретът и картата на монета, надпис на табелка), от снимките
отгоре и отдолу. Детайлът се строи от измерени очертания (CadQuery), а релефът не е размер, затова влиза само в STL
файла и в прегледа; STEP файлът и part.py остават чистият измерен детайл (service.build).

AI дълбочината (app/depth.py, Depth Anything V2) вижда дребната височина по лицето: на монета от 2 евро лицето,
брадата и надписите излизат изпъкнали. От нея остава само дребното спрямо самото лице (без наклона на снимката и без
ръба на детайла), а височината в мм не може да се измери от снимка: релефът се мащабира до оценка (AMPLITUDE). Лице без
релеф (гладко, само с цвят или печат) не се променя, ако сенките не го доказват (shading); приложението обаче иска
релефа винаги ("force", service.relief), защото при равна светлина истинската монета не минава проверката.

Само плоската част на лицето (триъгълниците точно на най-високото или най-ниското Z) се заменя с мрежа от височини, а
заоблените ръбове, скосяванията и отворите остават точно както са построени. Булевите операции са с manifold3d:
резултатът винаги е затворено тяло за печат.

Отделен процес (като build.py): python -m app.cad.relief <заявка.json>; заявката: {"stl": път, "out": път, "faces":
[{"name", "side": "+" или "-", "A": 2 x 3 от мм на изгледа отгоре към пиксели на снимката, "photo": път, "size": [ш, в]
на снимката, за която е A (смалената, vision.load), "cache": път}], "force": релефът и без проверката по сенките}.
Отпечатва отчета като JSON."""

import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

RES = 240  # точки на мрежата по по-дългата страна на плоското лице
# Височините по-широки от толкова (от по-дългата страна) са наклонът на снимката, не релеф. На монетата: при 6% лицето
# на портрета беше едно изпъкнало петно с ров около него, при 3% се виждат косата и надписите, при 2% - и шумът.
DETAIL = 0.03
EDGE = 0.035  # релефът изчезва плавно в толкова (от по-късата страна) до ръба на плоското лице и до отворите
# Височината на релефа: толкова от по-късата страна на лицето, между мм, и не повече от THICK от дебелината. Монета от
# 27 мм: 0,4 мм, ключ: 0,35 мм. Преди 0,15 мм: под един слой при печат, на ключа не се виждаше нищо (2026-12-10).
AMPLITUDE = (0.015, 0.3, 1.0)
THICK = 0.25
# Толкова (от по-дългата страна на лицето) навътре от ръба и отворите моделът за дълбочина смесва детайла с масата
# зад него: тъмни ями по зъбите на ключа, които взимаха целия релеф. Там е гладко (височината е най-близката отвътре,
# за да не влиза ивицата в изглаждането), а релефът започва плавно след нея.
BAND = 0.02
LOCAL, FLOOR = 0.08, 0.35
# Истински релеф или измислен от печата (виж shading), само по вътрешната част на лицето (GATE_EDGE от по-късата
# страна от ръба навътре: там и при гладко лице има ивици от заоблените ръбове и сянката). Напасването е главното:
# монети (20 евроцента, 2 евро) 0,16-0,41; пи от пластмаса, шперплат, куки, USB със стикери, поставка с карта:
# най-много 0,08 (2026-12-10, 13 сканирания). Делът скача при гладко лице (0,1 до 1,0 според ивицата) и е само
# предпазител срещу печат (яркостта следва самите височини); монетата от 20 евроцента: 0,53. При съмнение гладко.
# При равна светлина и истинска монета не минава (20 евроцента, 10 декември: напасване 0,007, а дълбочината ясно показва
# картата и цифрите): затова приложението иска релефа винаги ("force"), а го изключва потребителят.
MIN_SHARE, MIN_FIT, GATE_EDGE = 0.4, 0.1, 0.08
# Височините се делят на този персентил и се смекчават (tanh): високото остава високо, без плато и отвесна стена.
SPREAD, COMPRESS = 97, "tanh"
FLAT = 1e-4  # мм: триъгълник на лицето е на най-високото Z с точност толкова


def flat_region(mesh, top: bool):
    """Плоската част на горното (или долното) лице като shapely многоъгълник в XY и Z на лицето; None без такава."""
    from shapely.ops import unary_union
    from shapely.geometry import Polygon

    z = mesh.bounds[1][2] if top else mesh.bounds[0][2]
    tri = mesh.triangles
    n = mesh.face_normals[:, 2]
    on = (np.abs(tri[:, :, 2] - z).max(1) < FLAT) & ((n > 0.999) if top else (n < -0.999))
    if not on.any():
        return None, z
    region = unary_union([Polygon(t[:, :2]) for t in tri[on]]).buffer(0)
    return (region if region.area > 0 else None), z


def heights(image: Image.Image, A: np.ndarray, region, depth_fn, cache: Path | None = None):
    """Височините по мрежа върху плоското лице: (xs, ys, h от -1 до 1, тежест 0..1, (дял, напасване) от shading).
    h > 0: изпъкнало (към снимащия телефон, тоест навън от лицето)."""
    import shapely

    x0, y0, x1, y1 = region.bounds
    step = max(x1 - x0, y1 - y0) / RES
    xs = np.arange(x0, x1 + step / 2, step)
    ys = np.arange(y0, y1 + step / 2, step)
    X, Y = np.meshgrid(xs, ys)
    px = A[0, 0] * X + A[0, 1] * Y + A[0, 2]
    py = A[1, 0] * X + A[1, 1] * Y + A[1, 2]
    W, H = image.size
    pad = 0.04 * max(px.max() - px.min(), py.max() - py.min())
    box = (max(0, int(px.min() - pad)), max(0, int(py.min() - pad)), min(W, int(px.max() + pad) + 1),
           min(H, int(py.max() + pad) + 1))  # fmt: skip
    disp = None
    if cache is not None and cache.exists():
        z = np.load(cache)
        # и размерът на снимката: запазените преди поправката на размера (без "size") са от отместено място
        if tuple(z["box"]) == box and "size" in z and tuple(z["size"]) == image.size:
            disp = z["disp"]
    if disp is None:
        disp = np.asarray(depth_fn(image.crop(box)), np.float32)
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache, disp=disp, box=np.array(box), size=np.array(image.size))
    d = ndimage.map_coordinates(disp, [py - box[1], px - box[0]], order=1, mode="nearest")
    pts = shapely.points(X.ravel(), Y.ravel())
    inside = shapely.contains(region, pts).reshape(X.shape)
    dist = shapely.distance(region.boundary, pts).reshape(X.shape)
    band = BAND * max(x1 - x0, y1 - y0)
    solid = inside & (dist >= band)
    if solid.sum() >= 100:
        _, (iy, ix) = ndimage.distance_transform_edt(~solid, return_indices=True)
        d = d[iy, ix]
    else:
        band = 0.0
    edge = EDGE * min(x1 - x0, y1 - y0)
    t = np.clip((dist - band) / edge, 0, 1) * inside
    w = t * t * (3 - 2 * t)  # плавно от 0 на ръба до 1 навътре
    core = w > 0.99
    if core.sum() < 100:
        return xs, ys, np.zeros_like(d), w, (0.0, 0.0)
    m = inside.astype(float)
    sig = DETAIL * max(len(xs), len(ys))

    def detail(a, smooth=0.0):
        low = ndimage.gaussian_filter(a * m, sig) / np.maximum(ndimage.gaussian_filter(m, sig), 1e-6)
        if not smooth:
            return a - low
        return ndimage.gaussian_filter((a - low) * m, smooth) / np.maximum(ndimage.gaussian_filter(m, smooth), 1e-6)

    r = detail(d, 0.7)
    s = float(np.percentile(np.abs(r[core]), SPREAD)) or 1.0
    # Мащабът и според околността (LOCAL от по-дългата страна): плиткият надпис до дълбоките канали на ключа иначе
    # оставаше почти гладък. Не по-малко от FLOOR от общия, за да не се надува шумът по гладкото.
    loc = np.sqrt(ndimage.gaussian_filter(r * r * w, LOCAL * max(len(xs), len(ys)))
                  / np.maximum(ndimage.gaussian_filter(w, LOCAL * max(len(xs), len(ys))), 1e-6))
    s = np.maximum(2.5 * loc, FLOOR * s)
    h = (np.clip(r / s, -1, 1) if COMPRESS == "clip" else np.tanh(r / s)) * inside
    gray = np.asarray(image.convert("L"), np.float64)
    bright = detail(ndimage.map_coordinates(gray, [py, px], order=1, mode="nearest"))
    inner = inside & (dist >= GATE_EDGE * min(x1 - x0, y1 - y0))
    return xs, ys, h, w, (shading(bright, h, inner) if inner.sum() >= 100 else (0.0, 0.0))


def shading(bright: np.ndarray, h: np.ndarray, core: np.ndarray) -> tuple[float, float]:
    """Дали височините са истински релеф: (дял, напасване). Релеф от един цвят (метал на монета) се вижда по сенките:
    яркостта следва наклона на повърхността (светлината пада от едната страна на всяка издатина). Когато моделът за
    дълбочина бърка цвета с височина (печат, стикер, дърворезба, гладко лице с петна), яркостта следва самите
    височини. Напасване: колко от дребната яркост обясняват наклонът и височината заедно (R2); дял: колко от това е
    само от наклона."""

    def fit(cols):
        M = np.c_[np.stack([c[core] for c in cols], 1), np.ones(int(core.sum()))]
        y = bright[core]
        coef, *_ = np.linalg.lstsq(M, y, rcond=None)
        return 1.0 - float((y - M @ coef).var() / max(float(y.var()), 1e-12))

    gy, gx = np.gradient(h)
    alone, both = fit([h]), fit([h, gx, gy])
    return float((both - alone) / max(both, 1e-9)), float(fit([gx, gy]))


def to_manifold(vertices: np.ndarray, faces: np.ndarray):
    import manifold3d as mf

    return mf.Manifold(mf.Mesh(vert_properties=np.asarray(vertices, np.float32),
                               tri_verts=np.asarray(faces, np.uint32)))  # fmt: skip


def grid_solid(xs: np.ndarray, ys: np.ndarray, top: np.ndarray, bottom: float):
    """Затворено тяло: отдолу равно на `bottom`, отгоре височините `top` (ys x xs)."""
    nx, ny = len(xs), len(ys)
    X, Y = np.meshgrid(xs, ys)
    n = nx * ny
    v = np.r_[np.c_[X.ravel(), Y.ravel(), top.ravel()], np.c_[X.ravel(), Y.ravel(), np.full(n, bottom)]]
    i = np.arange(n).reshape(ny, nx)
    a, b, c, d = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, 1:].ravel(), i[1:, :-1].ravel()
    up = np.r_[np.c_[a, b, c], np.c_[a, c, d]]
    down = up[:, ::-1] + n
    ring = np.r_[i[0, :], i[1:, -1], i[-1, -2::-1], i[-2:0:-1, 0]]  # обратно на часовника, гледано отгоре
    p, q = ring, np.roll(ring, -1)
    walls = np.r_[np.c_[p + n, q + n, q], np.c_[p + n, q, p]]
    return to_manifold(v, np.r_[up, down, walls])


def prism(region, z0: float, z1: float):
    """Многоъгълникът (shapely, с отворите) изтеглен от z0 до z1."""
    import manifold3d as mf
    from shapely.geometry import MultiPolygon
    from shapely.geometry.polygon import orient

    polys = region.geoms if isinstance(region, MultiPolygon) else [region]
    rings = []
    for p in polys:
        p = orient(p, 1.0)  # външният обратно на часовника, отворите по часовника
        rings.append(np.asarray(p.exterior.coords[:-1], float))
        rings += [np.asarray(h.coords[:-1], float) for h in p.interiors]
    return mf.Manifold.extrude(mf.CrossSection(rings), z1 - z0).translate((0, 0, z0))


SLIM = 0.005  # мм: толкова може да се мести повърхността при олекотяване (слой на принтер е 0,1-0,2 мм)


def slim(meshes: list):
    """Затворените тела (trimesh, мм) като едно тяло без излишни триъгълници, или None, ако не излиза затворено.
    Заобляне от 0,1 мм по гладко очертание излизаше от OpenCascade с 1,1 милиона триъгълника (GLB 33 MB в телефона);
    с SLIM остават 19 000 и обемът се променя с 0,02%. Допрените тела (капачка и тяло) споделяха стената помежду си и
    моделът не минаваше за затворен: обединени, стената вътре изчезва."""
    import manifold3d as mf
    import trimesh

    try:
        solids = [to_manifold(m.vertices, m.faces) for m in meshes]
        whole = mf.Manifold.batch_boolean(solids, mf.OpType.Add) if len(solids) > 1 else solids[0]
        want = sum(abs(float(m.volume)) for m in meshes)
        for tol in (SLIM, SLIM / 5, 0.0):  # при запис като STL близки върхове могат да се слеят: по-малко олекотяване
            got = (whole.simplify(tol) if tol else whole).to_mesh()
            out = trimesh.Trimesh(np.asarray(got.vert_properties)[:, :3], np.asarray(got.tri_verts), process=False)
            if len(out.faces) and abs(float(out.volume) - want) < 0.01 * want and closed_after_save(out):
                return out
    except (ValueError, RuntimeError):
        pass
    return None


def amplitude(region, thickness: float) -> float:
    x0, y0, x1, y1 = region.bounds
    k, lo, hi = AMPLITUDE
    return float(min(max(k * min(x1 - x0, y1 - y0), lo), hi, THICK * thickness))


LAYOUTS = (("air", 0.01, 0.005), ("slab", 0.0, 0.0), ("air", 0.0, 0.0), ("slab", 0.01, 0.005))  # виж emboss
# Ако нито едно подреждане не остане затворено след записа (два върха на релефа, слети в STL: ръб на 4 триъгълника),
# височините се побутват с толкова от височината на релефа (под микрон) и пак: случайното съвпадение изчезва.
JITTER, JITTER_SEEDS = 1e-3, (1, 2, 3)


def emboss(mesh, top: bool, xs, ys, h, w, a: float):
    """Плоската част на лицето заменена с височините h * a (мм, навън от лицето): нов trimesh или None, ако не излиза
    затворено тяло. Булевите операции на manifold3d дават затворено тяло, но върхове на няколко милионни от мм един от
    друг (ръбът на заменената част) се сливат при записа на STL и тялото се отваря. Затова няколко подреждания (само
    въздухът над повърхността или целият слой; ръбът точно по лицето или 10 микрона навътре и 5 по-ниско) и първото,
    което остава затворено и след записа и прочитането на STL."""
    import trimesh

    if not top:  # долното лице: огледално по Z, същото като горното, и обратно
        flip = np.diag([1.0, 1.0, -1.0, 1.0])
        m = mesh.copy()
        m.apply_transform(flip)
        got = emboss(m, True, xs, ys, h, w, a)
        return None if got is None else got.apply_transform(flip)
    region, z = flat_region(mesh, True)
    if region is None:
        return None
    t = a + 0.05  # толкова под лицето се заменя (вдлъбнатото стига до a)
    body = to_manifold(mesh.vertices, mesh.faces)
    for kind, inset, sink in LAYOUTS:
        inner = region.buffer(-inset) if inset else region
        if inner.is_empty:
            continue
        zone = prism(inner, z - t, z + a + 1.0)
        surface = grid_solid(xs, ys, z + h * w * a - sink * (1 - w), z - t - 1.0)
        out = (body - zone) + (surface ^ zone) if kind == "slab" else (body - (zone - surface)) + (surface ^ zone)
        got = out.to_mesh()
        res = trimesh.Trimesh(np.asarray(got.vert_properties)[:, :3], np.asarray(got.tri_verts), process=False)
        if closed_after_save(res):
            return res
    return None


def closed_after_save(mesh) -> bool:
    """Тялото е затворено и след запис като STL и прочитане (както го отваря програмата за печат)."""
    import io

    import trimesh

    back = trimesh.load(io.BytesIO(mesh.export(file_type="stl")), file_type="stl", force="mesh")
    return bool(back.is_watertight and back.is_volume)


def run(req: dict, depth_fn=None) -> dict:
    """Релефът по лицата от заявката (виж горе); записва STL в req["out"]. Отчетът: за всяко лице дали е с релеф."""
    import trimesh

    if depth_fn is None:
        from .. import depth as DP

        sess = None

        def depth_fn(crop):
            nonlocal sess
            sess = sess or DP.session()
            return DP.disparity(sess, crop)

    mesh = trimesh.load(req["stl"], force="mesh")
    thickness = float(mesh.extents[2])
    report = []
    for f in req["faces"]:
        top = f["side"] == "+"
        region, _ = flat_region(mesh, top)
        if region is None:
            report.append({"name": f["name"], "relief": False, "why": "no flat face"})
            continue
        image = Image.open(f["photo"])
        from PIL import ImageOps

        image = ImageOps.exif_transpose(image).convert("RGB")
        size = tuple(int(v) for v in f.get("size") or ())
        if len(size) == 2 and image.size != size:  # A е в пикселите на смалената снимка (vision.load: 2400), не на
            image = image.resize(size, Image.LANCZOS)  # оригинала; иначе релефът се взима отместен от детайла
        cache = Path(f["cache"]) if f.get("cache") else None
        xs, ys, h, w, (share, fit) = heights(image, np.asarray(f["A"], float), region, depth_fn, cache)
        a = amplitude(region, thickness)
        used = bool(req.get("force")) or (share >= MIN_SHARE and fit >= MIN_FIT)
        if used:
            got = emboss(mesh, top, xs, ys, h, w, a)
            for seed in JITTER_SEEDS:  # две точки на релефа, слети при записа (монетата от 20 цента, отдолу)
                if got is not None:
                    break
                bump = np.random.default_rng(seed).uniform(-JITTER, JITTER, h.shape) * (h != 0)
                got = emboss(mesh, top, xs, ys, h + bump, w, a)
            used = got is not None
            mesh = got if used else mesh
        report.append({"name": f["name"], "relief": used, "shading": round(share, 2), "fit": round(fit, 3),
                       "height_mm": round(a, 3)})  # fmt: skip
    if any(f["relief"] for f in report):
        mesh = slim([mesh]) or mesh
    mesh.export(req["out"])
    return {"faces": report, "watertight": bool(mesh.is_watertight)}


if __name__ == "__main__":
    print(json.dumps(run(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))), ensure_ascii=False))
