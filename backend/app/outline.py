"""AI моделът на Pro от цялото видео (app/ai.py, метод "single"): очертанията на предмета, изрязани с AI във всеки
кадър, измерената между кадрите дълбочина и AI дълбочината, слети в тях, и снимките като текстура. Решаващият
алгоритъм разполага кадрите (COLMAP); търсачът на предмета (app/segment.py) и MobileSAM с подсказки от 3D
(app/refine.py) изрязват предмета от всеки; формата от очертанията е това, което е вътре в предмета в (почти) всеки
кадър (обвивка от очертанията), върху фина мрежа. Само очертанията дават гладка бучка (основата на фигура е могила,
без ръце и гънки), затова измерената между кадрите дълбочина (OpenMVS) и AI дълбочината (app/depth.py) се сливат в
нея (app/fuse.py), както при експресно сканиране: ръб на основа, ръце, крака, гънки, вълни в косата. След това
текстурата от снимки (app/texture.py) показва всеки нарисуван детайл, както е заснет. Предположението на TripoSR от
един кадър (app/single3d.py) беше пробвано като източник на вдлъбнатините, напаснато между камерите: при фигура то
измисли второ лице и куха основа, затова е само резервен вариант, когато кадрите не могат да се разположат.
Координати: световни (на камерите, COLMAP) и на облака (света, завъртян с to_up, z нагоре, като Cloud от
app/mesh.py)."""

from dataclasses import replace
from pathlib import Path
from typing import Callable

import numpy as np
import trimesh
from PIL import Image
from scipy import ndimage

from . import mesh as M
from . import parallel as PAR
from . import pipeline as P
from . import segment as S

# Кадрите се коригират, съпоставят и сливат по дълбочина при този размер, с такава ширина на клетките на сливането (от
# размера), както при пълно сканиране. Спрямо 1280 и 0,4% при експресно сканиране върху същите кадри (сървър,
# 2026-11-04): етикетът и ръбовете на дрелка и лицето и надписът на фигура излязоха видимо по-остри.
SIDE = 1920
VOXEL = 0.0025
CELLS = 192  # мрежата на формата от очертанията: по-фина от 160 при сканиране (при неуспешно сливане тя е повърхността на модела)
# Воксел е вътре, когато този дял от кадрите, които го показват, го има в предмета: с очертания, уточнени с MobileSAM,
# всички без един на 20 (фигура, 18 кадъра: очертанията на формата се припокриват 97% с тези на кадрите, спрямо 87%
# при снизходителните 0,75 на сканиране, които оставяха тънкото ѝ тяло дебело); само с маските на търсача на предмета:
# 0,75 като при сканиране.
AGREE_SHARP = 0.95
# Използва се този от дяловете (до заявения), чиято форма е най-вярна на очертанията (припокриване): тънка част
# (дръжка на дрелка, 47 кадъра от глобалния алгоритъм) се разминава с очертанието в няколко кадъра и изчезва при 0,95,
# оставяйки батерията като кутия (задача 6509: 76% вярност на очертанията), докато тънкото тяло на фигура остава
# дебело при 0,75.
AGREE_LEVELS = (0.95, 0.9, 0.85, 0.8, 0.75)
# Тънките части, които строгият дял губи (thin_parts): с какви дялове се търсят, с колко (от размера) стърчат, най-малкият
# им обем (дял от формата), по колко на дял и каква част от новото очертание трябва да е предмет на снимките.
THIN_LEVELS = (0.9, 0.8, 0.7, 0.6, 0.5, 0.4)
THIN_OUT = 0.012
# И на по колко пъти повече. При 80% съгласие антената на кола играчка (в 86% от кадрите) се слива с рехава обвивка около
# цялата кола и отпадаше заедно с нея (28% от двете бяха предмет). По-далече от колата обвивката свършва, а антената не.
THIN_FURTHER = (1, 3, 6)
# Толкова стига за намереното по-далече: антената е широка 4 пиксела и само размитият ѝ ръб е една трета от нея (66% от
# новите пиксели бяха предмет), а при рехавата обвивка и другите излишни части са до 35%. Над 50% формата става по-вярна.
THIN_FAR_TRUE = 0.55
THIN_CELLS = 0.0002
THIN_MOST = 12
THIN_TRUE = 0.75
MISFIT = 0.02  # от ширината на предмета в кадъра: толкова встрани е очертанието му, когато камерата е на грешно място (misfits)
MISFIT_TIMES = 4.0  # и поне толкова пъти повече, отколкото при повечето кадри
MISFIT_MOST = 0.2
# Измерването вижда само вътре в маските, затова масата се намира сред точките на решаващия алгоритъм, които виждат
# стаята. Не е масата, когато над този дял от предмета е под нея или когато предметът свършва на толкова (от размера
# му) над нея: далечен под би оставил формата да стигне до него.
TABLE_BELOW = 0.05
TABLE_GAP = 0.08
# Гъстото съпоставяне работи там, където предметът може да бъде в кадъра, толкова (от размера му там) около него:
# очертанието му и където го поставят очертанията на другите, със запълнени дупки (процепът между дръжка и батерия се
# измерва: казва, че пространството е празно). Сливането гледа не повече от 2% от размера извън формата
# (fuse.OUTSIDE), а масата идва от точките на решаващия алгоритъм. Областта при сканиране (segment.dense_area, почти
# целият кадър) заемаше 5 от 14-те минути за дрелка. Времето върви с пикселите.
BAND = 0.06
BAND_CELLS = 96  # мрежата на формата от очертанията за това: грубата стига


def project(X: np.ndarray, R, t, K, scale: float):
    """Пикселни координати (u, v) на световни точки при 1/scale от размера на кадъра и дали са отпред."""
    fx, fy, cx, cy = K
    Xc = PAR.turned(X, np.asarray(R)) + t
    front = Xc[:, 2] > 1e-9
    z = np.where(front, Xc[:, 2], 1.0)
    return (fx * Xc[:, 0] / z + cx) / scale, (fy * Xc[:, 1] / z + cy) / scale, front


def shown(X: np.ndarray, step: float, R, t, K, shape: tuple, scale: int) -> np.ndarray:
    """Очертанието на центровете на воксели X (свят; воксели с ширина `step`) в кадър, при размера на маските му
    (1/scale)."""
    u, v, front = project(X, R, t, K, scale)
    img = np.zeros(shape, bool)
    ui, vi = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
    ok = front & (ui >= 0) & (vi >= 0) & (ui < shape[1]) & (vi < shape[0])
    img[vi[ok], ui[ok]] = True
    depth = float(np.median((PAR.turned(X, np.asarray(R)) + t)[:, 2]))
    gap = int(np.ceil(step * K[0] / depth / scale)) if depth > 0 else 0  # центровете на воксели са на пиксел или повече един от друг
    if gap:
        img = ndimage.binary_closing(img, iterations=gap, border_value=0)
    return ndimage.binary_fill_holes(img)


def overlap(occ: np.ndarray, axes, step: float, to_up: np.ndarray, views: M.Views, masks: list, scale: int) -> float:
    """Средно припокриване (IoU) на очертанията на вътрешните воксели с маските на кадрите: колко вярна им е формата."""
    X = np.stack([axes[k][idx] for k, idx in enumerate(np.nonzero(occ))], -1) @ to_up  # облак -> свят
    if len(X) > 300_000:
        X = X[np.random.default_rng(0).choice(len(X), 300_000, replace=False)]

    def fit(frame):
        R, t, K, m = frame
        a, b = shown(X, step, R, t, K, m.shape, scale), m > 127
        return (a & b).sum() / max(1, (a | b).sum())

    return float(np.mean(PAR.each(fit, zip(views.R, views.t, views.K, masks))))


def misfits(views: M.Views, masks: list, cloud: M.Cloud) -> list[str]:
    """Кадрите, чието очертание се разминава с формата от очертанията на всички: по средата на ръба му с повече от
    MISFIT от ширината на предмета и MISFIT_TIMES колкото при повечето кадри. Камерата им е изместена спрямо предмета,
    макар че фонът съвпада (динозавър: 2 от 46 кадъра, с 3-4%), и режат тънките части (рогата). Най-много MISFIT_MOST от
    кадрите: при повече не се знае кои са верните."""
    found = M.hull_volume(views, masks, S.MASK_SCALE, cloud, cells=BAND_CELLS)
    if found is None:
        return []
    frac, axes, step = found
    tried = {a: overlap(frac >= a, axes, step, cloud.to_up, views, masks, S.MASK_SCALE) for a in AGREE_LEVELS if (frac >= a).any()}
    inside = few(frac >= max(tried, key=tried.get))
    X = np.stack([axes[k][idx] for k, idx in enumerate(np.nonzero(inside))], -1) @ cloud.to_up

    def off(frame):
        R, t, K, m = frame
        m = m > 127
        shape = shown(X, step, R, t, K, m.shape, S.MASK_SCALE)
        frame_edge = np.ones(m.shape, bool)
        frame_edge[1:-1, 1:-1] = False
        rim = shape & ~ndimage.binary_erosion(shape, border_value=1) & ~frame_edge
        if not rim.any() or not m.any():
            return 1.0
        away = ndimage.distance_transform_edt(~m) + ndimage.distance_transform_edt(m) - 1  # пиксели до ръба на маската
        return float(np.median(away[rim]) / np.sqrt(m.sum()))

    far = np.array(PAR.each(off, zip(views.R, views.t, views.K, masks)))
    out = np.flatnonzero(far > max(MISFIT, MISFIT_TIMES * np.median(far)))
    return [views.names[i] for i in out] if len(out) <= MISFIT_MOST * len(far) else []


def thin_parts(frac: np.ndarray, inside: np.ndarray, axes, step: float, to_up: np.ndarray, views: M.Views, masks: list,
               scale: int) -> tuple[np.ndarray, int]:  # fmt: skip
    """(вътрешните воксели с върнатите тънки части, колко са частите). Рог, дръжка или крак с дебелина 2-3% от предмета
    излиза извън очертанието си в няколко кадъра, щом камерите грешат с 1%, и при строг дял изчезва, а при снизходителен
    дебелее всичко друго. Затова при все по-малък дял (THIN_LEVELS) се гледа какво стърчи от формата дотук с повече от
    THIN_OUT и остава само ако там, където то се показва извън нея, кадрите наистина имат предмет: поне THIN_TRUE от
    новите пиксели. После върнатото надебелява, докато повечето нови пиксели още са от предмета."""
    out, parts = inside.copy(), []
    reach = max(2, int(round(THIN_OUT * max(inside.shape))))
    small = max(1, int(THIN_CELLS * inside.sum()))

    def points(o: np.ndarray) -> np.ndarray:
        return np.stack([axes[i][idx] for i, idx in enumerate(np.nonzero(o))], -1) @ to_up

    def new(part: np.ndarray, core: int) -> tuple[int, int]:
        """(колко от пикселите, които part добавя към очертанията на формата, са от предмета на снимките; колко са)."""
        X, Y = points(part), points(few(out))

        def look(frame):
            R, t, K, m = frame
            shape = shown(X, step, R, t, K, m.shape, scale) & ~shown(Y, step, R, t, K, m.shape, scale)
            shape = ndimage.binary_opening(shape, iterations=core) if core else shape  # ивицата по ръба не е от частта
            return int((shape & (m > 127)).sum()), int(shape.sum())

        good, every = np.sum(PAR.each(look, zip(views.R, views.t, views.K, masks)), 0)
        return int(good), int(every)

    def around(where: np.ndarray, box: tuple, k: int, cells: np.ndarray) -> np.ndarray:
        """Вокселите cells до k воксела от where (в кутията box около него)."""
        wide = tuple(slice(max(0, b.start - k), b.stop + k) for b in box)
        near = np.zeros_like(out)
        near[wide] = ndimage.binary_dilation(where[wide], iterations=k) & cells[wide]
        return near

    def down(where: np.ndarray, box: tuple, k: int, cells: np.ndarray) -> np.ndarray:
        """Частта where с това от cells, до което се стига от нея за k стъпки само през cells."""
        wide = tuple(slice(max(0, b.start - k), b.stop + k) for b in box)
        whole = np.zeros_like(out)
        whole[wide] = ndimage.binary_dilation(where[wide], np.ones((3, 3, 3)), iterations=k, mask=cells[wide])
        return whole

    for level in THIN_LEVELS:
        away = ndimage.distance_transform_edt(~out)
        for times in THIN_FURTHER:
            more = (frac >= level) & ~out
            beyond, found = ndimage.label(more & (away > times * reach), np.ones((3, 3, 3)))
            if not found:
                break
            sizes, boxes = np.bincount(beyond.ravel()), ndimage.find_objects(beyond)
            for k in np.argsort(-sizes[1:])[:THIN_MOST] + 1:
                if sizes[k] < small:
                    break
                link = around if times == 1 else down  # и връзката с формата
                part = link(beyond == k, boxes[k - 1], times * reach + 1, more)
                good, every = new(part, 1)
                if every and good >= (THIN_TRUE if times == 1 else THIN_FAR_TRUE) * every:
                    out |= part
                    parts.append(part)
    for part in parts:
        box = ndimage.find_objects(part.astype(np.uint8))[0]
        for level in THIN_LEVELS:
            more = around(part, box, reach, (frac >= level) & ~out)
            if not more.any():
                continue
            good, every = new(more, 0)
            if good < 0.5 * every:
                break
            out |= more
    return out, len(parts)


def few(occ: np.ndarray) -> np.ndarray:
    """Външният слой на вокселите: силуетът му е същият, а точките са в пъти по-малко."""
    return occ & ~ndimage.binary_erosion(occ, iterations=2)


def surface(occ: np.ndarray, axes, step: float) -> trimesh.Trimesh | None:
    """Затворената повърхност около вътрешните воксели (координати на облака), заглаждана с воксел: от собствените им
    вътре/вън, а не от дяловете им, така че тънка част (ръка, шия) да запази пълната си ширина."""
    return M.hull_mesh(occ.astype(np.float32), axes, step, 0.5, joined=True)


def on_table(job: Path, cloud: M.Cloud, ground_z: float) -> M.Cloud:
    """Измереният облак, стоящ върху масата, намерена от точките на решаващия алгоритъм (същото z: облакът е изравнен
    по нея), или какъвто е, когато тази равнина не може да е това, върху което стои предметът."""
    z = cloud.points[:, 2]
    lo, hi = np.percentile(cloud.points, 2, axis=0), np.percentile(cloud.points, 98, axis=0)
    size = float((hi - lo).max())
    below = float((z < ground_z).mean())
    gap = (float(lo[2]) - ground_z) / size
    if below > TABLE_BELOW or gap > TABLE_GAP:
        P.note(job, f"AI model: the solver's plane is not the table ({below:.0%} of the object below it, object "
               f"{gap:.1%} of its size above it)")  # fmt: skip
        return cloud
    P.note(job, f"AI model: table from the solver's points ({below:.1%} of the object below it, object {gap:.1%} of "
           "its size above it)")  # fmt: skip
    keep = z > ground_z + 0.015 * size  # като mesh.clean_cloud
    return replace(cloud, points=cloud.points[keep], normals=cloud.normals[keep], colors=cloud.colors[keep],
                   ground_z=ground_z)  # fmt: skip


def dense_areas(views: M.Views, masks: list, cloud: M.Cloud) -> list[np.ndarray] | None:
    """За всеки кадър, при размера на маската му, къде трябва да работи гъстото съпоставяне (вижте BAND); None без
    форма от очертанията."""
    found = M.hull_volume(views, masks, S.MASK_SCALE, cloud, cells=BAND_CELLS)
    if found is None:
        return None
    frac, axes, step = found
    X = np.stack([axes[k][idx] for k, idx in enumerate(np.nonzero(frac >= P.LOOSE_AGREE))], -1) @ cloud.to_up

    def area(frame):
        R, t, K, m = frame
        a = shown(X, step, R, t, K, m.shape, S.MASK_SCALE) | (m > 127)
        if not a.any():
            return np.ones(m.shape, bool)
        ys, xs = np.nonzero(a)
        width = max(np.ptp(ys), np.ptp(xs)) + 1
        return ndimage.binary_fill_holes(ndimage.binary_dilation(a, iterations=max(2, int(np.ceil(BAND * width)))))

    return PAR.each(area, zip(views.R, views.t, views.K, masks))


def measured(job: Path, work: Path, dense: Path, views: M.Views, masks: list, cloud: M.Cloud, up: np.ndarray | None,
             agree: float, set_state: Callable[[str], None], sh: Callable[[str, list], None], side: int = SIDE,
             voxel: float = VOXEL, fixed: bool = False, table: bool = True, flap: float | None = None,
             wide: bool = False, geometric: bool = True, passes: int | None = None):  # fmt: skip
    """Повърхността на модела (координати на облака) и облакът, в който е: измерената между кадрите дълбочина
    (OpenMVS, в маските) и AI дълбочината, слети във формата от очертанията; самата форма, когато измерването или
    сливането се провали (dense: коригираните кадри, моделът на COLMAP в dense/sparse). side: размерът на кадрите;
    voxel: мрежата на сливането; fixed: формата точно при `agree`, без избор; table: използва масата на решаващия
    алгоритъм (на `cloud`, намерена сред точките му); flap: fuse.FLAP на сливането; wide: гъсто съпоставяне в
    областта на сканиране вместо около предмета; geometric: вторият му проверяващ проход; passes: fuse.PASSES на
    сливането."""
    solvers = cloud.ground_z if table else None
    mask_dir = work / "dense_masks"
    mask_dir.mkdir(exist_ok=True)
    areas = None if wide else dense_areas(views, masks, cloud)
    if areas is not None:
        P.note(job, f"AI model: dense matching on {np.mean([a.mean() for a in areas]):.0%} of the frames' pixels")
    for k, (name, m) in enumerate(zip(views.names, masks)):
        with Image.open(dense / "images" / name) as im:
            size = im.size
        if areas is None:
            area = Image.fromarray(S.dense_area(m, size))
        else:
            area = Image.fromarray(areas[k].astype(np.uint8) * 255).resize(size, Image.NEAREST)
        area.save(mask_dir / f"{Path(name).stem}.mask.png")
    dense_cloud = False
    try:
        sh("dense setup", ["InterfaceCOLMAP", "-w", dense, "-i", dense, "-o", dense / "scene.mvs",
            "--image-folder", dense / "images"])  # fmt: skip
        neighbors = dense / "neighbors.txt"
        lines = P.neighbor_lines(views, P.mvs_indices(dense / "sparse" / "images.bin"))
        neighbors.write_text("\n".join(lines) + "\n")
        # Като при експресно сканиране (app/pipeline.py run), с уточнените маски.
        sh("dense matching", ["DensifyPointCloud", "-w", dense, "-i", dense / "scene.mvs", "-o", dense / "dense.mvs",
            "--view-neighbors-file", neighbors, "--mask-path", mask_dir, "--ignore-mask-label", "0",
            "--resolution-level", "0", "--max-resolution", str(side), "--number-views", "4",
            "--geometric-iters", "1" if geometric else "0", "--estimate-roi", "0", "--crop-to-roi", "0", "--remove-dmaps", "0",
            "--max-threads", P.THREADS])  # fmt: skip
        pts, nrm, col = P.load_cloud(dense / "dense.ply")
        upward = cloud.to_up[2] if solvers is not None else up  # z, както го дава масата на решаващия алгоритъм
        cloud = M.clean_cloud(pts, nrm, col, views, masks, S.MASK_SCALE, upward)
        if cloud.ground_z is None and solvers is not None:
            cloud = on_table(job, cloud, solvers)
        dense_cloud = True
        P.note(job, f"AI model: {len(pts)} measured points, {len(cloud.points)} on the object, table found: "
               f"{cloud.ground_z is not None}")  # fmt: skip
    except (P.Failed, M.MeshError, OSError, ValueError) as e:  # после формата от очертанията
        P.note(job, f"AI model: no depth measured ({e}); the outlines' shape")
    set_state("meshing")
    found = M.hull_volume(views, masks, S.MASK_SCALE, cloud, cells=CELLS)
    if found is None:
        raise P.Failed("the frames' outlines give no shape")
    frac, axes, step = found
    tried = {}
    for level in [agree] if fixed else [a for a in AGREE_LEVELS if a <= agree] or [agree]:
        occ = frac >= level
        if occ.sum() >= 1000:
            tried[level] = overlap(occ, axes, step, cloud.to_up, views, masks, S.MASK_SCALE)
    if not tried:
        raise P.Failed("the frames' outlines give no shape")
    best = max(tried, key=lambda a: (round(tried[a], 3), a))  # най-вярната; при равни по-строгата
    agree = best
    inside = frac >= agree
    inside, thin = thin_parts(frac, inside, axes, step, cloud.to_up, views, masks, S.MASK_SCALE)
    if thin:
        P.note(job, f"AI model: {thin} thin parts put back in the outline shape: true to the frames "
               f"{overlap(inside, axes, step, cloud.to_up, views, masks, S.MASK_SCALE):.1%}")  # fmt: skip
    outline = surface(inside, axes, step)
    if outline is None:
        raise P.Failed("the frames' outlines give no shape")
    P.note(job, f"AI model: outline shape from {len(views)} frames, agreeing {agree:.0%}: true to them "
           f"{tried[agree]:.1%} (" + ", ".join(f"{a:.0%}: {o:.1%}" for a, o in tried.items()) + ")")  # fmt: skip
    fused = None
    if dense_cloud:
        P.carved_hull(work, dense, views, masks, cloud, sh, found)  # AI дълбочината (app/depth.py) за сливането
        fused = P.fused_surface(work, dense, views, cloud, outline, sh, voxel, flap, passes or P.F.PASSES,
                                masks)
        for p in dense.glob("*.dmap"):
            p.unlink(missing_ok=True)
    if fused is None:
        P.note(job, "AI model: the outlines' shape (no fused depth)")
        return outline, cloud
    try:
        fused, cloud = P.levelled(job, fused, cloud)
    except Exception as e:  # тогава моделът остава както е слят
        P.note(job, f"AI model: standing it upright failed ({e!r})")
    return M.clip_to_outline(fused, views, masks, S.MASK_SCALE, cloud), cloud
