"""Предмет върху поставка, която излиза от кадъра (носорог върху саксия, фигурка на стълб): търсачът на предмета
(app/segment.py) взима и поставката в повечето кадри, а в другите не, очертанията си противоречат и моделът се
разпада. Предмет, заснет цял, почти никога не опира в долния ръб на кадъра (при осем истински видеа: в най-много 4% от
кадрите), а поставката го прави в 76%. Тогава MobileSAM се пита какво е нещото горе, с две точки в него и без подсказка
докъде стига. Отговорът се приема само ако в повечето такива кадри MobileSAM е по-сигурен в горната част, отколкото в
цялото: лъв с отрязани от кадъра крака си остава цял, а не става на глава. Работи като собствен процес (стъпка
"finding the object", втори път): python stand.py <папка с изображения> <маски.npz> <out.npz>. Маските са тези на
segment.py; out.npz се записва само ако предметът е отделен."""

import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

if __package__:
    from . import parallel as PAR
    from . import refine as RF
    from . import segment as S
else:  # изпълнение като скрипт: импортира пакета по пътя му
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from app import parallel as PAR
    from app import refine as RF
    from app import segment as S

FOOT = 0.25  # очертание, което опира в долния ръб с поне толкова от ширината си, излиза от кадъра
OFTEN = 0.5  # в поне толкова от кадрите: предметът е върху поставка
UPPER = 0.4  # точките за MobileSAM са в горните толкова от височината на очертанието
INSIDE = 0.85  # отделената част е поне толкова вътре в старото очертание
WHOLE = 0.9  # част с поне толкова от площта му е самото то
LEAST = 0.05  # и не е по-малка от толкова: само рог или ухо
SURE = 0.85  # увереността на MobileSAM, под която отговорът не се брои
BETTER = 0.5  # в поне толкова от излизащите кадри частта е по-сигурна от цялото
ENOUGH = 0.6  # и в поне толкова от всички кадри е намерена


def foot(on: np.ndarray) -> float:
    """С каква част от ширината си очертанието опира в долния ръб на кадъра."""
    wide = int(on.any(0).sum())
    return float(on[-2:].any(0).sum()) / wide if wide else 0.0


def runs_off(masks: dict[str, np.ndarray]) -> bool:
    """В повечето кадри с предмет очертанието излиза през долния ръб."""
    found = [foot(m > 127) for m in masks.values() if (m > 127).any()]
    return bool(found) and float(np.mean(np.array(found) > FOOT)) >= OFTEN


def upper_points(on: np.ndarray) -> list[tuple[int, int]]:
    """Две точки (x, y) дълбоко в горната част на очертанието: най-дълбоката и далечна от нея."""
    ys = np.flatnonzero(on.any(1))
    deep = ndimage.distance_transform_edt(np.pad(on, 1))[1:-1, 1:-1]
    deep[int(ys[0] + UPPER * (ys[-1] + 1 - ys[0])):] = 0
    y, x = np.unravel_index(int(np.argmax(deep)), deep.shape)
    yy, xx = np.nonzero(deep > 0.5 * deep.max())
    if not len(yy):
        return [(int(x), int(y))]
    i = int(np.argmax(np.hypot(yy - y, xx - x)))
    return [(int(x), int(y)), (int(xx[i]), int(yy[i]))]


def answers(dec, emb: np.ndarray, size: tuple[int, int], points, shape: tuple) -> list[tuple[np.ndarray, float]]:
    """Маските на MobileSAM (в размера на старите) и увереността му само от точки в предмета, без кутия."""
    W, H = size
    s = RF.SIZE / max(W, H)
    feed = {
        "image_embeddings": emb,
        "point_coords": (np.array([*points, (0, 0)], np.float32) * s)[None],
        "point_labels": np.array([1] * len(points) + [-1], np.float32)[None],  # -1: няма кутия
        "mask_input": np.zeros((1, 1, 256, 256), np.float32),
        "has_mask_input": np.zeros(1, np.float32),
        "orig_im_size": np.array([H, W], np.float32),
    }
    masks, sure = dec.run(None, feed)[:2]
    small = [np.asarray(Image.fromarray((m > 0).astype(np.uint8) * 255).resize(shape[::-1], Image.BILINEAR)) > 127
             for m in masks[0]]  # fmt: skip
    return list(zip(small, (float(q) for q in sure[0])))


def upper_part(found: list[tuple[np.ndarray, float]], on: np.ndarray, points) -> tuple[np.ndarray | None, float, float]:
    """От отговорите на MobileSAM: (предметът горе или None, увереността в него, увереността в цялото очертание)."""
    area, best, sure, whole = on.sum(), None, 0.0, 0.0
    for m, q in found:
        inside, share = (m & on).sum() / max(m.sum(), 1), m.sum() / area
        if q < SURE or inside < INSIDE or share < LEAST or not all(m[y, x] for x, y in points):
            continue
        if share >= WHOLE and foot(on) > FOOT:
            whole = max(whole, q)
        elif foot(m) == 0 and q > sure:
            best, sure = m, q
    return best, sure, whole


def separated(parts: dict[str, tuple], masks: dict[str, np.ndarray]) -> dict[str, np.ndarray] | None:
    """Новите маски или None, ако предметът не се отделя убедително от това под него. parts: upper_part по кадри.
    Кадър, в който не е намерен, остава без маска: формата от другите го изрязва по-късно (pipeline.sharpened_masks)."""
    if not parts:
        return None
    off = [n for n in parts if foot(masks[n] > 127) > FOOT]
    better = np.mean([parts[n][0] is not None and parts[n][1] >= parts[n][2] for n in off]) if off else 0.0
    have = np.mean([p[0] is not None for p in parts.values()])
    print(f"on a stand: the upper part is clearer than the whole in {better:.0%} of {len(off)} frames that run off the "
          f"picture; found in {have:.0%} of {len(parts)}", flush=True)  # fmt: skip
    if better < BETTER or have < ENOUGH:
        return None
    none = {n: np.zeros_like(m) for n, m in masks.items()}
    return none | {n: RF.tidy(p[0]).astype(np.uint8) * 255 for n, p in parts.items() if p[0] is not None}


def main(images: Path, masks_file: Path, out: Path) -> bool:
    with np.load(masks_file) as z:
        masks = {n: z[n] for n in z.files}

    def one(models, name):
        on = masks[name] > 127
        with Image.open(images / name) as im:
            im = im.convert("RGB")
        points = upper_points(on)
        emb = RF.embedding(models[0], im)
        full = [((x + 0.5) * S.MASK_SCALE, (y + 0.5) * S.MASK_SCALE) for x, y in points]
        return upper_part(answers(models[1], emb, im.size, full, on.shape), on, points)

    names = [n for n, m in masks.items() if (m > 127).any()]
    new = separated(dict(zip(names, PAR.each_model(RF.sessions, one, names))), masks)
    if new is None:
        print("the object stays as it was found", flush=True)
        return False
    np.savez_compressed(out, **new)
    return True


if __name__ == "__main__":
    main(*(Path(a) for a in sys.argv[1:4]))
