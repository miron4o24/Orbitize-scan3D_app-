"""Каишка, шнур или кабел, хванати в очертанието на снимката.

Каишката на ролетката влезе в очертанието отляво: двете снимки отстрани не си приличаха и лявата отпадна, заедно с
дълбочината си. Такава част е дълга и тънка, а на срещуположната снимка я няма. Маха се само ако без нея двете снимки си
пасват, а с нея не: дръжка или щифт има и на двете и остава."""

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from . import photos as P

VERSION = 1  # при промяна запазените снимки се гледат наново
SIDE = 700  # очертанието се гледа в толкова пиксела по дългата страна
WIDTHS = (0.04, 0.06, 0.09, 0.13, 0.18, 0.24)  # полуширина на махнатото: дял от корена на площта
LONG = 1.5  # махнатото стърчи поне толкова пъти ширината си
GAIN = 0.15  # поне толкова по-добре си пасват снимките без него
SAME = 0.02  # почти еднакво добро: по-малко махнатото


def without(shot: dict) -> list[np.ndarray]:
    """Очертанието (в пиксели на снимката) без дългите тънки части: първо само най-тънките, после и по-широки."""
    from skimage import measure

    pts, pad = np.asarray(shot["outer"], float), 4
    lo, k = pts.min(0), SIDE / np.ptp(pts, 0).max()
    im = Image.new("L", tuple(int(x) for x in np.ceil(np.ptp(pts, 0) * k) + 2 * pad + 1), 0)
    draw = ImageDraw.Draw(im)
    draw.polygon([tuple(p) for p in (pts - lo) * k + pad], fill=1)
    for hole in shot.get("holes", []):
        draw.polygon([tuple(p) for p in (np.asarray(hole, float) - lo) * k + pad], fill=0)
    full = np.asarray(im, bool)
    inside, out = ndimage.distance_transform_edt(full), []
    for width in WIDTHS:
        r = width * np.sqrt(full.sum())
        parts, n = ndimage.label(inside > r)
        if not n:
            break
        core = parts == 1 + int(np.argmax(np.bincount(parts.ravel())[1:]))
        far = ndimage.distance_transform_edt(~core)
        rest, n = ndimage.label(full & (far > r + 1))
        if not n:
            continue
        reach = ndimage.maximum(far, rest, np.arange(1, n + 1)) - r
        gone = np.isin(rest, 1 + np.flatnonzero(reach > LONG * 2 * r))
        if not gone.any():
            continue
        parts, _ = ndimage.label(full & ~gone)
        left = ndimage.binary_fill_holes(parts == parts[core][0])
        ring = max(measure.find_contours(ndimage.gaussian_filter(np.pad(left, 2).astype(float), 1), 0.5), key=len) - 2
        out.append((ring[:, ::-1] + 0.5 - pad) / k + lo)
    return out


def cleaned(shots: dict) -> dict:
    """{снимка: очертанието ѝ без каишката}, само когато без нея двете срещуположни снимки вече си пасват. Поправената с
    докосване (points) остава, както я е избрал човекът."""
    if "top" not in shots:
        return {}
    out = {}

    def match(pair: tuple, sh: dict) -> float | None:
        got = P.layout(sh)["iou"]
        return next((got[n] for n in pair if n in got), None)

    for pair in P.PAIRS.values():
        if not all(n in shots for n in pair):
            continue
        was = match(pair, shots | out)
        if was is None or was >= P.FUSE_IOU:
            continue
        found = []
        for n in pair:
            if shots[n].get("points"):
                continue
            for outer in without(shots[n]):
                new = {"outer": outer.round(2).tolist(), "holes": [], "strap": True}
                found.append((match(pair, shots | out | {n: shots[n] | new}) or 0.0, n, new))
        best = max((q for q, _, _ in found), default=0.0)
        if best >= max(was + GAIN, P.FUSE_IOU):
            _, n, new = next(x for x in found if x[0] >= best - SAME)
            out[n] = new
    return out
