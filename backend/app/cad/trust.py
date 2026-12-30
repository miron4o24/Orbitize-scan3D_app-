"""Дали построеният по нивата детайл прилича на снимките, без да се знае верният модел. Ядрото понякога връща здраво
тяло само от няколко парчета, а и четенето може да сгреши много: очертанията на готовото тяло от трите страни трябва да
са тези от снимките, а обемът и силуетите му - като на формата, прочетена от картите. Ако не са, а детайлът само по
очертанията си е ясно по-добър, остава той. В отделен процес, както строенето (service.trusted)."""

import copy
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from . import design as D
from . import proof

CELLS = 400  # клетки по дългата страна на очертанието
GOOD = 0.9  # очертание, което съвпада поне толкова със снимката, не е счупено: другото не се строи
WORSE = 0.2  # очертание, с толкова по-зле от детайла без нивата: нивата са развалили формата. До 0,12 губи и по-верен детайл
#             (стъпалото е малко по-ниско), а изпусната от ядрото страна или счупено тяло губи над 0,25
OWN = 0.85  # силуетът на тялото съвпада с този на прочетената форма поне толкова: построено е прочетеното. Тогава и лошо
#             съвпадение със снимката не е счупено тяло: ребрата на радиатор се сливат в очертанието, а картата ги вижда
LOST = 0.5  # само по снимките: толкова по-зле е счупено, каквото и да е прочетено
VOLUME = 0.15  # обемът (дял от кутията) е най-много с толкова различен от прочетения: формата там е от едри кубчета


def shadows(vertices: np.ndarray, faces: np.ndarray, size: dict) -> dict[str, np.ndarray]:
    """Силуетът на мрежата отгоре, отпред и отстрани, със запълнени отвори (снимката дава само външното очертание)."""
    out = {}
    for view in ("top", "side", "end"):
        a, b = D.VIEW_AXES[view]
        k = CELLS / max(size[a], size[b])
        nu, nv = max(3, round(size[a] * k)), max(3, round(size[b] * k))
        im = Image.new("1", (nu, nv))
        pen, p = ImageDraw.Draw(im), vertices[:, ["xyz".index(a), "xyz".index(b)]] * k - 0.5
        for t in p[faces]:
            pen.polygon([tuple(q) for q in t], fill=1, outline=1)
        out[view] = ndimage.binary_fill_holes(np.asarray(im).T)
    return out


def alike(shades: dict[str, np.ndarray], outers: dict, size: dict) -> dict[str, float]:
    """{изглед: съвпадението (IoU) на силуета с очертанието от снимката}."""
    out = {}
    for view, outer in outers.items():
        if view not in shades:
            continue
        a, b = D.VIEW_AXES[view]
        nu, nv = shades[view].shape
        photo = proof.fill(np.asarray(outer, float) * (nu / size[a], nv / size[b]), nu, nv)
        out[view] = round(float((photo & shades[view]).sum() / max((photo | shades[view]).sum(), 1)), 3)
    return out


def as_read(shades: dict[str, np.ndarray], own: dict) -> dict[str, float]:
    """{изглед: съвпадението (IoU) на силуета с този на прочетената форма (levels.Model.shadow)}."""
    out = {}
    for view, a in own.items():
        nu, nv = shades[view].shape
        a = ndimage.binary_fill_holes(np.asarray(a, bool))
        iu, iv = (((np.arange(n) + 0.5) / n * k).astype(int) for n, k in ((nu, a.shape[0]), (nv, a.shape[1])))
        a = a[iu[:, None], iv[None]]
        out[view] = round(float((a & shades[view]).sum() / max((a | shades[view]).sum(), 1)), 3)
    return out


def measured(d: dict, outers: dict, own: dict | None = None) -> dict | None:
    """Построеното по описанието: {"fit": alike, "own": as_read, "volume": дял от кутията, "whole"}; None: не може да се
    построи."""
    from . import build as B

    size = {a: D.total(d, a) for a in "xyz"}
    try:
        shape = B.made(copy.deepcopy(d))[2]  # точно както се строи и накрая, с опростеното и пропуснатото
        v, f = shape.tessellate(max(size.values()) / 500, 0.3)
        shades = shadows(np.array([p.toTuple() for p in v], float), np.array(f, int), size)
        return {"fit": alike(shades, outers, size), "own": as_read(shades, own or {}),
                "volume": round(shape.Volume() / math.prod(size.values()), 3), "whole": shape.isValid()}
    except Exception as e:  # noqa: BLE001 - ядрото хвърля какво ли не; важното е, че тялото го няма
        print(f"не се построи: {e!r}", file=sys.stderr)
        return None


def wrong(got: dict | None, share: float | None) -> str | None:
    """Какво не е наред с построеното само по себе си: None: нищо."""
    if got is None or not got["whole"] or got["volume"] <= 0:
        return "тялото не е цяло"
    if share is not None and abs(got["volume"] - share) > VOLUME:
        return "обемът не е прочетеният"
    return "очертанието не е от снимките" if min(got["fit"].values(), default=1.0) < GOOD else None


def verdict(new: dict, plain: dict, outers: dict, share: float | None, own: dict | None = None) -> dict:
    """{"keep": нивата остават, "why", "new", "plain"}. Без нивата само когато така детайлът е цял и ясно по-верен.
    share, own: обемът и силуетите на формата, прочетена от картите."""
    got = measured(new, outers, own)
    why = wrong(got, share)
    if why is None:
        return {"keep": True, "why": None, "new": got, "plain": None}
    old = measured(plain, outers)
    if old is None or not old["whole"] or old["volume"] <= 0:
        return {"keep": True, "why": why, "new": got, "plain": old}
    # грешен обем: само ако без нивата е по-близо до прочетения. Кухо тяло с изпуснат джоб е по-вярно от плътно
    off = lambda q: abs(q["volume"] - share)  # noqa: E731
    broken = got is None or not got["whole"] or got["volume"] <= 0 or (share is not None and off(got) > VOLUME and off(old) <= off(got))
    if not broken:
        lost = max(old["fit"][v] - got["fit"][v] for v in old["fit"])
        broken = lost > LOST or (lost > WORSE and min(got["own"].values(), default=0.0) < OWN)
    return {"keep": not broken, "why": why, "new": got, "plain": old}


if __name__ == "__main__":
    from .. import guard
    from .build import BUILD_GB

    guard.limit(BUILD_GB)
    task = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    print(json.dumps(verdict(task["new"], task["plain"], task["outers"], task["share"], task["own"])))
