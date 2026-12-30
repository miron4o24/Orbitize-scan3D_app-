"""Накъде е обърната всяка снимка отстрани (app/cad/upright.py): блок с по-ниска дясна част, сниман отгоре и отдолу по
точната перспектива; очертанието отстрани е дадено веднъж вярно и веднъж обърнато, все едно човекът е обърнал детайла
не както казва приложението."""

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter

from app.cad import levels as LV
from app.cad import photos as P
from app.cad import rounds as RO
from app.cad import upright as UP

L, W, H = 100.0, 70.0, 40.0
SIZE, FPX, FAR, EYE = (1200, 900), 1500.0, 260.0, (54.0, 33.0)
TABLE, TOP, LOW, WALL = (196, 178, 150), (150, 154, 160), (120, 124, 130), (84, 88, 94)
STEP, SHELF = 62.0, 15.0  # отгоре детайлът е висок до x = STEP, после до z = SHELF
SIDE = [[0, 0], [L, 0], [L, SHELF], [STEP, SHELF], [STEP, H], [0, H]]


def on_photo(q, high: float) -> np.ndarray:
    k = FPX / (FAR - high)
    q = np.asarray(q, float)
    return np.c_[SIZE[0] / 2 + (q[:, 0] - EYE[0]) * k, SIZE[1] / 2 - (q[:, 1] - EYE[1]) * k]


def corners(x0: float, x1: float) -> list:
    return [(x0, 0), (x1, 0), (x1, W), (x0, W)]


def photo(name: str, faces: list, field) -> dict:
    """Картата на снимка отгоре или отдолу. faces: [(ъглите, височината, цветът)] подред отдолу нагоре."""
    s = 3
    im = Image.new("RGB", (SIZE[0] * s, SIZE[1] * s), TABLE)
    d = ImageDraw.Draw(im)
    for q, z, colour in faces:
        d.polygon([tuple(p) for p in on_photo(q, z) * s], fill=colour)
    a = np.asarray(im.resize(SIZE, Image.BOX).filter(ImageFilter.GaussianBlur(0.8)), float)
    a = np.clip(a + np.random.default_rng(1).normal(0, 1.5, a.shape), 0, 255).astype(np.uint8)
    rims = [P.Polygon(on_photo(q, z)) for q, z, _ in faces]
    outer = np.asarray(rims[0].union(rims[-1]).convex_hull.exterior.coords)[:-1]
    ev = np.array([0.0, 1.0])
    if name == "bottom":  # обърнат около дължината: снимката е с Y надолу
        a, outer, ev = a[::-1], outer * [1, -1] + [0, SIZE[1]], -ev
    x = (np.arange(190) + 0.5) / 190 * L
    return {"name": name, "view": "top", "axis": "z", "sign": 1 if name == "top" else -1, "U": L, "V": W, "T": H,
            "eu": np.array([1.0, 0.0]), "ev": ev, "Z": np.repeat(field(x)[:, None], 133, 1), "M": np.ones((190, 133), bool),
            "shot": {"outer": outer, "size": SIZE, "edges": RO.Edges(Image.fromarray(a), outer)},
            "cam": {"fpx": FPX, "zc": FAR, "a0": -EYE[0], "b0": -EYE[1], "su": 1.0, "sv": 1.0}}  # fmt: skip


@pytest.fixture(scope="module")
def maps():
    top = photo("top", [(corners(0, L), 0, WALL), (corners(STEP, L), SHELF, LOW), (corners(0, STEP), H, TOP)],
                lambda x: np.where(x < STEP, H, SHELF))  # fmt: skip
    return {"top": top, "bottom": photo("bottom", [(corners(0, L), H, TOP)], lambda x: np.full(x.shape, H))}


def views(fu: bool = False, fv: bool = False) -> dict:
    side = {"outer": np.array(SIDE, float), "U": L, "V": H}
    side["outer"] = UP.mirrored(side, fu, fv)
    return {"top": {"outer": np.array(corners(0, L), float), "U": L, "V": W}, "side": side,
            "end": {"outer": np.array([[0, 0], [W, 0], [W, H], [0, H]], float), "U": W, "V": H}}  # fmt: skip


@pytest.mark.parametrize("fu, fv", [(False, False), (True, False), (False, True), (True, True)])
def test_a_photo_turned_the_wrong_way_is_put_right(maps, fu, fv):
    got = UP.turns(maps, views(fu, fv))
    assert got == ({"side": (fu, fv)} if fu or fv else {})


def test_the_step_is_a_line_where_the_outline_says(maps):
    e, m = UP.edges(maps["top"]), maps["top"]
    assert UP.shown(e, m, 0, STEP, H, (0.0, W)) > 0.9
    assert UP.shown(e, m, 0, L - STEP, H, (0.0, W)) < 0.35  # там е огледалното стъпало
    assert UP.shown(e, m, 0, 0.0, H, (0.0, W)) is None  # самият край на детайла не доказва нищо


def test_nothing_to_decide_for_a_plain_box(maps):
    plain = views()
    plain["side"]["outer"] = np.array([[0, 0], [L, 0], [L, H], [0, H]], float)
    assert UP.turns(maps, plain) == {}


def test_round_bodies_have_no_straight_edges():
    """Стъпало има ръб отгоре, а обла стена (цилиндър, легнал отстрани) - не."""
    t = (np.arange(UP.PLACES) + 0.5) / UP.PLACES * L
    sharp = np.where(t < 40, 30.0, 10.0)
    assert [(round(a), h) for a, h in UP.steps(t, sharp, H)] == [(40, 30.0)]
    round_ = 10 + 20 * np.sqrt(np.clip(1 - ((t - 50) / 20) ** 2, 0, None))
    assert UP.steps(t, round_, H) == []


def test_a_turned_map_is_the_same_photo(maps):
    """Обърнатите посоки само разменят краищата: същата точка е на същия пиксел."""
    m = maps["top"]
    t = UP.faced(m, True, True)
    here = LV.to_photo(m, np.array([[20.0, 15.0]]), 25.0)
    assert np.allclose(LV.to_photo(t, np.array([[L - 20.0, W - 15.0]]), 25.0), here)
    assert t["sign"] == 1 and UP.faced(m, True, False)["sign"] == -1
    assert np.array_equal(t["Z"][::-1, ::-1], m["Z"])


def test_a_height_the_photo_from_above_does_not_see(maps):
    """Обърнатото очертание казва, че над ниската част има материал до горе, а отгоре се вижда, че го няма."""
    m, x = maps["top"], (np.arange(190) + 0.5) / 190 * L
    assert UP.unseen(m, 0, np.where(x < STEP, H, SHELF)) == 0
    assert UP.unseen(m, 0, np.full(x.shape, H)) > 5
