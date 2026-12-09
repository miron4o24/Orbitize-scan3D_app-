"""Картинките към въпросите за общите размери: снимката е изправена, линията е хоризонтална, а изводните линии
тръгват от най-крайните точки на детайла (кука под 20 градуса: наклонената линия до нея не казваше какво се мери)."""

import math

import numpy as np
from PIL import Image, ImageDraw

from app.cad import render as R


def tilted(deg: float, U: float = 40.0, V: float = 20.0, scale: float = 12.0):
    """Снимка с бял правоъгълник U x V мм, завъртян на deg градуса, и A (мм -> пиксели, y надолу)."""
    a = math.radians(deg)
    lin = scale * np.array([[math.cos(a), math.sin(a)], [math.sin(a), -math.cos(a)]])
    A = np.c_[lin, [900.0, 700.0]]
    im = Image.new("RGB", (1800, 1400), (60, 60, 60))
    corners = np.array([[0, 0], [U, 0], [U, V], [0, V]], float) @ lin.T + A[:, 2]
    ImageDraw.Draw(im).polygon([tuple(p) for p in corners], fill=(255, 255, 255))
    return im, A, U, V


def test_tilted_part_is_turned_upright_with_the_part_in_place():
    im, A, U, V = tilted(20)
    out, B = R.upright_photo(im, A, U, V, (1000, 750), 0.42)
    assert abs(B[1, 0]) < 1e-6 * np.linalg.norm(B[:, 0])  # u е хоризонтално
    for u, v in ((U / 2, V / 2), (2, 2), (U - 2, V - 2), (2, V - 2)):
        x, y = B[:, :2] @ [u, v] + B[:, 2]
        assert min(out.getpixel((int(x), int(y)))) > 200  # детайлът е там, където го слага новото A


def test_small_tilt_needs_no_turn_and_the_turn_is_at_most_45_degrees():
    im, A, U, V = tilted(0.2)
    assert R.upright_photo(im, A, U, V, (1000, 750), 0.42)[1] is A
    im, A, U, V = tilted(70)  # 70 градуса: завъртане с -20 до вертикал, не с -70
    _, B = R.upright_photo(im, A, U, V, (1000, 750), 0.42)
    assert abs(B[0, 0]) < 1e-6 * np.linalg.norm(B[:, 0])


def test_extension_lines_start_at_the_extreme_points_with_dots():
    im, A, U, V = tilted(20)
    outline = np.array([[0, 5], [10, 0], [U, 12], [30, V]], float)  # най-лявата (0, 5), най-дясната (U, 12)
    pic = R.overall(im, A, U, V, "L", "u", "top", outline=outline)
    sh = R.PhotoSheet(im, A, U, V, upright=True)
    for u, v in ((0, 5), (U, 12)):
        x, y = sh.px(u, v)
        assert pic.getpixel((round(x), round(y))) == R.ACCENT
    xa, ya = sh.shift((0, 0), (0, 70))
    xb, yb = sh.shift((U, 0), (0, 70))
    assert abs(ya - yb) < 1.0  # размерната линия е хоризонтална
