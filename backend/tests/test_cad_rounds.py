"""Кръглите ръбове по стената (app/cad/rounds.py): нарисувани отвори, чиито места и диаметри са известни."""

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFilter

from app.cad import rounds as RO

TABLE, PART = (196, 178, 150), (118, 124, 132)
OUTER = np.array([(100, 80), (900, 80), (900, 620), (100, 620)], float)


def scene(draw=lambda d, s: None, noise=2.0, size=(1000, 700)) -> Image.Image:
    """Сива плоча върху дървена маса; draw рисува по нея в 4 пъти по-едър мащаб (s), за да са ръбовете гладки."""
    s = 4
    im = Image.new("RGB", (size[0] * s, size[1] * s), TABLE)
    d = ImageDraw.Draw(im)
    d.rectangle([v * s for v in (100, 80, 900, 620)], fill=PART)
    draw(d, s)
    a = np.asarray(im.resize(size, Image.BOX).filter(ImageFilter.GaussianBlur(0.8)), float)
    return Image.fromarray(np.clip(a + np.random.default_rng(1).normal(0, noise, a.shape), 0, 255).astype(np.uint8))


def disc(d, s, x, y, r, fill):
    d.ellipse([(x - r) * s, (y - r) * s, (x + r) * s, (y + r) * s], fill=fill)


def place(r: dict) -> tuple[float, float, float]:
    p = np.array(r["pts"])
    c = p.mean(0)
    return *c, float(np.linalg.norm(p - c, axis=1).mean())


def test_holes_are_measured_to_a_fraction_of_a_pixel():
    """През отвора се вижда масата, дъното на другия е черно, третият е плитък зенкер със същия цвят и ръб в сянка."""

    def draw(d, s):
        disc(d, s, 300.0, 250.0, 60, TABLE)
        disc(d, s, 640.0, 420.0, 31, (22, 22, 24))
        disc(d, s, 760.0, 200.0, 45, (70, 74, 80))
        disc(d, s, 760.0, 200.0, 41, PART)

    found = RO.find(scene(draw), OUTER)
    spots = {}
    for x, y, r in ((300, 250, 60), (640, 420, 31), (760, 200, 45)):
        near = [q for q in found if np.hypot(place(q)[0] - x, place(q)[1] - y) < 2 and abs(place(q)[2] - r) < 3]
        assert near, (x, y, r)
        spots[r] = near[0]
        assert near[0]["full"] > 0.95
    for r, (x, y) in {60: (300, 250), 31: (640, 420)}.items():
        assert place(spots[r]) == pytest.approx((x, y, r), abs=0.5)
    assert spots[60]["table"] > 0.9 and spots[60]["part"] < 0.05
    assert spots[31]["dark"] > 0.9
    assert spots[45]["part"] > 0.6 and spots[45]["table"] < 0.05


def test_square_pocket_slot_and_plain_face_have_no_circles():
    def draw(d, s):
        d.rectangle([v * s for v in (200, 150, 330, 280)], fill=(40, 42, 45))
        d.rounded_rectangle([v * s for v in (450, 300, 750, 360)], radius=30 * s, fill=(30, 30, 32))

    assert [r for r in RO.find(scene(draw, noise=6.0), OUTER) if r["full"] >= 0.9] == []
    assert [r for r in RO.find(scene(noise=6.0), OUTER) if r["full"] >= 0.9] == []


def test_the_round_end_of_the_part_is_not_a_hole():
    """Кръглият край на самия детайл не е отвор в него."""
    t = np.linspace(0, 2 * np.pi, 120, endpoint=False)
    outer = np.c_[500 + 260 * np.cos(t), 350 + 260 * np.sin(t)]
    s = 4
    im = Image.new("RGB", (1000 * s, 700 * s), TABLE)
    disc(ImageDraw.Draw(im), s, 500, 350, 260, PART)
    found = RO.find(im.resize((1000, 700), Image.BOX), outer)
    assert not [r for r in found if place(r)[2] > 200]


def test_large_photo_is_measured_in_its_own_pixels():
    def draw(d, s):
        disc(d, s, 300.0, 250.0, 60, TABLE)

    im = scene(draw).resize((3000, 2100), Image.BICUBIC)
    found = [r for r in RO.find(im, OUTER * 3) if r["full"] >= 0.95]
    assert len(found) == 1
    assert place(found[0]) == pytest.approx((900, 750, 180), abs=1.5)


def test_an_edge_shows_only_where_it_is():
    def draw(d, s):
        d.rectangle([v * s for v in (200, 150, 330, 280)], fill=(95, 100, 107))

    e = RO.Edges(scene(draw), OUTER)
    rim = np.array([(200, 150), (330, 150), (330, 280), (200, 280)], float)
    assert RO.shows(e, rim).mean() > 0.9
    assert RO.shows(e, rim + [200, 100]).mean() < 0.2
    assert RO.shows(e, rim + [40, 0]).mean() < 0.65  # само двете страни, които минават по ръба
