"""Картинката на модела (app/render.py)."""

import numpy as np

from app import box as BX
from app import render as R


def test_no_background_specks_on_the_walls_of_a_box(tmp_path):
    """По стръмните стени пробите са редки: фонът прозираше като бели точки из цялата кутия."""
    BX.make(tmp_path, [(0, 0), (520, 0), (520, 210), (0, 210)], 52, 21, 8.5)
    im = np.asarray(R.picture(tmp_path)).astype(int)
    assert (im[235:375, 80:400].min(2) > 175).sum() == 0  # основата заема всичко там; моделът е сив (под 170)


def test_real_holes_stay_open():
    mask = np.ones((80, 80), bool)
    mask[20:40, 20:40] = False  # отвор
    mask[60:64, 60:64] = False  # липсващи проби
    rgb = np.dstack([mask * 100.0] * 3)
    R.fill_gaps(rgb, mask)
    assert not mask[25:35, 25:35].any() and mask[58:66, 58:66].all() and (rgb[60:64, 60:64] == 100).all()
