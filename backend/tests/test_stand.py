"""Предмет върху поставка, която излиза от кадъра (app/stand.py): отделя се само когато е убедително."""

import numpy as np
import pytest
from PIL import Image, ImageDraw

from app import pipeline as P
from app import refine as RF
from app import segment as S
from app import stand as ST


def outline(*boxes, shape=(120, 160)) -> np.ndarray:
    m = np.zeros(shape, bool)
    for x0, y0, x1, y1 in boxes:
        m[y0:y1, x0:x1] = True
    return m


OBJECT, STAND = (50, 20, 110, 60), (60, 60, 100, 120)
BOTH = outline(OBJECT, STAND)
POINTS = [(80, 40), (60, 40)]


def as_mask(on: np.ndarray) -> np.ndarray:
    return on.astype(np.uint8) * 255


def test_an_outline_that_runs_off_the_picture():
    inside, off = as_mask(outline(OBJECT)), as_mask(BOTH)
    assert ST.foot(BOTH) == pytest.approx(40 / 60) and ST.foot(outline(OBJECT)) == 0
    assert ST.runs_off({"a": off, "b": off, "c": inside})
    assert not ST.runs_off({"a": off, "b": inside, "c": inside})
    assert not ST.runs_off({"a": as_mask(outline()), "b": as_mask(outline())})  # нищо не е намерено


def test_the_points_are_in_the_upper_part():
    points = ST.upper_points(BOTH)
    assert len(points) == 2 and points[0] != points[1]
    assert all(BOTH[y, x] and y < 60 for x, y in points)


def test_the_upper_part_and_how_sure_it_is():
    top, head = outline(OBJECT), outline((75, 20, 85, 60))
    part, sure, whole = ST.upper_part([(BOTH, 0.9), (top, 0.97), (head, 0.99)], BOTH, POINTS)
    assert np.array_equal(part, top) and (sure, whole) == (0.97, 0.9)  # в `head` едната точка я няма
    assert ST.upper_part([(BOTH, 0.99)], BOTH, POINTS)[0] is None
    assert ST.upper_part([(top, 0.5)], BOTH, POINTS)[0] is None  # несигурно
    wall = outline((0, 0, 160, 100))
    assert ST.upper_part([(wall, 0.99)], BOTH, POINTS)[0] is None  # стената отзад
    alone = ST.upper_part([(top, 0.95)], top, POINTS)  # в този кадър поставката не е била взета
    assert np.array_equal(alone[0], top)


def frames(kinds: str) -> tuple[dict, dict]:
    """По кадър за всяка буква: s - предметът е по-ясен от цялото; w - цялото е по-ясно; n - нищо не е намерено."""
    top = outline(OBJECT)
    answer = {"s": (top, 0.98, 0.9), "w": (top, 0.9, 0.98), "n": (None, 0.0, 0.0)}
    return {f"{i}.jpg": answer[k] for i, k in enumerate(kinds)}, {f"{i}.jpg": as_mask(BOTH) for i in range(len(kinds))}


def test_it_is_separated_only_when_it_is_clear():
    parts, masks = frames("sssssswn")
    masks["empty.jpg"] = np.zeros_like(masks["0.jpg"])
    new = ST.separated(parts, masks)
    assert set(new) == set(masks)
    assert np.array_equal(new["0.jpg"] > 127, outline(OBJECT))
    assert not new["7.jpg"].any() and not new["empty.jpg"].any()  # без маска: формата от другите ги изрязва после
    assert ST.separated(*frames("wwwwwwss")) is None  # лъв с крака извън кадъра: цялото е по-ясно
    assert ST.separated(*frames("sssnnnnn")) is None  # в твърде малко кадри
    assert ST.separated({}, {}) is None


def job_with(tmp_path, off: bool):
    work = tmp_path / "work"
    work.mkdir()
    masks = {f"{i}.jpg": as_mask(BOTH if off else outline(OBJECT)) for i in range(4)}
    np.savez(work / "photo_masks.npz", **masks)
    return tmp_path, work, work / "photo_masks.npz", masks


def models(monkeypatch, tmp_path):
    for name in ("ENCODER", "DECODER"):
        (tmp_path / name).write_bytes(b"")
        monkeypatch.setattr(RF, name, tmp_path / name)


def test_the_scan_goes_on_with_the_object_alone(tmp_path, monkeypatch):
    models(monkeypatch, tmp_path)
    job, work, file, masks = job_with(tmp_path, True)

    def sh(step, argv):
        np.savez_compressed(argv[-1], **{n: as_mask(outline(OBJECT)) for n in masks})

    new = P.off_its_stand(job, work, tmp_path, file, masks, sh)
    assert all(np.array_equal(m > 127, outline(OBJECT)) for m in new.values())
    with np.load(file) as z:  # и за стъпките, които четат файла
        assert ST.foot(z["0.jpg"] > 127) == 0
    assert P.tips(job) == [P.TIP_TEXT["stand"]]


def test_the_first_outlines_stay_otherwise(tmp_path, monkeypatch):
    models(monkeypatch, tmp_path)

    def never(step, argv):
        raise AssertionError("не е върху поставка")

    (tmp_path / "a").mkdir()
    job, work, file, masks = job_with(tmp_path / "a", False)
    assert P.off_its_stand(job, work, tmp_path, file, masks, never) is masks

    def failed(step, argv):
        raise P.Failed("няма памет")

    (tmp_path / "b").mkdir()
    job, work, file, masks = job_with(tmp_path / "b", True)
    assert P.off_its_stand(job, work, tmp_path, file, masks, failed) is masks
    assert P.off_its_stand(job, work, tmp_path, file, masks, lambda step, argv: None) is masks  # не се отделя
    assert P.tips(job) == []


@pytest.mark.skipif(not (RF.ENCODER.exists() and RF.DECODER.exists()), reason="MobileSAM not downloaded")
def test_a_ball_on_a_post(tmp_path):
    rng = np.random.default_rng(0)
    masks = {}
    for i in range(3):
        im = Image.fromarray((rng.normal(170, 6, (480, 640, 3)) + (0, 5, 15)).clip(0, 255).astype(np.uint8))
        on = Image.new("L", im.size)
        x = 300 + 20 * i
        for d, ball, post in ((ImageDraw.Draw(im), (40, 90, 60), (190, 40, 30)), (ImageDraw.Draw(on), 255, 255)):
            d.rectangle([x - 45, 250, x + 45, 480], fill=post)
            d.ellipse([x - 90, 90, x + 90, 262], fill=ball)
        im.save(tmp_path / f"{i}.jpg", quality=95)
        masks[f"{i}.jpg"] = np.asarray(on.resize((640 // S.MASK_SCALE, 480 // S.MASK_SCALE)))
    np.savez(tmp_path / "m.npz", **masks)
    assert ST.runs_off(masks)
    assert ST.main(tmp_path, tmp_path / "m.npz", tmp_path / "new.npz")
    with np.load(tmp_path / "new.npz") as z:
        for m in z.values():
            assert (m[25:60] > 127).any() and not (m[75:] > 127).any()
