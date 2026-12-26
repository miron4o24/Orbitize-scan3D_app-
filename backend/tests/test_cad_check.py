"""Проверката на готовия детайл по снимките (app/cad/check.py) и как сървърът я пази (service.check): снимката е
изчислена от известен детайл."""

import json
import types

import numpy as np
import pytest
import trimesh
from PIL import Image
from scipy import ndimage
from shapely.geometry import box

from app.cad import check as CK
from app.cad import design as D
from app.cad import service as S
from app.cad.levels import placed
from tests.test_cad_levels import photo, steps

L, W, H = 100.0, 70.0, 30.0
PLATE, TALL = box(0, 0, L, W), box(0, 20, 30, 50)  # плоча 10 мм с висока част до левия край
SIDE = {"view": "top", "eu": np.array([1.0, 0.0]), "ev": np.array([0.0, 1.0])}


def solid(*parts):
    return trimesh.util.concatenate([trimesh.creation.extrude_polygon(shape, z) for shape, z in parts])


@pytest.fixture(scope="module")
def taken():
    """(снимката, очертанието ѝ): светъл детайл на тъмна маса, всяка стена със своя светлина."""
    disp, _, shot = photo(steps((PLATE, 10.0), (TALL, H)), L, W, H)
    near = 1 / disp
    top = np.where(near < near.max() - 5, np.where(near < near.min() + 5, 230.0, 190.0), 40.0)
    lit = ndimage.zoom(top, 2, order=1)
    im = Image.fromarray(np.clip(lit, 0, 255).astype(np.uint8)).convert("RGB")
    return im.resize(shot["size"]), shot


def seen(shot, o=SIDE):
    return placed({"U": L, "V": W, "T": H, "cam": CK.starts(shot, o, L, W, H)[0], "name": "top"}, o, shot, None, None)


def looked(taken, mesh, o=SIDE, sure=True):
    im, shot = taken
    return CK.one(mesh, seen(shot, o), CK.starts(shot, o, L, W, H), im, sure)


def test_the_right_part_lies_on_its_photo(taken):
    got, im = looked(taken, solid((PLATE, 10.0), (TALL, H)))
    assert got["off"] < 0.35 and got["within"] > 0.97 and not got["differs"] and got["shown"] > 0.95
    assert max(im.size) == CK.SIDE
    orange = np.abs(np.asarray(im.convert("RGB"), int) - np.array(CK.R.ACCENT)).sum(2) < 60
    assert orange.sum() > 2000  # ръбовете са нарисувани


def test_a_missing_corner_is_marked(taken):
    cut = PLATE.difference(box(80, 0, L, 15))
    got, im = looked(taken, solid((cut, 10.0), (TALL, H)))
    assert got["differs"] and got["worst"] > 2
    red = np.abs(np.asarray(im.convert("RGB"), int) - np.array(CK.BAD)).sum(2) < 60
    y, x = np.nonzero(red)
    assert x.mean() > 0.65 * im.size[0] and y.mean() > 0.6 * im.size[1]  # долу вдясно, където е отрязаният ъгъл


def test_a_photo_read_upside_down_is_turned(taken):
    """Очертанието на правоъгълна плоча не казва кой край е кой: решават ръбовете вътре в нея."""
    o = {"view": "top", "eu": np.array([-1.0, 0.0]), "ev": np.array([0.0, -1.0])}
    got, _ = looked(taken, solid((PLATE, 10.0), (TALL, H)), o, sure=False)
    assert got["off"] < 0.35 and not got["differs"]


def test_runs():
    assert CK.runs(np.array([True, True, False, True, False])) == [(0, 2), (3, 4)]
    assert CK.runs(np.zeros(3, bool)) == []


# --- Запазването ------------------------------------------------------------------------------------------------------


@pytest.fixture()
def built(tmp_path, monkeypatch):
    """Задача с построен детайл; самата проверка е заменена с (снимките, какво става, докато тече)."""
    out = tmp_path / "job1" / "cad" / "out"
    out.mkdir(parents=True)
    (out / "part.step").write_text("step")
    calls = []

    def run(args, **_):
        calls.append(args)
        work = CK.Path(args[-1])
        (work / "check-top.jpg").write_bytes(b"jpg")
        (work / "photos.json").write_text(json.dumps([{"photo": "top", "off": 0.1}]))
        built_.during()
        return types.SimpleNamespace(returncode=built_.code, stderr="why")

    built_ = types.SimpleNamespace(job=tmp_path / "job1", out=out, calls=calls, during=lambda: None, code=0)
    monkeypatch.setattr(S.subprocess, "run", run)
    return built_


def test_the_check_is_made_once(built):
    got = S.check(built.job)
    assert [p["photo"] for p in got["photos"]] == ["top"] and got["stamp"]
    assert S.check(built.job) == got and len(built.calls) == 1
    assert S.check_photo(built.job, "top").read_bytes() == b"jpg"
    assert not (built.job / "cad" / "check.tmp").exists()
    for name in ("bottom", "../../x"):
        with pytest.raises(D.DesignError):
            S.check_photo(built.job, name)


def test_a_check_of_an_older_build_is_not_kept(built):
    def rebuilt():
        S.os.utime(built.out / "part.step", ns=(1, 1))

    built.during = rebuilt
    with pytest.raises(D.DesignError):
        S.check(built.job)
    assert not (built.out / "check.json").exists() and not (built.out / "check-top.jpg").exists()
    built.during = lambda: None
    assert S.check(built.job)["photos"]


def test_a_failed_check_says_so_and_is_tried_again(built):
    built.code = 1
    with pytest.raises(D.DesignError):
        S.check(built.job)
    built.code = 0
    assert S.check(built.job)["photos"] and len(built.calls) == 2


def test_nothing_to_check_before_the_build(tmp_path):
    with pytest.raises(D.DesignError):
        S.check(tmp_path / "job2")
