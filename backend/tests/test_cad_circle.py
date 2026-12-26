"""Отворите, подредени в кръг (app/cad/circle.py): една мярка вместо мястото на всеки, а ъглите са точно равни."""

import math

import numpy as np
import pytest

from app.cad import assemble as AS
from app.cad import circle as CI
from app.cad import design as D
from app.cad import rank
from app.cad import render as R

SIZE, T = 80.0, 10.0


def plate(spots: list, bore: tuple | None = (40.0, 40.0), sunk: bool = False, wide: float = SIZE) -> dict:
    """Плоча с отвор Ø20 (bore) и отвори Ø6.6 на тези места, като прочетени от снимките; sunk: и със зенкер."""
    d = D.new("block", wide, SIZE, T)
    for k in ("L", "W", "H"):
        d["dims"][k]["src"] = "measured"

    def put(u, v, dia, blind=None):
        AS.add_hole(d, None, "z", "top", max(wide, SIZE), blind=blind, shape={"t": "hole", "u": u, "v": v, "d": dia})
        return d["features"][-1]

    if bore:
        put(*bore, 20.0)
    holes = [put(u, v, 6.6) for u, v in spots]
    for f in holes[1:]:
        f["d"] = holes[0]["d"]
    if sunk:
        heads = [put(u, v, 11.0, "top") for u, v in spots]
        for f in heads:
            f["d"], f["depth"] = heads[0]["d"], heads[0]["depth"]
    D.unused_cleanup(d)
    return d


def around(n: int, r: float, turn: float, c=(40.0, 40.0), noise: float = 0.0) -> list:
    rng = np.random.default_rng(1)
    a = np.radians(turn + 360 / n * np.arange(n))
    return [(c[0] + r * math.cos(x) + rng.normal(0, noise), c[1] + r * math.sin(x) + rng.normal(0, noise)) for x in a]


def holes(d: dict, dia: float = 6.6) -> list[dict]:
    return [f for f in d["features"] if f["t"] == "hole" and abs(D.value(d, f["d"]) - dia) < 0.1]


def test_six_screws_on_a_flange_are_one_measurement():
    d = plate(around(6, 30.0, 4.0, noise=0.08), sunk=True)
    before = len(D.questions(d))
    CI.circles(d)
    fs = holes(d) + holes(d, 11.0)
    assert len(fs) == 12 and len({f["polar"]["pcd"] for f in fs}) == 1  # и зенкерите са на същия кръг
    pcd = fs[0]["polar"]["pcd"]
    assert D.value(d, pcd) == pytest.approx(60.0, abs=0.15)
    assert len(D.questions(d)) <= before - 5
    assert next(q for q in rank.questions(d) if q["id"] == pcd)["main"]
    turns = sorted(f["polar"]["a"] % 60 for f in fs)
    assert turns[0] == pytest.approx(4.0, abs=0.3) and turns[-1] - turns[0] < 0.02
    d["dims"][pcd]["v"] = 50.0  # премереното мести всички
    for f in fs:
        p = D.feature_place(d, f)
        assert math.hypot(p["u"] - 40, p["v"] - 40) == pytest.approx(25.0)


def test_odd_number_is_measured_between_neighbours():
    d = plate(around(5, 28.0, 90.0, noise=0.05))
    CI.circles(d)
    fs = holes(d)
    pol = fs[0]["polar"]
    assert pol["n"] == 5 and D.value(d, pol["pcd"]) == pytest.approx(2 * 28 * math.sin(math.pi / 5), abs=0.15)
    assert any(f["polar"]["a"] == 90.0 for f in fs)  # на снимката е 90 с точност до част от градуса
    d["dims"][pol["pcd"]]["v"] = 30.0
    at = sorted((math.atan2(p["v"] - 40, p["u"] - 40), p["u"], p["v"]) for f in fs for p in [D.feature_place(d, f)])
    gaps = [math.dist(a[1:], b[1:]) for a, b in zip(at, at[1:] + at[:1])]
    assert gaps == pytest.approx([30.0] * 5, abs=0.01)
    assert math.dist(CI.beside(d, fs[0]), [D.feature_place(d, fs[0])[k] for k in "uv"]) == pytest.approx(30.0)


def test_the_circle_follows_the_bore_and_not_the_middle_of_the_part():
    d = plate(around(6, 20.0, 0.0, c=(70.0, 40.0)), bore=(70.0, 40.0), wide=120.0)
    CI.circles(d)
    bore, fs = holes(d, 20.0)[0], holes(d)
    assert all(f["u"] == bore["u"] and f["polar"] for f in fs)
    dim = d["levels"][bore["u"]["lvl"]]["dim"]
    d["dims"][dim]["v"] += 2.0
    moved = D.feature_place(d, bore)["u"]
    assert np.mean([D.feature_place(d, f)["u"] for f in fs]) == pytest.approx(moved)


@pytest.mark.parametrize("spots", [
    [(10, 10), (70, 10), (10, 70), (70, 70)],  # в ъглите: двете разстояния до края се мерят по-лесно
    [(40, 10), (62, 58), (10, 50)],  # не са на равни ъгли
    [(40, 12), (68, 40)],
], ids=["corners", "uneven", "two"])  # fmt: skip
def test_other_layouts_stay_as_they_are(spots):
    d = plate(spots)
    CI.circles(d)
    assert not any(f.get("polar") for f in d["features"])


def test_two_circles_of_equal_holes_have_their_own_sizes():
    d = plate(around(6, 31.0, 0.0) + around(3, 16.0, 30.0), bore=(40.0, 40.0))
    CI.circles(d)
    assert sorted(round(CI.radius(d, f["polar"])) for f in holes(d)) == [16] * 3 + [31] * 6


@pytest.mark.parametrize("n", [6, 5])
def test_the_question_shows_the_circle(n):
    d = plate(around(n, 30.0, 0.0))
    CI.circles(d)
    dim = holes(d)[0]["polar"]["pcd"]
    im = np.asarray(R.question(d, dim).convert("RGB"), int)
    orange = (np.abs(im - np.array(R.ACCENT)).sum(2) < 40).sum()
    assert orange > 2000


@pytest.mark.parametrize("n", [6, 5])
def test_the_part_and_its_drawing(n, tmp_path):
    pytest.importorskip("cadquery")
    from app.cad import build as B
    from app.cad import sheet as SH

    d = plate(around(n, 30.0, 4.0), sunk=True)
    CI.circles(d)
    f = holes(d)[0]
    d = D.set_values(d, {i: dim["v"] for i, dim in d["dims"].items()} | {f["polar"]["pcd"]: 56.0 if n == 6 else 34.0})
    rep = B.build(d, tmp_path)
    r = CI.radius(d, holes(d)[0]["polar"])
    deep = D.value(d, holes(d, 11.0)[0]["depth"])
    hole = lambda dia, h: math.pi * dia**2 / 4 * h  # noqa: E731
    assert rep["volume_mm3"] == pytest.approx(SIZE * SIZE * T - hole(20, T) - n * (hole(6.6, T - deep) + hole(11, deep)), rel=1e-4)
    shape = B.solid((tmp_path / "part.py").read_text(encoding="utf-8"))
    axes = {(round(c.x, 2), round(c.y, 2)) for g in shape.Faces() if g.geomType() == "CYLINDER" for c in [g.Center()]}
    on = [q for q in axes if abs(math.hypot(q[0] - 40, q[1] - 40) - r) < 0.05 or abs(math.hypot(*q) - r) < 0.05]
    assert len(on) >= n
    page = SH.compose(d, shape)
    words = " ".join(str(t) for t in texts(page))
    assert f"Ø{D.mm(2 * r)}" in words and f"{n}×Ø6,6" in words.replace(" ", "")


def test_a_round_flange_has_one_diameter_and_its_four_holes_a_circle(tmp_path):
    pytest.importorskip("cadquery")
    from app.cad import build as B
    from app.cad import sheet as SH

    d = plate(around(4, 30.0, 45.0))
    d["views"]["top"] = {"pts": D.box("x", "y"), "round": True}
    CI.circles(d)  # на кръгъл детайл няма прав край, от който да се мерят
    assert {f["polar"]["a"] for f in holes(d)} == {45.0, 135.0, 225.0, 315.0}
    rep = B.build(D.set_values(d, {i: dim["v"] for i, dim in d["dims"].items()}), tmp_path)
    assert rep["volume_mm3"] == pytest.approx(math.pi * T * (40**2 - 10**2 - 4 * 3.3**2), rel=1e-4)
    page = SH.compose(d, B.solid((tmp_path / "part.py").read_text(encoding="utf-8")))
    words = [t.replace(" ", "").rstrip("*") for t in texts(page)]
    assert "Ø80" in words and "80" not in words  # един диаметър, а не дължина и ширина
    assert f"Ø{D.mm(2 * CI.radius(d, holes(d)[0]['polar']))}" in words


def texts(page) -> list[str]:
    """Всички надписи на листа."""
    out: list[str] = []

    def walk(x, depth=0):
        if isinstance(x, str):
            out.append(x)
        elif depth < 8 and isinstance(x, dict):
            for v in x.values():
                walk(v, depth + 1)
        elif depth < 8 and isinstance(x, (list, tuple, set)):
            for v in x:
                walk(v, depth + 1)
        elif depth < 8 and hasattr(x, "__dataclass_fields__"):
            for k in x.__dataclass_fields__:
                walk(getattr(x, k), depth + 1)

    walk(page)
    return out
