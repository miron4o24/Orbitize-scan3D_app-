"""Техническият чертеж (app/cad/sheet.py) и разрезът към въпросите за дълбочина (app/cad/render.py): върху плоча с
втулка, глух отвор в нея, зенкери и отвор отзад, описана на ръка."""

import functools
import json
import math

import numpy as np
import pytest
from PIL import Image

from app.cad import design as D
from app.cad import render as R

L, W, H = 100.0, 70.0, 25.0


def flanged() -> dict:
    """Плоча 8 мм с втулка Ø30 до 25 мм, глух отвор Ø12 в нея (10 от върха ѝ), 4 отвора Ø6 със зенкер Ø11 x 3 в плочата
    и ниска издатина (6 над плочата)."""
    from app.cad import assemble as AS

    def rect(U, V):
        return {"outer": np.array([[0, 0], [U, 0], [U, V], [0, V]], float), "holes": [], "U": U, "V": V, "each": [], "blind": []}

    d = AS.assemble({"top": rect(L, W), "side": rect(L, H), "end": rect(W, H)}, L, W, H)

    def dim(prefix, v, name, kind="length", fid=None):
        return D.add_dim(d, prefix, v, name, name, kind=kind, show={"feature": fid})

    def level(axis, v, fid):
        i = dim(axis, v, f"Разстояние по {axis}", fid=fid)
        d["levels"][f"L{i}"] = {"axis": axis, "dim": i, "from": "start"}
        return {"lvl": f"L{i}", "anchor": "center"}

    def put(t, fid, **more):
        d["features"].append({"id": fid, "t": t, "axis": "z", "side": "+", "face": "top", "view": "top"} | more)

    mid = {"u": {"lvl": "xc", "anchor": "center"}, "v": {"lvl": "yc", "anchor": "center"}}
    put("layer", "layer1", depth=dim("t", 8.0, "Дебелина", fid="layer1"), thick=True, islands=["hole1", "rect1"])
    put("hole", "hole1", **mid, d=dim("d", 30.0, "Втулка", "diameter", "hole1"), keep=True)
    put("hole", "hole2", **mid, d=dim("d", 12.0, "Глух отвор", "diameter", "hole2"), on="hole1",
        depth=dim("t", 10.0, "Дълбочина", fid="hole2"))  # fmt: skip
    put("rect", "rect1", u=level("x", 84.0, "rect1"), v={"lvl": "yc", "anchor": "center"}, keep=True, on="layer1", up=True,
        w=dim("w", 12.0, "Издатина", fid="rect1"), h=dim("w", 20.0, "Издатина", fid="rect1"),
        depth=dim("t", 6.0, "Стърчи", fid="rect1"))  # fmt: skip
    small, wide, deep = dim("d", 6.0, "Отвор", "diameter", "hole3"), dim("d", 11.0, "Зенкер", "diameter", "hole4"), dim("t", 3.0, "Дълбочина", fid="hole4")
    xs, ys = (level("x", 12.0, "hole3"), level("x", 65.0, "hole5")), (level("y", 12.0, "hole3"), level("y", 58.0, "hole7"))
    for k, (u, v) in enumerate((u, v) for v in ys for u in xs):
        put("hole", f"hole{3 + 2 * k}", u=u, v=v, d=small)
        put("hole", f"hole{4 + 2 * k}", u=u, v=v, d=wide, depth=deep, on="layer1")
    D.check(d)
    return d


# --- Разрезът към въпроса ---------------------------------------------------------------------------------------------


def test_section_has_the_steps_the_bosses_and_the_holes():
    d = flanged()
    across = R.section(d, "y", W / 2)  # през втулката, глухия отвор и ниската издатина
    assert across.area == pytest.approx(L * 8 + 30 * 17 - 12 * 10 + 12 * 6, rel=1e-3)
    chord = 2 * math.sqrt(15**2 - 10**2)  # кръгът на картинката е от 48 отсечки
    assert R.section(d, "x", 40.0).area == pytest.approx(W * 8 + 17 * chord, rel=5e-3)
    holes = R.section(d, "y", 12.0)  # през два отвора със зенкери
    assert holes.area == pytest.approx(L * 8 - 2 * (6 * 8 + (11 - 6) * 3), rel=1e-3)
    assert R.section(d, "z", 20.0).area == pytest.approx(math.pi * (15**2 - 6**2), rel=0.01)


@pytest.mark.parametrize("fid, mine, ref", [("layer1", 8, 0), ("hole2", 15, 25), ("rect1", 14, 8), ("hole4", 5, 8)])
def test_the_picture_shows_between_which_surfaces_the_depth_is(fid, mine, ref):
    d = flanged()
    f = next(f for f in d["features"] if f["id"] == fid)
    got = R.depth_places(d, f)
    assert got["mine"] == pytest.approx(mine) and got["ref"] == pytest.approx(ref)
    im = R.question(d, f["depth"])
    assert im.size == (1000, 750)
    low = np.asarray(im)[350:]
    assert (np.abs(low.astype(int) - R.ACCENT).sum(2) < 30).sum() > 1500  # двете повърхности и размерът
    assert (np.abs(np.asarray(im)[:350].astype(int) - R.BLUE).sum(2) < 30).sum() > 100  # къде е разрезът


def test_the_depth_question_is_drawn_over_the_photo():
    d = flanged()
    photo = Image.new("RGB", (1500, 1100), (120, 110, 100))
    A = np.array([[10.0, 0, 250], [0, -10.0, 900]])
    bore = next(f for f in d["features"] if f["id"] == "hole2")
    im = R.question(d, bore["depth"], {"top": {"image": photo, "A": A, "name": "top"}})
    assert im.size == (1000, 750) and im.getpixel((5, 5))[0] < 140  # горе е снимката


# --- Чертежът ---------------------------------------------------------------------------------------------------------


@functools.cache
def drawn(tmp: str):
    from pathlib import Path

    from app.cad import build as B
    from app.cad import sheet as S

    out = Path(tmp)
    d = B.clean(flanged())
    B.build(d, out)
    (out / "design.json").write_text(json.dumps(d), encoding="utf-8")
    return S.write(out, "Фланец за проба", "a1b2c3d4"), d, out


@pytest.fixture(scope="module")
def sheet(tmp_path_factory):
    return drawn(str(tmp_path_factory.mktemp("sheet")))


def inside(a, b) -> bool:
    return a[0] >= b[0] - 0.01 and a[1] >= b[1] - 0.01 and a[2] <= b[2] + 0.01 and a[3] <= b[3] + 0.01


def test_every_size_is_on_the_drawing_and_nothing_overlaps(sheet):
    from app.cad import sheet as S

    page, d, _ = sheet
    text = " | ".join(t for t, _ in page.texts)
    for size in ("100", "70", "25", "Ø30", "Ø12", "4×Ø6", "4×Ø11", "↧3", "↧10", "84", "65", "58"):
        assert size in text, (size, text)
    linear = [op[1] for op in page.ops if op[0] == "dim"]
    assert {"8", "6"} <= {q["text"].rstrip("*") for q in linear}  # дебелината и колко стърчи издатината
    boxes = [b for _, b in page.texts]
    assert all(inside(b, page.paper.frame) for b in boxes)
    hit = [(page.texts[i][0], page.texts[j][0]) for i in range(len(boxes)) for j in range(i) if S.clash(boxes[i], boxes[j], -0.2)]
    assert hit == []
    assert page.scale in S.SCALES


def test_estimated_sizes_have_a_star(sheet):
    page, d, _ = sheet
    assert any(t.endswith("*") for t, _ in page.texts)  # нищо не е мерено
    assert all(dim["src"] == "photo" or not dim["est"] for dim in d["dims"].values())


def test_pdf_png_and_dxf_open(sheet):
    import ezdxf

    page, _, out = sheet
    pdf = (out / "drawing.pdf").read_bytes()
    assert pdf[:5] == b"%PDF-" and b"/FontFile" in pdf and b"%%EOF" in pdf[-1024:]
    with Image.open(out / "drawing.png") as im:
        assert im.size[0] > 3000 and im.size[0] / im.size[1] == pytest.approx(420 / 297, rel=0.01)
    doc = ezdxf.readfile(out / "drawing.dxf")
    assert doc.audit().errors == []
    msp = doc.modelspace()
    assert {"KONTUR", "SKRITI", "OSI", "RAZMERI"} <= {layer.dxf.name for layer in doc.layers}
    assert len(msp.query("DIMENSION")) >= 5 and doc.units == ezdxf.units.MM
    # В DXF детайлът е 1:1: кръгът на втулката е с истинския си радиус, а измереното от CAD програмата - с размера.
    assert any(c.dxf.radius == pytest.approx(15, abs=0.01) for c in msp.query("CIRCLE"))
    sizes = {round(float(q.get_measurement()), 2) for q in msp.query("DIMENSION")}
    assert {100.0, 70.0, 25.0, 8.0, 6.0} <= sizes


def test_the_drawing_has_a_hatched_section_through_the_middle(sheet):
    """Изгледът отпред е разрез през втулката и глухия отвор в нея: срязаното е точно колкото в описанието, прекъснати
    линии няма, а отгоре е означено къде минава равнината."""
    from shapely.geometry import Polygon

    page, d, out = sheet
    texts = [t for t, _ in page.texts]
    assert "Разрез А–А" in texts and "Изглед отпред" not in texts and "Изглед отгоре" in texts
    cut = [Polygon(op[2][0], op[2][1:]) for op in page.ops if op[0] == "hatch"]
    assert sum(p.area for p in cut) / page.scale**2 == pytest.approx(R.section(d, "y", W / 2).area, rel=5e-3)
    assert sum(op[1] == "mark" for op in page.ops) == 2 and sum(op[0] == "text" and op[3] == "А" for op in page.ops) == 2
    import ezdxf

    assert len(ezdxf.readfile(out / "drawing.dxf").modelspace().query('HATCH[layer=="SHTRIHOVKA"]')) == len(cut)


def test_where_the_section_goes():
    from app.cad import section as SE
    from app.cad import sheet as S

    d = flanged()
    ways = {n: S.directions(d)[n] for n in ("front", "top", "left")}
    best = SE.ranked(d, ways)[0]
    assert best == SE.Cut("front", "y", W / 2, 1)  # главният отвор, а не дупките за винтове
    assert SE.marked_on(ways, best) == "top"
    holes = [f for f in d["features"] if f["t"] == "hole" and not f.get("keep")]
    solid = d | {"features": [f for f in d["features"] if not any(f is h for h in holes)]}
    assert SE.ranked(solid, ways) == []  # няма нищо скрито: обикновени изгледи
    # Глух отвор на предната стена се вижда само отпред: разрез става другият изглед.
    blind = next(f for f in holes if f.get("depth"))
    face = blind | {"id": "hole99", "axis": "y", "side": "-", "face": "front", "view": "side", "v": {"lvl": "zc", "anchor": "center"}}
    assert {c.view for c in SE.ranked(d | {"features": [*d["features"], face]}, ways)} == {"left"}


def test_a_size_never_points_at_something_the_section_took_away():
    """Шийка отляво и отвор отгоре вдясно: разрезът отляво би махнал шийката, чийто диаметър се пише точно там."""
    import cadquery as cq

    from app.cad import section as SE
    from app.cad import sheet as S

    d = flanged()
    body = cq.Workplane("XY").box(60, 40, 30, centered=False).cut(cq.Workplane("XY").center(40, 20).circle(8).extrude(30))
    ways = S.directions(d)
    neck = body.union(cq.Workplane("YZ", origin=(-20, 20, 15)).circle(9).extrude(20))
    for solid, axis, cut, fine in ((neck, "x", SE.Cut("left", "x", 40.0, 1), False), (neck, "x", SE.Cut("left", "x", -10.0, 1), True),
                                   (body, "y", SE.Cut("front", "y", 20.0, 1), True)):  # fmt: skip
        v = S.View(cut.view, *ways[cut.view], SE.lines(solid.val(), *ways[cut.view], cut), cut=cut)
        side = v.comp("y" if axis == "x" else "x")[1]
        if axis == "x":
            v.leaders.append(S.Leader([(side * 20 + 9, 15.0, 0, "arrow")], "Ø18"))
        else:
            v.linear.append(S.Linear("u", [S.Span(32.0, 48.0, [0], [0])], "16"))
        assert SE.honest(v) is fine, cut


def test_the_hatching_stays_inside():
    from shapely.geometry import LineString, box

    from app.cad import section as SE

    area = box(0, 0, 40, 20).difference(box(10, 5, 20, 20))
    rows = [LineString(q) for q in SE.hatching(area, 2.0)]
    assert all(area.buffer(1e-6).contains(q) for q in rows)
    assert sum(q.length for q in rows) == pytest.approx(area.area / 2.0, rel=0.03)  # през 2 мм


def test_crowded_hidden_lines_are_thinned():
    from app.cad import lines as LN

    seen = [("line", (0, 0), (100, 0)), ("line", (0, 40), (100, 40))]
    teeth = [("line", (x, 10), (x, 16)) for x in range(60)]
    long = [("line", (0, 20), (100, 20))]
    assert LN.calm(teeth[:10] + long, seen) == teeth[:10] + long
    assert LN.calm(teeth + long, seen) == long
