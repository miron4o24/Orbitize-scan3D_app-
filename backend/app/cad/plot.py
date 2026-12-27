"""Чертежът (sheet.Page) като файлове: PDF (векторен, A3), PNG за телефона и DXF за CAD програмите и лазерното рязане.
В DXF всичко е в реални размери (1:1 в мм, каквото и да е мащабът на листа), на слоеве, с истински размерни линии."""

import datetime
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon

from . import lines as LN
from . import section as SE
from . import sheet as S

# Линиите по БДС EN ISO 128: (дебелина в мм, прекъсване в мм, цвят, номер на цвета и слой в DXF).
STYLE = {
    "seen": (0.5, None, "#15171c", 7, "KONTUR"),
    "hidden": (0.25, (3.0, 1.3), "#5b6270", 8, "SKRITI"),
    "axis": (0.18, (6.0, 1.2, 0.7, 1.2), "#b4232a", 1, "OSI"),
    "dim": (0.18, None, "#1d4ed8", 5, "RAZMERI"),
    "thin": (0.18, None, "#15171c", 7, "TYNKI"),
    "soft": (0.13, None, "#7c8494", 8, "PREHODI"),
    "hatch": (0.13, None, "#3d4452", 8, "SHTRIHOVKA"),
    "plane": (0.25, (8.0, 1.5, 0.8, 1.5), "#15171c", 7, "RAZREZ"),  # равнината на разреза и дебелите ѝ краища
    "mark": (0.8, None, "#15171c", 7, "RAZREZ_KRAI"),
    "frame": (0.7, None, "#15171c", 7, "RAMKA"),
    "text": (0.18, None, "#15171c", 7, "NADPISI"),
}
ANSI31 = 3.175  # мм между линиите на шарката в CAD програмите при мащаб 1
PT = 72 / 25.4
DPI = 200


def flat(ops: list) -> list:
    out = []
    for op in ops:
        out += op[2] if op[0] == "dim" else [op]
    return out


def figure(page: S.Page):
    from matplotlib.collections import LineCollection, PolyCollection
    from matplotlib.figure import Figure

    fig = Figure(figsize=(page.paper.size[0] / 25.4, page.paper.size[1] / 25.4), facecolor="white")
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, page.paper.size[0])
    ax.set_ylim(0, page.paper.size[1])
    ax.axis("off")
    ops = flat(page.ops)
    for z, (name, (mm, dash, color, _, _)) in enumerate(STYLE.items()):
        rows = []
        for op in ops:
            if op[1] == name and op[0] in ("line", "poly", "circle", "arc"):
                rows.append(np.asarray(op[2]) if op[0] == "poly" else LN.points((op[0], *op[2:])))
            if op[1] == name and op[0] == "hatch":
                rows += [np.asarray(q) for q in SE.hatching(Polygon(op[2][0], op[2][1:]), op[3])]
        order = {"seen": 5, "frame": 6, "dim": 4}.get(name, 3)
        if rows:
            style = "solid" if dash is None else (0, tuple(x * PT for x in dash))
            ax.add_collection(LineCollection(rows, linewidths=mm * PT, colors=color, linestyles=style, zorder=order,
                                             capstyle="round" if dash is None else "butt", joinstyle="round"))
        fills = [np.asarray(op[2]) for op in ops if op[0] == "fill" and op[1] == name]
        if fills:
            ax.add_collection(PolyCollection(fills, facecolors=color, edgecolors="none", zorder=order))
    for op in ops:
        if op[0] != "text":
            continue
        _, layer, (x, y), text, h, align, turn, box = op
        if box is not None:  # помощна линия не минава през надпис
            ax.fill([box[0], box[2], box[2], box[0]], [box[1] + 0.3, box[1] + 0.3, box[3], box[3]], color="white",
                    linewidth=0, zorder=4.5)
        ax.text(x, y, text, fontsize=h * S.EM * PT, color=STYLE[layer][2], ha=align, va="baseline" if not turn else "bottom",
                rotation=turn, zorder=7, rotation_mode="anchor" if turn else "default")
    return fig


def _rc():
    import matplotlib

    # Пунктирът е в мм на листа, а не спрямо дебелината; шрифтът се вгражда (кирилица и на чужд компютър).
    return matplotlib.rc_context({"lines.scale_dashes": False, "pdf.fonttype": 42, "font.family": "DejaVu Sans"})


def pdf(page: S.Page, path: Path) -> None:
    with _rc():
        figure(page).savefig(path, format="pdf", metadata={"Title": page.title, "Creator": "Orbitize", "Author": "Orbitize",
                                                           "CreationDate": datetime.datetime.now()})  # fmt: skip


def png(page: S.Page, path: Path) -> None:
    from PIL import Image

    tmp = path.with_suffix(".tmp.png")
    with _rc():
        figure(page).savefig(tmp, format="png", dpi=DPI)
    with Image.open(tmp) as im:  # малко цветове: файлът е няколко пъти по-лек за телефона
        im.convert("RGB").quantize(64, dither=Image.Dither.NONE).save(path, "PNG", optimize=True)
    tmp.unlink(missing_ok=True)


def dxf(page: S.Page, path: Path) -> None:
    import ezdxf
    from ezdxf import units

    k = 1 / page.scale  # мм на листа -> мм на детайла
    doc = ezdxf.new("R2010", setup=True)
    doc.units = units.MM
    doc.header["$LTSCALE"] = 1.0
    doc.styles.add("ORBITIZE", font="arial.ttf")
    for name, (mm, dash, _, color, layer) in STYLE.items():
        line = "CONTINUOUS"
        if dash:
            line = f"ORB_{layer}"
            parts = [x * k * (1 if i % 2 == 0 else -1) for i, x in enumerate(dash)]
            doc.linetypes.add(line, [sum(map(abs, parts)), *parts], description=layer)
        doc.layers.add(layer, color=color, linetype=line, lineweight=min((13, 18, 25, 35, 50, 70), key=lambda w: abs(w - mm * 100)))
    style = doc.dimstyles.duplicate_entry("EZDXF", "ORBITIZE")
    style.dxf.dimtxsty = "ORBITIZE"
    look = {"dimtxt": page.h, "dimasz": S.ARROW, "dimscale": k, "dimexe": 2.0, "dimexo": 0.8, "dimgap": 0.9, "dimtad": 1,
            "dimtsz": 0, "dimblk": "", "dimtih": 0, "dimtoh": 0, "dimclrt": 5, "dimclrd": 5, "dimclre": 5, "dimtfill": 1,
            "dimtix": 1, "dimlfac": 1.0}  # fmt: skip
    msp = doc.modelspace()

    def at(p):
        return (p[0] * k, p[1] * k)

    def plain(text: str) -> str:
        return text.replace(S.DEPTH, "дълб. ")  # знакът го няма в шрифтовете на CAD програмите

    for op in page.ops:
        if op[0] == "dim":
            q = op[1]
            dim = msp.add_linear_dim(base=at(q["base"]), p1=at(q["from"][0]), p2=at(q["from"][1]), angle=q["angle"],
                                     text=plain(q["text"]), dimstyle="ORBITIZE", override=look,
                                     location=at(q["mid"]) if q["way"] in ("after", "before") else None,
                                     dxfattribs={"layer": STYLE["dim"][4]})  # fmt: skip
            dim.render()
            continue
        kind, name = op[0], op[1]
        attribs = {"layer": STYLE[name][4]}
        if kind == "line":
            msp.add_line(at(op[2]), at(op[3]), dxfattribs=attribs)
        elif kind == "poly":
            msp.add_lwpolyline([at(p) for p in op[2]], dxfattribs=attribs)
        elif kind == "circle":
            msp.add_circle(at(op[2]), op[3] * k, dxfattribs=attribs)
        elif kind == "arc":
            msp.add_arc(at(op[2]), op[3] * k, op[4], op[5], dxfattribs=attribs)
        elif kind == "fill":
            hatch = msp.add_hatch(color=STYLE[name][3], dxfattribs=attribs)
            hatch.paths.add_polyline_path([at(p) for p in op[2]], is_closed=True)
        elif kind == "hatch":  # истинска щриховка: в CAD програмата се променя като такава
            hatch = msp.add_hatch(color=STYLE[name][3], dxfattribs=attribs)
            hatch.set_pattern_fill("ANSI31", scale=op[3] * k / ANSI31)
            for i, ring in enumerate(op[2]):
                hatch.paths.add_polyline_path([at(p) for p in ring], is_closed=True, flags=1 if i == 0 else 16)
        elif kind == "text":
            from ezdxf.enums import TextEntityAlignment as A

            _, _, p, text, h, align, turn, _ = op
            t = msp.add_text(plain(text), height=h * k, rotation=turn, dxfattribs={**attribs, "style": "ORBITIZE"})
            t.set_placement(at(p), align={"left": A.LEFT, "center": A.BOTTOM_CENTER if turn else A.CENTER, "right": A.RIGHT}[align])
    doc.saveas(path)
