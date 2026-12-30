"""Техническият чертеж на построения детайл по правилата на техническото чертане (БДС EN ISO 128 за линиите, 129-1 за
размерите, 5455 за мащабите, 5456-2 за изгледите по европейския метод, 7200 за основния надпис): лист A3 с изгледите в
проекционна връзка и в стандартен мащаб, скритите линии с прекъсната линия или разрез (section.py), осите, изометрия и
всеки размер от описанието точно веднъж (A2 или A1, ако са твърде много). Размер, който не е измерен, а оценен от
снимките, е със звездичка.

Линиите са от самото тяло (lines.py), размерите - от описанието (design.py). Редът: views -> items (кой размер в кой
изглед) -> page (най-едрият мащаб, при който всичко се събира) -> ops (линии, дъги и надписи в мм на листа), а plot.py
ги записва като PDF, PNG и DXF. В отделен процес (service.sheet): python -m app.cad.sheet <папката на детайла>."""

import json
import logging
import math
import sys
import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon

from . import circle
from . import design as D
from . import lines as LN
from . import section as SE

log = logging.getLogger(__name__)

CUTS = 4  # толкова разреза се пробват
SCALES = (10.0, 5.0, 2.0, 1.0, 0.5, 0.2, 0.1, 0.05, 0.02)  # БДС EN ISO 5455
GRID = {"right": (0, 1), "front": (1, 1), "top": (1, 2), "bottom": (1, 0), "left": (2, 1), "back": (3, 1)}  # колона, ред
CAPTION = {"front": "отпред", "top": "отгоре", "left": "отляво", "right": "отдясно", "bottom": "отдолу", "back": "отзад"}
PREFER = {"front": ("top", "left"), "top": ("bottom", "left"), "left": ("bottom", "right"), "right": ("bottom", "left"),
          "bottom": ("top", "left"), "back": ("top", "right")}  # fmt: skip  # откъм външната страна на листа
SIDES = {"u": ("bottom", "top"), "v": ("left", "right")}
FIRST, PITCH = 10.0, 7.5  # мм: първият ред размери до изгледа и през колко са следващите
ARROW = 2.8
HEIGHTS = (3.5, 2.5)  # височината на цифрите (БДС EN ISO 3098)
GAP, EDGE = 8.0, 4.0  # между изгледите и до рамката
CAPTION_H = 6.0
BLOCK = (180.0, 36.0)  # основният надпис, долу вдясно
EM = 1 / 0.729  # DejaVu Sans: шрифтът е толкова пъти по-висок от главните си букви
DEPTH = "↧"  # дълбочина (БДС EN ISO 129-1)


@dataclass(frozen=True)
class Paper:
    """Легнал лист (БДС EN ISO 5457): рамката е с 20 мм отляво за подвързване."""

    name: str
    size: tuple[float, float]

    @property
    def frame(self) -> tuple[float, float, float, float]:
        return 20.0, 10.0, self.size[0] - 10, self.size[1] - 10

    @property
    def block(self) -> tuple[float, float, float, float]:
        x1, y0 = self.frame[2], self.frame[1]
        return x1 - BLOCK[0], y0, x1, y0 + BLOCK[1]

    @property
    def room(self) -> tuple[float, float, float, float]:
        x0, y0, x1, y1 = self.frame
        return x0 + EDGE, y0 + EDGE, x1 - EDGE, y1 - EDGE


PAPERS = (Paper("A3", (420.0, 297.0)), Paper("A2", (594.0, 420.0)), Paper("A1", (841.0, 594.0)))  # първият, на който се събира


@lru_cache(maxsize=1)
def _font():
    import matplotlib
    from PIL import ImageFont

    return ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"), 200)


def width(text: str, h: float) -> float:
    """Ширината на надпис с височина на буквите h, мм."""
    return _font().getlength(text) / 200 * h * EM


# --- Изгледите и размерите в тях --------------------------------------------------------------------------------------


@dataclass
class Span:
    """Място за линеен размер: от lo до hi по изгледа; at: откъде по другата посока тръгват помощните линии."""

    lo: float
    hi: float
    at_lo: list
    at_hi: list


@dataclass
class Linear:
    along: str  # "u": хоризонтален, "v": вертикален
    spans: list  # еднаквите елементи с този размер: стои на най-удобния от тях
    text: str
    ids: tuple = ()
    total: bool = False  # общ размер: най-отвън
    inside: tuple | None = None  # (другата координата, колко място има): диаметър на стъпало от вал, вътре в изгледа
    span: Span | None = None
    side: str = ""
    row: int = 0
    way: str = "in"


@dataclass
class Leader:
    tips: list  # (u, v, посоката към надписа в градуси, "arrow" или "dot")
    text: str
    ids: tuple = ()


@dataclass
class View:
    name: str
    normal: tuple
    right: tuple
    lines: dict
    linear: list = field(default_factory=list)
    leaders: list = field(default_factory=list)
    axes: list = field(default_factory=list)  # осите: ((u, v), (u, v)) от край до край на елемента
    at: tuple = (0.0, 0.0)  # нулата на изгледа на листа
    s: float = 1.0
    cut: SE.Cut | None = None  # изгледът е разрез

    def __post_init__(self):
        self.up = LN.up(self.normal, self.right)
        self.box = LN.bounds(self.lines["seen"] + self.lines["hidden"])

    def comp(self, axis: str) -> tuple[str, float] | None:
        """Накъде на листа е оста на детайла: ("u" или "v", знакът) или None (към гледащия)."""
        k = "xyz".index(axis)
        return ("u", self.right[k]) if self.right[k] else ("v", self.up[k]) if self.up[k] else None

    def px(self, u: float, v: float) -> tuple[float, float]:
        return self.at[0] + u * self.s, self.at[1] + v * self.s


def directions(d: dict) -> dict:
    return LN.UPRIGHT if d.get("upright") else LN.BLOCK


def facing(d: dict, axis: str, side: str) -> str:
    """Изгледът, в който стената се вижда отпред."""
    n = tuple((1 if side == "+" else -1) if a == axis else 0 for a in "xyz")
    return next((name for name, (normal, _) in directions(d).items() if tuple(normal) == n), "front")


def wanted(d: dict) -> list[str]:
    """Нужните изгледи: отпред, отгоре и отляво, а другите - само ако там има нещо, което не е проходно."""
    feats = [f for f in d["features"] if f["t"] in ("hole", "rect", "slot", "layer") and D.present(d, f)]
    need = {facing(d, f["axis"], f.get("side", "+")) for f in feats if f.get("depth") or f.get("islands")}
    if d["kind"] == "turned":
        ends = ("top", "bottom") if d.get("upright") else ("left", "right")
        seen = {facing(d, f["axis"], f.get("side", "+")) for f in feats if f["axis"] == "x"}
        blind = [e for e in ends if e in need & seen]
        return ["front", *(blind or [e for e in ends if e in seen][:1])]
    if d.get("flat") and not need & {"left", "right"}:
        return ["front", "top", *(["bottom"] if "bottom" in need else [])]
    sides = ["right"] if "right" in need and "left" not in need else ["left"]
    if {"right", "left"} <= need:
        sides = ["left", "right"]
    return ["front", "top", *sides, *(n for n in ("bottom", "back") if n in need)]


def number(d: dict, i: str, sign: str = "") -> str:
    dim = d["dims"][i]
    return sign + D.mm(float(dim["v"])) + ("" if dim["src"] in D.KNOWN else "*")


ROUND_SAME = 0.3  # мм: двата общи размера на кръгъл детайл, премерени поотделно, се разминават с до толкова


def times(n: int) -> str:
    return f"{n}×" if n > 1 else ""


class Items:
    """Кой размер в кой изглед и как. Накрая `left` са размерите без място на чертежа (отиват в бележките)."""

    def __init__(self, d: dict, views: dict[str, View]):
        self.d, self.views, self.notes = d, views, []
        self.feats = [f for f in d["features"] if D.present(d, f)]
        self.done: set[str] = set()
        # Еднаквите елементи (същият вид и същите числа) са написани веднъж, с броя им: (изглед, ...) -> местата и размерите.
        self.sizes: dict[tuple, tuple[list, set]] = {}
        self.holes: dict[tuple, tuple[list, set]] = {}
        self.depths: dict[tuple, tuple[list, set]] = {}
        self.where: dict[str, dict] = {}  # ниво -> {изглед: другите координати}
        self.overall()
        for f in self.feats:
            self.feature(f)
        for view in ("top", "side", "end", "profile"):
            self.outline(view)
        self.levels()
        self.flush()
        self.edges()
        hidden = {i for i, dim in d["dims"].items() if dim.get("hidden") or dim.get("noask")}
        self.left = [i for i in D.used_dims(d) if i not in self.done | hidden]
        for i in self.left:
            self.notes.append(f"{d['dims'][i]['name']}: {number(d, i)}")

    @staticmethod
    def put(group: dict, key: tuple, places: list, *ids: str):
        got = group.setdefault(key, ([], set()))
        got[0].extend(places)
        got[1].update(ids)

    # Общите размери -----------------------------------------------------------------------------------------------

    def overall(self):
        d = self.d
        if d["kind"] == "turned":
            v = self.views["front"]
            self.total(v, "x", "L", "")
            rows = [r for r in d["views"]["profile"]["pts"] if r[1] in ("rD", "rL")]
            self.diameter("D", D.value(d, "D") / 2, [D.coord(d, r[0]) for r in rows], total=True)
            along, sign = v.comp("x")
            c = v.comp("z")[1] * D.value(d, "D") / 2
            ends = sorted((0.0, sign * D.value(d, "L")))
            v.axes.append(((ends[0], c), (ends[1], c)) if along == "u" else ((c, ends[0]), (c, ends[1])))
            for w in self.views.values():
                if w.comp("x") is None:
                    self.cross(w, *(w.comp(a)[1] * D.value(d, "D") / 2 for a in self.axes_of(w)), D.value(d, "D") / 2)
            return
        flat = self.views.get("top") or self.views["front"]
        if (d["views"].get("top") or {}).get("round") and abs(D.value(d, "L") - D.value(d, "W")) <= ROUND_SAME:
            self.total(self.views["front"], "x", "L", "Ø")  # кръгъл отгоре: един диаметър, а не дължина и ширина
            self.total(self.views["front"], "z", "H", "")
            self.done.add("W")
            cu, cv = (flat.comp(a)[1] * D.total(d, a) / 2 for a in self.axes_of(flat))
            self.cross(flat, cu, cv, D.value(d, "L") / 2)
            return
        self.total(flat, "x", "L", "")
        self.total(flat, "y", "W", "")
        self.total(self.views["front"], "z", "H", "")

    def axes_of(self, v: View) -> tuple[str, str]:
        """Осите на детайла по u и по v на изгледа."""
        by = {v.comp(a)[0]: a for a in "xyz" if v.comp(a)}
        return by["u"], by["v"]

    def total(self, v: View, axis: str, i: str, sign: str):
        c = v.comp(axis)
        if c is None:
            return
        ends = sorted((0.0, c[1] * D.total(self.d, axis)))
        other = [v.box[1], v.box[3]] if c[0] == "u" else [v.box[0], v.box[2]]
        v.linear.append(Linear(c[0], [Span(*ends, other, other)], number(self.d, i, sign), (i,), total=True))
        self.done.add(i)

    def diameter(self, i: str, r: float, xs: list, total: bool = False):
        """Диаметър на детайл от струг в изгледа отпред, на стъпалото, където го има."""
        v = self.views["front"]
        along, sign = v.comp("z")
        c = sign * D.value(self.d, "D") / 2
        at = [v.comp("x")[1] * x for x in xs] or [0.0]
        inside = ((min(at) + max(at)) / 2, max(at) - min(at)) if len(at) > 1 else None
        v.linear.append(Linear(along, [Span(c - r, c + r, at, at)], number(self.d, i, "Ø"), (i,), total, inside))
        self.done.add(i)

    # Елементите ---------------------------------------------------------------------------------------------------

    def view_of(self, f: dict) -> View | None:
        """Изгледът, в който елементът е с истинската си форма; ако го няма - срещуположният."""
        for side in (f.get("side", "+"), "-" if f.get("side", "+") == "+" else "+"):
            v = self.views.get(facing(self.d, f["axis"], side))
            if v is not None and v.comp(f["axis"]) is None:
                return v
        return None

    def box_of(self, v: View, f: dict) -> tuple[float, float, float, float]:
        """Центърът и половините размери на елемента по u и v на изгледа v (стената му е срещу гледащия)."""
        d = self.d
        p = D.feature_place(d, f)
        a, b = D.plane_axes(f["axis"])
        if f["t"] == "hole":
            half = {a: D.value(d, f["d"]) / 2, b: D.value(d, f["d"]) / 2}
        elif f["t"] == "slot":
            long = f.get("angle", 0) == 0
            half = {a: D.value(d, f["len"] if long else f["w"]) / 2, b: D.value(d, f["w"] if long else f["len"]) / 2}
        else:
            half = {a: D.value(d, f["w"]) / 2, b: D.value(d, f["h"]) / 2}
        at = {a: p["u"], b: p["v"]}
        x, y = self.axes_of(v)
        return v.comp(x)[1] * at[x], v.comp(y)[1] * at[y], half[x], half[y]

    def cross(self, v: View, cu: float, cv: float, r: float):
        v.axes += [((cu - r, cv), (cu + r, cv)), ((cu, cv - r), (cu, cv + r))]

    def feature(self, f: dict):
        d, t = self.d, f["t"]
        if t == "split":
            for key, name in (("at", "top"), ("at2", "front")):
                if f.get(key) in d["levels"]:
                    v = self.views.get(name) or self.views["front"]
                    self.where.setdefault(f[key], {}).setdefault(v.name, []).extend([v.box[1], v.box[3]])
            return
        if t == "layer":
            self.step(f, f["depth"], None)
            return
        if t not in ("hole", "rect", "slot"):
            return
        v = self.view_of(f)
        if v is None:
            return
        cu, cv, hu, hv = self.box_of(v, f)
        a, _ = D.plane_axes(f["axis"])
        for key, axis in zip(("u", "v"), D.plane_axes(f["axis"])):
            lvl = f[key]["lvl"]
            if f.get("polar") and d["kind"] != "turned":
                break  # мястото му е по окръжността (flush), а центърът ѝ е на друг елемент
            along = v.comp(axis)[0]
            mid, half = (cv, hv) if along == "u" else (cu, hu)
            if lvl in d["levels"]:
                self.where.setdefault(lvl, {}).setdefault(v.name, []).extend(
                    [mid] if t == "hole" else [mid - half, mid + half])  # fmt: skip
            elif lvl[1:] == "c" and not f.get("polar") and d["kind"] != "turned":  # в средата: оста на симетрия го казва
                c = v.comp(axis)[1] * D.total(d, axis) / 2
                v.axes.append(((c, v.box[1]), (c, v.box[3])) if along == "u" else ((v.box[0], c), (v.box[2], c)))
        if t == "hole":
            self.cross(v, cu, cv, hu)
            deep = None if f.get("keep") or f.get("boss") else f.get("depth")
            text = f.get("thread") or number(d, f["d"], "Ø")
            if deep and not (d["dims"][deep].get("hidden") or d["dims"][deep].get("noask")):
                text += f" {DEPTH}{number(d, deep)}"
            self.put(self.holes, (v.name, text), [(cu, cv, hu)], f["d"], *([deep] if deep else []))
            self.deep_axis(f)
        else:
            along_a = v.comp(a)[0]
            if t == "slot":
                long = f.get("angle", 0) == 0
                keys = {along_a: f["len"] if long else f["w"], "uv".replace(along_a, ""): f["w"] if long else f["len"]}
                v.axes += [((cu - hu, cv), (cu + hu, cv)), ((cu, cv - hv), (cu, cv + hv))]
            else:
                keys = {along_a: f["w"], "uv".replace(along_a, ""): f["h"]}
            same = (t, *sorted(number(d, i) for i in keys.values()), bool(f.get("keep")))
            for along, i in keys.items():
                if d["dims"][i].get("hidden") or d["dims"][i].get("noask"):
                    continue
                mid, half, other, oh = (cu, hu, cv, hv) if along == "u" else (cv, hv, cu, hu)
                at = [other - oh, other + oh]
                k = 0 if along == "u" else 1
                if mid - half < v.box[k] + 0.05 and mid + half > v.box[k + 2] - 0.05:  # колкото целия детайл: общият размер
                    self.done.add(i)
                    continue
                self.put(self.sizes, (v.name, along, number(d, i), same), [Span(mid - half, mid + half, at, at)], i)
            if f.get("r") and D.value(d, f["r"]) > 0:
                r = D.value(d, f["r"])
                tips = [self.arc_tip(cu + a * (hu - r), cv + b * (hv - r), r, math.degrees(math.atan2(b, a)))
                        for a in (-1, 1) for b in (-1, 1)]  # fmt: skip
                self.put(self.depths, (v.name, number(d, f["r"], "R")), tips, f["r"])
            if f.get("port"):
                from .ports import PORTS

                v.leaders.append(Leader(self.dots(cu, cv, hu, hv), PORTS[f["port"]]["name"]))
        if f.get("depth"):
            if f.get("keep") or f.get("boss"):
                self.step(f, f["depth"], f)
            elif t != "hole" and not (d["dims"][f["depth"]].get("hidden") or d["dims"][f["depth"]].get("noask")):
                self.put(self.depths, (v.name, number(d, f["depth"], DEPTH)), [self.dots(cu, cv, hu, hv)], f["depth"])

        for k, i in zip((-1, 1), (f["tilt"]["lo"], f["tilt"]["hi"])) if f.get("tilt") else ():  # колко по-ниско е този край
            if i and not (d["dims"][i].get("hidden") or d["dims"][i].get("noask")):
                along, way = v.comp(D.plane_axes(f["axis"])["uv".index(f["tilt"]["along"])])
                at = 0.8 * k * way
                spot = (cu + at * hu, cv, 0.15 * hu, hv) if along == "u" else (cu, cv + at * hv, hu, 0.15 * hv)
                self.put(self.depths, (v.name, number(d, i, DEPTH)), [self.dots(*spot)], i)

    def arc_tip(self, cu: float, cv: float, r: float, angle: float) -> list:
        """Върховете на стрелката към дъга с център (cu, cv): отвън и откъм центъра."""
        out = []
        for a in (angle, angle - 22, angle + 22):
            u, v = cu + r * math.cos(math.radians(a)), cv + r * math.sin(math.radians(a))
            out += [(u, v, a, "arrow"), (u, v, a + 180, "arrow")]
        return out

    def dots(self, cu: float, cv: float, hu: float, hv: float) -> list:
        return [(cu + a * hu, cv + b * hv, ang, "dot") for a in (-0.55, 0.0, 0.55) for b in (-0.55, 0.0, 0.55)
                for ang in range(15, 361, 30)]  # fmt: skip

    def deep_axis(self, f: dict):
        """Оста на отвора в изгледите, в които се вижда отстрани."""
        d = self.d
        T = D.total(d, f["axis"])
        if f.get("keep"):  # издатина: от основата ѝ до върха
            low = [D.depth_of(d, g) for g in self.feats if f["id"] in (g.get("islands") or [])]
            top, deep = D.depth_of(d, f), max([x for x in low if x is not None], default=T)
        else:
            base = D.base_of(d, f)
            top, deep = (D.depth_of(d, base) or 0.0) if base else 0.0, D.depth_of(d, f) if f.get("depth") else T
        p = D.feature_place(d, f)
        at = dict(zip(D.plane_axes(f["axis"]), (p["u"], p["v"])))
        ends = (T - deep, T - top) if f.get("side", "+") == "+" else (top, deep)
        for v in self.views.values():
            c = v.comp(f["axis"])
            if c is None or v.cut and abs(at[v.cut.axis] - v.cut.at) > SE.CENTRED * D.total(d, v.cut.axis):
                continue  # в разрез само срязаният отвор е с ос: другите не се виждат
            other = next(a for a in self.axes_of(v) if a != f["axis"])
            x = v.comp(other)[1] * at[other]
            lo, hi = sorted(c[1] * e for e in ends)
            v.axes.append(((lo, x), (hi, x)) if c[0] == "u" else ((x, lo), (x, hi)))

    def step(self, f: dict, i: str, near: dict | None):
        """Височина на стъпало или издатина: линеен размер в изглед отстрани, от повърхността, от която се мери."""
        d, axis = self.d, f["axis"]
        T, h = D.total(d, axis), D.value(d, i)
        plus = f.get("side", "+") == "+"
        if f.get("boss") and f.get("outside"):
            ends = (T, T + h) if plus else (-h, 0.0)
        else:
            base, deep = D.base_of(d, f), D.depth_of(d, f)
            start = T if f.get("thick") else (D.depth_of(d, base) or 0.0) if base else 0.0
            a, b = sorted((start, deep))
            ends = (T - b, T - a) if plus else (a, b)
        order = {"z": ("front", "left", "right"), "x": ("front", "top", "bottom"), "y": ("left", "right", "top", "front")}
        v = next((self.views[n] for n in (*order[axis], *self.views) if n in self.views and self.views[n].comp(axis)), None)
        if v is None:
            return
        along, sign = v.comp(axis)
        at = [v.box[1], v.box[3]] if along == "u" else [v.box[0], v.box[2]]
        if near is not None:
            other = next(a for a in self.axes_of(v) if a != axis)
            p = D.feature_place(d, near)
            k = D.plane_axes(axis).index(other)
            if near["t"] == "hole":
                half = D.value(d, near["d"]) / 2
            elif near["t"] == "slot":
                half = D.value(d, near["len"] if (near.get("angle", 0) == 0) == (k == 0) else near["w"]) / 2
            else:
                half = D.value(d, near["w" if k == 0 else "h"]) / 2
            c = v.comp(other)[1] * p["uv"[k]]
            at = [c - half, c + half]
        lo, hi = sorted(sign * e for e in ends)
        self.put(self.sizes, (v.name, along, number(d, i), ("step", round(lo, 2))), [Span(lo, hi, at, at)], i)

    # Очертанията и нивата -----------------------------------------------------------------------------------------

    def outline(self, view: str):
        d = self.d
        spec = d["views"].get(view)
        if not spec or spec.get("off"):
            return
        if spec.get("curve") or spec.get("free"):
            self.notes.append(f"Криволинейният контур {D.VIEW_NAME[view]} е по снимката")
        names = {"top": ("top",), "side": ("front",), "end": ("left", "right"), "profile": ("front",)}[view]
        v = next((self.views[n] for n in names if n in self.views), None)
        if v is None or spec.get("round"):
            return
        if view == "profile":
            self.profile(v, spec)
            return
        a, b = D.VIEW_AXES[view]
        (ka, sa), (_, sb) = v.comp(a), v.comp(b)
        for u, w, _r in spec["pts"]:
            cu, cw = sa * D.coord(d, u), sb * D.coord(d, w)
            if u in d["levels"]:
                self.where.setdefault(u, {}).setdefault(v.name, []).append(cw)
            if w in d["levels"]:
                self.where.setdefault(w, {}).setdefault(v.name, []).append(cu)
        pts = [((sa * u, sb * w) if ka == "u" else (sb * w, sa * u), r, rid) for u, w, r, rid in D.corners(d, view)]
        self.radii(v, pts)

    def radii(self, v: View, pts: list):
        groups: dict[str, list] = {}
        for k, (p, r, rid) in enumerate(pts):
            if rid and r > 0:
                got = self.corner(pts[k - 1][0], p, pts[(k + 1) % len(pts)][0], r)
                if got:
                    groups.setdefault(rid, []).append(got)
        for rid, tips in groups.items():
            self.put(self.depths, (v.name, number(self.d, rid, "R")), tips, rid)

    def corner(self, a, p, b, r: float) -> list | None:
        """Върховете на стрелката към дъгата, която заобля ъгъла p между a и b."""
        x, y = np.subtract(a, p), np.subtract(b, p)
        nx, ny = np.hypot(*x), np.hypot(*y)
        if nx < 1e-9 or ny < 1e-9:
            return None
        x, y = x / nx, y / ny
        half = math.acos(float(np.clip(x @ y, -1, 1))) / 2
        m = x + y
        if np.hypot(*m) < 1e-6 or math.sin(half) < 1e-6:
            return None
        c = np.asarray(p) + m / np.hypot(*m) * r / math.sin(half)
        out = np.subtract(p, c)
        return self.arc_tip(c[0], c[1], r, math.degrees(math.atan2(out[1], out[0])))

    def profile(self, v: View, spec: dict):
        """Профилът на детайл от струг: положенията на стъпалата, диаметрите и заоблените ъгли."""
        d = self.d
        along_x, sx = v.comp("x")
        c = v.comp("z")[1] * D.value(d, "D") / 2
        by_r: dict[str, list] = {}
        for x, r, _ in spec["pts"]:
            if x in d["levels"]:
                R = D.coord(d, r)
                self.where.setdefault(x, {}).setdefault(v.name, []).extend([c - R, c + R])
            if r in d["levels"]:
                by_r.setdefault(r, []).append(D.coord(d, x))
        for r, xs in by_r.items():
            self.diameter(d["levels"][r]["dim"], D.coord(d, r), xs)
        pts = [((sx * x, c + r) if along_x == "u" else (c + r, sx * x), rr, rid) for x, r, rr, rid in D.corners(d, "profile")]
        self.radii(v, pts)

    def levels(self):
        """Всяко ниво с размера си от края, от който се мери; отворите в редица са с един общ."""
        d = self.d
        same: dict[tuple, Linear] = {}
        for lid, seen in self.where.items():
            spec = d["levels"][lid]
            dim = d["dims"][spec["dim"]]
            if dim.get("hidden") or dim.get("noask"):
                continue
            for name, other in seen.items():
                v = self.views[name]
                c = v.comp(spec["axis"])
                if c is None:
                    continue
                along, sign = c
                T = D.total(d, spec["axis"])
                level, start = sign * D.coord(d, lid), sign * (T if spec["from"] == "end" else 0.0)
                edge = [v.box[1], v.box[3]] if along == "u" else [v.box[0], v.box[2]]
                span = Span(level, start, other, edge) if level < start else Span(start, level, edge, other)
                self.done.add(spec["dim"])
                k = 0 if along == "u" else 1
                if span.hi - span.lo < 1e-6 or (span.lo < v.box[k] + 0.05 and span.hi > v.box[k + 2] - 0.05):
                    break
                key = (name, along, round(span.lo, 2), round(span.hi, 2), number(d, spec["dim"]))
                if key in same:
                    q = same[key]
                    q.spans[0].at_lo, q.spans[0].at_hi = [*q.spans[0].at_lo, *span.at_lo], [*q.spans[0].at_hi, *span.at_hi]
                    q.ids += (spec["dim"],)
                else:
                    same[key] = Linear(along, [span], number(d, spec["dim"]), (spec["dim"],))
                    v.linear.append(same[key])
                break

    def flush(self):
        """Размерите на елементите: еднаквите са написани веднъж, с броя им."""
        d = self.d
        for (name, along, text, _), (spans, ids) in self.sizes.items():
            self.views[name].linear.append(Linear(along, spans, times(len(spans)) + text, tuple(ids)))
            self.done |= ids
        for (name, text), (places, ids) in self.holes.items():
            tips = [(cu + r * math.cos(math.radians(a)), cv + r * math.sin(math.radians(a)), a, "arrow")
                    for cu, cv, r in places[:12] for a in range(15, 361, 30)]  # fmt: skip
            self.views[name].leaders.append(Leader(tips, times(len(places)) + text, tuple(ids)))
            self.done |= ids
        for (name, text), (groups, ids) in self.depths.items():
            self.views[name].leaders.append(Leader([t for g in groups[:12] for t in g], times(len(groups)) + text, tuple(ids)))
            self.done |= ids
        for f in self.feats:  # окръжността, по която са отворите
            if f.get("polar") and f["polar"]["pcd"] not in self.done:
                v = self.view_of(f)
                if v is None:
                    continue
                r, i = circle.radius(d, f["polar"]), f["polar"]["pcd"]
                cu, cv, *_ = self.box_of(v, {k: x for k, x in f.items() if k != "polar"})
                text = f"Ø{D.mm(2 * r)}" + ("" if d["dims"][i]["src"] in D.KNOWN else "*")  # мерено е може би между два съседни
                v.lines.setdefault("axis", []).append(("circle", (cu, cv), r))
                v.leaders.append(Leader([(cu + r * math.cos(math.radians(a)), cv + r * math.sin(math.radians(a)), a, "arrow")
                                         for a in range(5, 361, 15)], text, (i,)))  # fmt: skip
                self.done.add(i)

    def edges(self):
        """Заобляне или фаска на ръбове: вертикалните се виждат отгоре като ъгли, другите са с думи в бележките."""
        d = self.d
        for f in self.feats:
            if f["t"] not in ("fillet", "chamfer"):
                continue
            i = f["r" if f["t"] == "fillet" else "c"]
            top, spec = self.views.get("top"), d["views"].get("top")
            plain = d["kind"] == "block" and top is not None and spec and not (spec.get("curve") or spec.get("round"))
            if f["t"] == "fillet" and f["edges"] == "vertical" and plain:
                pts = [((u, w), 0.0, None) for u, w, _, _ in D.corners(d, "top")]
                r = D.value(d, i)
                tips = [self.corner(pts[k - 1][0], p, pts[(k + 1) % len(pts)][0], r) for k, (p, _, _) in enumerate(pts)]
                tips = [t for t in tips if t]
                top.leaders.append(Leader([x for t in tips for x in t], times(len(tips)) + number(d, i, "R"), (i,)))
            else:
                size = number(d, i, "R") if f["t"] == "fillet" else f"{number(d, i)}×45°"
                self.notes.append(f"{D.label(d, f)}: {size}")
            self.done.add(i)


# --- Подреждането ------------------------------------------------------------------------------------------------------


def ways(lo: float, hi: float, tw: float) -> list[tuple]:
    """Как стои надписът на размер от lo до hi на листа: (как, от, до на реда, средата на надписа)."""
    n, mid = round(hi - lo, 4), (lo + hi) / 2
    if n >= tw + 2 * ARROW + 1:
        return [("in", lo, hi, mid)]
    a, b = lo - 2 * ARROW, hi + 2 * ARROW  # тясно: стрелките са отвън
    if n >= tw + 0.5:
        return [("over", a, b, mid)]
    return [("after", a, b + tw + 1.5, b + 0.75 + tw / 2), ("before", a - tw - 1.5, b, a - 0.75 - tw / 2)]


def clash(p: tuple, q: tuple, gap: float = 0.0) -> bool:
    return p[0] < q[2] + gap and q[0] < p[2] + gap and p[1] < q[3] + gap and q[1] < p[3] + gap


def base_of(v: View, side: str, row: int, s: float) -> float:
    """Къде е размерната линия на ред `row`, спрямо нулата на изгледа, мм на листа."""
    off = FIRST + row * PITCH
    return {"bottom": v.box[1] * s - off, "top": v.box[3] * s + off, "left": v.box[0] * s - off,
            "right": v.box[2] * s + off}[side]  # fmt: skip


def text_box(along: str, base: float, mid: float, tw: float, h: float) -> tuple:
    if along == "u":
        return (mid - tw / 2, base + 0.4, mid + tw / 2, base + 1.2 + h)
    return (base - 1.2 - h, mid - tw / 2, base - 0.4, mid + tw / 2)


def arrange(v: View, s: float, h: float) -> tuple[float, float, float, float]:
    """Размерите на изгледа по редове около него при мащаб s: късите най-близо, общите най-отвън, без застъпване.
    Връща докъде стигат (ляво, долу, дясно, горе), мм на листа спрямо нулата на изгледа."""
    u0, v0, u1, v1 = (x * s for x in v.box)
    rows: dict[str, list] = {side: [] for side in ("bottom", "top", "left", "right")}
    boxes: list[tuple] = []
    reach = [u0 - 5, v0 - 5, u1 + 5, v1 + 5]
    prefer = dict(zip("uv", PREFER[v.name]))
    for q in sorted(v.linear, key=lambda q: (q.total, min(x.hi - x.lo for x in q.spans))):
        tw = width(q.text, h)
        near0, near1 = (v0, v1) if q.along == "u" else (u0, u1)
        best = None
        for k, span in enumerate(q.spans):
            for way, x0, x1, mid in ways(span.lo * s, span.hi * s, tw):
                for side in SIDES[q.along]:
                    low = side == SIDES[q.along][0]
                    cross = sum((min(at) * s - near0) if low else (near1 - max(at) * s) for at in (span.at_lo, span.at_hi))
                    row = len(rows[side]) if q.total else 0
                    while row < len(rows[side]) and any(not free(x0, x1, way, r) for r in rows[side][row]):
                        row += 1
                    box = text_box(q.along, base_of(v, side, row, s), mid, tw, h)
                    cost = (row * PITCH + 0.3 * max(cross, 0) + (0 if side == prefer[q.along] else 4) + 0.01 * k
                            + {"in": 0, "over": 1.5}.get(way, 6) + 80 * any(clash(box, b, 0.5) for b in boxes))  # fmt: skip
                    if best is None or cost < best[0]:
                        best = (cost, span, side, row, way, x0, x1, box)
            if q.inside and q.inside[1] * s > h + 6 and span.hi * s - span.lo * s > tw + 2 * ARROW + 1:
                box = text_box(q.along, q.inside[0] * s + (h / 2 if q.along == "v" else -h / 2), (span.lo + span.hi) / 2 * s, tw, h)
                cost = 5.0 + 80 * any(clash(box, b, 0.5) for b in boxes)
                if cost < best[0]:
                    best = (cost, span, "inside", 0, "in", span.lo * s, span.hi * s, box)
        _, q.span, q.side, q.row, q.way, x0, x1, box = best
        boxes.append(box)
        if q.side != "inside":
            while len(rows[q.side]) <= q.row:
                rows[q.side].append([])
            rows[q.side][q.row].append((x0, x1, q.way))
            base = base_of(v, q.side, q.row, s)
            line = (x0, base - 2, x1, base + 2) if q.along == "u" else (base - 2, x0, base + 2, x1)
            for b in (box, line):
                reach = [min(reach[0], b[0]), min(reach[1], b[1]), max(reach[2], b[2]), max(reach[3], b[3])]
    return tuple(reach)


def free(x0: float, x1: float, way: str, other: tuple) -> bool:
    """Двата размера не се застъпват на един ред. Последователни размери (общ край) са един до друг."""
    a, b, w = other
    gap = -0.05 if way == w == "in" and min(abs(x0 - b), abs(a - x1)) < 0.05 else 1.5
    return x0 >= b + gap or a >= x1 + gap


def fit(views: dict[str, View], s: float, h: float, iso: tuple[float, float], paper: Paper, block: tuple) -> dict | None:
    """Местата на изгледите и на изометрията при мащаб s и буквите h; None: не се събират на листа."""
    reach = {n: arrange(v, s, h) for n, v in views.items()}
    cols, rows = {}, {}
    for n, (x0, y0, x1, y1) in reach.items():
        c, r = GRID[n]
        a = cols.get(c, (math.inf, -math.inf))
        cols[c] = (min(a[0], x0), max(a[1], x1))
        a = rows.get(r, (math.inf, -math.inf))
        rows[r] = (min(a[0], y0), max(a[1], y1 + CAPTION_H))
    X0, Y0, X1, Y1 = paper.room
    left_x = X1 - X0 - sum(b - a for a, b in cols.values()) - GAP * (len(cols) - 1)
    left_y = Y1 - Y0 - sum(b - a for a, b in rows.values()) - GAP * (len(rows) - 1)
    if left_x < 0 or left_y < 0:
        return None
    for share in (1.0, 0.5, 0.2, 0.0):
        gx, gy = (min(left / (n + 1), 20.0) * share for left, n in ((left_x, len(cols)), (left_y, len(rows))))
        ox, oy, x, y = {}, {}, X0 + gx, Y1 - gy
        for c in sorted(cols):
            ox[c] = x - cols[c][0]
            x += cols[c][1] - cols[c][0] + GAP + gx
        for r in sorted(rows):
            oy[r] = y - rows[r][1]
            y -= rows[r][1] - rows[r][0] + GAP + gy
        at = {n: (ox[GRID[n][0]], oy[GRID[n][1]]) for n in views}
        cells = {n: (at[n][0] + r[0], at[n][1] + r[1], at[n][0] + r[2], at[n][1] + r[3] + CAPTION_H) for n, r in reach.items()}
        if any(clash(c, block) for c in cells.values()):
            continue
        spot = iso_spot(cells, iso, s, paper, block)
        if spot:
            return {"s": s, "h": h, "at": at, "cells": cells, "iso": spot}
    return None


def iso_spot(cells: dict, size: tuple[float, float], s: float, paper: Paper, block: tuple) -> tuple | None:
    """Изометрията в най-голямото свободно място: (мащабът ѝ, средата). Не е по-едра от изгледите."""
    X0, Y0, X1, Y1 = paper.room
    taken = [*cells.values(), block]
    xs = sorted({X0, X1, *(x for c in taken for x in (c[0] - GAP / 2, c[2] + GAP / 2) if X0 < x < X1)})
    ys = sorted({Y0, Y1, *(y for c in taken for y in (c[1] - GAP / 2, c[3] + GAP / 2) if Y0 < y < Y1)})
    best = None
    for i, x0 in enumerate(xs):
        for x1 in xs[i + 1:]:
            for j, y0 in enumerate(ys):
                for y1 in ys[j + 1:]:
                    k = min((x1 - x0) / size[0], (y1 - y0 - CAPTION_H) / size[1])
                    if (best is None or k > best[0]) and not any(clash((x0, y0, x1, y1), c) for c in taken):
                        best = (k, ((x0 + x1) / 2, (y0 + y1 - CAPTION_H) / 2))
    scale = next((x for x in SCALES if best and x <= min(best[0], s)), None)
    return (scale, best[1]) if scale and scale >= 0.19 * s else None


# --- Листът ------------------------------------------------------------------------------------------------------------


@dataclass
class Page:
    """Готовият лист: операции (вид, слой, данни...) в мм и мащабът му (за DXF, който е в реални размери)."""

    scale: float
    h: float
    ops: list
    title: str
    texts: list  # правоъгълниците на надписите (за проверка, че не се застъпват)
    paper: Paper = PAPERS[0]


def scale_text(s: float) -> str:
    return f"{s:g}:1" if s >= 1 else f"1:{1 / s:g}"


def moved(p: tuple, o: tuple, s: float) -> tuple:
    """Линията от мм на изгледа в мм на листа."""
    def at(q):
        return (o[0] + q[0] * s, o[1] + q[1] * s)

    if p[0] == "line":
        return ("line", at(p[1]), at(p[2]))
    if p[0] == "poly":
        return ("poly", [at(q) for q in p[1]])
    return (p[0], at(p[1]), p[2] * s, *p[3:])


def dim_ops(v: View, q: Linear, h: float) -> tuple[list, tuple]:
    """Линейният размер на листа: помощните линии, размерната линия със стрелките и надписът; и мястото на надписа."""
    along = q.along
    k = 0 if along == "u" else 1
    o = v.at
    lo, hi = o[k] + q.span.lo * v.s, o[k] + q.span.hi * v.s
    tw = width(q.text, h)
    way, x0, x1, mid = next(w for w in ways(lo, hi, tw) if w[0] == q.way)
    if q.side == "inside":
        base = o[1 - k] + q.inside[0] * v.s + (h / 2 if along == "v" else -h / 2)
    else:
        base = o[1 - k] + base_of(v, q.side, q.row, v.s)

    def at(x, t):  # по размерната линия, встрани от нея (надписът е откъм плюса)
        return (x, base + t) if along == "u" else (base - t, x)

    ops = []
    if q.side != "inside":
        low = q.side in ("bottom", "left")
        for x, ends in ((lo, q.span.at_lo), (hi, q.span.at_hi)):
            edge = o[1 - k] + (min(ends) if low else max(ends)) * v.s
            t = edge - base if along == "u" else base - edge
            sign = 1 if t > 0 else -1
            if abs(t) > 1:
                ops.append(("line", "dim", at(x, t - sign * 0.8), at(x, -sign * 2)))
    ops.append(("line", "dim", at(x0, 0), at(x1, 0)))
    for x, out in ((lo, 1), (hi, -1)):
        side = out if way == "in" else -out
        ops.append(("fill", "dim", [at(x, 0), at(x + side * ARROW, ARROW * 0.17), at(x + side * ARROW, -ARROW * 0.17)]))
    box = text_box(along, base, mid, tw, h)
    ops.append(("text", "dim", at(mid, 0.9), q.text, h, "center", 0 if along == "u" else 90, box))
    record = {"p": (at(lo, 0), at(hi, 0)), "base": at(mid, 0), "angle": 0 if along == "u" else 90, "text": q.text,
              "mid": at(mid, 0.9 + h / 2), "way": way}  # fmt: skip
    start = [at(x, (o[1 - k] + (min(e) if q.side in ("bottom", "left") else max(e)) * v.s - base) * (1 if along == "u" else -1))
             if q.side != "inside" else at(x, 0) for x, e in ((lo, q.span.at_lo), (hi, q.span.at_hi))]  # fmt: skip
    return [("dim", record | {"from": start}, ops)], box


RES = 0.5  # мм: клетката на картата на заетото
REACH = (5, 7, 10, 14, 19, 25, 32, 42, 55)


class Busy:
    """Кое на листа е заето: линиите тежат малко, надписите и забранените места - много."""

    def __init__(self, paper: Paper):
        self.n = (int(paper.size[1] / RES), int(paper.size[0] / RES))
        self.map = np.full(self.n, 500.0)
        x0, y0, x1, y1 = (int(round(x / RES)) for x in paper.frame)
        self.map[y0 + 2:y1 - 2, x0 + 2:x1 - 2] = 0
        self.sum = None

    def lines(self, ops: list, weight: float = 1.0):
        from PIL import Image, ImageDraw

        im = Image.new("L", (self.n[1], self.n[0]), 0)
        draw = ImageDraw.Draw(im)
        for op in ops:
            if op[0] in ("line", "poly", "circle", "arc", "fill"):
                xy = np.asarray(op[2]) if op[0] in ("poly", "fill") else LN.points((op[0], *op[2:]))
                draw.line([(x / RES, y / RES) for x, y in xy], fill=1, width=1)
        self.map += weight * np.asarray(im, float)
        self.sum = None

    def box(self, b: tuple, weight: float = 60.0):
        x0, y0, x1, y1 = (int(round(x / RES)) for x in b)
        self.map[max(y0, 0):y1 + 1, max(x0, 0):x1 + 1] += weight
        self.sum = None

    def inside(self, b: tuple) -> float:
        if self.sum is None:
            self.sum = np.pad(self.map.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        x0, y0, x1, y1 = (int(round(x / RES)) for x in b)
        if x0 < 0 or y0 < 0 or x1 >= self.n[1] or y1 >= self.n[0]:
            return 1e6
        s = self.sum
        return float(s[y1 + 1, x1 + 1] - s[y0, x1 + 1] - s[y1 + 1, x0] + s[y0, x0])

    def along(self, p: tuple, q: tuple) -> float:
        n = max(2, int(math.dist(p, q) / RES))
        t = np.linspace(0.12, 1, n)
        x = np.clip(((p[0] + (q[0] - p[0]) * t) / RES).astype(int), 0, self.n[1] - 1)
        y = np.clip(((p[1] + (q[1] - p[1]) * t) / RES).astype(int), 0, self.n[0] - 1)
        return float(self.map[y, x].sum())


def lead(v: View, q: Leader, h: float, busy: Busy) -> tuple[list, tuple, float]:
    """Надписът с линия към отвор, дъга или джоб на най-свободното място наблизо."""
    tw = width(q.text, h) + 1.0
    best = None
    for u, w, angle, end in q.tips:
        x, y = v.px(u, w)
        c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
        for far in REACH:
            ex, ey = x + far * c, y + far * s
            for way in (1, -1) if abs(c) < 0.3 else ((1,) if c > 0 else (-1,)):
                box = (ex, ey + 0.2, ex + tw, ey + 1.2 + h) if way > 0 else (ex - tw, ey + 0.2, ex, ey + 1.2 + h)
                cost = 2.0 * busy.inside((box[0] - 0.7, box[1] - 0.9, box[2] + 0.7, box[3] + 0.5)) + 0.25 * far
                if best is not None and cost >= best[0]:
                    continue
                cost += 1.2 * busy.along((x, y), (ex, ey))
                if best is None or cost < best[0]:
                    best = (cost, x, y, ex, ey, way, box, end, c, s)
    cost, x, y, ex, ey, way, box, end, c, s = best
    ops = [("poly", "dim", [(x, y), (ex, ey), (ex + way * tw, ey)])]
    if end == "dot":
        ops.append(("fill", "dim", [(x + 0.6 * math.cos(t), y + 0.6 * math.sin(t)) for t in np.linspace(0, 2 * math.pi, 13)]))
    else:
        bx, by = x + ARROW * c, y + ARROW * s
        ops.append(("fill", "dim", [(x, y), (bx - ARROW * 0.17 * s, by + ARROW * 0.17 * c),
                                    (bx + ARROW * 0.17 * s, by - ARROW * 0.17 * c)]))  # fmt: skip
    ops.append(("text", "dim", ((box[0] + box[2]) / 2, ey + 0.9), q.text, h, "center", 0, box))
    return ops, box, cost


def title_block(d: dict, title: str, sub: str, s: float, date: str, paper: Paper) -> list:
    """Основният надпис (БДС EN ISO 7200) със знака за първи ъгъл."""
    x0, y0, x1, y1 = paper.block
    summary = D.summary(d)
    ops = [("poly", "frame", [(x0, y0), (x0, y1), (x1, y1)])]

    def line(a, b, layer="thin"):
        ops.append(("line", layer, a, b))

    def cell(x, y, label, text, h=3.5):
        ops.append(("text", "text", (x + 1.5, y - 3.2), label, 1.8, "left", 0, None))
        ops.append(("text", "text", (x + 1.5, y - 4.4 - h), text, h, "left", 0, None))

    line((x0, y1 - 14), (x1, y1 - 14))
    line((x0, y1 - 25), (x1, y1 - 25))
    line((x1 - 55, y1), (x1 - 55, y1 - 25))
    line((x1 - 28, y1), (x1 - 28, y1 - 25))
    line((x0 + 62, y1 - 14), (x0 + 62, y1 - 25))
    h = 5.0
    while h > 2.5 and width(title, h) > x1 - 55 - x0 - 4:
        h -= 0.5
    cell(x0, y1, "Наименование", title, h)
    cell(x1 - 55, y1, "Мащаб", scale_text(s), 5.0)
    cell(x1 - 28, y1, "Формат", paper.name, 5.0)
    cell(x0, y1 - 14, "Създаден с", "Orbitize", 3.5)
    cell(x0 + 62, y1 - 14, "Чертеж №", sub or "–", 3.5)
    cell(x1 - 55, y1 - 14, "Дата", date, 3.0)
    ops.append(("text", "text", (x1 - 26.5, y1 - 17.2), "Метод", 1.8, "left", 0, None))
    cx, cy = x1 - 17, y1 - 20.5  # пресечен конус и двата му кръга вдясно: първи ъгъл
    ops += [("poly", "thin", [(cx - 6, cy - 1.4), (cx, cy - 2.6), (cx, cy + 2.6), (cx - 6, cy + 1.4), (cx - 6, cy - 1.4)]),
            ("circle", "thin", (cx + 7, cy), 2.6), ("circle", "thin", (cx + 7, cy), 1.4)]  # fmt: skip
    text = f"Размерите са в мм. Измерени с шублер: {len(summary['measured'])}, оценени от снимките (*): {len(summary['estimated'])}."
    ops.append(("text", "text", (x0 + 1.5, y0 + 6.3), text, 2.5, "left", 0, None))
    ops.append(("text", "text", (x0 + 1.5, y0 + 1.8), "Линиите са от построения CAD модел (part.step).", 2.0, "left", 0, None))
    return ops


def axis_ops(v: View) -> list:
    """Осите на листа, с по 2,5 мм навън. Застъпените по една права (концентрични отвори, отвори един под друг) са една
    ос: две щрихпунктирни линии една върху друга изглеждат като плътна."""
    rows: dict[tuple, list] = {}
    for p, q in v.axes:
        a, b = v.px(*p), v.px(*q)
        k = 0 if abs(b[0] - a[0]) >= abs(b[1] - a[1]) else 1  # осите са по листа: хоризонтални и вертикални
        lo, hi = sorted((a[k], b[k]))
        if hi - lo > 1e-6:
            rows.setdefault((k, round(a[1 - k], 1)), []).append((lo - 2.5, hi + 2.5, a[1 - k]))
    out = []
    for (k, _), parts in rows.items():
        merged: list[list] = []
        for lo, hi, c in sorted(parts):
            if merged and lo <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], hi)
            else:
                merged.append([lo, hi, c])
        for lo, hi, c in merged:
            a, b = ((lo, c), (hi, c)) if k == 0 else ((c, lo), (c, hi))
            out.append(("line", "axis" if hi - lo > 14 else "thin", a, b))
    return out


def wrap(notes: list[str], h: float, room: float) -> list[str]:
    out = []
    for note in notes:
        line = ""
        for word in note.split():
            if line and width(f"{line} {word}", h) > room:
                out.append(line)
                line = "   " + word
            else:
                line = f"{line} {word}".strip() if line else word
        out.append(line)
    return out


def placed(d: dict, shape, way: dict, names: list[str]) -> tuple[dict[str, View], Items]:
    """Изгледите с размерите им. Един става разрез, ако показва повече и нито един размер не остава без линията си."""
    lines = {n: LN.project(shape, *way[n]) for n in names}
    for cut in SE.ranked(d, {n: way[n] for n in names})[:CUTS]:
        try:
            views = {n: View(n, *way[n], dict(lines[n])) for n in names}
            views[cut.view] = View(cut.view, *way[cut.view], SE.lines(shape, *way[cut.view], cut), cut=cut)
            items = Items(d, views)
            if SE.honest(views[cut.view]):
                return views, items
        except Exception:  # OpenCascade не успя да среже тялото: следващият разрез или обикновени изгледи
            log.exception("разрезът не стана: %s", cut)
    views = {n: View(n, *way[n], dict(lines[n])) for n in names}
    return views, Items(d, views)


def compose(d: dict, shape, title: str = "Детайл", sub: str = "", date: str = "") -> Page:
    """Листът за построеното тяло `shape` (в осите на описанието) по описанието d."""
    way = directions(d)
    views, items = placed(d, shape, way, wanted(d))
    cut = next((v.cut for v in views.values() if v.cut), None)
    iso = LN.project(shape, *(LN.UPRIGHT_ISO if d.get("upright") else LN.ISO))
    ib = LN.bounds(iso["seen"])
    size = (ib[2] - ib[0], ib[3] - ib[1])
    notes = wrap(items.notes, 2.5, BLOCK[0] - 6)
    above = len(notes) * 4.6 + 4 if notes else 0  # бележките са над основния надпис
    for paper in PAPERS:
        x0, y0, x1, y1 = paper.block
        block = (x0 - 2, y0, x1, y1 + above)
        got = next((g for s in SCALES for h in HEIGHTS if (g := fit(views, s, h, size, paper, block))), None)
        if got:
            break
    else:
        raise ValueError("the drawing does not fit on any sheet")
    s, h = got["s"], got["h"]
    ops, texts, busy = [], [], Busy(paper)
    busy.box(block, 500.0)
    x0, y0, x1, y1 = paper.frame
    ops.append(("poly", "frame", [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]))
    ops.append(("poly", "thin", [(0, 0), (paper.size[0], 0), paper.size, (0, paper.size[1]), (0, 0)]))
    for n, v in views.items():
        v.at, v.s = got["at"][n], s
        arrange(v, s, h)  # подреждането при избрания мащаб (последното пробвано може да е друго)
        drawn = [(p[0], layer, *p[1:]) for layer in ("hidden", "seen", "axis")
                 for p in (moved(p, v.at, s) for p in v.lines.get(layer, []))]  # fmt: skip
        drawn += axis_ops(v)
        areas = [Polygon([v.px(*p) for p in a.exterior.coords], [[v.px(*p) for p in r.coords] for r in a.interiors])
                 for a in v.lines.get("cut", [])]  # fmt: skip
        step = SE.spacing(areas)
        for a in areas:
            ops.append(("hatch", "hatch", [list(r.coords) for r in (a.exterior, *a.interiors)], step))
            busy.lines([("line", "hatch", *q) for q in SE.hatching(a, step)])
        if cut and n == SE.marked_on({k: way[k] for k in views}, cut):
            mark, boxes = SE.marks(v, cut, 3.5)
            drawn += mark
            for b in boxes:
                busy.box(b)
        ops += drawn
        busy.lines(drawn)
        cell = got["cells"][n]
        text = f"Разрез {SE.LETTER}–{SE.LETTER}" if v.cut else "Изглед " + CAPTION[n]
        box = (cell[0] + 1, cell[3] - 4, cell[0] + 1 + width(text, 2.0), cell[3] - 1)
        ops.append(("text", "soft", (cell[0] + 1, cell[3] - 3.6), text, 2.0, "left", 0, box))
        busy.box(box)
        texts.append((text, box))
        for q in v.linear:
            got_ops, box = dim_ops(v, q, h)
            ops += got_ops
            busy.lines(got_ops[0][2])
            busy.box(box)
            texts.append((q.text, box))
    k, mid = got["iso"]
    o = (mid[0] - (ib[0] + ib[2]) / 2 * k, mid[1] - (ib[1] + ib[3]) / 2 * k)
    drawn = [(p[0], layer, *p[1:]) for layer in ("soft", "seen") for p in (moved(p, o, k) for p in iso[layer])]
    ops += drawn
    busy.box((mid[0] - size[0] * k / 2, mid[1] - size[1] * k / 2, mid[0] + size[0] * k / 2, mid[1] + size[1] * k / 2), 3.0)
    text = "Изометрия" + ("" if k == s else f" ({scale_text(k)})")
    tw = width(text, 2.0)
    box = (mid[0] - tw / 2, mid[1] + size[1] * k / 2 + 2, mid[0] + tw / 2, mid[1] + size[1] * k / 2 + 5)
    ops.append(("text", "soft", (mid[0], box[1] + 0.4), text, 2.0, "center", 0, box))
    texts.append((text, box))
    busy.box(box)
    todo = [(v, q) for v in views.values() for q in v.leaders]
    for v, q in sorted(todo, key=lambda t: (len(t[1].tips), -len(t[1].text))):
        got_ops, box, _ = lead(v, q, h, busy)
        ops += got_ops
        busy.lines(got_ops, 3.0)
        busy.box(box)
        texts.append((q.text, box))
    for k, line in enumerate(reversed(notes)):
        ops.append(("text", "text", (paper.block[0] + 1.5, paper.block[3] + 3 + k * 4.6), line, 2.5, "left", 0, None))
    ops += title_block(d, title, sub, s, date or time.strftime("%d.%m.%Y"), paper)
    return Page(s, h, ops, title, texts, paper)


# --- Отделен процес ----------------------------------------------------------------------------------------------------


def load(out: Path, d: dict):
    """Тялото от part.step в осите на описанието (изправеният цилиндър е записан стоящ на дъното)."""
    import cadquery as cq

    got = cq.importers.importStep(str(out / "part.step")).vals()
    shape = got[0] if len(got) == 1 else cq.Compound.makeCompound(got)
    if d.get("upright"):
        shape = shape.translate(cq.Vector(-D.value(d, "D"), 0, 0)).rotate(cq.Vector(0, 0, 0), cq.Vector(0, 1, 0), 90)
    return shape


def write(out: Path, title: str = "Детайл", sub: str = "") -> Page:
    """drawing.pdf, drawing.png и drawing.dxf за построения детайл в папката out."""
    from . import plot

    d = json.loads((out / "design.json").read_text(encoding="utf-8"))
    page = compose(d, load(out, d), title, sub)
    plot.pdf(page, out / "drawing.pdf")
    plot.dxf(page, out / "drawing.dxf")
    plot.png(page, out / "drawing.png")
    return page


if __name__ == "__main__":
    from .. import guard

    guard.limit(3.0)
    write(Path(sys.argv[1]), *sys.argv[2:4])
