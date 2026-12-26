"""Съвпаденията между кадрите в базите на COLMAP: двата вида особености (SIFT и научените) в една база и проверка по тях
дали намерените камери са на местата си."""

import contextlib
import shutil
import sqlite3
from pathlib import Path
from typing import Callable

import numpy as np

from . import mesh as M

PAIR_ID = 2147483647  # COLMAP: номерът на двойка кадри е PAIR_ID * единия + другия

# Точка от единия кадър, видяна и в другия, лежи на една линия в него (епиполярната), която следва само от местата на
# двете камери. Точно съвпадение е до FIT_PX пиксела от нея; двойка кадри с под FIT_LEAST съвпадения не казва нищо, а от
# останалите всяка тежи най-много колкото FIT_MOST съвпадения (съседните кадри имат хиляди).
FIT_PX = 2.0
FIT_LEAST = 15
FIT_MOST = 100
# Кадърът е на грешно място, ако си пасват под LOST[0] от съвпаденията му и под LOST[1] от поне LOST[2] двойки с него. При
# добри камери на 6 истински видеа най-лошият кадър има 35% и 22%, а сбърканите - до 6% и 4%; очертанието на предмета не
# ги издава винаги (динозавър: кадър от обратната страна съвпадна с формата от останалите).
LOST = (0.2, 0.15, 4)


def found_matches(db: Path) -> tuple[dict, dict]:
    """({кадър: особеностите му [n, 2]}, {(кадър, кадър): проверените съвпадения между тях [k, 2]}) от база на COLMAP."""
    with contextlib.closing(sqlite3.connect(db)) as con:
        names = dict(con.execute("SELECT image_id, name FROM images"))
        points = {names[i]: np.frombuffer(b, np.float32).reshape(r, c)[:, :2]
                  for i, r, c, b in con.execute("SELECT image_id, rows, cols, data FROM keypoints") if r}  # fmt: skip
        pairs = {(names[(i - i % PAIR_ID) // PAIR_ID], names[i % PAIR_ID]): np.frombuffer(b, np.uint32).reshape(r, c)
                 for i, r, c, b in con.execute("SELECT pair_id, rows, cols, data FROM two_view_geometries") if r}  # fmt: skip
    return points, pairs


def both_matches(sift: Path, learned: Path, db: Path, listed: Path) -> int:
    """Особеностите и съвпаденията на двата вида в една база db (listed: съвпаденията като текст за matches_importer).
    Връща колко двойки кадри имат съвпадения."""
    none = np.zeros((0, 2), np.float32)
    (p1, m1), (p2, m2) = found_matches(sift), found_matches(learned)
    shutil.copyfile(learned, db)
    with contextlib.closing(sqlite3.connect(db)) as con:
        ids = {n: i for i, n in con.execute("SELECT image_id, name FROM images")}
        for table in ("matches", "two_view_geometries", "descriptors", "keypoints"):
            con.execute(f"DELETE FROM {table}")
        for n, i in ids.items():
            q = np.r_[p1.get(n, none), p2.get(n, none)].astype(np.float32)
            con.execute("INSERT INTO keypoints (image_id, rows, cols, data) VALUES (?, ?, ?, ?)", (i, len(q), 2, q.tobytes()))
        con.commit()
    lines, pairs = [], sorted({tuple(sorted(k)) for k in (*m1, *m2)})
    for a, b in pairs:
        rows = []
        for m, before in ((m1, {}), (m2, p1)):  # научените са след тези на SIFT
            got = m.get((a, b))
            if got is None:
                got = m[(b, a)][:, ::-1] if (b, a) in m else none
            rows.append(got.astype(np.int64) + [len(before.get(a, none)), len(before.get(b, none))])
        lines.append(f"{a} {b}\n" + "".join(f"{i} {j}\n" for i, j in np.concatenate(rows)) + "\n")
    listed.write_text("".join(lines))
    return len(pairs)


def fitting(views: M.Views, found: list[tuple[dict, dict]], straight: Callable[[np.ndarray], np.ndarray]) -> tuple[int, set[str]]:
    """(колко съвпадения си пасват при тези камери; кадрите на грешно място: LOST). found: found_matches на всяка база;
    straight: пиксели -> посоки (x, y) пред камерата, без изкривяването на обектива."""
    at = {n: i for i, n in enumerate(views.names)}
    total, votes = 0, {n: np.zeros(4) for n in at}  # съвпаденията: пасват, всички; двойките: пасват (по тежест), броят им
    for points, pairs in found:
        rays = {n: np.c_[straight(q.astype(float)), np.ones(len(q))] for n, q in points.items() if n in at}
        for (a, b), m in pairs.items():
            if a not in at or b not in at or len(m) < FIT_LEAST:
                continue
            i, j = at[a], at[b]
            turn = views.R[j] @ views.R[i].T
            x, y, z = views.t[j] - turn @ views.t[i]
            essential = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]]) @ turn
            p, q = rays[a][m[:, 0]], rays[b][m[:, 1]]
            there, back = p @ essential.T, q @ essential  # линиите в другия кадър и обратно
            wide = np.sqrt((there[:, :2] ** 2).sum(1) + (back[:, :2] ** 2).sum(1))
            fits = np.abs((q * there).sum(1)) * views.K[0][0] < FIT_PX * np.maximum(wide, 1e-12)
            total += int(fits.sum())
            weight = min(len(m), FIT_MOST)
            for n in (a, b):
                votes[n] += weight * fits.mean(), weight, weight * (fits.mean() > 0.5), 1
    lost = {n for n, (good, every, pairs_ok, many) in votes.items()
            if many >= LOST[2] and good < LOST[0] * every and pairs_ok < LOST[1] * every}  # fmt: skip
    return total, lost
