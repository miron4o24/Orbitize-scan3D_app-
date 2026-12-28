"""Снимки (или видео кадри) -> положения на камерите (COLMAP) -> гъсти точки (OpenMVS) -> мрежа за печат (app.mesh)."""

import contextlib
import functools
import json
import os
import re
import shutil
import sqlite3
import struct
import subprocess
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path
from typing import Callable

import imageio_ffmpeg
import numpy as np
import pymeshlab
import trimesh
from PIL import Image
from scipy import ndimage
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from . import depth as D
from . import fuse as F
from . import guard
from . import matches as MA
from . import mesh as M
from . import motion as MO
from . import parallel as PAR
from . import refine as RF
from . import segment as S
from . import stand as ST
from . import texture as TX
from . import video as V

# Инструментите се намират в PATH (scripts/run-server.ps1 ги добавя на Windows). При нужда ffmpeg идва от версията в
# пакета за pip.
COLMAP = os.environ.get("COLMAP", "colmap")
FFMPEG = shutil.which("ffmpeg") or imageio_ffmpeg.get_ffmpeg_exe()
THREADS = str(os.cpu_count() or 2)
SIFT_THREADS = str(max(1, (os.cpu_count() or 2) // 2))  # по една на ядро: всяка държи около половин GB
MAX_IMAGE = os.environ.get("MAX_IMAGE_SIZE", "1600")
MAX_POINTS = 1_500_000  # пази почистването и Поасон в рамките на няколко GB памет
VIDEO = "video.mp4"  # в папката на задачата; съдържание MP4 или MOV, ffmpeg се води по съдържанието
MAX_FRAME_SIDE = 1920  # кадрите за гъсто съпоставяне и всичко освен текстурата се смаляват до това
# Бързи сканирания: гъстото съпоставяне при този размер отнема около 55% от времето. Клетките на слятата повърхност
# (0,25% от предмета) все още покриват повече от пиксел; текстурата пази кадрите си в пълен размер.
QUICK_FRAME_SIDE = 1440
# Експресни сканирания (Pro, около 5 минути на 12-те нишки на сървъра): по времената на стъпките при сканиране с 80
# кадъра съпоставянето на снимки расте с квадрата на кадрите, а останалото с кадрите; 30 кадъра, гъсто съпоставяне при
# 1280 px, без проход на MobileSAM (1,5 мин) и клетки за сливане от 0,4% (четвърт от клетките) дават около 4-5 мин.
EXPRESS_FRAMES = 30
EXPRESS_FRAME_SIDE = 1280
EXPRESS_VOXEL = 0.004
# Един инкрементален модел с този дял от кадрите: глобалният алгоритъм не се изпълнява допълнително (помага само
# когато инкременталният раздели сканирането на части).
ONE_PIECE = 0.95
# Разположени (съгласни с очертанията) под този дял от кадрите с маска: инкременталният алгоритъм още веднъж, от
# друго начало (RETRY_SEED, по-малък ъгъл за първата двойка). Той не е детерминиран: същото видео (задача 62d7) на
# сървъра даде модел от един кадър, а на лаптопа 25 от 48 разположени. Повтаря се само решаването (около 10-40 с на
# сървъра); особеностите, съпоставянето и маските остават.
RETRY_BELOW = 0.75
RETRY_SEED = "7"
# Ако инкременталният алгоритъм със SIFT разположи по-малко от толкова от кадрите в една част, кадрите се разполагат
# и с научени особености (ALIKED) и съпоставяне (LightGlue), но само за да се съединят частите на SIFT (вижте
# bridge_pieces). Метална колонка върху поднос с повтарящи се сладкиши: SIFT я раздели на ниския кръг (28 кадъра) и
# високия (15), без общи кадри; ALIKED + LightGlue разположи всичките 48 в една част, но десетина от високите - на
# грешно място (повтарящата се шарка), различно при всяко пускане, а очертанията на кръгъл предмет не го издават:
# гъстите точки след това минаваха през 81% от формата. Затова неговият модел се използва сам само когато частите на
# SIFT го потвърждават (LEARNED_CONFIRMED). Само тогава, защото е няколко пъти по-бавно на процесор.
LEARNED_BELOW = 0.95
# Моделът с научените особености се използва сам (без съединяване), когато всяка част на SIFT с поне BRIDGE_MIN
# кадъра има поне толкова от кадрите си на едно и също място в него (same_place): там, където SIFT знае, той го
# потвърждава. The Rock върху черна кутия (задача 109a68, 17.11.2026): части на SIFT от 13 и 7 кадъра, и двете изцяло
# на мястото си в научения модел на всичките 50 кадъра. Съединени, кадрите на частта от 7 (лицето) останаха решени с
# нейното фокусно разстояние (1388 px), а се използваха с това на основата (1480): очертанията им се съгласяваха
# 78-83% вместо 90%, а моделът излезе с двойни очи и размазано лице. Наученият модел сам: 91,5% срещу 87,1% съединен,
# без съединяването (1,5 мин на сървъра). Колонката от LEARNED_BELOW: 6 от 15-те кадъра на високия кръг на мястото
# си, затова там се съединява както преди.
LEARNED_CONFIRMED = 0.9
# Част на SIFT, несъгласна с научения модел, не го отхвърля, ако очертанията се съгласяват с него с толкова повече,
# отколкото с нея самата: тогава грешната е тя. Фродо върху черна кутия (задача 9ce800, 18.11.2026): частта от 23
# кадъра с кадрите на лицето (3-8) сложени грешно, очертанията ѝ съгласни 60,5%; наученият модел - 93,2% за всичките
# 50 (15 от 23 на същото място). Съединени около тази част, кадрите на лицето бяха 53-62%: дупки в лицето. Колонката
# от LEARNED_BELOW: частта 85%, наученият модел 66% - частта остава.
LEARNED_BETTER = 0.1
BOTH_TRIES = 3  # решения от двата вида съвпадения, всяко от друго начало (both_cameras)
UNSTEADY = "unsteady.txt"  # до модела на камерите: кадрите, които всеки път излизат на друго място
NEARLY = 0.9  # модел с поне толкова от най-многото кадри на мястото си се сравнява по съвпаденията (the_best)
BOTH_ENOUGH = 0.85  # толкова от кадрите съгласни в решението от двата вида съвпадения (both_cameras): частите не се лепят
LEARNED_FEATURES = 2048  # на кадър: при 4096 съпоставянето е 3 пъти по-бавно, а кадрите - същите
# Двойките за него (вижте match_pairs): по-малко от тези за SIFT, защото LightGlue е около 1 с на двойка на процесор, а
# моделът му е само резервен (при неуспех на SIFT).
LEARNED_NEAR, LEARNED_EVERY = 3, 3
# Мрежите му се пускат по няколко наведнъж, но всяка заема GB: 12 (колкото са нишките) не се събраха в паметта и
# резервният път отпадна точно там, където е нужен (носорог на гола маса: 26 от 50 кадъра; с две мрежи - всичките 50,
# камерите до 2,3% от точните). Затова са колкото се събират, а при неуспех се опитва пак с по-малко.
LEARNED_GB = (3.0, 1.0)  # GB за една мрежа: особеностите; съпоставянето
# Кадър е на едно и също място в два модела, когато след напасването им центърът му е до толкова от размаха на
# камерите, а посоката му - до толкова градуса; за съединяване трябват поне толкова такива кадъра.
BRIDGE_CENTER = 0.03
BRIDGE_TURN = 5.0
BRIDGE_MIN = 4
PATH_TURN = 30.0  # градуса между посоките на съседни кадри, над които пътят на камерата е прекъснат
PATH_GAP = 5  # липсващи кадри между два разположени, над които не се знае дали пътят е непрекъснат
PATH_TRUSTED = 2  # потвърдени от SIFT кадъра, с които откъс от пътя на научения модел е за вярване
PATH_SOLID = 3  # кадъра в непрекъснат откъс от част на SIFT, от които мястото им там не се поправя
# Пренесена част се нагласява (завъртане, отместване, мащаб около предмета) така, че очертанията на всички кадри да са
# най-съгласни (OutlineScore): през няколкото общи кадъра мащабът и наклонът ѝ излизат грешни с до 9% и 9 градуса
# (колонка: съгласие 81%, след нагласяне 87%, при 89% за най-голямата част сама). Уточняването на COLMAP след това
# го разваляше (64%): между частите почти няма общи точки. JOIN_TURN, JOIN_SHIFT, JOIN_SCALE: докъде се търси
# (градуси, проценти от размера на предмета, проценти). JOIN_WORSE: колко по-несъгласни от най-голямата част сама
# може да са очертанията с още една част или група кадри, за да остане тя.
JOIN_AGREE = 0.9
JOIN_TURN, JOIN_SHIFT, JOIN_SCALE = 12.0, 30.0, 20.0
JOIN_WORSE = 0.07
JOIN_OWN = 0.12  # колко по-несъгласни от основата може да са очертанията само на добавяните кадри
JOIN_STRAY = 0.5  # кадър на основата с под толкова от обичайното съгласие на очертанието си не участва
JOIN_TRIES = 300  # най-много толкова оценки при грубото търсене (и една трета от тях при уточняването)
JOIN_GROUP = 0.02  # с толкова по-несъгласни очертания най-много се приема група кадри само от научения модел
JOINED = "joined"  # файл в папката на модел, съединен така
# От размера на предмета: колко пред измерена точка от повърхността кадър трябва да вижда през обвивката, за да я
# издълбае (гъстите точки имат шум от няколко десети от процента).
FREE_MARGIN = 0.02
# Усещането на телефона за посока нагоре, завъртяно кадър по кадър в координатите на решаващия алгоритъм, трябва да е
# съгласувано толкова добре (медиана в градуси), за да му се вярва: така дневникът на положението се проверява спрямо
# решените камери.
GRAVITY_AGREE = 10.0
# Под този дял от кадрите, разположени от решаващия алгоритъм, се пробват сензорите за движение на телефона
# (app/motion.py): едноцветна колонка върху кадифе имаше 46 от 80 разположени кадъра от част от кръга и излезе клин с
# ръбове.
SFM_ENOUGH = 0.85
# Повърхността, слята от картите на дълбочината (app/fuse.py), се използва, когато гъстите точки са толкова близо до
# нея (медиана, от размера на предмета; при дрелка 0,2%) и поне половината кадри са влезли в нея; иначе Поасон върху
# гъстите точки.
FUSED_OFF = 0.01


class Failed(Exception):
    """Съобщение за неуспех за потребителя."""


OOM_WORDS = ("bad allocation", "bad_alloc", "out of memory", "memoryerror", "failed to allocate", "not enough memory")


def ran_out_of_memory(job: Path, since: int = 0) -> bool:
    """В дневника на задачата (от байт `since` нататък) има грешка от недостиг на памет."""
    try:
        with open(job / "log.txt", "rb") as f:
            f.seek(since)
            text = f.read().decode("utf-8", "replace").lower()
    except OSError:
        return False
    return any(w in text for w in OOM_WORDS)


def log_size(job: Path) -> int:
    try:
        return (job / "log.txt").stat().st_size
    except OSError:
        return 0


# Съвети към потребителя в отчета на модела ("tips"; приложението ги показва под модела), когато видеото е заснето
# така, че моделът страда: какво се е объркало и как да се заснеме следващия път. Само по измереното в самото
# сканиране.
TIPS = "tips.json"
TIP_TEXT = {
    # SIFT не свързва кадрите в една част: еднообразна повърхност под предмета (черна кутия под фигурка: най-голямата
    # част 13 от 50 кадъра, задача 109a; същата фигурка върху шарен поднос: 44 от 48 в една част) или резки движения.
    # Тогава камерите се разполагат по по-бавния и по-неточен начин (4,5 мин повече; двойни очи в текстурата).
    "plain": "Камерата трудно разбираше откъде е заснет всеки кадър. Сложете предмета върху нещо шарено (вестник, "
             "списание, шарена кърпа) и обикаляйте бавно: моделът излиза по-точен и по-бързо.",
    # Бели отблясъци по предмета: при същата фигурка с лампа/светлина отблизо 1,1-1,9% от предмета (до 39% в кадър),
    # при всички добри сканирания под 0,15%. Отблясъкът се мести с камерата и разваля и формата, и цветовете.
    "glare": "По предмета имаше силни отблясъци. Изключете светлината на телефона и не го осветявайте отблизо: "
             "по-добре равна светлина в стаята или до прозорец.",
    # app/stand.py: очертанията излизат през долния ръб в повечето кадри и MobileSAM отделя предмета от това под него.
    "stand": "Предметът стои върху нещо, което не се вижда цяло във видеото, затова е направен само предметът отгоре. "
             "Ако искате и поставката, снимайте от по-далече, така че да се вижда цялата.",
}
PLAIN_BELOW = 0.6  # най-голямата част на SIFT е под толкова от кадрите
GLARE_ABOVE = 0.8  # медианният процент от предмета с канал >= 250 в кадрите над толкова
GLARE_LEVEL = 250


def tip(job: Path, key: str):
    """Добавя съвета `key` (TIP_TEXT) към отчета на задачата."""
    path = job / TIPS
    try:
        have = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
        if key not in have:
            path.write_text(json.dumps(have + [key]), encoding="utf-8")
    except (OSError, ValueError):
        pass
    note(job, f"tip for the user: {key}")


def tips(job: Path) -> list[str]:
    try:
        keys = json.loads((job / TIPS).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [TIP_TEXT[k] for k in keys if k in TIP_TEXT]


def glare_share(photos: Path, masks: dict[str, np.ndarray], every: int = 6) -> float | None:
    """Медианният процент от предмета (по маските), който е преекспониран, в всеки `every`-ти кадър с маска."""
    vals = []
    for name in sorted(masks)[::every]:
        m = masks[name] > 0
        if m.sum() < 50:
            continue
        with Image.open(photos / name) as im:
            a = np.asarray(im.convert("RGB").resize((m.shape[1], m.shape[0])))
        vals.append(float((a[m].max(1) >= GLARE_LEVEL).mean() * 100))
    return float(np.median(vals)) if vals else None


def note(job: Path, text: str):
    """Ред в log.txt на задачата до изхода на инструментите (GET /jobs/{id}/log)."""
    try:
        # UTF-8: подразбиращото се на Windows (cp1252) не може да запише българския текст в някои редове и записът би
        # провалил задачата.
        with open(job / "log.txt", "a", encoding="utf-8", errors="replace") as f:
            f.write(f"\n[{time.strftime('%H:%M:%S')}] {text}\n")
    except OSError:  # задачата е изтрита междувременно
        pass


@functools.cache
def has_learned_features() -> bool:
    """COLMAP 4 с особености ALIKED и съпоставяне LightGlue (моделите ONNX се изтеглят при първото използване)."""
    r = subprocess.run([COLMAP, "feature_extractor", "-h"], capture_output=True, text=True)
    return "AlikedExtraction" in r.stdout + r.stderr


@functools.cache
def colmap_prefixes() -> tuple[str, str]:
    """COLMAP 4 преименува опциите SiftExtraction./SiftMatching. на FeatureExtraction./FeatureMatching."""
    r = subprocess.run([COLMAP, "feature_extractor", "-h"], capture_output=True, text=True)
    out = r.stdout + r.stderr  # COLMAP 4 печата помощта в stderr
    return ("FeatureExtraction", "FeatureMatching") if "FeatureExtraction.use_gpu" in out else ("SiftExtraction", "SiftMatching")


@functools.cache
def has_global_mapper() -> bool:
    """COLMAP 4 включва GLOMAP като `colmap global_mapper`; пакетът на Debian (3.x) не го включва."""
    r = subprocess.run([COLMAP, "help"], capture_output=True, text=True)
    return "global_mapper" in r.stdout + r.stderr


def video_format(video: Path) -> str:
    """Кодек, размер и кадрова честота, както ги чете ffmpeg: приложението иска 4K, но телефони без него в приложния
    интерфейс на камерата записват по-малко (наблюдавано: 1080p), а този размер ограничава детайла повече от всичко
    тук."""
    r = subprocess.run([FFMPEG, "-hide_banner", "-i", str(video)], capture_output=True, text=True, errors="replace")
    line = next((ln.strip() for ln in r.stderr.splitlines() if "Video:" in ln), "")
    return line.split("Video:", 1)[1].strip()[:200] if line else "unknown"


# Добавяне на липсваща страна: кадрите на изходния модел чакат тук (app/main.py start_job), докато излязат тези от
# новото видео.
MORE_FRAMES = "more_frames"
EXTRA_FRAMES = 30  # кадри от новото видео: старите вече покриват останалото


def frames_to_take(job: Path, most: int) -> int:
    return min(most, EXTRA_FRAMES) if (job / MORE_FRAMES).is_dir() else most


def merge_more_frames(job: Path, photos: Path):
    """Кадрите на изходния модел до тези от новото видео, решени заедно като едно сканиране. Дневникът на положението
    покрива само новото видео, затова отпада. Всички кадри трябва да са с един размер: решаващият алгоритъм ги приема
    като една камера."""
    more = job / MORE_FRAMES
    if not more.is_dir():
        return
    old = sorted(more.glob("*.jp*g"))
    new = sorted(photos.glob("*.jp*g"))
    if not old or not new:
        raise Failed("Кадрите на модела вече ги няма. Направете ново сканиране.")
    with Image.open(old[0]) as a, Image.open(new[0]) as b:
        if a.size != b.size:
            raise Failed("Заснемете допълнението със същия телефон и в същото положение като първото видео.")
    for f in old:
        shutil.copy(f, photos / f.name)
    (job / MO.MOTION).unlink(missing_ok=True)
    (job / MO.FRAME_TIMES).unlink(missing_ok=True)
    note(job, f"adding a side: {len(new)} new frames with the model's {len(old)}")


def extract_frames(video: Path, photos: Path, work: Path, sh: Callable[[str, list], None], most: int = V.MAX_FRAMES) -> int:
    """Записва най-резките, равномерно разпределени кадри от видеото (най-много `most`) като photos/img_0001.jpg...
    Връща колко са."""
    for p in photos.glob("*.jp*g"):  # повторен опит извлича отново от видеото
        p.unlink()
    note(work.parent, f"video file: {video_format(video)}")
    # И двата прохода на ffmpeg започват със същия филтър fps, така че кадър n означава един и същ кадър и в двата.
    raw = work / "thumbs.gray"
    sh("reading video", [FFMPEG, "-v", "error", "-y", "-i", video, "-an",
        "-vf", f"fps={V.CANDIDATE_FPS},scale={V.THUMB}:{V.THUMB},format=gray", "-f", "rawvideo", raw])  # fmt: skip
    thumbs = np.fromfile(raw, np.uint8)
    raw.unlink()
    scores = V.score_thumbs(thumbs)
    if len(scores) < max(V.MIN_FRAMES, V.MIN_SECONDS * V.CANDIDATE_FPS):
        raise Failed("Видеото е твърде кратко. Обиколете предмета бавно и докрай (около 30–60 секунди).")
    keep = V.pick(scores, V.frame_count(len(scores), most), V.motion(thumbs))
    del thumbs
    # Кога е заснет всеки кадър, за съпоставяне с положението на телефона (app/motion.py). Филтърът fps поставя
    # кандидат n на n / CANDIDATE_FPS с след първия кадър.
    times = {f"img_{i + 1:04d}.jpg": round(k / V.CANDIDATE_FPS, 3) for i, k in enumerate(keep)}
    (work.parent / MO.FRAME_TIMES).write_text(json.dumps(times))
    kept = scores[keep]
    note(work.parent, f"video: {len(scores)} candidate frames, kept {len(keep)}; sharpness of kept frames "
         f"min {kept.min():.0f} / median {np.median(kept):.0f}, of all frames median {np.median(scores):.0f}")  # fmt: skip
    select = "+".join(f"eq(n,{i})" for i in keep)
    # Пълен размер до 4K: текстурата чете дребен текст от тях (app/texture.py); решаването на камерите и гъстото
    # съпоставяне сами ги смаляват.
    scale = f"scale=w='trunc(iw*min(1,{TX.TEXTURE_SIDE}/max(iw,ih))/2)*2':h=-2"
    sh("picking frames", [FFMPEG, "-v", "error", "-y", "-i", video, "-an",
        "-vf", f"fps={V.CANDIDATE_FPS},select='{select}',{scale}", "-fps_mode", "vfr", "-q:v", "2",
        photos / "img_%04d.jpg"])  # fmt: skip
    return len(list(photos.glob("*.jpg")))


# идентификатор на модел на камера в COLMAP -> (брой параметри, дали има отделни fx и fy)
CAMERA_MODELS = {0: (3, False), 1: (4, True), 2: (4, False), 3: (5, False), 4: (8, True), 5: (8, True), 6: (12, True)}


def read_cameras(path: Path) -> dict[int, tuple[int, int, int, tuple[float, ...]]]:
    """(идентификатор на модел в COLMAP, ширина, височина, параметри) за всеки идентификатор на камера от cameras.bin."""
    cams = {}
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        for _ in range(n):
            cid, model, w, h = struct.unpack("<iiQQ", f.read(24))
            if model not in CAMERA_MODELS:
                raise ValueError(f"unsupported COLMAP camera model {model}")
            count, _ = CAMERA_MODELS[model]
            cams[cid] = (model, w, h, struct.unpack(f"<{count}d", f.read(8 * count)))
    return cams


def read_cameras_bin(path: Path) -> dict[int, tuple[float, float, float, float]]:
    """fx, fy, cx, cy за всеки идентификатор на камера от cameras.bin на COLMAP. Изкривяването на обектива се
    пренебрегва: точно след корекцията (PINHOLE), достатъчно близко за оценка на решение преди нея (SIMPLE_RADIAL,
    OPENCV...)."""
    return {
        cid: (p[0], p[1], p[2], p[3]) if CAMERA_MODELS[model][1] else (p[0], p[0], p[1], p[2])
        for cid, (model, _w, _h, p) in read_cameras(path).items()
    }


def distort(model: int, p: tuple[float, ...], x: np.ndarray, y: np.ndarray):
    """Пиксел (u, v) в оригиналния кадър от нормализирани координати (x, y) за простите модели на обектив в COLMAP
    (както ги изкривява COLMAP); None за останалите."""
    r2 = x * x + y * y
    if model in (0, 2, 3):  # SIMPLE_PINHOLE f cx cy, SIMPLE_RADIAL f cx cy k, RADIAL f cx cy k1 k2
        f, cx, cy = p[:3]
        k1, k2 = (p[3:] + (0.0, 0.0))[:2]
        s = 1 + k1 * r2 + k2 * r2 * r2
        return f * x * s + cx, f * y * s + cy
    if model in (1, 4):  # PINHOLE fx fy cx cy, OPENCV fx fy cx cy k1 k2 p1 p2
        fx, fy, cx, cy = p[:4]
        k1, k2, p1, p2 = (p[4:] + (0.0,) * 4)[:4]
        s = 1 + k1 * r2 + k2 * r2 * r2
        xd = x * s + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        yd = y * s + 2 * p2 * x * y + p1 * (r2 + 2 * y * y)
        return fx * xd + cx, fy * yd + cy
    return None


PLAIN_LENS = (0, 1, 2, 3, 4)  # моделите на обектив, които distort познава


def straight(camera: tuple, q: np.ndarray) -> np.ndarray:
    """Обратното на distort: посоките (x, y) пред камерата (model, w, h, p) за пикселите q [n, 2]."""
    model, _, _, p = camera
    f, c = (p[:2], p[2:4]) if CAMERA_MODELS[model][1] else ((p[0], p[0]), p[1:3])
    out = (q - c) / f
    for _ in range(8):
        out = out - (np.stack(distort(model, p, *out.T), 1) - q) / f
    return out


def undistort_masks(masks: dict[str, np.ndarray], distorted: Path, undistorted: Path):
    """Маските на предмета, завъртени така, както коригиращият инструмент на COLMAP е завъртял кадрите (от моделите на
    камерите на входа и изхода му), вместо сегментиране на коригираните кадри наново (2,5 минути от сканиране). Връща
    ({име: маска}, {име: (ширина, височина)}) или None за модел на обектив, който `distort` не познава."""
    src = read_cameras(distorted / "cameras.bin")
    src_cam = {name: cid for name, _, _, cid in read_images_bin(distorted / "images.bin")}
    dst = read_cameras(undistorted / "cameras.bin")
    out, sizes = {}, {}
    for name, _, _, cid in read_images_bin(undistorted / "images.bin"):
        model, w, h, (fx, fy, cx, cy) = dst[cid][0], dst[cid][1], dst[cid][2], dst[cid][3][:4]
        smodel, _, _, sp = src[src_cam[name]]
        if model != 1:  # коригиращият инструмент записва камери PINHOLE
            return None
        cols, rows = np.meshgrid((np.arange(max(1, w // S.MASK_SCALE)) + 0.5) * S.MASK_SCALE,
                                 (np.arange(max(1, h // S.MASK_SCALE)) + 0.5) * S.MASK_SCALE)  # fmt: skip
        uv = distort(smodel, sp, (cols - cx) / fx, (rows - cy) / fy)
        if uv is None:
            return None
        u, v = uv
        m = ndimage.map_coordinates(masks[name].astype(np.float32), [v / S.MASK_SCALE - 0.5, u / S.MASK_SCALE - 0.5],
                                    order=1, cval=0.0)  # fmt: skip
        out[name], sizes[name] = np.clip(np.rint(m), 0, 255).astype(np.uint8), (w, h)
    return out, sizes


def read_images_bin(path: Path):
    """[(име, R, t, идентификатор на камера)] от images.bin на COLMAP: световната точка X е в R X + t в камерата."""
    out = []
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        for _ in range(n):
            _id, qw, qx, qy, qz, tx, ty, tz, cam = struct.unpack("<I7dI", f.read(64))
            name = bytearray()
            while (c := f.read(1)) != b"\0":
                name += c
            (n2d,) = struct.unpack("<Q", f.read(8))
            f.seek(24 * n2d, 1)
            R = np.array(
                [
                    [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
                    [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
                    [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
                ]
            )
            out.append((name.decode(), R, np.array([tx, ty, tz]), cam))
    return out


def read_points_bin(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """(точки (n, 3), цветове (n, 3) uint8) от points3D.bin на COLMAP: редките точки на решаващия алгоритъм."""
    data = path.read_bytes()
    (n,) = struct.unpack_from("<Q", data, 0)
    pts, cols = np.empty((n, 3)), np.empty((n, 3), np.uint8)
    at = 8
    for i in range(n):
        # идентификатор (uint64), x y z (double), r g b (uint8), грешка (double), дължина на следата (uint64), после
        # толкова двойки uint32 (идентификатор на изображение, индекс на 2D точка)
        x, y, z, r, g, b, _err, track = struct.unpack_from("<3d3BdQ", data, at + 8)
        pts[i], cols[i] = (x, y, z), (r, g, b)
        at += 8 + 43 + 8 * track
    return pts, cols


def read_views(model: Path) -> M.Views:
    cams = read_cameras_bin(model / "cameras.bin")
    imgs = read_images_bin(model / "images.bin")
    return M.Views(
        R=np.array([i[1] for i in imgs]),
        t=np.array([i[2] for i in imgs]),
        K=np.array([cams[i[3]] for i in imgs]),
        names=[i[0] for i in imgs],
    )


def read_image_ids(path: Path) -> list[int]:
    """Идентификаторите в COLMAP на изображенията по реда в images.bin (реда на read_views)."""
    ids = []
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        for _ in range(n):
            ids.append(struct.unpack("<I", f.read(4))[0])
            f.seek(60, 1)
            while f.read(1) != b"\0":
                pass
            (n2d,) = struct.unpack("<Q", f.read(8))
            f.seek(24 * n2d, 1)
    return ids


def mvs_indices(path: Path) -> list[int]:
    """За всяко изображение по реда в images.bin, индексът му в сцената на OpenMVS (InterfaceCOLMAP добавя
    регистрираните изображения по реда на идентификаторите в COLMAP)."""
    ids = read_image_ids(path)
    rank = {colmap_id: i for i, colmap_id in enumerate(sorted(ids))}
    return [rank[i] for i in ids]


def neighbor_lines(views: M.Views, index: list[int], best_deg=12.0, lo_deg=4.0, hi_deg=35.0, n=8) -> list[str]:
    """Партньорите на всеки кадър за гъсто съпоставяне, като редове за --view-neighbors-file на OpenMVS "<id> <id>
    ...". OpenMVS избира партньори по общи редки точки; при еднообразна маса те са малко и много кадри не
    получаваха нито един (без никаква дълбочина). Кадри от обиколка са добри партньори, когато гледат предмета на
    разстояние от няколко до около 35°."""
    d = views.dirs
    angle = np.degrees(np.arccos(np.clip(d @ d.T, -1, 1)))
    lines = []
    for i in range(len(views)):
        ok = np.flatnonzero((angle[i] >= lo_deg) & (angle[i] <= hi_deg))
        if len(ok) < 2:  # малко кадри: взимат се най-близките, които не са същият изглед
            ok = np.flatnonzero(angle[i] > 1.0)
        best = ok[np.argsort(np.abs(angle[i, ok] - best_deg))][:n]
        lines.append(" ".join(str(index[k]) for k in [i, *best]))
    return lines


def load_cloud(path: Path):
    ms = pymeshlab.MeshSet()
    ms.load_new_mesh(str(path))
    m = ms.current_mesh()
    pts, nrm, col = m.vertex_matrix(), m.vertex_normal_matrix(), m.vertex_color_matrix()
    if len(pts) > MAX_POINTS:
        idx = np.random.default_rng(0).choice(len(pts), MAX_POINTS, replace=False)
        pts, nrm, col = pts[idx], nrm[idx], col[idx]
    has_normals = np.abs(nrm).sum() > 0
    return pts, (nrm if has_normals else None), col


def carved_hull(work: Path, dense: Path, views: M.Views, masks: list, cloud: M.Cloud, sh, found=None):
    """Обвивката от очертанията, издълбана там, където кадрите са виждали през нея: гъстите точки (измерени:
    вътрешност на чаша, отвор на дръжка) и после AI дълбочината (app/depth.py: вдлъбнатини и плоски върхове без
    гъсти точки). AI дълбочината се мащабира за всеки кадър към известните 3D точки: гъстите точки (с най-голямо
    доверие) и обвивката, където не ги надвишава. Без модела, при неуспех на стъпката или при твърде голямо
    издълбаване: обвивката, издълбана само от гъстите точки. None, ако очертанията не дават форма. found:
    резултатът от M.hull_volume, ако вече е наличен."""
    found = found if found is not None else M.hull_volume(views, masks, S.MASK_SCALE, cloud)
    outline = M.hull_mesh(*found) if found is not None else None
    if outline is None:
        return None
    frac, axes, step = found
    size = float(outline.extents.max())
    inside, probes = M.voxels_inside(frac, axes)
    probes = probes @ cloud.to_up  # обратно към света
    free = M.free_space_limit(views, cloud.points @ cloud.to_up, cloud.normals @ cloud.to_up, probes,
                              FREE_MARGIN * size)  # fmt: skip
    # Издълбаните дялове се броят във воксели: издълбаната обвивка може да не е затворена и тогава обемът ѝ не значи
    # нищо.
    frac = M.limited(frac, inside, free)
    kept = int((frac >= M.HULL_AGREE).sum())
    hull = M.hull_mesh(frac, axes, step)
    if hull is None:
        hull, frac, kept = outline, found[0], len(inside)
    note(work.parent, f"dense points see through {1 - kept / len(inside):.0%} of the outline shape")
    if not D.MODEL.exists() and not D.MV.ready():
        note(work.parent, f"AI depth: skipped, model missing ({D.MODEL}); install-task.ps1 downloads it")
        return hull
    samples, _, _, over = M.hull_samples(hull, cloud.points, cloud.normals)
    refs = np.vstack([cloud.points, samples[~over]]) @ cloud.to_up  # обратно към света
    weights = np.r_[np.full(len(cloud.points), 3.0), np.ones(int((~over).sum()))]
    inputs, out = work / "depth_inputs.npz", work / "depth_carve.npz"
    np.savez(inputs, R=views.R, t=views.t, K=views.K, names=np.array(views.names), refs=refs, ref_weights=weights,
             probes=probes, margin=D.CARVE_MARGIN * size, agree=M.HULL_AGREE,
             **{f"masks_{i}": m for i, m in enumerate(masks)})  # fmt: skip
    limit = None
    for light in ([], ["light"]):  # втори опит в нов процес и с по-малко памет: без дълбочина остават само очертанията
        try:
            sh("estimating depth", [sys.executable, D.__file__, dense / "images", inputs, out, work / CROPS, *light])
            with np.load(out) as z:
                limit, fits, used = z["limit"], int(z["fits"]), bool(z["used"])
            break
        except (Failed, OSError, ValueError, KeyError) as e:
            note(work.parent, f"AI depth: failed ({e}); "
                 + ("going on with the outline shape" if light else "again with less memory"))  # fmt: skip
    if limit is None:
        return hull
    ai = M.limited(frac, inside, limit)
    carved = M.hull_mesh(ai, axes, step) if used else None
    share = 1 - (ai >= M.HULL_AGREE).sum() / max(kept, 1) if carved is not None else 0.0  # отвъд тези на гъстите точки
    use = carved is not None and share <= D.MAX_CARVE
    note(work.parent, f"AI depth: fits {fits} of {len(views)} frames, carves {share:.0%} more of the outline shape: "
         + ("using it" if use else "not used"))  # fmt: skip
    return carved if use else hull


CROPS = "depth_crops.npz"  # в work/: изрязванията с дълбочина от app/depth.py, за app/fuse.py
LOOSE_AGREE = 0.5  # по-свободната обвивка за app/refine.py: маските на половината кадри са съгласни
# Кой изрязва предмета наново в sharpened_masks за задачата в тази нишка: "sam3" (третият режим, SAM 3 в облака,
# app/sam3.py) или нищо (MobileSAM на сървъра). Задава го app/ai.py за времето на задачата; AI задачите вървят една
# по една в своята нишка (app/jobs.py), а сканиранията в друга не го виждат.
OUTLINES = threading.local()
PROMPT_MARGIN = 0.04  # от размера: колко извън по-свободната обвивка измерена точка казва "не е предмет" и колко дълбоко
# в обвивката точка казва "предмет" (app/refine.py)


def sharpened_masks(work: Path, dense: Path, views: M.Views, masks: list, cloud: M.Cloud, found, pts: np.ndarray, sh):
    """Маските, направени наново от MobileSAM с подсказки от 3D (app/refine.py), или None: няма обвивка, липсва модел,
    стъпката се е провалила или е пасвала на под половината кадри (тогава остават първите маски). pts: гъстите точки,
    световни, заедно с фона."""
    if found is None:
        return None
    if not (RF.ENCODER.exists() and RF.DECODER.exists()):
        note(work.parent, f"sharpening the outlines: skipped, model missing ({RF.MODEL_DIR}); "
             "install-task.ps1 downloads it")  # fmt: skip
        return None
    frac, axes, step = found
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1)
    tight = frac >= M.HULL_AGREE
    if not tight.any():
        return None
    size = float(np.ptp(grid[tight], axis=0).max())
    deep = tight & (ndimage.distance_transform_edt(tight) * step > PROMPT_MARGIN * size)
    loose = frac >= LOOSE_AGREE
    # Измерени точки доста извън по-свободната обвивка (и извън мрежата ѝ): масата, етикети, стаята.
    away = ndimage.distance_transform_edt(~loose) * step
    local = pts @ cloud.to_up.T
    lo = np.array([a[0] for a in axes]) - step / 2
    idx = np.floor((local - lo) / step).astype(int)
    ingrid = np.all((idx >= 0) & (idx < np.array(frac.shape)), axis=1)
    outside = np.ones(len(local), bool)
    outside[ingrid] = away[tuple(idx[ingrid].T)] > PROMPT_MARGIN * size
    outside = np.flatnonzero(outside)
    if len(outside) > 200_000:
        outside = np.random.default_rng(0).choice(outside, 200_000, replace=False)
    inputs, out = work / "refine_inputs.npz", work / "refine_masks.npz"
    np.savez(inputs, names=np.array(views.names), R=views.R, t=views.t, K=views.K, step=step,
             tight=grid[tight] @ cloud.to_up, loose=grid[loose] @ cloud.to_up, deep=grid[deep] @ cloud.to_up,
             outside=pts[outside], **{f"masks_{i}": m for i, m in enumerate(masks)})  # fmt: skip
    cloud = getattr(OUTLINES, "model", None) == "sam3"
    try:
        sh("sharpening the outlines", [sys.executable, RF.__file__, dense / "images", inputs, out, work / "sam_cache",
                                       *(["--sam3"] if cloud else [])])  # fmt: skip
        with np.load(out) as z:
            used = z["used"]
            by_cloud = int(z["cloud"].sum()) if "cloud" in z.files else 0
            sharp = [z[f"masks_{i}"] for i in range(len(views.names))]
    except (Failed, OSError, ValueError, KeyError) as e:
        note(work.parent, f"sharpening the outlines: failed ({e}); keeping the first masks")
        return None
    use = used.sum() >= len(views.names) / 2
    who = f"SAM 3 (cloud) {by_cloud}, MobileSAM {int(used.sum()) - by_cloud}" if cloud else "MobileSAM"
    note(work.parent, f"sharpening the outlines: {who}; fitted {used.sum()} of {len(views.names)} frames: "
         + ("using them" if use else "keeping the first masks"))  # fmt: skip
    return sharp if use else None


COARSER = 1.4  # толкова по-едра е мрежата на сливането при втория опит (под половината от паметта)


def rim_inputs(images: Path, views: M.Views, masks: list) -> dict:
    """Камерите и очертанията за app/rims.py, с K за пикселите на самата маска."""
    Ks = []
    for name, (fx, fy, cx, cy), m in zip(views.names, views.K, masks):
        with Image.open(images / name) as im:
            sx, sy = m.shape[1] / im.size[0], m.shape[0] / im.size[1]
        Ks.append([[fx * sx, 0, cx * sx], [0, fy * sy, cy * sy], [0, 0, 1]])
    return {"rim_K": np.array(Ks), "rim_R": views.R, "rim_C": views.centers,
            **{f"rim_mask_{i}": m for i, m in enumerate(masks)}}  # fmt: skip


def fused_surface(work: Path, dense: Path, views: M.Views, cloud: M.Cloud, hull: trimesh.Trimesh | None, sh,
                  voxel: float = F.VOXEL, flap: float | None = None, passes: int = F.PASSES,
                  masks: list | None = None):  # fmt: skip
    """Повърхността, слята от картите на дълбочината на кадрите (app/fuse.py), или None: няма обвивка или изрязвания с
    AI дълбочина, стъпката се е провалила или гъстите точки не са съгласни с нея (тогава Поасон върху гъстите
    точки). masks: очертанията на предмета в кадрите, по които се наместват ръбовете (app/rims.py)."""
    crops = work / CROPS
    if hull is None or not crops.exists():
        return None
    inputs, out = work / "fuse_inputs.npz", work / "fused.ply"
    try:
        rims = rim_inputs(dense / "images", views, masks) if masks is not None else {}
    except OSError as e:  # тогава ръбовете остават от дълбочината
        rims = {}
        note(work.parent, f"edges along the outlines: skipped ({e})")
    mesh = None
    for grow in (1.0, COARSER):  # втори опит с по-малко памет: без сливането остава само гладката форма от очертанията
        np.savez(inputs, names=np.array(views.names), to_up=cloud.to_up, voxel=voxel * grow, passes=passes,
                 flap=F.FLAP if flap is None else flap, most=F.MAX_VOXELS / grow**3,
                 ground_z=np.nan if cloud.ground_z is None else cloud.ground_z, hull_v=hull.vertices, hull_f=hull.faces,
                 **rims)  # fmt: skip
        try:
            sh("fusing depth", [sys.executable, F.__file__, dense, inputs, crops, out])
            info = json.loads(out.with_suffix(".json").read_text())
            mesh = trimesh.load(out, force="mesh")
            break
        except (Failed, OSError, ValueError, KeyError) as e:
            note(work.parent, f"depth fusion: failed ({e}); "
                 + ("again with a coarser grid" if grow == 1 else "using the dense points"))  # fmt: skip
    if mesh is None:
        return None
    size = float(np.ptp(cloud.points, axis=0).max())
    surface, _ = trimesh.sample.sample_surface(mesh, 400_000, seed=0)  # (проверка, а не моделът)
    pick = np.random.default_rng(0).choice(len(cloud.points), min(len(cloud.points), 50_000), replace=False)
    off = float(np.median(cKDTree(surface).query(cloud.points[pick], workers=-1)[0])) / size
    use = info["frames"] >= len(views) / 2 and off <= FUSED_OFF
    note(work.parent, f"depth fusion: {info['frames']} of {info['total']} frames, dense points {off:.2%} of the size "
         "off its surface: " + ("using it" if use else "not used"))  # fmt: skip
    mesh.metadata["shapes"] = info.get("shapes", [])
    mesh.metadata["fused"] = True  # вече е загладен (M.finishing)
    return mesh if use else None


LEVEL_MIN, LEVEL_MAX = 1.0, 10.0  # градуси между "нагоре" и оста на формата, между които моделът се изправя по нея


def levelled(job: Path, mesh: trimesh.Trimesh, cloud: M.Cloud) -> tuple[trimesh.Trimesh, M.Cloud]:
    """Моделът и облакът, завъртени така, че оста на най-голямата точна форма (цилиндър, или нормалата на равнина:
    fuse.snap_shapes), която е почти нагоре, да е точно нагоре. Масата се намира от малкото точки на решаващия
    алгоритъм и излиза килната с няколко градуса: колонката стоеше наклонена на 6 градуса и дъното ѝ беше отрязано
    косо. Предмет с цилиндрична страна или плосък капак почти нагоре стои на масата по тях."""
    near = []
    for shape in mesh.metadata.get("shapes", []):
        up = np.array(shape["up"]) * np.sign(shape["up"][2] or 1.0)
        lean = float(np.degrees(np.arccos(np.clip(up[2], -1, 1))))
        if lean <= LEVEL_MAX:
            near.append((shape["share"], lean, up))
    if not near:
        return mesh, cloud
    _, lean, up = max(near, key=lambda s: s[0])
    if lean < LEVEL_MIN:
        return mesh, cloud
    about = np.cross(up, [0, 0, 1.0])
    # Q @ up = нагоре; координатите се въртят около началото, а to_up поема същото завъртане
    Q = Rotation.from_rotvec(about / np.linalg.norm(about) * np.radians(lean)).as_matrix()
    floor = cloud.ground_z
    if floor is not None:  # точката от масата под предмета остава на масата
        under = np.r_[(mesh.bounds[0, :2] + mesh.bounds[1, :2]) / 2, floor]
        floor = float((Q @ under)[2])
    note(job, f"AI model: stood upright along its exact shape, {lean:.1f}° from the table's up")
    out = trimesh.Trimesh(mesh.vertices @ Q.T, mesh.faces, process=False)
    out.metadata.update(mesh.metadata)
    return out, replace(cloud, points=cloud.points @ Q.T, normals=cloud.normals @ Q.T, to_up=Q @ cloud.to_up,
                        ground_z=floor)  # fmt: skip


def run(
    job: Path,
    flat_base: bool,
    set_state: Callable[[str], None],
    sh: Callable[[str, list], None],
    quick: bool = False,
    express: bool = False,
) -> dict:
    """sh(step_name, argv) изпълнява един външен инструмент и хвърля грешка при неуспех. Връща отчета за печата.
    quick: по-малко кадри и по-малки кадри за гъсто съпоставяне, за около 40% от времето (бързото сканиране в
    приложението). express: сканирането на Pro за около 5 минути (EXPRESS_*)."""
    side = EXPRESS_FRAME_SIDE if express else QUICK_FRAME_SIDE if quick else MAX_FRAME_SIDE
    photos, video = job / "photos", job / VIDEO
    work = job / "work"
    shutil.rmtree(work, ignore_errors=True)
    TX.clear(job)  # старата текстура на повторно изпълнена задача
    dense = work / "dense"
    work.mkdir(parents=True)

    set_state("reconstructing")
    if video.exists():
        extract_frames(video, photos, work, sh, frames_to_take(job, EXPRESS_FRAMES if express else V.QUICK_FRAMES if quick else V.MAX_FRAMES))
        merge_more_frames(job, photos)
    n_photos = len(list(photos.glob("*.jp*g")))
    if quick or express:
        note(job, f"{'express' if express else 'quick'} scan: {n_photos} frames, dense matching at {side} px")

    best, placed, stray, all_masks, photo_masks = solve_cameras(job, work, photos, n_photos, sh)
    if placed < SFM_ENOUGH * n_photos and MO.load(job) is not None:
        focal = float(np.median(read_views(best).K[:, 0])) if placed >= 10 else 0.0
        found = by_motion(job, work, photo_masks, focal, placed, n_photos, flat_base, sh)
        if found is not None:
            mesh, used = found
            width = float(np.median([S.object_width(m) for m in all_masks.values()]))
            return finish(job, mesh) | {"photos_used": used, "photos_total": n_photos, "object_width": round(width, 3)}
    if best is None or placed < max(10, n_photos // 3):
        note(job, f"only {placed} of {n_photos} frames placed in 3D")
        raise Failed(
            "Кадрите не можаха да се съпоставят: видеото е твърде бързо или размазано, или предметът и подложката "
            "нямат достатъчно шарка. Снимайте по-бавно, дръжте предмета в кръга и го сложете на подложка с шарка в "
            "различен цвят от него."
        )
    best = drop_stray(work, best, stray, sh)

    # Гъстото съпоставяне получава кадрите в пълен размер: малък предмет често е широк само няколкостотин пиксела.
    sh("undistorting", [COLMAP, "image_undistorter", "--image_path", photos, "--input_path", best,
        "--output_path", dense, "--output_type", "COLMAP", "--max_image_size", str(side)])  # fmt: skip
    masks_file, dense_masks = work / "masks.npz", work / "dense_masks"
    turned = undistort_masks(all_masks, best, dense / "sparse")
    if turned is None:
        sh("finding the object", [sys.executable, S.__file__, dense / "images", masks_file, dense_masks])
    else:
        warped, sizes = turned
        np.savez_compressed(masks_file, **warped)
        dense_masks.mkdir()
        for name, m in warped.items():
            Image.fromarray(S.dense_area(m, sizes[name])).save(dense_masks / f"{Path(name).stem}.mask.png")
    sh("dense setup", ["InterfaceCOLMAP", "-w", dense, "-i", dense, "-o", dense / "scene.mvs",
        "--image-folder", dense / "images"])  # fmt: skip
    neighbors = dense / "neighbors.txt"
    lines = neighbor_lines(read_views(dense / "sparse"), mvs_indices(dense / "sparse" / "images.bin"))
    neighbors.write_text("\n".join(lines) + "\n")
    # Най-бавната стъпка. Съпоставя се само областта около предмета (маските), което прави пълната разделителна
    # способност достъпна: при половината малък предмет получаваше няколко хиляди точки и формата му идваше само от
    # очертанието. Съседните видео кадри силно се припокриват, затова стигат 4 изгледа на карта и един геометричен
    # проход. Без изрязване на област на интерес: маските вече ограничават работата, а собствената оценка на OpenMVS
    # веднъж отряза всичко. Картите на дълбочината остават за app/fuse.py (изтриват се след него).
    sh("dense matching", ["DensifyPointCloud", "-w", dense, "-i", dense / "scene.mvs", "-o", dense / "dense.mvs",
        "--view-neighbors-file", neighbors, "--mask-path", dense_masks, "--ignore-mask-label", "0",
        "--resolution-level", "0", "--max-resolution", str(side), "--number-views", "4",
        "--geometric-iters", "1", "--estimate-roi", "0", "--crop-to-roi", "0", "--remove-dmaps", "0",
        "--max-threads", THREADS])  # fmt: skip

    set_state("meshing")
    ply = dense / "dense.ply"
    if not ply.exists():
        raise Failed("Формата на предмета не можа да се измери. Може да е твърде лъскав, едноцветен или размазан на кадрите.")
    pts, nrm, col = load_cloud(ply)
    note(job, f"dense cloud: {len(pts)} points")
    views = read_views(dense / "sparse")
    with np.load(masks_file) as npz:
        masks = [npz[name] for name in views.names]
    width = float(np.median([S.object_width(m) for m in masks]))
    note(job, f"object width: median {width:.0%} of the frame")
    up = gravity_up(job, views)
    cloud = M.clean_cloud(pts, nrm, col, views, masks, S.MASK_SCALE, up)
    note(job, f"object cloud: {len(cloud.points)} points, table found: {cloud.ground_z is not None}")
    found = M.hull_volume(views, masks, S.MASK_SCALE, cloud)
    sharp = None if express else sharpened_masks(work, dense, views, masks, cloud, found, pts, sh)
    if sharp is not None:  # оттук нататък всичко с по-добрите маски
        masks = sharp
        cloud = M.clean_cloud(pts, nrm, col, views, masks, S.MASK_SCALE, up)
        note(job, f"object cloud: {len(cloud.points)} points, table found: {cloud.ground_z is not None}")
        found = M.hull_volume(views, masks, S.MASK_SCALE, cloud)
    # Гъстите точки там, където ги има, а (издълбаната) форма от очертанията в празнините им. При кутия това даде
    # плоски страни, остри ръбове и верни пропорции; с добавени и точки от AI дълбочина страните бяха груби с ръбове,
    # а кутията с една трета по-плоска (височина 0,65 от дължината; гъстите ѝ точки казват 0,96).
    hull = carved_hull(work, dense, views, masks, cloud, sh, found)
    note(job, "visual hull: " + (f"{len(hull.faces)} faces" if hull is not None else "none, using the points only"))
    # Сливането получава формата от очертанията неиздълбана: издълбава сама, пиксел по пиксел. Издълбаването от
    # гъстите точки отрязваше предната част на черната дръжка на дрелка (малко шумни точки там), а сливането се държи
    # близо до обвивката си.
    outline = M.hull_mesh(*found) if found is not None else None
    mesh = fused_surface(work, dense, views, cloud, outline, sh, EXPRESS_VOXEL if express else F.VOXEL, masks=masks)
    for p in dense.glob("*.dmap"):  # по 40 MB
        p.unlink(missing_ok=True)
    if mesh is None:
        mesh = M.poisson(cloud, hull)

    set_state("cleaning")
    mesh = M.clip_to_outline(mesh, views, masks, S.MASK_SCALE, cloud)
    M.paint(mesh, views, [dense / "images" / n for n in views.names], cloud.to_up)
    out = M.make_printable(mesh, M.floor_z(cloud), flat_base, smoothing=M.finishing(mesh))
    photo_texture(job, work, photos, best, out, cloud, sh, all_masks)
    # Приложението предлага заснемане отблизо, когато предметът е заемал малка част от кадрите (по-малко детайли).
    return finish(job, out) | {"photos_used": placed, "photos_total": n_photos, "object_width": round(width, 3)}


def photo_texture(job: Path, work: Path, photos: Path, best: Path, out: trimesh.Trimesh, cloud: M.Cloud, sh,
                  all_masks: dict[str, np.ndarray]):  # fmt: skip
    """Текстурата от снимки на модела за печат (app/texture.py); при неуспех той запазва цветовете на върховете си."""
    try:
        info = TX.texture_model(job, work, photos, best, out, out.metadata["to_print"], cloud.to_up, sh, COLMAP,
                                THREADS, read_views(best).names, all_masks)  # fmt: skip
        note(job, f"photo texture: from the sharpest {info['frames']} frames, {info['textures']} pixels, "
             f"{info['unseen']:.1%} of the faces seen by no frame (painted); seams levelled: {info['levelled']}")  # fmt: skip
    except (Failed, OSError, ValueError, KeyError) as e:
        TX.clear(job)
        note(job, f"photo texture: failed ({e}); the model keeps its vertex colours")


def drop_stray(work: Path, best: Path, stray: list[str], sh, name: str = "clean") -> Path:
    """Моделът на камерите без грешно разположените кадри (те биха развалили гъстите точки и биха издълбали формата от
    очертанията), в work/sparse/<name>."""
    if not stray:
        return best
    listed = work / f"{name}_dropped.txt"
    listed.write_text("\n".join(stray) + "\n")
    clean = work / "sparse" / name
    clean.mkdir()
    sh("camera solving", [COLMAP, "image_deleter", "--input_path", best, "--output_path", clean,
        "--image_names_path", listed])  # fmt: skip
    return clean


PAIR_NEAR = 5  # (съпоставяне по двойки) всеки кадър със следващите толкова, в реда на заснемане
PAIR_EVERY = 2  # и всеки толкова-ти кадър с всеки друг такъв (2, не 3: двойно повече връзки между нисък и висок кръг)


def match_pairs(names: list[str], near: int = PAIR_NEAR, every: int = PAIR_EVERY) -> list[tuple[str, str]]:
    """Двойките кадри за съпоставяне вместо всички (кадри в реда на заснемане): всеки със следващите `near`, което
    свързва видеото, и всеки `every`-ти с всеки друг такъв, което затваря кръга и свързва високия кръг с ниския. 48
    кадъра: около 450 двойки вместо 1128 (съпоставянето е около 0,1 с на двойка на сървъра)."""
    pairs = {(i, j) for i in range(len(names)) for j in range(i + 1, min(len(names), i + near + 1))}
    spread = range(0, len(names), every)
    pairs |= {(i, j) for i in spread for j in spread if i < j}
    return [(names[i], names[j]) for i, j in sorted(pairs)]


def off_its_stand(job: Path, work: Path, photos: Path, file: Path, masks: dict[str, np.ndarray], sh) -> dict[str, np.ndarray]:
    """Маските само на предмета, когато той стои върху поставка, която излиза от кадъра (app/stand.py); иначе същите.
    Новите се записват и във `file` на търсача."""
    if not ST.runs_off(masks) or not (RF.ENCODER.exists() and RF.DECODER.exists()):
        return masks
    alone = work / "stand_masks.npz"
    try:
        sh("finding the object", [sys.executable, ST.__file__, photos, file, alone])
        if not alone.exists():
            return masks
        with np.load(alone) as npz:
            masks = {name: npz[name] for name in npz.files}
    except (Failed, OSError, ValueError, KeyError) as e:  # старите очертания остават, както преди тази стъпка
        note(job, f"object on a stand: failed ({e}); keeping the first masks")
        return masks
    shutil.copy(alone, file)
    tip(job, "stand")
    return masks


def solve_cameras(job: Path, work: Path, photos: Path, n_photos: int, sh: Callable[[str, list], None],
                  paired: bool = False, mask_every: int = 1, features: int | None = None):  # fmt: skip
    """Откъде е заснет всеки кадър (COLMAP) и предметът във всеки кадър (AI маски, app/segment.py). paired: съпоставя
    двойките от match_pairs, а не всеки кадър с всеки (повече кадри за същото време). mask_every: изрязва предмета
    само от всеки толкова-ти кадър; останалите само помагат да се разположат и се броят за отклонени. Връща (папката
    на най-добрия модел на камерите или None, колко от кадрите му с маска са съгласувани с очертанията на предмета,
    кадрите, които не са или нямат маска, {име на кадър: маска}, файла на маските). features: най-много на кадър,
    вместо 8192 на COLMAP."""
    sparse, db = work / "sparse", work / "db.db"
    sparse.mkdir(parents=True, exist_ok=True)
    (job / TIPS).unlink(missing_ok=True)  # съветите от предишен опит на същата задача
    ext, match = colmap_prefixes()
    sh("feature extraction", [COLMAP, "feature_extractor", "--database_path", db, "--image_path", photos,
        "--ImageReader.single_camera", "1", f"--{ext}.use_gpu", "0",
        f"--{ext}.max_image_size", MAX_IMAGE, f"--{ext}.num_threads", SIFT_THREADS,
        "--SiftExtraction.peak_threshold", "0.002",
        *(["--SiftExtraction.max_num_features", str(features)] if features else [])])  # fmt: skip
    # По-нисък праг на пика: повече особености по еднообразни повърхности (велурена възглавница: 80 от 80 разположени
    # кадъра вместо 70). Всеки кадър с всеки друг: затваря кръга и свързва ниския кръг с високия. Без насочвано
    # съпоставяне: на процесор отнемаше над 12 мин за 20 кадъра.
    names = sorted(p.name for p in photos.glob("*.jp*g"))
    if paired:
        pair_list = work / "pairs.txt"
        pair_list.write_text("".join(f"{a} {b}\n" for a, b in match_pairs(names)))
        sh("photo matching", [COLMAP, "matches_importer", "--database_path", db, "--match_list_path", pair_list,
            "--match_type", "pairs", f"--{match}.use_gpu", "0", f"--{match}.num_threads", THREADS])  # fmt: skip
    else:
        sh("photo matching", [COLMAP, "exhaustive_matcher", "--database_path", db, f"--{match}.use_gpu", "0",
            f"--{match}.num_threads", THREADS])  # fmt: skip
    # Глобалният алгоритъм (COLMAP 4) решава всички кадри наведнъж: при едноцветна възглавница разположи 73 от 80
    # кадъра, докато инкременталният ги раздели на части от 44, 11 и 10. Инкременталният все още работи като резервен.
    # Два алгоритъма, защото всеки се проваля при някои видеа: инкременталният разделя сканирането на части, когато
    # кръговете имат малко общи особености; глобалният (COLMAP 4) разполага повече кадри, но при едноцветна
    # възглавница веднъж върна модел, чиито камери дори не гледаха към предмета. Всеки модел се оценява по кадрите,
    # които наистина сочат към предмета.
    (sparse / "incremental").mkdir()
    (sparse / "global").mkdir()
    # Съседните видео кадри са само на няколко градуса, затова се позволява по-малък ъгъл за първата двойка и се
    # приемат кадри с по-малко (но проверени) съвпадения, защото размазването струва особености.
    sh("camera solving", [COLMAP, "mapper", "--database_path", db, "--image_path", photos,
        "--output_path", sparse / "incremental", "--Mapper.num_threads", THREADS,
        "--Mapper.init_min_tri_angle", "8", "--Mapper.abs_pose_min_num_inliers", "20"])  # fmt: skip
    pieces = [read_views(d) for d in sorted((sparse / "incremental").iterdir()) if (d / "images.bin").exists()]
    one_piece = len(pieces) == 1 and len(pieces[0]) >= ONE_PIECE * n_photos
    if one_piece:
        note(job, f"camera solving: one piece with {len(pieces[0])} of {n_photos} frames; global solver not needed")
    if has_global_mapper() and not one_piece:
        try:
            # Видео кадрите нямат фокусно разстояние; глобалният алгоритъм изисква то първо да се оцени.
            sh("camera solving", [COLMAP, "view_graph_calibrator", "--database_path", db])
            sh("camera solving", [COLMAP, "global_mapper", "--database_path", db, "--image_path", photos,
                "--output_path", sparse / "global"])  # fmt: skip
        except Failed:
            note(job, "global mapper failed; using the incremental one")
    if not one_piece:
        for family in ("incremental", "global"):
            merge_pieces(job, work, photos, sparse, family, sh)

    # Всяко решение се оценява по AI маските: при верни положения формата от очертанията от всички кадри съвпада с
    # маската на всеки кадър; несъвпадащите са грешно разположени и отпадат.
    photo_masks = work / "photo_masks.npz"
    masked = photos
    if mask_every > 1:
        masked = work / "masked"
        masked.mkdir(exist_ok=True)
        for name in names[::mask_every]:
            shutil.copy(photos / name, masked / name)
    sh("finding the object", [sys.executable, S.__file__, masked, photo_masks])
    with np.load(photo_masks) as npz:
        all_masks = {name: npz[name] for name in npz.files}
    all_masks = off_its_stand(job, work, masked, photo_masks, all_masks, sh)
    try:
        glare = glare_share(photos, all_masks)
        if glare is not None and glare > GLARE_ABOVE:
            note(job, f"glare: {glare:.1f}% of the object blown out (median over frames)")
            tip(job, "glare")
    except Exception as e:  # само съвет: не бива да проваля сканирането
        note(job, f"glare check failed ({e!r})")
    if not one_piece:
        biggest = max((len(read_views(d)) for d in sparse.rglob("*") if (d / "images.bin").exists()
                       and "global" not in d.parent.name), default=0)  # fmt: skip
        if biggest < PLAIN_BELOW * n_photos:
            tip(job, "plain")
        whole = max((len(p) for p in pieces), default=0)  # без слепените: те са по-неточни от решение наведнъж
        if whole < LEARNED_BELOW * n_photos and has_learned_features():
            try:
                learned_cameras(job, work, photos, names, paired, all_masks, sh)
            except Exception as e:  # каквото и да се обърка там, частите на SIFT остават и сканирането продължава
                shutil.rmtree(sparse / "bridged", ignore_errors=True)
                shutil.rmtree(sparse / "learned", ignore_errors=True)
                note(job, f"camera solving: joining the pieces failed ({e!r}); keeping the pieces")
    found = matches_in(work)
    models = judged(job, sorted(p for p in sparse.rglob("*") if (p / "images.bin").exists()), all_masks, found)
    best, placed, stray = the_best(models, all_masks)
    if not one_piece and placed < RETRY_BELOW * len(all_masks):
        note(job, f"camera solving: only {placed} of {len(all_masks)} frames placed; solving again from another start")
        retry = sparse / "retry"
        retry.mkdir(exist_ok=True)
        try:
            sh("camera solving", [COLMAP, "mapper", "--database_path", db, "--image_path", photos,
                "--output_path", retry, "--Mapper.num_threads", THREADS, "--Mapper.random_seed", RETRY_SEED,
                "--Mapper.init_min_tri_angle", "4", "--Mapper.abs_pose_min_num_inliers", "15"])  # fmt: skip
            merge_pieces(job, work, photos, sparse, "retry", sh)
            again = [p for p in [*retry.iterdir(), *(sparse / "merged-retry").glob("*")] if (p / "images.bin").exists()]
            models += judged(job, sorted(again), all_masks, found)
            best, placed, stray = the_best(models, all_masks)
        except Failed:
            note(job, "camera solving: solving again failed; keeping the first models")
    return best, placed, stray, all_masks, photo_masks


def judged(job: Path, models: list[Path], masks: dict, found: list[tuple[dict, dict]]) -> list[tuple]:
    """За всеки модел на камерите: (папката му, колко кадъра са на мястото си, кои не са, колко съвпадения му пасват). На
    мястото си е кадър, чието очертание съвпада с формата от всички очертания и на когото съвпаденията с другите кадри
    пасват (found: matches_in)."""
    out = []
    for d in models:
        views = read_views(d)
        has = np.array([n in masks for n in views.names])
        ok = np.zeros(len(views), bool)
        if has.sum() >= 3:
            ok[has] = M.consistent_frames(M.subset(views, has), [masks[n] for n in views.names if n in masks], S.MASK_SCALE)
        fits, lost = by_matches(d, found)
        if (d / UNSTEADY).exists():
            lost = lost | set((d / UNSTEADY).read_text().split("\n"))
        lost = sorted(n for n, good in zip(views.names, ok) if good and n in lost)
        out.append((d, int(ok.sum()) - len(lost), [n for n, good in zip(views.names, ok) if not good or n in lost], fits))
        note(job, f"camera solving: {d.parent.name} model {d.name}: {len(views)} frames, {ok.sum()} of {int(has.sum())} "
             f"with the object cut out consistent with its outline, {fits} matches fit"
             + (f"; in a wrong place by their matches: {', '.join(lost)}" if lost else ""))  # fmt: skip
    return out


def the_best(models: list[tuple], masks: dict) -> tuple[Path | None, int, list[str]]:
    """Моделът на камерите (judged) с най-много пасващи съвпадения от тези с почти най-много кадри на мястото си (папка,
    колко са, кои не са); при равен брой - този, при който очертанията съвпадат по-добре. Само по броя кадри печелеше и
    модел с един грешен кадър повече, а само по съвпаденията - огледален (задната страна отпред)."""
    most = max((m[1] for m in models), default=0)
    if not most:
        return None, 0, []
    near = [m for m in models if m[1] >= NEARLY * most]
    fits = max(m[3] for m in near)
    first = [m for m in near if m[3] == fits]
    if len(first) > 1:
        first.sort(key=lambda m: (-m[1], -outline_agreement(read_views(m[0]), masks)))
    return first[0][:3]


def same_place(a: M.Views, b: M.Views):
    """Подобието X_b = s R X_a + t между два модела на камерите от общите им кадри, когато поне BRIDGE_MIN от тях са
    на едно и също място и в двата (вижте BRIDGE_CENTER): (s, R, t, имената на тези кадри) или None. Устойчиво на
    грешно разположени кадри: всяка двойка общи кадри предлага подобие (завъртането от първия, мащабът от
    разстоянието между двата), печели това с най-много съгласни кадри и се уточнява по центровете им."""
    shared = [n for n in a.names if n in set(b.names)]
    if len(shared) < BRIDGE_MIN:
        return None
    ia, ib = [a.names.index(n) for n in shared], [b.names.index(n) for n in shared]
    Ca, Cb, Ra, Rb = a.centers[ia], b.centers[ib], a.R[ia], b.R[ib]
    span = float(np.ptp(b.centers, axis=0).max())

    def agree(s, R, t):
        off = np.linalg.norm(s * Ca @ R.T + t - Cb, axis=1) / span
        turn = np.einsum("nij,jk,nik->n", Rb, R, Ra)  # следата на Rb R Ra^T
        return (off <= BRIDGE_CENTER) & (np.degrees(np.arccos(np.clip((turn - 1) / 2, -1, 1))) <= BRIDGE_TURN)

    best = None
    for i in range(len(shared)):
        R = Rb[i].T @ Ra[i]
        for j in range(len(shared)):
            far = np.linalg.norm(Ca[i] - Ca[j])
            if i == j or far < 1e-9:
                continue
            s = np.linalg.norm(Cb[i] - Cb[j]) / far
            ok = agree(s, R, Cb[i] - s * R @ Ca[i])
            if best is None or ok.sum() > best[3].sum():
                best = (s, R, Cb[i] - s * R @ Ca[i], ok)
    if best is None or best[3].sum() < BRIDGE_MIN:
        return None
    ok = best[3]
    ma, mb = Ca[ok].mean(0), Cb[ok].mean(0)
    U, S, Vt = np.linalg.svd((Ca[ok] - ma).T @ (Cb[ok] - mb))
    flip = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ flip @ U.T
    s = float((S * np.diag(flip)).sum() / ((Ca[ok] - ma) ** 2).sum())
    again = agree(s, R, mb - s * R @ ma)
    if again.sum() >= ok.sum():
        best = (s, R, mb - s * R @ ma, again)
    return best[0], best[1], best[2], [n for n, k in zip(shared, best[3]) if k]


def frame_numbers(names: list[str]) -> list[int]:
    """Поредният номер на всеки кадър във видеото (img_0012.jpg: 12); без номера - мястото му по азбучен ред."""
    found = [re.findall(r"\d+", Path(n).stem) for n in names]
    if all(found):
        return [int(f[-1]) for f in found]
    order = {n: k for k, n in enumerate(sorted(names))}
    return [order[n] for n in names]


def path_runs(views: M.Views) -> list[list[int]]:
    """Кадрите на модел (индекси), наредени както са заснети и разделени там, където пътят на камерата се къса:
    съседни кадри от видео гледат в близки посоки, така че скок над PATH_TURN градуса (или липсващи над PATH_GAP
    кадъра помежду им) значи, че едната страна е на грешно място."""
    numbers = frame_numbers(views.names)
    order = sorted(range(len(views)), key=lambda k: numbers[k])
    runs = [order[:1]] if order else []
    for before, k in zip(order, order[1:]):
        turn = np.degrees(np.arccos(np.clip(views.dirs[before] @ views.dirs[k], -1, 1)))
        if turn > PATH_TURN or numbers[k] - numbers[before] > PATH_GAP:
            runs.append([])
        runs[-1].append(k)
    return runs


def database_ids(db: Path) -> dict[str, int]:
    """Идентификаторът на всяко изображение в база на COLMAP по името му."""
    with contextlib.closing(sqlite3.connect(db)) as con:
        return {name: image for image, name in con.execute("SELECT image_id, name FROM images")}


def moved(views: M.Views, s: float, R: np.ndarray, t: np.ndarray) -> dict:
    """{име: (R, t)} на камерите, пренесени с подобието X' = s R X + t."""
    turned = np.einsum("nij,kj->nik", views.R, R)
    centers = s * views.centers @ R.T + t
    return {n: (Rc, -Rc @ C) for n, Rc, C in zip(views.names, turned, centers)}


class OutlineScore:
    """Колко съгласни са очертанията на кадрите при дадени камери: формата, която поне JOIN_AGREE от кадрите виждат в
    маската си (воксели в куб около предмета), нарисувана във всеки кадър, и средното ѝ припокриване (IoU) с
    маските. `frames`: {име: (R, t)} на кадрите, които не се местят (от тях са центърът и размерът на предмета);
    K: камерата (fx, fy, cx, cy) на всички. cells: воксели по страна; grow: с колко пиксела се дебелее рисунката."""

    def __init__(self, frames: dict, masks: dict, K: np.ndarray, cells: int, grow: int):
        self.masks, self.K, self.grow = masks, K, grow
        R = np.array([R for R, _ in frames.values()])
        C = np.array([-R.T @ t for R, t in frames.values()])
        across = np.eye(3) - np.einsum("ni,nj->nij", R[:, 2], R[:, 2])  # напречно на лъча на погледа
        self.center = np.linalg.solve(across.sum(0), np.einsum("nij,nj->i", across, C))
        self.size = 0.0
        for n, c in zip(frames, C):
            if n in masks and masks[n].any():
                ys, xs = np.nonzero(masks[n])
                wide = max(np.ptp(xs), np.ptp(ys)) * S.MASK_SCALE / K[0]
                self.size = max(self.size, float(wide * np.linalg.norm(c - self.center)))
        side = 1.5 * self.size
        axis = (np.arange(cells) + 0.5) / cells * side - side / 2
        self.X = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), -1).reshape(-1, 3) + self.center
        self.still = self.seen(frames)

    def seen(self, frames: dict) -> list:
        """За всеки кадър с маска: къде в маската му попада всеки воксел и дали е в нея."""
        out = []
        for n, (R, t) in frames.items():
            if n not in self.masks:
                continue
            m = self.masks[n]
            x = PAR.turned(self.X, R) + t
            z = np.maximum(x[:, 2], 1e-9)
            u = np.round((self.K[0] * x[:, 0] / z + self.K[2]) / S.MASK_SCALE).astype(np.int64)
            v = np.round((self.K[1] * x[:, 1] / z + self.K[3]) / S.MASK_SCALE).astype(np.int64)
            ok = (x[:, 2] > 1e-9) & (u >= 0) & (v >= 0) & (u < m.shape[1]) & (v < m.shape[0])
            inside = np.zeros(len(self.X), bool)
            inside[ok] = m[v[ok], u[ok]]
            out.append((u, v, ok, inside, m))
        return out

    def keep(self, frames: dict) -> None:
        """И тези кадри вече не се местят."""
        self.still += self.seen(frames)

    def __call__(self, frames: dict | None = None) -> float:
        return float(np.mean(self.fits(frames)))

    def fits(self, frames: dict | None = None) -> list[float]:
        """Припокриването на формата с маската на всеки кадър: първо на тези, които не се местят, после на `frames`."""
        both = self.still + self.seen(frames or {})
        shape = np.mean([f[3] for f in both], axis=0) >= JOIN_AGREE
        fit = []
        for u, v, ok, _, m in both:
            drawn = np.zeros(m.shape, np.uint8)
            drawn[v[shape & ok], u[shape & ok]] = 1
            # Удебеляване и затваряне на дупките между вокселите (филтри за максимум и минимум: по-бързи от
            # морфологичните на scipy, а това се смята стотици пъти).
            close = 2 * self.grow + 3
            drawn = ndimage.maximum_filter(drawn, size=2 * self.grow + 1 + close - 1)
            drawn = ndimage.minimum_filter(drawn, size=close) > 0
            fit.append((drawn & m).sum() / max(1, (drawn | m).sum()))
        return fit


def nudged(frames: dict, x: np.ndarray, center: np.ndarray, size: float) -> dict:
    """Камерите {име: (R, t)}, завъртени (x[:3], градуси като вектор на завъртане), отместени (x[3:6], проценти от
    size) и с мащаб (x[6], проценти) около center - заедно, като едно цяло."""
    turn = Rotation.from_rotvec(np.radians(x[:3])).as_matrix()
    scale = np.exp(x[6] / 100)
    out = {}
    for n, (R, t) in frames.items():
        C = center + scale * turn @ (-R.T @ t - center) + x[3:6] / 100 * size
        out[n] = (R @ turn.T, -(R @ turn.T) @ C)
    return out


class OutlineJoin:
    """Камери, събирани една по една около основа (най-голямата част на SIFT) по съгласието на очертанията. Всяка
    група камери (част на SIFT, пренесена при основата, или няколко съседни кадъра от научения модел) се нагласява
    като едно цяло (nudged) за най-голямо съгласие (OutlineScore) и остава само ако с нея очертанията са най-много
    JOIN_WORSE по-несъгласни от тези в основата сама. Така една лоша част не проваля останалите: при колонката,
    разделена на три (20 + 15 + 11 кадъра), третата сваляше съгласието от 84% на 80% и целият съединен модел
    отпадаше, а сканирането оставаше с 30 кадъра. masks: булеви, по име; K: камерата (fx, fy, cx, cy)."""

    def __init__(self, base: dict, masks: dict, K: np.ndarray):
        # Кадър на основата, чието очертание не се съгласува с останалите (под JOIN_STRAY от обичайното: един кадър
        # под масата при колонката), не участва: иначе и той определя формата, по която се нагласяват другите.
        fits = OutlineScore(base, masks, K, 56, 1).fits()
        seen = [n for n in base if n in masks]
        self.stray = {n for n, fit in zip(seen, fits) if fit < JOIN_STRAY * np.median(fits)}
        self.poses = {n: pose for n, pose in base.items() if n not in self.stray}
        self.coarse, self.fine = (OutlineScore(self.poses, masks, K, cells, grow) for cells, grow in ((32, 2), (56, 1)))
        self.alone = self.fine()
        self.reach = [(-JOIN_TURN, JOIN_TURN)] * 3 + [(-JOIN_SHIFT, JOIN_SHIFT)] * 3 + [(-JOIN_SCALE, JOIN_SCALE)]

    def agreement(self) -> float:
        return self.fine()

    def fitted(self, there: dict, wide: bool) -> tuple[dict, float, float]:
        """Камерите `there`, нагласени заедно по очертанията спрямо вече сложените; съгласието преди и след. wide:
        първо грубо търсене в целия обхват (за част, пренесена през няколко кадъра); без него само уточняване."""
        coarse, fine = self.coarse, self.fine
        before = fine(there)
        start = np.zeros(7)
        if wide:
            rough = {"xtol": 0.5, "ftol": 5e-4, "maxfev": JOIN_TRIES}
            start = minimize(lambda x: -coarse(nudged(there, x, coarse.center, coarse.size)), start, method="Powell",
                             bounds=self.reach, options=rough).x  # fmt: skip
        exact = {"xtol": 0.2, "ftol": 5e-4, "maxfev": JOIN_TRIES // 3}
        best = minimize(lambda x: -fine(nudged(there, x, fine.center, fine.size)), start, method="Powell",
                        bounds=self.reach, options=exact)  # fmt: skip
        if -best.fun <= before:
            return there, before, before
        return nudged(there, best.x, fine.center, fine.size), before, -best.fun

    def add(self, there: dict, wide: bool, worse: float = JOIN_WORSE) -> tuple[bool, float, float]:
        """Нагласява камерите `there` и ги приема, ако с тях съгласието е поне това на основата сама минус JOIN_WORSE
        и поне сегашното минус `worse`, а съгласието само на техните очертания - поне това на основата минус
        JOIN_OWN (средното по всички кадри скрива няколко грешни сред много верни: при разменени места на 13 кадъра
        на колонката то пада от 88% на 76%, а тяхното собствено - на 54%; на верните е 85-91%). Връща (приети ли
        са, съгласието с тях преди нагласянето, след него)."""
        without = self.fine()
        there, before, after = self.fitted(there, wide)
        own = float(np.mean(self.fine.fits(there)[len(self.fine.still):]))
        ok = after >= self.alone - JOIN_WORSE and after >= without - worse and own >= self.alone - JOIN_OWN
        if ok:
            self.poses |= there
            for scorer in (self.coarse, self.fine):
                scorer.keep(there)
        return ok, before, after


def bridge_pieces(job: Path, work: Path, photos: Path, learned: Path, masks: dict,
                  sh: Callable[[str, list], None]) -> None:  # fmt: skip
    """Частите на инкременталния алгоритъм (SIFT), съединени през модел с научени особености, в sparse/bridged/0.
    Частите на SIFT са точни, но без общи кадри; моделът от ALIKED + LightGlue съдържа почти всички кадри, но някои
    на грешно място. Най-голямата част е основата; всяка друга се пренася при нея през кадрите, които са на едно и
    също място и в нея, и в научения модел (same_place), и се нагласява по съгласието на очертанията (вижте
    JOIN_AGREE). Кадър само от научения модел се взима от него, когато е в непрекъснат откъс от пътя на камерата
    (path_runs) с поне PATH_TRUSTED кадъра, потвърдени от SIFT; откъсите без потвърдени кадри са грешните. Кадър на
    SIFT се заменя с този от научения модел само ако в своята част е сам (откъс под PATH_SOLID кадъра: един кадър
    под масата при колонката); в непрекъснат откъс от своята част остава (десет кадъра от високия кръг, които
    наученият модел струпа до последния верен, без скок в пътя). Камерите остават така: точките на SIFT само се
    триангулират при тях. Всяка част и група остава само ако очертанията са почти толкова съгласни, колкото в
    основата сама (OutlineJoin)."""
    sparse, db = work / "sparse", work / "db.db"
    pieces = sorted((d for d in (sparse / "incremental").iterdir() if (d / "images.bin").exists()),
                    key=lambda d: -len(read_views(d)))  # fmt: skip
    models = sorted((d for d in learned.iterdir() if (d / "images.bin").exists()), key=lambda d: -len(read_views(d)))
    if not pieces or not models:
        return
    base = read_views(pieces[0])
    for model in models:
        mid = read_views(model)
        down = same_place(mid, base)
        if down is not None:
            break
    else:
        note(job, "camera solving: the learned features place the frames differently; not used")
        return
    join = OutlineJoin({n: (R, t) for n, R, t in zip(base.names, base.R, base.t)},  # от SIFT, при основата
                       {n: m > 127 for n, m in masks.items()}, base.K[0])  # fmt: skip
    trusted, joined = set(down[3]), [len(base)]

    def solid_frames(views: M.Views) -> set[str]:
        return {views.names[k] for run in path_runs(views) if len(run) >= PATH_SOLID for k in run}

    solid = solid_frames(base)  # кадри в непрекъснат откъс от пътя на своята част: SIFT не се поправя там
    for other in pieces[1:]:
        views = read_views(other)
        up = same_place(views, mid)
        if up is None:
            continue
        there = moved(views, down[0] * up[0], down[1] @ up[1], down[0] * down[1] @ up[2] + down[2])
        there = {n: pose for n, pose in there.items() if n not in join.poses}
        if not there:
            continue
        ok, before, after = join.add(there, wide=True)
        note(job, f"camera solving: a piece of {len(views)} frames joined through {len(up[3])} frames; the frames' "
             f"outlines agree {before:.1%}, after fitting it to them {after:.1%} ({join.alone:.1%} in the biggest "
             "piece alone): " + ("kept" if ok else "left out"))  # fmt: skip
        if ok:  # кадрите на оставена част се опитват и от научения модел, по-долу
            trusted |= set(up[3])
            solid |= solid_frames(views)
            joined.append(len(views))
    from_learned = moved(mid, *down[:3])
    added = 0
    for run in path_runs(mid):
        names = [mid.names[k] for k in run]
        if sum(n in trusted for n in names) < PATH_TRUSTED:
            continue
        # Кадрите от откъса, които ги няма в SIFT (или са сами там и на друго място), на групи от съседни кадри:
        # всяка се нагласява по очертанията като част и остава само ако не ги прави по-несъгласни (JOIN_GROUP).
        groups, numbers = [], frame_numbers(names)
        for n, number in sorted(zip(names, numbers), key=lambda pair: pair[1]):
            if n in trusted or n in solid:
                continue
            if groups and number - groups[-1][-1][1] <= PATH_GAP and not any(
                    m in trusted or m in solid for m, k in zip(names, numbers) if groups[-1][-1][1] < k < number):
                groups[-1].append((n, number))
            else:
                groups.append([(n, number)])
        for group in groups:
            without = join.agreement()
            ok, _, after = join.add({n: from_learned[n] for n, _ in group}, wide=False, worse=JOIN_GROUP)
            if ok:
                added += len(group)
            else:
                note(job, f"camera solving: {len(group)} frames placed only by the learned features left out: with "
                     f"them the outlines agree {after:.1%}, without {without:.1%}")  # fmt: skip
    poses = join.poses
    if len(poses) <= len(base):
        note(job, "camera solving: the learned features add no frames to the biggest piece")
        return
    note(job, f"camera solving: {' + '.join(map(str, joined))} frames of the pieces and {added} placed by the learned "
         f"features where the camera path is unbroken; the outlines agree {join.agreement():.1%} ({join.alone:.1%} "
         "in the biggest piece alone)")  # fmt: skip
    out = sparse / "bridged" / "0"
    try:
        ids = database_ids(db)
        final = from_poses(work, "bridge", db, photos, pieces[0], {ids[n]: (n, *pose) for n, pose in poses.items()}, sh,
                           refine=False)  # fmt: skip
        shutil.copytree(final, out)
        (out / JOINED).write_text("")
    except (Failed, KeyError):
        shutil.rmtree(out.parent, ignore_errors=True)
        note(job, "camera solving: joining the pieces through the learned features failed; not used")


def from_poses(work: Path, name: str, db: Path, photos: Path, cameras: Path, poses: dict,
               sh: Callable[[str, list], None], refine: bool = True) -> Path:  # fmt: skip
    """Модел на камерите от готови пози {идентификатор на изображение в db: (име, R, t)}: точките от съвпаденията в
    db, триангулирани при тях (point_triangulator), и всичко уточнено (bundle_adjuster). cameras: модел, от който е
    камерата (обективът)."""
    start, placed, out = (work / f"{name}-{step}" for step in ("start", "points", "refined"))
    for d in (start, placed, out):
        d.mkdir(parents=True, exist_ok=True)
    sh("camera solving", [COLMAP, "model_converter", "--input_path", cameras, "--output_path", start,
        "--output_type", "TXT"])  # fmt: skip
    lines, camera = [], next(iter(read_cameras(cameras / "cameras.bin")))
    for image, (image_name, Rc, tc) in sorted(poses.items()):
        pose = [*np.roll(Rotation.from_matrix(Rc).as_quat(), 1), *tc]  # w x y z, после отместването
        lines += [f"{image} {' '.join(repr(float(v)) for v in pose)} {camera} {image_name}", ""]
    (start / "images.txt").write_text("\n".join(lines) + "\n")
    (start / "points3D.txt").write_text("")
    for own in ("rigs.txt", "frames.txt"):  # COLMAP 4: без тях позите се четат от images.txt
        (start / own).unlink(missing_ok=True)
    sh("camera solving", [COLMAP, "point_triangulator", "--database_path", db, "--image_path", photos,
        "--input_path", start, "--output_path", placed])  # fmt: skip
    if not refine:
        return placed
    sh("camera solving", [COLMAP, "bundle_adjuster", "--input_path", placed, "--output_path", out])
    return out


def learned_cameras(job: Path, work: Path, photos: Path, names: list[str], paired: bool, masks: dict,
                    sh: Callable[[str, list], None]) -> None:
    """Кадрите, разположени и с ALIKED + LightGlue (вижте LEARNED_BELOW), в work/learned (не в sparse/: този модел
    не се оценява и не се използва сам), и частите на SIFT, съединени през него (bridge_pieces). Не става ли (няма
    моделите, грешка) - остават само моделите от SIFT."""
    db = work / "learned.db"
    out = work / "learned"
    out.mkdir(parents=True, exist_ok=True)
    note(job, "camera solving: placing the frames again with learned features (ALIKED + LightGlue)")

    def fitting(gb: float, argv: Callable[[str], list]) -> None:
        """Командата с толкова мрежи наведнъж, колкото се събират; при неуспех - пак, с все по-малко. Каквото е
        станало дотам, остава в базата."""
        many = max(1, min(int((guard.free_gb() - guard.RESERVE) / gb), int(THREADS)))
        while True:
            try:
                return sh("camera solving", argv(str(many)))
            except Failed:
                if many == 1:
                    raise
                many = max(1, many // 2)
                note(job, f"camera solving: learned features: again with {many} at a time")

    try:
        fitting(LEARNED_GB[0], lambda n: [COLMAP, "feature_extractor", "--database_path", db, "--image_path", photos,
            "--ImageReader.single_camera", "1", "--FeatureExtraction.use_gpu", "0", "--FeatureExtraction.type",
            "ALIKED_N16ROT", "--AlikedExtraction.max_num_features", str(LEARNED_FEATURES),
            "--FeatureExtraction.max_image_size", MAX_IMAGE, "--FeatureExtraction.num_threads", n])  # fmt: skip
        match = ["--FeatureMatching.use_gpu", "0", "--FeatureMatching.type", "ALIKED_LIGHTGLUE"]
        if paired:
            pair_list = work / "learned_pairs.txt"
            pairs = match_pairs(names, LEARNED_NEAR, LEARNED_EVERY)
            pair_list.write_text("".join(f"{a} {b}\n" for a, b in pairs))
            match = ["matches_importer", "--match_list_path", pair_list, "--match_type", "pairs", *match]
        else:
            match = ["exhaustive_matcher", *match]
        fitting(LEARNED_GB[1], lambda n: [COLMAP, match[0], "--database_path", db, *match[1:],
            "--FeatureMatching.num_threads", n])  # fmt: skip
        sh("camera solving", [COLMAP, "mapper", "--database_path", db, "--image_path", photos, "--output_path", out,
            "--Mapper.num_threads", THREADS, "--Mapper.init_min_tri_angle", "8",
            "--Mapper.abs_pose_min_num_inliers", "20"])  # fmt: skip
    except Failed:
        note(job, "camera solving: learned features failed; keeping SIFT")
        return
    sizes = [len(read_views(d)) for d in sorted(out.iterdir()) if (d / "images.bin").exists()]
    note(job, f"camera solving: learned features placed {' + '.join(map(str, sizes)) or 'no'} frames")
    both = both_cameras(job, work, photos, sh)
    if confirmed(job, work, out, masks):
        return
    if both is not None:  # почти всички кадри са на място: частите не са нужни
        views = read_views(both)
        views = M.subset(views, np.array([n in masks for n in views.names]))
        good = M.consistent_frames(views, [masks[n] for n in views.names], S.MASK_SCALE) if len(views) >= 3 else np.zeros(1)
        if good.sum() >= BOTH_ENOUGH * max(1, len(masks)):
            note(job, f"camera solving: {int(good.sum())} of {len(masks)} frames agree there; the pieces need no joining")
            return
    bridge_pieces(job, work, photos, out, masks, sh)


def both_cameras(job: Path, work: Path, photos: Path, sh: Callable[[str, list], None]) -> Path | None:
    """Камерите от съвпаденията на SIFT и на научените особености заедно (в sparse/both): SIFT е по-точен, научените
    свързват кадри, които той не може. По-добре е, отколкото да се избира между двата модела или частите да се лепят:
    динозавър, на който SIFT даде 34 + 33 кадъра - 49 от 50 кадъра с обичайна грешка 2,1% от разстоянието вместо 47 с
    3,0% и един напълно грешен. Връща папката на най-добрия модел или None.

    Решава се BOTH_TRIES пъти от различно начало (по половин минута): остава решението, на което пасват най-много
    съвпадения, а кадър, който в другите е на друго място, е несигурен и отпада (UNSTEADY). При динозавъра такъв беше
    един: от 6 до 34% встрани, а останалите 48 бяха все на едно и също място."""
    db, listed, out, tries = work / "both.db", work / "both_matches.txt", work / "sparse" / "both", work / "both"
    try:
        many = MA.both_matches(work / "db.db", work / "learned.db", db, listed)
        match = colmap_prefixes()[1]
        sh("camera solving", [COLMAP, "matches_importer", "--database_path", db, "--match_list_path", listed,
            "--match_type", "raw", f"--{match}.use_gpu", "0", f"--{match}.num_threads", THREADS])  # fmt: skip
        found, solved = matches_in(work), []
        for seed in range(BOTH_TRIES):
            folder = tries / str(seed)
            folder.mkdir(parents=True)
            sh("camera solving", [COLMAP, "mapper", "--database_path", db, "--image_path", photos, "--output_path", folder,
                "--Mapper.num_threads", THREADS, "--Mapper.random_seed", str(seed), "--Mapper.init_min_tri_angle", "8",
                "--Mapper.abs_pose_min_num_inliers", "20"])  # fmt: skip
            models = [d for d in folder.iterdir() if (d / "images.bin").exists()]
            if models:
                solved.append(max(models, key=lambda d: len(read_views(d))))
        if not solved:
            raise Failed("no model")
        fits = {d: by_matches(d, found)[0] for d in solved}
        best = max(solved, key=lambda d: fits[d])
        mine = read_views(best)
        others = [same_place(mine, read_views(d)) for d in solved if d is not best]
        others = [set(o[3]) for o in others if o is not None]
        unsteady = [n for n in mine.names if others and 2 * sum(n not in o for o in others) > len(others)]
        shutil.copytree(best, out / "0")
        (out / "0" / UNSTEADY).write_text("\n".join(unsteady))
    except (Failed, sqlite3.Error, OSError, ValueError) as e:
        shutil.rmtree(out, ignore_errors=True)
        note(job, f"camera solving: SIFT and learned features together failed ({e})")
        return None
    note(job, f"camera solving: SIFT and learned features together ({many} pairs of frames), {len(solved)} times: "
         + ", ".join(f"{len(read_views(d))} frames with {n} matches that fit" for d, n in fits.items())
         + (f"; in another place each time: {', '.join(unsteady)}" if unsteady else ""))  # fmt: skip
    return out / "0"


def matches_in(work: Path) -> list[tuple[dict, dict]]:
    """Проверените съвпадения между кадрите (matches.found_matches) от всички особености на сканирането."""
    return [MA.found_matches(db) for db in (work / "db.db", work / "learned.db") if db.exists()]


def by_matches(model: Path, found: list[tuple[dict, dict]]) -> tuple[int, set[str]]:
    """(колко съвпадения пасват на камерите на модела, кадрите на грешно място): matches.fitting. Без него (друг модел на
    обектива): (0, никой)."""
    camera = next(iter(read_cameras(model / "cameras.bin").values()))
    if camera[0] not in PLAIN_LENS:
        return 0, set()
    return MA.fitting(read_views(model), found, lambda q: straight(camera, q))


def outline_agreement(views: M.Views, masks: dict) -> float:
    """Колко съгласни са очертанията на кадрите при тези камери (средното на OutlineScore); masks: uint8 по име."""
    frames = {n: (R, t) for n, R, t in zip(views.names, views.R, views.t) if n in masks}
    if len(frames) < 3:
        return 0.0
    return OutlineScore(frames, {n: np.asarray(m) > 127 for n, m in masks.items()}, views.K[0], 56, 1)()


def confirmed(job: Path, work: Path, learned: Path, masks: dict | None = None) -> bool:
    """Дали най-големият модел с научени особености се потвърждава от частите на SIFT (вижте LEARNED_CONFIRMED и
    LEARNED_BETTER: masks, маските на кадрите, решават коя от двете страни греши); ако да, той е в sparse/learned/0
    и се оценява сам заедно с останалите модели."""
    sparse = work / "sparse"
    pieces = [read_views(d) for d in (sparse / "incremental").iterdir() if (d / "images.bin").exists()]
    pieces = [p for p in pieces if len(p) >= BRIDGE_MIN]
    models = sorted((d for d in learned.iterdir() if (d / "images.bin").exists()), key=lambda d: -len(read_views(d)))
    if not pieces or not models:
        return False
    mid = read_views(models[0])
    if len(mid) <= max(len(p) for p in pieces):
        return False
    found, against = [], []
    for piece in pieces:
        same = same_place(piece, mid)
        found.append((len(same[3]) if same else 0, len(piece)))
        if found[-1][0] < LEARNED_CONFIRMED * len(piece):
            against.append(piece)
    text = ", ".join(f"{a} of {b}" for a, b in found)
    if against and masks:
        # Несъгласна част: грешна е тя, ако очертанията много повече се съгласяват с научения модел.
        mine = outline_agreement(mid, masks)
        theirs = [outline_agreement(p, masks) for p in against]
        text += f"; outlines agree {mine:.1%} with the learned model, " + ", ".join(f"{t:.1%}" for t in theirs)
        text += " with the pieces that disagree"
        if all(mine >= t + LEARNED_BETTER for t in theirs):
            against = []
    if against:
        note(job, f"camera solving: the SIFT pieces' frames in the same place in the learned model: {text}; joining")
        return False
    note(job, f"camera solving: the SIFT pieces' frames in the same place in the learned model: {text}; using it alone")
    shutil.copytree(models[0], sparse / "learned" / "0")
    return True


def refine_cameras(job: Path, work: Path, model: Path, sh: Callable[[str, list], None]) -> Path:
    """Моделът на камерите, уточнен още веднъж (bundle_adjuster на COLMAP); моделът какъвто е бил, ако това се
    провали."""
    if (model / JOINED).exists():  # нагласен по очертанията (bridge_pieces): уточняването го разваля
        return model
    out = work / "sparse" / "refined"
    out.mkdir(parents=True, exist_ok=True)
    try:
        sh("camera solving", [COLMAP, "bundle_adjuster", "--input_path", model, "--output_path", out])
    except Failed as e:
        note(job, f"camera solving: refining failed ({e})")
        return model
    return out


def merge_pieces(job: Path, work: Path, photos: Path, sparse: Path, family: str, sh: Callable[[str, list], None]):
    """Един модел на камерите от частите, на които алгоритъм е разделил кадрите, когато частите имат общи кадри:
    model_merger на COLMAP съединява две части по общите им кадри (първо най-голямата, после всяка друга поред), а
    bundle_adjuster уточнява цялото. Дрелка, заснета в два кръга на различни разстояния, излезе на части от 35 и 24 от
    48-те кадъра, като 11 бяха и в двете (задача f4e8): нито една част не я показваше отвсякъде. Съединеният модел се
    записва в sparse/merged-<family>/0 и се оценява по очертанията на предмета като собствените на алгоритмите
    (solve_cameras), така че се използва само когато им пасва по-добре.

    Слепените части още нямат общи точки освен тези в общите кадри. Затова алгоритъмът продължава от слепения модел
    (sparse/merged-<family>/1): намира липсващите връзки между частите, маха грешните точки и намества всеки кадър
    наново. Динозавър от 35 + 30 кадъра: 48 от 49 съгласни с очертанията си вместо 46, средно отклонение на най-лошата
    пета от камерите 4,1% вместо 5,1%, за 7 секунди."""
    folder = sparse / family
    pieces = sorted((d for d in folder.iterdir() if (d / "images.bin").exists()), key=lambda d: -len(read_views(d)))
    if len(pieces) < 2:
        return
    steps = work / f"merging-{family}"
    steps.mkdir(exist_ok=True)
    current, joined = pieces[0], [len(read_views(pieces[0]))]
    for k, other in enumerate(pieces[1:]):
        step = steps / str(k)
        step.mkdir(exist_ok=True)
        try:
            sh("camera solving", [COLMAP, "model_merger", "--input_path1", current, "--input_path2", other,
                "--output_path", step])  # fmt: skip
        except Failed:  # няма общи кадри: тази част остава отделно
            continue
        if (step / "images.bin").exists() and len(read_views(step)) > len(read_views(current)):
            current = step
            joined.append(len(read_views(other)))
    if current == pieces[0]:
        note(job, f"camera solving: the {family} pieces share no frames; not joined")
        return
    out = sparse / f"merged-{family}" / "0"
    out.mkdir(parents=True, exist_ok=True)
    try:
        sh("camera solving", [COLMAP, "bundle_adjuster", "--input_path", current, "--output_path", out])
    except Failed:
        shutil.rmtree(out, ignore_errors=True)
        note(job, f"camera solving: joined the {family} pieces, but refining them failed; not used")
        return
    note(job, f"camera solving: joined {len(joined)} {family} pieces ({' + '.join(map(str, joined))} frames) into one "
         f"of {len(read_views(out))} frames")  # fmt: skip
    more = sparse / f"merged-{family}" / "1"
    more.mkdir()
    try:
        sh("camera solving", [COLMAP, "mapper", "--database_path", work / "db.db", "--image_path", photos,
            "--input_path", out, "--output_path", more, "--Mapper.num_threads", THREADS,
            "--Mapper.abs_pose_min_num_inliers", "20"])  # fmt: skip
    except Failed:
        shutil.rmtree(more, ignore_errors=True)
        note(job, f"camera solving: solving on from the joined {family} pieces failed; keeping them as joined")


def gravity_up(job: Path, views: M.Views) -> np.ndarray | None:
    """Посоката нагоре от сензора за гравитация на телефона (app/motion.py), ако кадрите са съгласни; иначе None
    (предположение от камерите)."""
    found = MO.gravity_up(job, views)
    if found is None:
        return None
    up, spread = found
    guess = M.estimate_up(views.centers, views.dirs, views.ups)
    off = np.degrees(np.arccos(np.clip(up @ guess / np.linalg.norm(guess), -1, 1)))
    use = spread <= GRAVITY_AGREE
    note(job, f"up from the phone's gravity sensor: frames agree within {spread:.1f}°, {off:.0f}° from the cameras' "
         "guess: " + ("using it" if use else "not used"))  # fmt: skip
    return up if use else None


def finish(job: Path, mesh: trimesh.Trimesh) -> dict:
    mesh.export(job / "model.ply")
    shutil.rmtree(job / "work", ignore_errors=True)
    (job / VIDEO).unlink(missing_ok=True)  # най-големият файл на задачата; извлечените кадри остават за отстраняване на грешки
    return M.report(mesh) | ({"tips": t} if (t := tips(job)) else {})


def by_motion(job: Path, work: Path, photo_masks: Path, focal: float, placed: int, n_photos: int, flat_base: bool,
              sh: Callable[[str, list], None]) -> tuple[trimesh.Trimesh, int] | None:  # fmt: skip
    """Формата от положението на телефона и очертанията (app/motion.py), ако очертанията са съгласувани със сензорите
    по-добре, отколкото с решаващия алгоритъм. Връща (мрежа за печат, използвани кадри) или None, за да се продължи с
    алгоритъма."""
    out = work / "sensor_shape.ply"
    try:
        sh("shape from motion sensors", [sys.executable, MO.__file__, job, photo_masks, f"{focal:.1f}", out,
            "1" if flat_base else "0"])  # fmt: skip
        info = json.loads(out.with_suffix(".json").read_text())
    except (Failed, OSError, ValueError) as e:
        note(job, f"sensor poses: failed ({e}); going on with the camera solver's frames")
        return None
    score = info["score"]
    use = out.exists() and (score >= MO.GOOD or (score >= MO.USABLE and placed < n_photos / 2))
    note(job, f"sensor poses: outlines agree {score:.0%} over {info['frames']} frames filmed from {info['around']}° "
         f"around (camera solver placed {placed} of {n_photos}): " + ("using them" if use else "not used"))  # fmt: skip
    return (trimesh.load(out, force="mesh"), info["frames"]) if use else None
