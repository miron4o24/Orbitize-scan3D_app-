import hashlib
import hmac
import io
import json
import logging
import math
import os
import re
import shutil
import threading
import time
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

import trimesh
from PIL import Image
from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

from . import accounts as A
from . import admin
from . import ai as AI
from . import ar as AR
from . import box as BX
from . import community
from . import edit as ED
from . import jobs
from . import mesh as M
from . import motion as MO
from . import pipeline as PI
from . import printing as PR
from . import progress
from . import render as RE
from . import shelf as SH
from . import silhouette as SIL
from . import stress as ST
from . import texture as TX
from .accounts import Principal, admin_only, principal
from .cad import design as CD
from .cad import service as CAD

API_TOKEN = os.environ.get("API_TOKEN", "")
if len(API_TOKEN) < 8:
    raise RuntimeError("Set API_TOKEN (at least 8 characters).")
if len(API_TOKEN) < 32:  # ключът на сървъра дава пълен достъп: къс ключ се познава по-лесно
    logging.getLogger("uvicorn.error").warning("API_TOKEN is short (%d characters); use at least 32: openssl rand -hex 24",
                                               len(API_TOKEN))  # fmt: skip

MIN_PHOTOS, MAX_PHOTOS = 8, 120
MAX_PHOTO_BYTES = 15 * 1024 * 1024
MAX_VIDEO_BYTES = int(os.environ.get("MAX_VIDEO_MB", "600")) * 1024 * 1024
MAX_CHUNK_BYTES = 16 * 1024 * 1024
MAX_MOTION_SAMPLES = 60_000  # по 60 в секунда за над 15 минути
# Сървърът е публичен, затова ограничаваме какво всеки може да го накара да пази или изчислява.
MAX_JOBS = int(os.environ.get("MAX_JOBS", "30"))
MAX_QUEUED = int(os.environ.get("MAX_QUEUED", "5"))
ID_RE = re.compile(r"^[0-9a-f]{32}\Z")
NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}\.jpe?g\Z")  # блокира и излизане извън папката

worker = jobs.Worker()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    worker.start()
    A.db.engine()  # свързва се и създава таблиците сега, за да се вижда неправилна настройка на базата веднага в дневника
    yield


# Описанието на API-то (/docs, /openapi.json) не е публично: показва на всеки всички пътища. API_DOCS=1 за разработка.
_docs = os.environ.get("API_DOCS", "").strip().lower() in ("1", "true", "yes", "on")
app = FastAPI(title="3D scan backend", lifespan=lifespan, docs_url="/docs" if _docs else None,
              redoc_url=None, openapi_url="/openapi.json" if _docs else None)  # fmt: skip
# Бомби от пиксели: малък файл, който се разпъва до гигабайти в паметта. Над 2x това PIL отказва (DecompressionBombError).
Image.MAX_IMAGE_PIXELS = 60_000_000
app.state.worker = worker
# Уебсайтът (папката website/, на IIS на собствен адрес) вика API-то от браузъра: позволени са само неговите адреси.
# Сесийният ключ е в заглавието Authorization (не бисквитка), затова без credentials. WEB_ORIGINS в .env: адресите,
# разделени със запетая.
app.add_middleware(
    CORSMiddleware,
    allow_origins=AR.WEB_ORIGINS,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
    allow_headers=["Authorization", "Content-Type"],
    expose_headers=["Content-Length", "Content-Disposition"],
    max_age=3600,
)
# Заглавки за сигурност на всеки отговор. Страници тук няма (те са на уебсайта): на JSON и файлове браузърът не
# изпълнява и не вгражда нищо.
SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Strict-Transport-Security": "max-age=31536000",
    "Cross-Origin-Opener-Policy": "same-origin",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=(), payment=(), usb=()",
}
DEFAULT_CSP = "default-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"


@app.middleware("http")
async def security_headers(request: Request, call_next):
    response = await call_next(request)
    for k, v in SECURITY_HEADERS.items():
        response.headers.setdefault(k, v)
    response.headers.setdefault("Content-Security-Policy", DEFAULT_CSP)
    return response


app.include_router(A.router)
app.include_router(admin.router)
app.include_router(community.router)
app.include_router(progress.router)


def existing(job_id: str, p: Principal) -> dict:
    """Състоянието на задачата, ако извикващият може да го вижда: администраторският ключ вижда всяка задача, профилът
    своите."""
    s = jobs.read(job_id) if ID_RE.match(job_id) else None
    if s is None or not A.can_see(p, s):
        raise HTTPException(404, "Сканирането вече не е на сървъра.")
    return s


@app.get("/health")
def health():
    return {"ok": True} | A.health_info()


@app.post("/jobs")
def create_job(p: Principal = Depends(principal)):
    if jobs.count() >= MAX_JOBS:
        raise HTTPException(503, "Услугата е натоварена в момента. Опитайте след малко.")
    if p.user_id:
        A.need_db()
    job_id = jobs.create(owner=p.user_id)
    if p.user_id:
        try:
            A.add_scan(job_id, p.user_id)
        except Exception:
            shutil.rmtree(jobs.job_dir(job_id), ignore_errors=True)
            raise
    return jobs.public(job_id)


# Готовите примери за инженерния режим: папка със снимки (top.jpg, front.jpg...) и example.json с името и общите мерки.
EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


@app.post("/jobs/example")
def create_example(p: Principal = Depends(principal)):
    """Нова задача с вече качени снимки на пробен детайл: инженерният режим се пробва без детайл и без снимане."""
    home = EXAMPLES / "bracket"
    try:
        about = json.loads((home / "example.json").read_text(encoding="utf-8"))
        photos = sorted(home.glob("*.jpg"))
    except (OSError, ValueError):
        photos = []
    if not photos:
        raise HTTPException(503, "Примерът не е на сървъра.")
    job = create_job(p)
    try:
        for photo in photos:
            shutil.copyfile(photo, jobs.job_dir(job["id"]) / "photos" / photo.name)
        jobs.write(job["id"], example=home.name)
    except OSError as e:
        A.delete_job_files(job["id"], worker)
        A.forget_scan(job["id"])
        raise HTTPException(503, "Примерът не можа да се подготви. Опитайте пак.") from e
    return {"job": job, "name": about["name"], "about": about["about"], "sizes": about["sizes"]}


@app.get("/jobs", dependencies=[Depends(admin_only)])
def list_jobs():
    return jobs.summaries()


@app.get("/jobs/{job_id}")
def get_job(job_id: str, p: Principal = Depends(principal)):
    s = existing(job_id, p)
    # ahead: чака реда си, колко са преди него (включително обработваната задача).
    return jobs.public(job_id) | {"ahead": worker.ahead(job_id, s.get("params")) if s["state"] == "queued" else None}


# Пълни пътища на сървъра в дневника (папки, потребител, инструменти): за потребителя остава само името на файла.
SERVER_PATH = re.compile(r"""(?:(?<![A-Za-z])[A-Za-z]:[\\/]|\\\\|(?<![\w.~/:])/(?=[A-Za-z_]))[^\s"'<>|]*""")


def hide_paths(text: str) -> str:
    return SERVER_PATH.sub(lambda m: "…/" + re.split(r"[\\/]", m.group(0).rstrip("\\/"))[-1], text)


@app.get("/jobs/{job_id}/log")
def get_log(job_id: str, lines: int = Query(60, ge=1, le=2000), p: Principal = Depends(principal)):
    existing(job_id, p)
    text = jobs.log_tail(job_id, lines)
    if not (p.admin or (p.user_id and A.is_staff(p.user_id))):
        text = hide_paths(text)
    return Response(text, media_type="text/plain; charset=utf-8")


@app.get("/jobs/{job_id}/thumb.jpg")
def get_thumb(job_id: str, p: Principal = Depends(principal)):
    existing(job_id, p)
    path = jobs.thumbnail(job_id)
    if path is None:
        raise HTTPException(404, "Още няма снимка.")
    return Response(path.read_bytes(), media_type="image/jpeg", headers={"Cache-Control": "private, max-age=300"})


@app.get("/jobs/{job_id}/frames.zip")
def get_frames(job_id: str, p: Principal = Depends(principal)):
    """Снимките или избраните от видеото кадри, плюс дневника на положението на телефона и времената на кадрите, ако
    ги има: за възпроизвеждане на сканиране другаде."""
    existing(job_id, p)
    d = jobs.job_dir(job_id)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:  # съхранено без компресия: JPEG файловете не се свиват повече
        for f in sorted((d / "photos").glob("*.jp*g")):
            z.write(f, f.name)
        for f in (d / MO.MOTION, d / MO.FRAME_TIMES):
            if f.exists():
                z.write(f, f.name)
    return Response(
        buf.getvalue(),
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="frames-{job_id[:8]}.zip"'},
    )


@app.put("/jobs/{job_id}/photos/{name}")
async def upload_photo(job_id: str, name: str, request: Request, p: Principal = Depends(principal)):
    if existing(job_id, p)["state"] not in ("uploading", "failed"):
        raise HTTPException(409, "Обработката вече е започнала.")
    if not NAME_RE.match(name):
        raise HTTPException(400, "Снимката е с неправилно име.")
    photos = jobs.job_dir(job_id) / "photos"
    if not (photos / name).exists() and len(list(photos.glob("*.jp*g"))) >= MAX_PHOTOS:
        raise HTTPException(400, f"До {MAX_PHOTOS} снимки на сканиране.")

    # Записва във временен файл и го преименува, за да не остава половин снимка при прекъснато качване.
    tmp = photos / f".{name}.part"
    size = 0
    with open(tmp, "wb") as f:
        async for chunk in request.stream():
            size += len(chunk)
            if size > MAX_PHOTO_BYTES:
                f.close()
                tmp.unlink()
                raise HTTPException(413, "Снимката е твърде голяма.")
            f.write(chunk)
    with open(tmp, "rb") as f:
        is_jpeg = f.read(3) == b"\xff\xd8\xff"
    if not is_jpeg:
        tmp.unlink()  # след затваряне: Windows не може да изтрие отворен файл
        raise HTTPException(400, "Файлът не е снимка (JPEG).")
    os.replace(tmp, photos / name)
    return {"name": name, "bytes": size}


@app.put("/jobs/{job_id}/video")
async def upload_video_chunk(job_id: str, request: Request, offset: int = Query(ge=0), p: Principal = Depends(principal)):
    """Добавя една част при `offset`. Прекъсната по средата част отпада изцяло, така че `video_bytes` е безопасна
    точка за продължаване."""
    if existing(job_id, p)["state"] not in ("uploading", "failed"):
        raise HTTPException(409, "Обработката вече е започнала.")
    video = jobs.video_path(job_id)
    have = video.stat().st_size if video.exists() else 0
    if offset != have:
        raise HTTPException(409, f"Качването се разминава ({have}, не {offset}). Опитайте отново.")
    body = bytearray()
    async for chunk in request.stream():
        body += chunk
        if len(body) > MAX_CHUNK_BYTES:
            raise HTTPException(413, "Частта от видеото е твърде голяма.")
    if offset + len(body) > MAX_VIDEO_BYTES:
        raise HTTPException(413, f"Видеото е твърде голямо (до {MAX_VIDEO_BYTES // 1024 // 1024} MB). Заснемете по-кратко.")
    if offset == 0 and body[4:8] != b"ftyp":
        raise HTTPException(400, "Файлът не е видео (MP4 или MOV).")
    with open(video, "ab") as f:
        f.write(body)
    return {"video_bytes": offset + len(body)}


class Motion(BaseModel):
    samples: list[tuple[float, float, float, float]] = Field(max_length=MAX_MOTION_SAMPLES)  # t, alpha, beta, gamma


@app.put("/jobs/{job_id}/motion")
def upload_motion(job_id: str, motion: Motion, p: Principal = Depends(principal)):
    """Положението на телефона по време на заснемане на видеото (app/motion.py): положенията на камерата за предмети,
    твърде едноцветни за съпоставяне на кадрите."""
    if existing(job_id, p)["state"] not in ("uploading", "failed", "done"):
        raise HTTPException(409, "Обработката вече е започнала.")
    path = jobs.job_dir(job_id) / MO.MOTION
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(motion.model_dump()))
    os.replace(tmp, path)
    return {"samples": len(motion.samples)}


class Tune(BaseModel):
    """Настройки на AI модела за сравнение върху тестовите задачи на сървъра; само с API ключа и само в тези граници
    (приложението никога не ги изпраща)."""

    side: int | None = Field(None, ge=960, le=1920)  # дългата страна на кадрите за очертанията, измерването и AI дълбочината
    voxel: float | None = Field(None, ge=0.002, le=0.006)  # от размера: мрежата на сливането
    agree: float | None = Field(None, ge=0.5, le=0.99)  # съгласието за формата от очертанията, вместо да се избира едно
    no_refine: bool = False  # без още едно уточняване на камерите преди каквото и да е измерване с тях
    no_table: bool = False  # без масата, намерена от точките на решаващия алгоритъм
    flap: float | None = Field(None, ge=0.005, le=0.05)  # от размера: fuse.FLAP, колко дебел лист върху масата може да отпадне
    wide_dense: bool = False  # гъсто съпоставяне в областта на сканиране (почти целия кадър), а не само около предмета
    no_geo: bool = False  # гъсто съпоставяне без втория, проверяващ проход
    passes: int | None = Field(None, ge=1, le=3)  # проходите за гласуване при сливането
    features: int | None = Field(None, ge=2000, le=8192)  # най-много особености на кадър за решаващия алгоритъм


class StartParams(BaseModel):
    flat_base: bool = True
    video_bytes: int | None = None  # размерът на файла в приложението, за да не се обработва никога наполовина качено видео
    quality: Literal["detailed", "quick"] = "detailed"  # quick: по-малко и по-малки кадри (pipeline.run)
    # single: AI моделът от видео; photo: от една снимка (безплатно, app/photo3d.py); claude: старо. scan: стандартното
    # сканиране, премахнато от приложението: само с API ключа на сървъра (тестове, сравнения). quick или express от
    # по-старо приложение е scan (start_job).
    method: Literal["scan", "express", "single", "sam3", "claude", "photo"] = "scan"
    # Модел от една снимка: кой ИИ (без него: Direct3D-V3, TRELLIS.2, TRELLIS, TripoSR поред). Само за собственика, за
    # сравнения; провал вместо преминаване към следващия, за да е ясно кой е направил модела.
    ai_model: Literal["direct3d", "trellis2", "trellis", "triposr"] | None = None
    tune: Tune | None = None
    extend: str | None = Field(None, pattern=r"^[0-9a-f]{32}$")  # това видео добавя липсваща страна към този модел


@app.post("/outline")
async def outline(request: Request, p: Principal = Depends(A.heavy)):
    """Очертанието на предмета от снимката преди запис за AI модел, за точките на екрана за заснемане
    (app/silhouette.py). Нищо не се пази. {"found": False}, когато предметът не се намира или моделът липсва."""
    if int(request.headers.get("content-length") or 0) > MAX_PHOTO_BYTES:
        raise HTTPException(413, "Снимката е твърде голяма.")
    data = await request.body()
    if len(data) > MAX_PHOTO_BYTES:
        raise HTTPException(413, "Снимката е твърде голяма.")
    if data[:3] != b"\xff\xd8\xff":
        raise HTTPException(400, "Файлът не е снимка (JPEG).")

    def work() -> dict:
        with CAD._busy:  # същият модел и същото ограничение като четенето на снимки в инженерния режим
            try:
                return SIL.profile(CAD.session(), data)
            except (SystemExit, OSError, ValueError):  # липсващ модел, повредена снимка
                return {"found": False}

    return await run_in_threadpool(work)


NO_SCAN = "Стандартното сканиране вече го няма. Използвайте AI модел или инженерния режим (обновете приложението)."


@app.post("/jobs/{job_id}/start")
def start_job(job_id: str, params: StartParams, p: Principal = Depends(A.heavy)):
    # Завършено сканиране може да се обработи отново (например след обновяване на сървъра): кадрите, избрани от
    # видеото, се пазят.
    s = existing(job_id, p)
    if s["state"] not in ("uploading", "failed", "done"):
        raise HTTPException(409, "Обработката вече е започнала.")
    if (s.get("params") or {}).get("method") == "edit":
        raise HTTPException(409, "Промяна не се пуска отново: опишете я пак от оригиналния модел.")
    status = jobs.public(job_id)
    if params.video_bytes is not None and params.video_bytes != status["video_bytes"]:
        raise HTTPException(400, "Видеото не се качи докрай. Опитайте отново.")
    n = len(status["received"])
    params.quality = "detailed"
    if not p.admin:
        params.tune = None
    if params.method != "photo":
        params.ai_model = None
    elif params.ai_model and not (p.admin or (p.user_id and A.is_owner_email(A.user_email(p.user_id)))):
        raise HTTPException(403, "Изборът на ИИ модел е само за собственика на приложението.")
    if params.method == "express":
        params.method = "scan"
    if params.method == "scan" and not p.admin:
        raise HTTPException(400, NO_SCAN)
    pro = params.method != "scan"  # AI модел: собствена опашка (jobs.is_pro); всеки профил може да го прави
    if pro and not AI.available()[params.method]:
        raise HTTPException(503, "Тази AI услуга още не е включена.")
    if not status["video_bytes"] and n < (1 if params.method in AI.METHODS else MIN_PHOTOS):
        raise HTTPException(400, f"Нужно е видео или поне {MIN_PHOTOS} снимки.")
    if (worker.ai_q if pro else worker.q).qsize() >= MAX_QUEUED:
        raise HTTPException(503, "Твърде много сканирания чакат в момента. Опитайте по-късно.")
    if params.extend:
        if not status["video_bytes"] or params.extend == job_id:
            raise HTTPException(400, "За допълнение е нужно ново видео.")
        add_frames_of(existing(params.extend, p), params.extend, job_id)
    worker.submit(job_id, params.model_dump(exclude={"extend"}))
    return jobs.public(job_id)


MORE_FRAMES_MOST = 96  # от кадрите на модела при добавяне на страна (модел с вече добавена страна има повече)


def add_frames_of(source: dict, source_id: str, job_id: str):
    """Копира кадрите на завършен модел в нова задача, където обработката ги съединява с тези от видеото ѝ."""
    if source["state"] != "done":
        raise HTTPException(409, "Моделът още не е готов.")
    frames = sorted((jobs.job_dir(source_id) / "photos").glob("*.jp*g"))
    if len(frames) < MIN_PHOTOS:
        raise HTTPException(409, "Кадрите на този модел вече не се пазят (пазят се 7 дни). Направете ново сканиране.")
    if len(frames) > MORE_FRAMES_MOST:
        frames = [frames[i] for i in range(0, len(frames), len(frames) // MORE_FRAMES_MOST + 1)]
    more = jobs.job_dir(job_id) / PI.MORE_FRAMES
    shutil.rmtree(more, ignore_errors=True)
    more.mkdir()
    for i, f in enumerate(frames):
        shutil.copy(f, more / f"old_{i + 1:04d}.jpg")


class NameplateParams(BaseModel):
    text: str = Field(min_length=1, max_length=40)
    shape: Literal["round", "square"] = "square"
    longest_mm: float = Field(100.0, gt=0, le=2000)
    title: str = Field("", max_length=100)


@app.post("/jobs/{job_id}/nameplate")
def nameplate_job(job_id: str, params: NameplateParams, p: Principal = Depends(A.heavy)):
    """Нов модел, създаден от този, стоящ върху плочка с име (app/edit.py); този остава непроменен."""
    if existing(job_id, p)["state"] != "done":
        raise HTTPException(409, "Моделът още не е готов.")
    if not " ".join(params.text.split()):
        raise HTTPException(400, "Напишете име.")
    if jobs.count() >= MAX_JOBS:
        raise HTTPException(503, "Услугата е натоварена в момента. Опитайте след малко.")
    if worker.ai_q.qsize() >= MAX_QUEUED:
        raise HTTPException(503, "Твърде много сканирания чакат в момента. Опитайте по-късно.")
    new = jobs.create(owner=p.user_id)
    try:
        if p.user_id:
            A.add_scan(new, p.user_id, params.title.strip())
        ED.copy_source(jobs.job_dir(job_id), jobs.job_dir(new))
    except Exception:
        shutil.rmtree(jobs.job_dir(new), ignore_errors=True)
        A.forget_scan(new)
        raise
    worker.submit(new, {"method": "edit", "source": job_id, "longest_mm": params.longest_mm,
                        "nameplate": {"text": params.text, "shape": params.shape}})  # fmt: skip
    return jobs.public(new)


# --- Инженерният режим: мерене по указания (app/cad) -------------------------------------------------------------
# Снимките (top.jpg и по желание front, back, right, left, bottom) се качват като при сканиране; четенето и строенето
# стават веднага, не в опашката на сканиранията. Безплатно и без външни услуги, затова е за всеки профил.


class CadRead(BaseModel):
    """Без размери: чете снимките и казва кои общи размери да се измерят. С тях: описанието на детайла."""

    L: float | None = Field(default=None, gt=0, le=CD.LIMIT)
    W: float | None = Field(default=None, gt=0, le=CD.LIMIT)
    H: float | None = Field(default=None, gt=0, le=CD.LIMIT)
    D: float | None = Field(default=None, gt=0, le=CD.LIMIT)
    flips: dict | None = None
    flat: bool = False  # плосък детайл (кука, пластина): само снимки отгоре и отдолу
    cylinder: bool = False  # цилиндър: снимки отгоре, отдолу и отстрани (app/cad/cylinder.py), мерки D и H


class CadEdit(BaseModel):
    design: dict
    op: dict


class CadBuild(BaseModel):
    design: dict


def cad_job(job_id: str, p: Principal):
    s = existing(job_id, p)
    if s["state"] in jobs.ACTIVE:
        raise HTTPException(409, "Тази задача е сканиране в обработка.")
    return jobs.job_dir(job_id)


def cad_call(fn, *args):
    try:
        return fn(*args)
    except CD.DesignError as e:
        raise HTTPException(400, str(e)) from e


@app.post("/jobs/{job_id}/cad/read")
def cad_read(job_id: str, body: CadRead | None = None, p: Principal = Depends(A.heavy)):
    """Без размери: чете снимките и връща общите размери за мерене (всеки с линия върху снимка). С измерените общи
    размери: описанието на детайла - разпознатото и въпросите с оценките от снимките."""
    job = cad_job(job_id, p)
    body = body or CadRead()
    values = {k: v for k, v in (("L", body.L), ("W", body.W), ("H", body.H), ("D", body.D)) if v}
    if values:
        return cad_call(CAD.assemble, job, values, CAD.sanitize_flips(body.flips), body.flat, body.cylinder)
    return cad_call(CAD.read, job, None, None, None, None, body.flat, body.cylinder)


@app.post("/jobs/{job_id}/cad/prepare")
def cad_prepare(job_id: str, p: Principal = Depends(A.heavy)):
    """Чете очертанията на вече качените снимки, докато човекът снима следващата: накрая четенето е веднага."""
    job = cad_job(job_id, p)
    return {"ready": sorted(cad_call(CAD.shots, job))}


@app.post("/jobs/{job_id}/cad/edit")
def cad_edit(job_id: str, body: CadEdit, p: Principal = Depends(principal)):
    job = cad_job(job_id, p)
    return cad_call(CAD.edit, job, body.design, body.op)


@app.get("/jobs/{job_id}/cad/question/{dim}.png")
def cad_question(job_id: str, dim: str, p: Principal = Depends(A.heavy)):
    job = cad_job(job_id, p)
    if not CD.DIM_ID.match(dim):
        raise HTTPException(404, "Няма такъв размер.")
    return Response(cad_call(CAD.question_png, job, dim), media_type="image/png",
                    headers={"Cache-Control": "private, max-age=60"})  # fmt: skip


@app.get("/jobs/{job_id}/cad/photo/{view}.jpg")
def cad_photo(job_id: str, view: str, p: Principal = Depends(A.heavy)):
    """Снимката (top, front, back, right, left, bottom) с очертанието от текущото описание."""
    job = cad_job(job_id, p)
    if view not in CAD.VIEWS:
        raise HTTPException(404, "Няма такава снимка.")
    return Response(cad_call(CAD.photo_jpg, job, view), media_type="image/jpeg",
                    headers={"Cache-Control": "private, max-age=60"})  # fmt: skip


@app.get("/jobs/{job_id}/cad/outline/{view}.jpg")
def cad_outline_jpg(job_id: str, view: str, p: Principal = Depends(A.heavy)):
    """Снимката с очертанието, изрязано от нея (за проверка; докосване върху нея поправя очертанието)."""
    job = cad_job(job_id, p)
    return Response(cad_call(CAD.outline_jpg, job, view), media_type="image/jpeg",
                    headers={"Cache-Control": "private, max-age=60"})  # fmt: skip


class CadTap(BaseModel):
    x: float = Field(ge=0, le=1)  # докоснатото място върху снимката с очертанието, от 0 до 1
    y: float = Field(ge=0, le=1)


@app.post("/jobs/{job_id}/cad/tap/{view}")
def cad_tap(job_id: str, view: str, body: CadTap, p: Principal = Depends(principal)):
    """Кой отвор (джоб, канал) е докоснат на снимката с очертанието: {"id", "text"} или {"id": null}. Приложението
    пита дали да го махне (лъжлив отвор от отблясъка на светкавицата)."""
    job = cad_job(job_id, p)
    if view not in CAD.VIEWS:
        raise HTTPException(404, "Няма такава снимка.")
    return cad_call(CAD.tap, job, view, body.x, body.y)


class CadOutline(BaseModel):
    # Докоснатите точки: x, y от 0 до 1 върху снимката; трето число 0 - "това не е детайлът". Празно: автоматичното.
    points: list[Annotated[list[Annotated[float, Field(ge=0, le=1)]], Field(min_length=2, max_length=3)]] = Field(
        default_factory=list, max_length=12)


@app.post("/jobs/{job_id}/cad/outline/{view}")
def cad_outline(job_id: str, view: str, body: CadOutline, p: Principal = Depends(A.heavy)):
    """Очертанието на снимката наново, по докоснатите точки (MobileSAM). След това приложението чете наново."""
    job = cad_job(job_id, p)
    cad_call(CAD.retrace, job, view, body.points)
    return {"ok": True}


@app.get("/jobs/{job_id}/cad/preview.glb")
def cad_preview(job_id: str, p: Principal = Depends(A.heavy)):
    """Детайлът по оценките от снимките, преди мерките: за проверка, че е разчетен правилно (посоки, стъпала)."""
    job = cad_job(job_id, p)
    path = cad_call(CAD.preview, job)
    return Response(path.read_bytes(), media_type="model/gltf-binary", headers={"Cache-Control": "no-store"})


@app.post("/jobs/{job_id}/cad/build")
def cad_build(job_id: str, body: CadBuild, p: Principal = Depends(A.heavy)):
    """Строи детайла от измерените числа; задачата става готова (в историята, с модела за прегледа)."""
    job = cad_job(job_id, p)
    report = cad_call(CAD.build, job, body.design)
    jobs.write(job_id, state="done", report=report, error=None, step=None, params={"method": "cad"})
    try:
        (job / jobs.THUMB).unlink(missing_ok=True)
        jobs.thumbnail(job_id)  # картинката на детайла за историята
    except OSError:
        pass
    return jobs.public(job_id)


class BoxParams(BaseModel):
    L: float = Field(gt=0, le=2000)  # дължина, ширина и височина на предмета (мм)
    W: float = Field(gt=0, le=2000)
    H: float = Field(gt=0, le=2000)
    text: str = Field("", max_length=200)  # надпис на капака по желание (гравиран; app/box.py го съкращава до TEXT_MAX)


@app.post("/jobs/{job_id}/box")
def box_build(job_id: str, body: BoxParams, p: Principal = Depends(A.heavy)):
    """Кутия за предмета (app/box.py) от снимката отгоре (качена като top.jpg и прочетена с cad/read) и мерките;
    задачата става готова модел (в историята, с основата и капака един до друг)."""
    job = cad_job(job_id, p)
    outer = cad_call(CAD.shots, job)["top"]["outer"]
    try:
        report = BX.make(job, outer, body.L, body.W, body.H, body.text)
    except BX.BoxError as e:
        raise HTTPException(400, str(e)) from e
    jobs.write(job_id, state="done", report=report, error=None, step=None, params={"method": "box"})
    try:
        (job / jobs.THUMB).unlink(missing_ok=True)
        jobs.thumbnail(job_id)
    except OSError:
        pass
    return jobs.public(job_id)


# --- Поставка за рафт с гнезда за инструменти (app/shelf.py) ---------------------------------------------------------
# Снимката отгоре се качва като top.jpg (както в инженерния режим и кутията); после се чете, поправя с докосване и
# накрая се строи по мерките на рафта и дебелината на всеки инструмент.


def shelf_call(fn, *args):
    try:
        return fn(*args)
    except (SH.ShelfError, CD.DesignError) as e:
        raise HTTPException(400, str(e)) from e


@app.post("/jobs/{job_id}/shelf/read")
def shelf_read(job_id: str, p: Principal = Depends(A.heavy)):
    """Инструментите на снимката (номерирани) и размерите им по квадратчетата, ако има лист на квадратчета."""
    job = cad_job(job_id, p)
    return SH.summary(shelf_call(SH.read, job))


@app.post("/jobs/{job_id}/shelf/tap")
def shelf_tap(job_id: str, body: CadTap, p: Principal = Depends(A.heavy)):
    """Докосване върху снимката: върху очертание го маха, другаде изрязва пропуснатия инструмент под пръста."""
    job = cad_job(job_id, p)
    return SH.summary(shelf_call(SH.tap, job, body.x, body.y))


@app.get("/jobs/{job_id}/shelf/outline.jpg")
def shelf_outline(job_id: str, p: Principal = Depends(A.heavy)):
    job = cad_job(job_id, p)
    return Response(shelf_call(SH.outline_jpg, job), media_type="image/jpeg", headers={"Cache-Control": "private, max-age=60"})


@app.get("/jobs/{job_id}/shelf/tool/{tool}.jpg")
def shelf_tool(job_id: str, tool: int, p: Principal = Depends(A.heavy)):
    """Снимката около един инструмент, с очертанието му: за мерките му."""
    job = cad_job(job_id, p)
    return Response(shelf_call(SH.outline_jpg, job, tool), media_type="image/jpeg",
                    headers={"Cache-Control": "private, max-age=60"})  # fmt: skip


class ShelfTool(BaseModel):
    L: float | None = Field(None, gt=0, le=2000)  # дължина и ширина (мм); без тях - по квадратчетата на снимката
    W: float | None = Field(None, gt=0, le=2000)
    H: float = Field(gt=0, le=2000)  # дебелина: дълбочината на гнездото


class ShelfSpot(BaseModel):
    turn: float = Field(ge=-360, le=360)  # градуса около началото на формата на инструмента (от shelf/layout)
    x: float = Field(ge=-5000, le=5000)  # мм от долния ляв ъгъл на поставката
    y: float = Field(ge=-5000, le=5000)


class ShelfParams(BaseModel):
    L: float = Field(gt=0, le=5000)  # дължина и дълбочина на рафта (мм)
    W: float = Field(gt=0, le=5000)
    tools: list[ShelfTool] = Field(min_length=1, max_length=SH.MAX_TOOLS)  # по реда на номерата на снимката
    spots: list[ShelfSpot] | None = Field(None, max_length=SH.MAX_TOOLS)  # подредбата на потребителя; без нея - сама


def spots_of(body: ShelfParams):
    return None if body.spots is None else [(s.turn, s.x, s.y) for s in body.spots]


@app.post("/jobs/{job_id}/shelf/layout")
def shelf_layout(job_id: str, body: ShelfParams, p: Principal = Depends(A.heavy)):
    """Автоматичната подредба и формите на гнездата: приложението ги показва и потребителят ги мести."""
    job = cad_job(job_id, p)
    return shelf_call(SH.layout, job, body.L, body.W, [t.model_dump() for t in body.tools])


@app.post("/jobs/{job_id}/shelf/check")
def shelf_check(job_id: str, body: ShelfParams, p: Principal = Depends(principal)):
    """Кои инструменти от подредбата се застъпват или излизат до ръба (след всяко преместване)."""
    job = cad_job(job_id, p)
    return shelf_call(SH.check_layout, job, body.L, body.W, [t.model_dump() for t in body.tools], spots_of(body) or [])


@app.post("/jobs/{job_id}/shelf")
def shelf_build(job_id: str, body: ShelfParams, p: Principal = Depends(A.heavy)):
    """Поставката по мерките: задачата става готов модел (в историята)."""
    job = cad_job(job_id, p)
    report = shelf_call(SH.make, job, body.L, body.W, [t.model_dump() for t in body.tools], spots_of(body))
    jobs.write(job_id, state="done", report=report, error=None, step=None, params={"method": "shelf"})
    try:
        (job / jobs.THUMB).unlink(missing_ok=True)
        jobs.thumbnail(job_id)
    except OSError:
        pass
    return jobs.public(job_id)


@app.get("/jobs/{job_id}/cad/file/{name}")
def cad_file(job_id: str, name: str, p: Principal = Depends(principal)):
    """Файловете на построения детайл: part.step (за CAD програмите), part.py (кодът), part.stl (в мм), part.glb
    (прегледът) и техническият чертеж: drawing.pdf (за печат), drawing.dxf (за CAD програмите), drawing.png (за екрана).
    cut.dxf (контурът за лазерно рязане) има само пластина (cut_mm в отчета)."""
    job = cad_job(job_id, p)
    if name not in CAD.FILES:
        raise HTTPException(404, "Няма такъв файл.")
    path = job / "cad" / "out" / name
    if not (path.parent / "part.step").exists():
        raise HTTPException(404, "Детайлът още не е построен.")
    if path.stem == "drawing":  # прави се при първото отваряне, с името на сканирането
        path = cad_call(CAD.drawing, job, name, A.scan_title(job_id))
    if not path.exists():
        raise HTTPException(404, "Няма такъв файл.")
    return Response(path.read_bytes(), media_type=CAD.FILES[name],
                    headers={"Content-Disposition": f'attachment; filename="{path.stem}-{job_id[:8]}{path.suffix}"'})


@app.get("/jobs/{job_id}/cad/check")
def cad_check(job_id: str, p: Principal = Depends(A.heavy)):
    """Проверката на построения детайл по снимките му (app/cad/check.py): за всяка снимка колко мм встрани от
    очертанието ѝ е детайлът и различава ли се някъде. Прави се при първото отваряне (около 5 секунди на снимка)."""
    return cad_call(CAD.check, cad_job(job_id, p))


@app.get("/jobs/{job_id}/cad/check/{photo}.jpg")
def cad_check_photo(job_id: str, photo: str, p: Principal = Depends(principal)):
    """Снимката с ръбовете на готовия детайл върху нея (оранжево) и местата, на които се различават (червено)."""
    job = cad_job(job_id, p)
    try:
        path = CAD.check_photo(job, photo)
    except CD.DesignError as e:
        raise HTTPException(404, str(e)) from e
    return Response(path.read_bytes(), media_type="image/jpeg", headers={"Cache-Control": "private, max-age=60"})


@app.delete("/jobs/{job_id}")
def delete_job(job_id: str, p: Principal = Depends(principal)):
    s = existing(job_id, p)
    if s.get("state") != "done" and not s.get("example") and owner(p):  # изоставен детайл на собственика: снимките остават за проверка
        CAD.keep_abandoned(jobs.job_dir(job_id))
    A.delete_job_files(job_id, worker)
    A.forget_scan(job_id)
    return {"id": job_id, "state": "cancelled", "received": [], "error": None, "report": None}


def owner(p: Principal) -> bool:
    try:
        return p.admin or (p.user_id is not None and A.is_owner_email(A.user_email(p.user_id)))
    except HTTPException:
        return False


@app.get("/admin/cad-kept", dependencies=[Depends(A.admin_only)])
def cad_kept():
    """Изоставените детайли на собственика, пазени за проверка (CAD.keep_abandoned), най-новите първи."""
    return CAD.kept_list()


@app.get("/admin/cad-kept/{job_id}.zip", dependencies=[Depends(A.admin_only)])
def cad_kept_zip(job_id: str):
    data = CAD.kept_zip(job_id) if ID_RE.match(job_id) else None
    if data is None:
        raise HTTPException(404, "Няма такъв пазен детайл.")
    return Response(data, media_type="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="cad-kept-{job_id[:8]}.zip"'})


@app.get("/jobs/{job_id}/result.{fmt}")
def result(job_id: str, fmt: str, longest_mm: float | None = Query(None, gt=0, le=2000), texture: bool = False,
           smooth: int = Query(0, ge=0, le=M.MAX_SMOOTH), p: Principal = Depends(principal)):  # fmt: skip
    """texture: GLB с текстура от снимки, ако задачата има такава. Само при заявка: компилации отпреди това се
    провалят при изображения в GLB (React Native няма декодер на изображения за three.js). smooth: допълнителни
    заглаждания за печат (app/mesh.py smooth); не и за GLB с текстура, чиято повърхност е собствена."""
    if fmt not in M.MEDIA_TYPES:
        raise HTTPException(404, "Непознат формат.")
    if existing(job_id, p)["state"] != "done":
        raise HTTPException(409, "Моделът още не е готов.")
    job = jobs.job_dir(job_id)
    # Детайл от инженерния режим: върховете по острите ръбове са нарочно разделени (остри ръбове, цветни части);
    # сливането им при зареждане (както за сканиране) би го показало размазан и закръглен.
    out = job / "cad" / "out"
    if fmt == "glb" and (out / "part.py").exists() and not (out / "display.ply").exists():
        CAD.refresh(job)  # построен преди цветните части: същото тяло с новия вид (и нова картинка в историята)
    cad = (out / "display.ply").exists() and fmt == "glb"
    mesh = CAD.print_model(job) if fmt == "stl" else None
    if mesh is None:
        mesh = trimesh.load(job / "model.ply", force="mesh", process=not cad)
    flat = BX.is_box(job) or SH.is_shelf(job)  # кутия и поставка: равни стени, острите ръбове остават остри
    sharp = (out / "part.stl").exists() or flat
    if fmt == "glb" and not cad and sharp:  # построен преди display.ply: само острите ръбове
        mesh = trimesh.graph.smooth_shade(mesh, angle=math.radians(30), facet_minarea=None)
    textured = TX.load(job) if fmt == "glb" and texture else None
    if textured is None and not flat:  # равни стени: заглаждането само заобля ръбовете
        mesh = M.smooth(mesh, smooth)
    return Response(
        M.export(mesh, fmt, longest_mm, textured),
        media_type=M.MEDIA_TYPES[fmt],
        headers={"Content-Disposition": f'attachment; filename="scan-{job_id[:8]}.{fmt}"'},
    )


@app.get("/jobs/{job_id}/geometry")
def get_geometry(job_id: str, p: Principal = Depends(principal)):
    """Обем и повърхност при съхранения размер (най-дълга страна 100 мм) за оценката на печата в приложението, за
    сканирания отпреди отчетът да ги съдържа; оттам нататък се пазят в отчета."""
    s = existing(job_id, p)
    if s["state"] != "done":
        raise HTTPException(409, "Моделът още не е готов.")
    report = s.get("report") or {}
    if "volume_mm3" not in report:
        mesh = trimesh.load(jobs.job_dir(job_id) / "model.ply", force="mesh")
        report = report | M.geometry(mesh)
        jobs.write(job_id, report=report)
    return {k: report[k] for k in ("dimensions_mm", "volume_mm3", "area_mm2") if k in report}


# --- Добавена реалност в приложението (app/ar.py)
# ------------------------------------------------------------------

AR_KEY = hmac.new(API_TOKEN.encode(), b"ar links", hashlib.sha256).digest()
AR_LINK_SECONDS = 6 * 3600


def ar_signature(job_id: str, tenths: int, expires: int) -> str:
    return hmac.new(AR_KEY, f"{job_id}/{tenths}/{expires}".encode(), hashlib.sha256).hexdigest()[:32]


class ArParams(BaseModel):
    longest_mm: float = Field(100.0, gt=0, le=2000)


@app.post("/jobs/{job_id}/ar")
def ar_link(job_id: str, params: ArParams, request: Request, p: Principal = Depends(principal)):
    """Линкове към модела в реален размер за AR: `url`, самият GLB, който приложението дава на Scene Viewer, и `page`,
    страницата с model-viewer (резервният път в браузъра). Scene Viewer и браузърът ги зареждат без ключа на
    приложението, затова са подписани и изтичат. Файлът се създава тук, така че чака приложението, а не Scene Viewer.
    Детайл от инженерния режим е в точния си размер, каквото и да изпрати приложението."""
    s = existing(job_id, p)
    if s["state"] != "done":
        raise HTTPException(409, "Моделът още не е готов.")
    real = (s.get("report") or {}).get("real_mm") if (s.get("params") or {}).get("method") == "cad" else None
    tenths = AR.tenths_of(real or params.longest_mm)
    AR.cached(jobs.job_dir(job_id), tenths)
    expires = int(time.time()) + AR_LINK_SECONDS
    base = f"{A.base_url(request)}/ar/{job_id}/{tenths}/{expires}/{ar_signature(job_id, tenths, expires)}"
    return {"page": f"{base}/view", "url": f"{base}/model.glb", "expires": expires, "longest_mm": tenths / 10}


def ar_checked(job_id: str, tenths: int, expires: int, sig: str):
    ok = ID_RE.match(job_id) and hmac.compare_digest(sig, ar_signature(job_id, tenths, expires))
    if not ok or expires < time.time() or (jobs.read(job_id) or {}).get("state") != "done":
        raise HTTPException(404, "Линкът е изтекъл. Отворете модела отново в приложението.")


@app.get("/ar/{job_id}/{tenths}/{expires}/{sig}/view")
def ar_page(job_id: str, tenths: int, expires: int, sig: str, title: str = Query("", max_length=100)):
    ar_checked(job_id, tenths, expires, sig)
    return RedirectResponse(AR.site_page(v=f"{job_id}/{tenths}/{expires}/{sig}", t=title), 302, {"Cache-Control": "no-store"})


@app.get("/ar/{job_id}/{tenths}/{expires}/{sig}/info")
def ar_info(job_id: str, tenths: int, expires: int, sig: str):
    """За страницата за AR на уебсайта, като accounts.share_info."""
    ar_checked(job_id, tenths, expires, sig)
    report = (jobs.read(job_id) or {}).get("report") or {}
    return {"title": "", "author": "", "size_mm": AR.size_mm(report.get("dimensions_mm"), tenths / 10)}


@app.api_route("/ar/{job_id}/{tenths}/{expires}/{sig}/model.glb", methods=["GET", "HEAD"])
def ar_model(job_id: str, tenths: int, expires: int, sig: str):
    ar_checked(job_id, tenths, expires, sig)
    path = AR.cached(jobs.job_dir(job_id), tenths)
    return Response(path.read_bytes(), media_type=M.MEDIA_TYPES["glb"], headers={"Cache-Control": "private, max-age=3600"})


@app.get("/ar/{job_id}/{tenths}/{expires}/{sig}/view.glb")
def ar_view_model(job_id: str, tenths: int, expires: int, sig: str):
    ar_checked(job_id, tenths, expires, sig)
    path = AR.cached(jobs.job_dir(job_id), tenths)
    return Response(AR.lit(path.read_bytes()), media_type=M.MEDIA_TYPES["glb"], headers={"Cache-Control": "private, max-age=3600"})


# --- Помощ за печат (app/printing.py)
# --------------------------------------------------------------------------------


class Bed(BaseModel):
    longest_mm: float = Field(100.0, gt=0, le=2000)
    bed_x: float = Field(220.0, ge=50, le=1000)
    bed_y: float = Field(220.0, ge=50, le=1000)
    bed_z: float = Field(250.0, ge=50, le=1000)

    def size(self) -> tuple[float, float, float]:
        return self.bed_x, self.bed_y, self.bed_z


def done_model(job_id: str, p: Principal) -> trimesh.Trimesh:
    if existing(job_id, p)["state"] != "done":
        raise HTTPException(409, "Моделът още не е готов.")
    solid = CAD.print_model(jobs.job_dir(job_id))
    return solid if solid is not None else trimesh.load(jobs.job_dir(job_id) / "model.ply", force="mesh")


@app.post("/jobs/{job_id}/print/plan")
def print_plan(job_id: str, bed: Bed, p: Principal = Depends(A.heavy)):
    try:
        return PR.plan(done_model(job_id, p), bed.longest_mm, bed.size())
    except M.MeshError as e:
        raise HTTPException(422, str(e))


@app.get("/jobs/{job_id}/print.zip")
def print_zip(job_id: str, longest_mm: float = Query(100.0, gt=0, le=2000), bed_x: float = Query(220.0, ge=50, le=1000),
              bed_y: float = Query(220.0, ge=50, le=1000), bed_z: float = Query(250.0, ge=50, le=1000),
              p: Principal = Depends(A.heavy)):  # fmt: skip
    """Моделът в най-добрата посока, разрязан на части, които се побират на плочата, като файлове STL."""
    try:
        pieces = PR.parts(done_model(job_id, p), longest_mm, (bed_x, bed_y, bed_z))
    except M.MeshError as e:
        raise HTTPException(422, str(e))
    return Response(PR.zip_of(pieces, f"scan-{job_id[:8]}"), media_type="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="print-{job_id[:8]}.zip"'})  # fmt: skip


# --- Видеото със завъртане (app/render.py spin)
# ----------------------------------------------------------------------

SPIN = "spin.mp4"
_spin_lock = threading.Lock()  # по едно наведнъж: заема процесорно ядро за минута-две
_spinning: set[str] = set()
_spin_failed: set[str] = set()


def make_spin(job_id: str):
    d = jobs.job_dir(job_id)
    try:
        with _spin_lock:
            RE.spin(d, d / SPIN, PI.FFMPEG)
    except Exception as e:
        PI.note(d, f"spinning video: {e!r}")
        _spin_failed.add(job_id)
    finally:
        _spinning.discard(job_id)


@app.post("/jobs/{job_id}/spin")
def start_spin(job_id: str, p: Principal = Depends(A.heavy)):
    """Създава видеото, ако го няма; приложението пита отново до `ready`, после го изтегля."""
    if existing(job_id, p)["state"] != "done":
        raise HTTPException(409, "Моделът още не е готов.")
    d = jobs.job_dir(job_id)
    out = d / SPIN
    if out.exists() and out.stat().st_mtime >= (d / "model.ply").stat().st_mtime:
        return {"ready": True}
    if job_id in _spin_failed:
        _spin_failed.discard(job_id)
        raise HTTPException(500, "Видеото не се получи. Опитайте отново.")
    if job_id not in _spinning:
        _spinning.add(job_id)
        threading.Thread(target=make_spin, args=(job_id,), daemon=True).start()
    return {"ready": False}


@app.get("/jobs/{job_id}/spin.mp4")
def get_spin(job_id: str, p: Principal = Depends(principal)):
    existing(job_id, p)
    out = jobs.job_dir(job_id) / SPIN
    if not out.exists():
        raise HTTPException(409, "Видеото още не е готово.")
    return Response(out.read_bytes(), media_type="video/mp4",
                    headers={"Content-Disposition": f'attachment; filename="orbitize-{job_id[:8]}.mp4"'})  # fmt: skip


# --- Тест за здравина (app/stress.py)
# --------------------------------------------------------------------------------


@app.get("/jobs/{job_id}/stress/{case}")
def get_stress(job_id: str, case: str, p: Principal = Depends(A.heavy)):
    if existing(job_id, p)["state"] != "done":
        raise HTTPException(409, "Моделът още не е готов.")
    return ST.summary_response(job_id, case, p.user_id)


@app.get("/jobs/{job_id}/stress/{case}/model.glb")
def get_stress_model(job_id: str, case: str, p: Principal = Depends(A.heavy)):
    if existing(job_id, p)["state"] != "done":
        raise HTTPException(409, "Моделът още не е готов.")
    return ST.model_response(job_id, case)


