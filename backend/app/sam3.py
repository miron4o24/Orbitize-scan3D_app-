"""SAM 3 в облака на Roboflow: изрязва предмета по кутия и точки и в двата режима. ИИ моделът (app/refine.py): кадрите
по подсказки от 3D, вместо MobileSAM на процесора на сървъра. Инженерният режим (app/cad/locate.py, cad/vision.py):
детайлът в кутията на Florence-2, проверката на отворите и поправката с докосване, вместо SAM 2.1 и MobileSAM. Подсказките са същите като за MobileSAM: кутията на
обвивката, точки дълбоко в нея (предмет) и измерени точки извън нея (маса, стая). С текст („figurine“) SAM 3 отделяше
фигурката от основата ѝ, а с кутия и точки върху основата взимаше и двете, с тревата (проба 2026-12-06, ~0,7 с на
кадър). Ключът е ROBOFLOW_API_KEY от средата на процеса или от backend/.env, никога в git; без ключ режимът е изключен.
Всяка грешка (няма мрежа, свършили безплатни кредити, бавен отговор) връща None и се използва локалният модел."""

import base64
import io
import os
import re
import time
from pathlib import Path

import numpy as np
from PIL import Image

URL = "https://serverless.roboflow.com/sam3/visual_segment"
KEY_NAME = "ROBOFLOW_API_KEY"
ENV_FILE = Path(__file__).resolve().parents[1] / ".env"
SEND_SIDE = 1024  # изрязването се смалява до толкова преди изпращане: по-бързо качване, SAM 3 вижда 1008 px
TIMEOUT_S = 30
TRIES = 3  # при 429 / 5xx / прекъсната връзка


def key() -> str:
    """Ключът от средата на процеса, иначе от backend/.env; "" без ключ."""
    if v := os.environ.get(KEY_NAME, "").strip():
        return v
    try:
        for line in ENV_FILE.read_text(encoding="utf-8-sig").splitlines():
            m = re.match(rf"^\s*{KEY_NAME}\s*=\s*(.*?)\s*$", line)
            if m:
                return m.group(1).strip().strip('"').strip("'")
    except OSError:
        pass
    return ""


def ready() -> bool:
    return bool(key())


def decode_rle(m: dict) -> np.ndarray:
    """Компресиран COCO RLE ({"size": [h, w], "counts": низ}) -> bool маска (h, w)."""
    h, w = m["size"]
    s, counts, p = m["counts"], [], 0
    while p < len(s):
        x, k, more = 0, 0, True
        while more:
            c = ord(s[p]) - 48
            x |= (c & 0x1F) << 5 * k
            more = bool(c & 0x20)
            p += 1
            k += 1
            if not more and c & 0x10:
                x |= -1 << 5 * k
        if len(counts) > 2:
            x += counts[-2]
        counts.append(x)
    flat = np.zeros(h * w, bool)
    i, on = 0, False
    for c in counts:
        flat[i : i + c] = on
        i += c
        on = not on
    return flat.reshape(w, h).T  # COCO брои по колони


def body(crop: Image.Image, box, points, labels) -> tuple[dict, float]:
    """Заявката за изрязването (кутия x0, y0, x1, y1 или None и точки в пиксели на изрязването) и мащабът на
    изпращане."""
    W, H = crop.size
    s = min(1.0, SEND_SIDE / max(W, H))
    small = crop.convert("RGB")
    if s < 1:
        small = small.resize((max(1, round(W * s)), max(1, round(H * s))), Image.BILINEAR)
    buf = io.BytesIO()
    small.save(buf, "JPEG", quality=90)
    prompt: dict = {}
    if box is not None:
        x0, y0, x1, y1 = (float(v) * s for v in box)
        prompt["box"] = {"x": (x0 + x1) / 2, "y": (y0 + y1) / 2, "width": x1 - x0, "height": y1 - y0}  # x, y: средата
    if len(points):
        prompt["points"] = [{"x": float(u) * s, "y": float(v) * s, "positive": bool(lab)}
                            for (u, v), lab in zip(points, labels)]  # fmt: skip
    return {"image": {"type": "base64", "value": base64.b64encode(buf.getvalue()).decode()}, "format": "rle",
            "multimask_output": False, "prompts": {"prompts": [prompt]}}, s  # fmt: skip


def mask(crop: Image.Image, box, points, labels, post=None) -> np.ndarray | None:
    """Маската на SAM 3 (bool, размер на изрязването) или None при каквато и да е грешка. post: за тестовете."""
    got = segment(crop, box, points, labels, post)
    return None if got is None else got[0]


def segment(crop: Image.Image, box, points, labels, post=None) -> tuple[np.ndarray, float] | None:
    """(маската, увереността на SAM 3 0..1) или None при каквато и да е грешка."""
    k = key()
    if not k or (box is None and not len(points)):
        return None
    import requests

    post = post or requests.post
    req, _ = body(crop, box, points, labels)
    for attempt in range(TRIES):
        try:
            r = post(URL, headers={"Authorization": f"Bearer {k}"}, json=req, timeout=TIMEOUT_S)
        except Exception:  # noqa: BLE001  (мрежа, изтекло време)
            r = None
        if r is not None and r.status_code == 200:
            try:
                preds = r.json().get("predictions") or []
                if not preds:
                    return None
                m = decode_rle(preds[0]["masks"])
                conf = float(preds[0].get("confidence") or 0.0)
            except (ValueError, KeyError, TypeError, IndexError):
                return None
            if not m.any():
                return None
            return np.asarray(Image.fromarray(m).resize(crop.size, Image.NEAREST), bool), conf
        if r is not None and r.status_code not in (408, 429, 500, 502, 503, 504):
            return None  # грешен ключ, свършили кредити (402/403) и т.н.: няма смисъл от повторение
        time.sleep(1.5 * (attempt + 1))
    return None


CONCEPT_URL = "https://serverless.roboflow.com/sam3/concept_segment"
HAND_CONF = 0.5  # ръка, намерена с по-малка увереност, не се маха


def hands(im: Image.Image, post=None) -> np.ndarray | None:
    """Ръцете на снимката (bool маска с размера ѝ) по текст „hand“: предметът в инженерния режим често е в ръка и
    изрязването по кутия взима и пръстите (powerbank отстрани: цялата длан, 2026-12-10). None без ключ или при
    грешка; празна маска, ако няма ръка."""
    k = key()
    if not k:
        return None
    import requests

    post = post or requests.post
    req, _ = body(im, (0, 0, im.width, im.height), [], [])
    req = {"id": "hand", "image": req["image"], "prompts": [{"type": "text", "text": "hand"}], "format": "rle",
           "output_prob_thresh": HAND_CONF}  # fmt: skip
    for attempt in range(TRIES):
        try:
            r = post(CONCEPT_URL, headers={"Authorization": f"Bearer {k}"}, json=req, timeout=TIMEOUT_S)
        except Exception:  # noqa: BLE001  (мрежа, изтекло време)
            r = None
        if r is not None and r.status_code == 200:
            out = np.zeros((im.height, im.width), bool)
            try:
                for res in r.json().get("prompt_results") or []:
                    for p in res.get("predictions") or []:
                        if float(p.get("confidence") or 0.0) < HAND_CONF:
                            continue
                        m = decode_rle(p["masks"])
                        out |= np.asarray(Image.fromarray(m).resize(im.size, Image.NEAREST), bool)
            except (ValueError, KeyError, TypeError, AttributeError):
                return None
            return out
        if r is not None and r.status_code not in (408, 429, 500, 502, 503, 504):
            return None
        time.sleep(1.5 * (attempt + 1))
    return None
