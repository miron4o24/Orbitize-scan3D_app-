"""SAM 3 в облака (app/sam3.py): без мрежа - отговорите на Roboflow са подменени."""

import numpy as np
from PIL import Image

from app import sam3 as SAM3


def encode_rle(m: np.ndarray) -> dict:
    """Обратното на decode_rle: компресиран COCO RLE, по колони."""
    flat = m.T.ravel()
    counts, cur, run = [], False, 0
    for v in flat:
        if v == cur:
            run += 1
        else:
            counts.append(run)
            cur, run = v, 1
    counts.append(run)
    out = []
    for i, x in enumerate(counts):
        if i > 2:
            x -= counts[i - 2]
        more = True
        while more:
            c = x & 0x1F
            x >>= 5
            more = not ((c & 0x10 == 0 and x == 0) or (c & 0x10 and x == -1))
            if more:
                c |= 0x20
            out.append(chr(c + 48))
    return {"size": list(m.shape), "counts": "".join(out)}


class Reply:
    def __init__(self, status, data=None):
        self.status_code, self.data = status, data

    def json(self):
        return self.data


def test_rle_round_trip():
    rng = np.random.default_rng(0)
    m = np.zeros((70, 50), bool)
    m[10:60, 5:45] = True
    m[rng.random(m.shape) < 0.05] ^= True  # разпръснати пиксели: дълги и къси серии, и отрицателни разлики
    assert np.array_equal(SAM3.decode_rle(encode_rle(m)), m)


def test_the_mask_comes_back_at_the_size_of_the_crop(monkeypatch):
    monkeypatch.setenv(SAM3.KEY_NAME, "k")
    crop = Image.new("RGB", (2048, 1024))  # изпраща се смалено до 1024
    sent = {}

    def post(url, headers, json, timeout):
        sent.update(json=json, headers=headers)
        m = np.zeros((512, 1024), bool)
        m[100:400, 200:800] = True
        return Reply(200, {"predictions": [{"confidence": 0.9, "masks": encode_rle(m)}]})

    got = SAM3.mask(crop, (400, 200, 1600, 800), [(1000, 500), (50, 50)], [1, 0], post=post)
    assert got.shape == (1024, 2048) and got[500, 1000] and not got[50, 50]
    prompt = sent["json"]["prompts"]["prompts"][0]
    assert prompt["box"] == {"x": 500.0, "y": 250.0, "width": 600.0, "height": 300.0}  # x, y: средата, при мащаб 0,5
    assert prompt["points"] == [{"x": 500.0, "y": 250.0, "positive": True}, {"x": 25.0, "y": 25.0, "positive": False}]
    assert sent["headers"] == {"Authorization": "Bearer k"}


def test_no_key_bad_key_or_a_busy_service_give_nothing(monkeypatch):
    crop, box = Image.new("RGB", (100, 100)), (10, 10, 90, 90)
    monkeypatch.setattr(SAM3, "ENV_FILE", SAM3.ENV_FILE.parent / "no-such-file")
    monkeypatch.delenv(SAM3.KEY_NAME, raising=False)
    assert not SAM3.ready() and SAM3.mask(crop, box, [], []) is None
    monkeypatch.setenv(SAM3.KEY_NAME, "k")
    monkeypatch.setattr(SAM3.time, "sleep", lambda s: None)
    calls = []

    def answer(status):
        def post(*a, **k):
            calls.append(status)
            return Reply(status, {})

        return post

    assert SAM3.mask(crop, box, [], [], post=answer(403)) is None and calls == [403]  # без повторение
    calls.clear()
    assert SAM3.mask(crop, box, [], [], post=answer(503)) is None and calls == [503] * SAM3.TRIES

    def broken(*a, **k):
        raise ConnectionError("offline")

    assert SAM3.mask(crop, box, [], [], post=broken) is None
    assert SAM3.mask(crop, box, [], [], post=lambda *a, **k: Reply(200, {"predictions": []})) is None


def test_the_key_is_read_from_the_env_file(monkeypatch, tmp_path):
    monkeypatch.delenv(SAM3.KEY_NAME, raising=False)
    env = tmp_path / ".env"
    env.write_text("SMTP_HOST=x\nROBOFLOW_API_KEY = abc123\n", encoding="utf-8")
    monkeypatch.setattr(SAM3, "ENV_FILE", env)
    assert SAM3.key() == "abc123" and SAM3.ready()


def test_every_ai_model_cuts_the_frames_with_sam3_when_the_server_has_the_key(monkeypatch, tmp_path):
    """И двата начина (single и старият тестов sam3) изрязват кадрите със SAM 3; без ключ - с MobileSAM."""
    from app import ai
    from app import pipeline as P

    seen = []
    monkeypatch.setattr(ai, "available", lambda: {"single": True, "sam3": True})
    monkeypatch.setattr(ai, "single", lambda *a, **k: seen.append(getattr(P.OUTLINES, "model", None)) or {})
    monkeypatch.setattr(ai.TX, "clear", lambda job: None)
    for has_key in (True, False):
        monkeypatch.setattr(SAM3, "ready", lambda: has_key)
        for method in ("single", "sam3"):
            report = ai.run(tmp_path, method, True, lambda s: None, None, lambda s: None)
            assert report == {"ai": method}
    assert seen == ["sam3", "sam3", None, None]
    assert getattr(P.OUTLINES, "model", None) is None  # не остава за следващата задача в нишката
