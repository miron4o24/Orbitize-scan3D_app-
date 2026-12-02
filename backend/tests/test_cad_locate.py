"""Изборът на детайла от описанието на Florence-2 (app/cad/locate.py), без самите модели: с отговорите им на снимките
на изоставените детайли от сървъра (ключ на лист, острилка, кука, флашка между пръстите)."""

from app.cad import locate as L

W, H = 2400, 1800


def test_the_subject_of_the_caption_is_what_was_photographed():
    assert L.subject("A bunch of keys sitting on top of a piece of paper.") == "A bunch of keys"
    assert L.subject("A close up of a metal hook on a wooden surface.") == "a metal hook"
    assert L.subject("A green and yellow lighter sitting on top of a wooden table.") == "A green and yellow lighter"


def test_the_paper_under_a_key_is_not_the_part():
    found = {"bboxes": [[992, 450, 1417, 1404], [150, 6, 1928, 1550]], "labels": ["keys", "paper"]}
    assert [box for _, box in L.candidates(found, W, H)] == [(992, 450, 1417, 1404)]


def test_the_hand_holding_the_part_is_not_the_part():
    found = {"bboxes": [[6, 493, 854, 1976], [540, 1107, 873, 1309], [6, 495, 852, 1976]],
             "labels": ["A person", "a pill", "their hand"]}  # fmt: skip
    assert [box for _, box in L.candidates(found, 1800, 2400)] == [(540, 1107, 873, 1309)]


def test_a_box_labelled_with_the_whole_caption_is_judged_by_its_size():
    """Florence-2 понякога дава цялото изречение като име на всяка кутия: последната дума ("surface") не казва нищо,
    кутията с размера на кадъра е повърхността, а другата - куката."""
    caption = "A close up of a metal hook on a wooden surface"
    found = {"bboxes": [[0, 1, 1797, 2305], [539, 594, 1250, 1510]], "labels": [caption, caption]}
    assert [box for _, box in L.candidates(found, 1800, 2400)] == [(539, 594, 1250, 1510)]


def test_only_the_surface_found_gives_no_part():
    found = {"bboxes": [[1, 0, 1717, 1797]], "labels": ["of paper"]}
    assert L.candidates(found, W, H) == []


def test_the_part_name_on_the_paper_box_is_the_paper():
    """Пауърбанк на бял лист (задача 14a3b5): Florence-2 дава на кутията на листа и името на детайла; детайлът е
    малката кутия."""
    found = {"bboxes": [[0, 514, 1781, 1846], [573, 992, 1201, 1472], [0, 514, 1781, 1846]],
             "labels": ["A small speaker", "A small speaker", "paper"]}  # fmt: skip
    assert [box for _, box in L.candidates(found, 1800, 2400)] == [(573, 992, 1201, 1472)]


def test_something_at_the_edge_of_the_photo_is_not_the_part():
    """Мишка, влизаща в кадъра отгоре, докато детайлът и листът имат една и съща кутия: няма детайл, остава IS-Net."""
    found = {"bboxes": [[168, 699, 1646, 1767], [171, 706, 1642, 1765], [834, 1, 1264, 466]],
             "labels": ["A cell phone", "paper", "mouse"]}  # fmt: skip
    assert L.candidates(found, 1800, 2400) == []


def test_the_paper_from_the_first_search_counts_in_the_second():
    """Второто търсене (само подлогът) пак намира листа под името на детайла: той е двойник на листа от първото."""
    first = {"bboxes": [[45, 680, 1662, 1894]], "labels": ["paper"]}
    again = {"bboxes": [[44, 675, 1664, 1894]], "labels": ["A mouse"]}
    assert L.candidates(again, 1800, 2400, L.scene_boxes(first, 1800, 2400)) == []


def test_a_failing_model_does_not_fail_the_reading(monkeypatch):
    """Първото четене след престой зарежда Florence-2 и SAM 2.1 наново (около 4 GB): ако не успее (няма памет) или
    моделът сгреши, снимката се изрязва с IS-Net, вместо цялото четене да се провали."""
    from contextlib import contextmanager

    from PIL import Image

    from app.cad import vision as V

    @contextmanager
    def broken(threads):
        raise MemoryError("not enough memory")
        yield

    monkeypatch.setattr(L, "available", lambda: True)
    monkeypatch.setattr(L, "held", broken)
    assert V.located(Image.new("RGB", (64, 48))) is None


def test_after_a_failed_load_the_models_wait_before_loading_again(monkeypatch):
    """Неуспешното зареждане не се повтаря за всяка снимка: следващите LOAD_PAUSE секунди без моделите (IS-Net)."""
    import sys

    tries = []

    class Fails:
        @staticmethod
        def from_pretrained(*a, **k):
            tries.append(1)
            raise MemoryError

    fake = type(sys)("transformers")
    fake.AutoProcessor = fake.Florence2ForConditionalGeneration = fake.Sam2Model = fake.Sam2Processor = Fails
    monkeypatch.setitem(sys.modules, "transformers", fake)
    monkeypatch.setattr(L, "available", lambda: True)
    monkeypatch.setattr(L, "_models", None)
    monkeypatch.setattr(L, "_load_failed", None)
    try:
        L.models(1)
    except MemoryError:
        pass
    assert tries == [1]
    assert L.models(1) is None and tries == [1]  # в паузата: без нов опит
    monkeypatch.setattr(L, "_load_failed", L._load_failed - L.LOAD_PAUSE - 1)
    try:
        L.models(1)
    except MemoryError:
        pass
    assert tries == [1, 1]  # след паузата: отново
