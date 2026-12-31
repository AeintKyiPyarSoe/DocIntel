import subprocess
import sys

import numpy as np
import pytest

from docintel import engines, pipeline, surya
from docintel.types import Cell, Line, Table

PAGE = np.full((400, 600, 3), 230, np.uint8)


def line(text, y, conf=.6, x0=20, x1=560, h=30, lang="my"):
    return Line(text, conf, lang, "PG-OCR Burmese", (x0, y, x1, y + h))


def block(text, y0=0.0, y1=1.0):
    return surya.Block(text, [-0.05] * len(text), (0, y0, 1, y1))


class Reader:
    def __init__(self, *answers):
        self.answers, self.seen, self.closed = list(answers), [], False

    def read(self, img, max_tokens=0):
        self.seen.append(img)
        return self.answers.pop(0)

    def close(self):
        self.closed = True


def test_endless_repeats_are_found():
    assert surya.find_loop("၁၃၂၃-ခု ဂ-ရက်= " + "ဒါ " * 40) is not None
    assert surya.find_loop("စာ" + '<div data-bbox="65 960 105 995">ဘိက္ခိတ္တိ</div>\n' * 5) is not None


def test_normal_text_is_not_a_repeat():
    assert surya.find_loop("မြန်မာရက်စွဲ အတိုကောက်ရေးနည်း၊ သက္ကရာဇ်ကိုလ-တွက်စစ်ခါ") is None
    assert surya.find_loop("စုစုပေါင်း ၁၀၀၀၀၀၀") is None


def test_only_finished_blocks_are_used():
    raw = '<div data-label="Text" data-bbox="0 0 500 100">က &amp; <b>ခ</b></div><div data-label="Text" data-bbox="0 100 500 200">ဂ'
    got = surya.parse(raw, [0.0] * len(raw))
    assert [" ".join(b.text.split()) for b in got] == ["က & ခ"] and got[0].box == (0, 0, .5, .1)
    assert len(got[0].text) == len(got[0].probs)


def test_page_text_is_divided_over_its_lines():
    want = ["မြန်မာရက်စွဲ အတိုကောက်", "သက္ကရာဇ်ကိုလ တွက်စစ်ခါ", "လဆန်းရက်သာ ရှေ့ထိပ်ထား"]
    hints = ["မြိန်းသရက်စု အတိုကောက်", "သတ္ခရာဇ်ကိုလ တွက်စ်ခါာ", "လဆနင်ရွက်သာ ရှေထိမ်ထား"]
    got = surya.divide([block(" ".join(want))], hints, [500, 500, 500])
    assert [t for t, _ in got] == want
    assert all(0.9 < c < 1 for _, c in got)


def test_no_text_is_lost_when_lines_do_not_fit():
    text = "က ခ ဂ ဃ င စ ဆ ဇ ဈ ည"
    got = surya.divide([block(text)], ["x"] * 4, [900, 1, 1, 1])
    assert "".join(t for t, _ in got).replace(" ", "") == text.replace(" ", "")
    assert surya.divide([], ["x"], [5]) == [("", 0.0)]


def test_lines_after_a_failure_get_a_second_try_and_are_never_certain():
    ls = [line("မြိန်းသရက်စု", 10), line("သတ္ခရာဇ်", 300)]
    r = Reader(([block("မြန်မာရက်စွဲ", 0, .3)], False), ([block("သက္ကရာဇ်")], True))
    out = surya.reread(r, PAGE, ls, [])
    assert [l.text for l in out] == ["မြန်မာရက်စွဲ", "သက္ကရာဇ်"]
    assert all(l.confidence <= surya.TRUST and l.engine == surya.NAME for l in out)


def test_unreadable_lines_keep_the_first_reading():
    ls = [line("မြိန်းသရက်စု", 10), line("သတ္ခရာဇ်", 300)]
    out = surya.reread(Reader(([], False), ([block("ဘိ")], False)), PAGE, ls, [])
    assert [l.text for l in out] == ["မြိန်းသရက်စု", "သတ္ခရာဇ်"]


def test_table_cells_and_sideways_notes_are_left_alone():
    img = PAGE.copy()
    img[200:300, 100:300] = 0
    table = Table((100, 200, 300, 300), 1, 1, [Cell(0, 0, 1, 1, (100, 200, 300, 300))], "ruled lines")
    ls = [line("မြိန်းသရက်စု", 10), line("၈၀၀", 220, x0=120, x1=280), line("ဘေးစာ", 100, x0=0, x1=20, h=250)]
    r = Reader(([block("မြန်မာရက်စွဲ")], True))
    out = surya.reread(r, img, ls, [table])
    assert [l.text for l in out] == ["မြန်မာရက်စွဲ", "၈၀၀", "ဘေးစာ"]
    assert img[250, 200].max() == 0 and r.seen[0].min() == 0 or r.seen[0].shape != img.shape


@pytest.mark.parametrize("conf,expected", [(.62, True), (.95, False)])
def test_handwriting_is_noticed_by_low_confidence(conf, expected):
    assert pipeline.looks_handwritten([line("မြန်မာရက်စွဲ အတိုကောက်ရေးနည်း", 10, conf)]) is expected


def test_one_unsure_word_is_not_a_handwritten_page():
    assert not pipeline.looks_handwritten([line("မြန်မာစာ", 10, .3)]) and not pipeline.looks_handwritten([])


def test_reader_is_closed_and_a_crash_keeps_the_first_reading(monkeypatch):
    r = Reader()
    r.read = lambda *a, **k: (_ for _ in ()).throw(OSError("gone"))
    monkeypatch.setattr(engines, "burmese_handwriting", lambda: r)
    ls = [line("မြိန်းသရက်စု", 10)]
    with pipeline._Handwriting() as w:
        assert w.read(PAGE, ls, []) == ls
    assert r.closed


def test_works_without_the_handwriting_model(monkeypatch):
    monkeypatch.setattr(engines, "burmese_handwriting", lambda: None)
    ls = [line("မြိန်းသရက်စု", 10)]
    with pipeline._Handwriting() as w:
        assert w.read(PAGE, ls, []) == ls


@pytest.mark.skipif(sys.platform != "win32", reason="uses a Windows job")
def test_the_helper_stops_when_docintel_is_killed():
    code = ("import subprocess, sys, time; from docintel.surya import _end_together;"
            "p = subprocess.Popen([sys.executable, '-c', 'import time; print(1, flush=True); time.sleep(60)'], stdout=sys.stdout);"
            "job = _end_together(p); time.sleep(60)")
    app = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE)
    assert app.stdout.readline().strip() == b"1"
    app.kill()
    assert app.communicate(timeout=20)[0] == b""        # ends only when the helper, which holds the other end, is gone
