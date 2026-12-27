import csv
import io
import json
import zipfile

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from docintel import api, engines, export, pipeline
from docintel.config import Settings
from docintel.fields import Field
from docintel.recognize import _TO_JA, read_lines, script_of, tidy
from docintel.types import Cell, Line, Region, Table


def make_doc(name="bill.png"):
    line = Line("ยอดรวม 5", .95, "th", "x", (1, 1, 50, 20))
    t = Table((0, 0, 99, 99), 1, 2, [Cell(0, 0, 1, 1, (0, 0, 9, 9), "=HYPERLINK(1)"), Cell(0, 1, 1, 1, (9, 0, 20, 9), "-5.00")], "ruled lines")
    p = pipeline.Page(1, np.full((100, 100, 3), 255, np.uint8), "th", [], [Region("text", (0, 0, 9, 9), .9, [line])], [t], [line], "ยอดรวม 5")
    return pipeline.Document(name, [p], {"total": Field("total", 5.0, "5", .9, "labels", (1, 1, 50, 20))}, {"total": 1.0})


# ---- choosing a reader per line ----
def fake(readings):
    def rec(role, crops):
        return [readings[role][int(c[0, 0, 0])] for c in crops]
    return rec


def run(monkeypatch, readings, n, **kw):
    monkeypatch.setattr(engines, "recognize", fake(readings))
    monkeypatch.setattr("docintel.recognize.crop_line", lambda img, b, c=None: np.full((4, 4, 3), int(b[0]), np.uint8))
    return read_lines(np.zeros((9, 9, 3), np.uint8), [(i, 0, i + 1, 1) for i in range(n)], [None] * n, Settings(**kw))


def test_each_line_gets_its_own_reader(monkeypatch):
    lines, _ = run(monkeypatch, {
        "main": [("Hello there", .99), ("fuuasn", .5), ("受付です", .98), ("JOJG", .6)],
        "th": [("Hello", .9), ("กรุณา", .97), ("xx", .2), ("JO", .3)],
        "my": [("Hello", .9), ("ab", .2), ("xx", .2), ("၂၀၂၆", .98)]}, 4)
    assert [l.text for l in lines] == ["Hello there", "กรุณา", "受付です", "၂၀၂၆"]
    assert [l.language for l in lines] == ["en", "th", "ja", "my"]


def test_burmese_digits_win_over_latin_lookalikes(monkeypatch):
    lines, page = run(monkeypatch, {"main": [("xq", .4), ("000", .95)], "th": [("a", .1), ("000", .93)],
                                    "my": [("စာအုပ်များကို", .98), ("၈၀၀", .84)]}, 2)
    assert page == "my" and lines[1].text == "၈၀၀"


def test_burmese_numbers_are_flagged_when_models_disagree(monkeypatch):
    from docintel.burmese import BurmeseRecognizer
    r = BurmeseRecognizer.__new__(BurmeseRecognizer)
    r.height, r.max_width = 80, 2048
    r.session = type("S", (), {"run": lambda self, o, x: [np.zeros((len(x["image"]), 600, 3), np.float32)]})()
    r._decode = lambda logits: ("၁၅-၂၀၆", 1.0)
    r.checker = type("C", (), {"digits": lambda self, c: "၁၅၂၀၂၆"})()
    assert r.read([np.zeros((40, 90, 3), np.uint8)]) == [("၁၅-၂၀၆", 0.6)]
    r.checker = type("C", (), {"digits": lambda self, c: "၁၅၂၀၆"})()
    assert r.read([np.zeros((40, 90, 3), np.uint8)]) == [("၁၅-၂၀၆", 1.0)]


def test_handwriting_reader_cannot_invent_text(monkeypatch):
    class Reader:
        def read(self, crops): return [("a completely different sentence", .99), ("Dear Sir", .97)]
    monkeypatch.setattr(engines, "trocr", lambda lang: Reader() if lang == "en" else None)
    lines, _ = run(monkeypatch, {"main": [("Meeting at noon", .95), ("Dcar Sir", .93)]}, 2, language="en", handwriting=True)
    assert [l.text for l in lines] == ["Meeting at noon", "Dear Sir"]


def test_text_repairs():
    assert tidy("จํานวน", "th") == "จำนวน"
    assert tidy("၁ဝ,ဝဝဝ", "my") == "၁၀,၀၀၀"
    assert tidy("ဝယ်သူ", "my") == "ဝယ်သူ"                        # the letter wa inside a word is left alone
    assert "消费税".translate(_TO_JA) == "消費税"
    assert script_of("12.50") is None and script_of("値段 USD") == "ja"


# ---- output files ----
def test_csv_is_safe_and_opens_in_excel():
    files = export.csv_files(make_doc())
    assert files["fields.csv"].startswith(b"\xef\xbb\xbf")
    assert next(csv.reader(io.StringIO(files["page1_table1.csv"].decode("utf-8-sig")))) == ["'=HYPERLINK(1)", "-5.00"]


def test_save_cannot_leave_the_folder(tmp_path):
    for p in export.save(make_doc("..\\..\\evil:name.png"), tmp_path):
        assert p.parent == tmp_path and p.exists()


def test_json_keeps_scripts_readable():
    assert "ยอดรวม" in export.to_json(make_doc()).decode()


# ---- files that cannot be read ----
@pytest.mark.parametrize("data,name", [(b"", "a.png"), (b"not an image", "a.jpg"), (b"%PDF-1.4 broken", "a.pdf"), (b"hello", "a.pdf")])
def test_bad_files(data, name):
    with pytest.raises(pipeline.DocumentError):
        pipeline.load_pages(data, name, Settings())


def test_reading_order_two_columns():
    order = pipeline._reading_order([(0, 0, 90, 10), (50, 20, 90, 60), (0, 20, 40, 45), (0, 50, 40, 80), (50, 58, 90, 80)], box=lambda b: b)
    assert order == [(0, 0, 90, 10), (0, 20, 40, 45), (0, 50, 40, 80), (50, 20, 90, 60), (50, 58, 90, 80)]


# ---- web API ----
@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(api, "process", lambda data, name, cfg: pipeline.load_pages(data, name, cfg) and make_doc(name))
    return TestClient(api.app, raise_server_exceptions=False)


PNG = cv2.imencode(".png", np.full((50, 50, 3), 255, np.uint8))[1].tobytes()


def test_api_round_trip(client):
    assert "Document reader" in client.get("/").text
    r = client.post("/api/documents", files={"file": ("บิล.png", PNG)})
    assert r.status_code == 200 and r.json()["fields"]["total"]["value"] == 5.0
    i = r.json()["id"]
    assert client.get(f"/api/documents/{i}/pages/1.jpg").headers["content-type"] == "image/jpeg"
    assert client.get(f"/api/documents/{i}/pages/2.jpg").status_code == 404
    assert json.loads(client.get(f"/api/documents/{i}/export/json").content)["file"] == "บิล.png"
    assert "fields.csv" in zipfile.ZipFile(io.BytesIO(client.get(f"/api/documents/{i}/export/csv").content)).namelist()


def test_api_errors(client, monkeypatch):
    assert client.post("/api/documents", files={"file": ("a.png", b"junk")}).status_code == 422
    assert client.post("/api/documents", files={"file": ("a.png", PNG)}, data={"language": "xx"}).status_code == 422
    assert client.get("/api/documents/none/export/json").status_code == 404
    assert client.get("/api/samples/..%2F..%2FREADME.md").status_code == 404
    monkeypatch.setattr(api, "MAX_BYTES", 10)
    assert client.post("/api/documents", files={"file": ("a.png", PNG)}).status_code == 413


def test_unexpected_failure_hides_details(client, monkeypatch):
    def boom(*a): raise RuntimeError("C:\\secret\\path")
    monkeypatch.setattr(api, "process", boom)
    r = client.post("/api/documents", files={"file": ("a.png", PNG)})
    assert r.status_code == 500 and "secret" not in r.text
