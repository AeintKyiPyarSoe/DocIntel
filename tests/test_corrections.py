import csv
import io
import json

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from docintel import api, corrections, export, pipeline
from docintel.fields import Field
from docintel.types import Cell, Line, Region, Table


@pytest.fixture(autouse=True)
def folder(tmp_path, monkeypatch):
    monkeypatch.setattr(corrections, "CORRECTIONS", tmp_path / "c")
    return tmp_path / "c"


def make(name="bill.png"):
    label, value = Line("Total", .9, "en", "x", (10, 10, 60, 30)), Line("5O.00", .5, "en", "x", (100, 10, 160, 30))
    hand, cell = Line("မြိန်းသား", .8, "my", "Surya Burmese", (10, 50, 190, 70)), Line("Pem", .7, "en", "x", (12, 112, 60, 128))
    table = Table((10, 110, 190, 130), 1, 2, [Cell(0, 0, 1, 1, (10, 110, 100, 130), "Pem"), Cell(0, 1, 1, 1, (100, 110, 190, 130), "2")], "ruled lines")
    lines = [label, value, hand, cell]
    regions = [Region("text", (10, 10, 160, 30), .9, [label, value]), Region("text", (10, 50, 190, 70), .9, [hand])]
    img = np.full((200, 200, 3), 255, np.uint8)
    p = pipeline.Page(1, img, "en", [], regions, [table], lines, pipeline.page_text(regions, [table]), cv2.imencode(".jpg", img)[1].tobytes(), "abc")
    return pipeline.Document(name, [p], pipeline.collect_fields([p]), {"total": 1.0})


def test_a_correction_reaches_text_fields_tables_and_exports(folder):
    doc = make()
    p = doc.pages[0]
    corrections.correct(doc, p, p.lines[1], "50.00")
    corrections.correct(doc, p, p.lines[2], " မြန်မာ\nရက်စွဲ ")
    corrections.correct(doc, p, p.lines[3], "Pen")
    assert doc.fields["total"].value == 50.0 and doc.fields["total"].page == 1
    assert "မြန်မာ ရက်စွဲ" in p.text and "မြိန်းသား" not in p.text
    assert p.tables[0].grid() == [["Pen", "2"]]
    out = json.loads(export.to_json(doc))["pages"][0]["lines"][1]
    assert out["text"] == "50.00" and out["corrected"] and out["read_as"] == "5O.00" and out["confidence"] == 1
    rows = list(csv.reader(io.StringIO(export.csv_files(doc)["lines.csv"].decode("utf-8-sig"))))
    assert rows[2][-2:] == ["yes", "5O.00"] and rows[1][-2:] == ["", ""]


def test_each_correction_is_saved_with_its_picture(folder):
    doc = make()
    p = doc.pages[0]
    corrections.correct(doc, p, p.lines[2], "မြန်မာ")
    corrections.correct(doc, p, p.lines[2], "မြန်မာရက်စွဲ")
    saved = list(folder.glob("*.json"))
    assert len(saved) == 1 and saved[0].with_suffix(".png").exists() and not list(folder.glob("*.part"))
    data = json.loads(saved[0].read_text(encoding="utf-8"))
    assert (data["text"], data["read_as"]) == ("မြန်မာရက်စွဲ", "မြိန်းသား")


def test_reading_the_same_file_again_puts_corrections_back(folder):
    doc = make()
    p = doc.pages[0]
    corrections.correct(doc, p, p.lines[1], "50.00")
    corrections.correct(doc, p, p.lines[2], "")
    again = make()
    assert corrections.restore(again) == 2
    assert again.fields["total"].value == 50.0 and again.pages[0].lines[2].text == ""
    other = make()
    other.pages[0].key = "another picture"
    assert corrections.restore(other) == 0


def test_removed_lines_leave_the_exports_and_can_come_back(folder):
    doc = make()
    p = doc.pages[0]
    corrections.correct(doc, p, p.lines[2], "x")
    corrections.correct(doc, p, p.lines[2], "")
    assert not list(folder.glob("*.png"))
    assert len(json.loads(export.to_json(doc))["pages"][0]["lines"]) == 3 and "မြိန်းသား" not in p.text
    corrections.undo(doc, p, p.lines[2])
    assert p.lines[2].text == "မြိန်းသား" and p.lines[2].confidence == .8 and "မြိန်းသား" in p.text
    assert not list(folder.iterdir())


def test_confirming_a_reading_counts_as_checked(folder):
    doc = make()
    p = doc.pages[0]
    corrections.correct(doc, p, p.lines[2], p.lines[2].text)
    assert p.lines[2].before and p.lines[2].confidence == 1 and list(folder.glob("*.png"))


def test_fields_found_by_layoutlm_are_kept_or_updated():
    doc = make()
    p = doc.pages[0]
    p.lines.append(Line("Acne Ltd", .9, "en", "x", (10, 150, 90, 170)))
    doc.fields["seller"] = Field("seller", "Acne Ltd", "Acne Ltd", .6, "LayoutLM", (10, 150, 90, 170), 1)
    corrections.correct(doc, p, p.lines[1], "50.00")
    assert doc.fields["seller"].value == "Acne Ltd"
    corrections.correct(doc, p, p.lines[4], "Acme Ltd")
    assert doc.fields["seller"].value == "Acme Ltd"
    corrections.correct(doc, p, p.lines[4], "")
    assert "seller" not in doc.fields


def test_damaged_file_is_ignored(folder):
    doc = make()
    p = doc.pages[0]
    corrections.correct(doc, p, p.lines[1], "50.00")
    next(folder.glob("*.json")).write_text("{", encoding="utf-8")
    assert corrections.restore(make()) == 0


def test_api(folder, monkeypatch):
    monkeypatch.setattr(api, "process", lambda data, name, cfg: make(name))
    c = TestClient(api.app, base_url="http://127.0.0.1:8765", raise_server_exceptions=False)
    i = c.post("/api/documents", files={"file": ("a.png", b"x")}).json()["id"]
    url = f"/api/documents/{i}/pages/1/lines/1"
    assert c.get(url + ".png").headers["content-type"] == "image/png"
    assert c.put(url, json={"text": "50.00"}).json()["fields"]["total"]["value"] == 50
    assert json.loads(c.get(f"/api/documents/{i}/export/json").content)["pages"][0]["lines"][1]["text"] == "50.00"
    again = c.post("/api/documents", files={"file": ("a.png", b"x")}).json()
    assert again["pages"][0]["lines"][1]["corrected"]
    assert "corrected" not in c.delete(url).json()["pages"][0]["lines"][1]
    for bad in ("/pages/1/lines/99", "/pages/1/lines/-1", "/pages/0/lines/0", "/pages/2/lines/0"):
        assert c.put(f"/api/documents/{i}{bad}", json={"text": "x"}).status_code == 404
    assert c.put(url, json={"text": "x" * 3000}).status_code == 422
    monkeypatch.setattr(corrections, "_write", lambda *a: (_ for _ in ()).throw(OSError("full")))
    r = c.put(url, json={"text": "9"})
    assert r.status_code == 500 and "could not be saved" in r.json()["detail"]
    assert api._docs[i].pages[0].lines[1].text == "5O.00"
