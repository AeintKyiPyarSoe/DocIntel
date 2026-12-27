"""Corrections made by the user. Each one is kept with a picture of its line, in a folder on this computer.

They are used in two ways: reading the same file again puts them back, and together they are examples of the
user's own documents that a reader could be trained on."""
from __future__ import annotations
import json
import os
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from . import tables
from .config import CORRECTIONS
from .fields import clean_value
from .pipeline import Document, Page, collect_fields, page_text
from .recognize import script_of
from .types import Line

MAX_TEXT = 2000


def tidy_text(text: str) -> str:
    text = "".join(" " if unicodedata.category(c) == "Cc" else c for c in unicodedata.normalize("NFC", text))
    return re.sub(r"\s+", " ", text).strip()[:MAX_TEXT]


def line_image(page: Page, line: Line) -> np.ndarray:
    """The line as it looks on the photo, before the cleaning that is meant for the readers."""
    img = cv2.imdecode(np.frombuffer(page.photo, np.uint8), cv2.IMREAD_COLOR) if page.photo else page.image
    x0, y0, x1, y1 = line.box
    pad = 0.12 * (y1 - y0)
    part = img[max(0, int(y0 - pad)):int(y1 + pad) + 1, max(0, int(x0 - 8)):int(x1 + 8) + 1]
    return part if part.size else np.full((8, 8, 3), 255, np.uint8)


def _file(page: Page, line: Line) -> Path:
    return CORRECTIONS / f"{page.key}_{'_'.join(str(round(v)) for v in line.box)}.json"


def _write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    part.write_bytes(data)
    os.replace(part, path)


def _store(doc: Document, page: Page, line: Line, text: str) -> None:
    f, picture = _file(page, line), _file(page, line).with_suffix(".png")
    if text:
        _write(picture, cv2.imencode(".png", line_image(page, line))[1].tobytes())
    else:                                                   # a removed line teaches a reader nothing
        picture.unlink(missing_ok=True)
    read_as = line.before[0] if line.before else line.text
    _write(f, json.dumps({"text": text, "read_as": read_as, "language": script_of(text) or line.language, "engine": line.engine,
                          "file": doc.name, "page": page.number, "box": [round(v) for v in line.box],
                          "saved": datetime.now(timezone.utc).isoformat(timespec="seconds")}, ensure_ascii=False, indent=1).encode("utf-8"))


def _apply(line: Line, text: str | None) -> None:
    if text is None:
        if line.before:
            line.text, line.confidence, line.language = line.before
            line.before = None
        return
    line.before = line.before or (line.text, line.confidence, line.language)
    line.text, line.confidence, line.language = text, 1.0, script_of(text) or line.language


def _refresh(doc: Document, changed: list[tuple[Page, Line, str]]) -> None:
    """Bring tables, page text and fields up to date. `changed` holds the text that each line had before."""
    for p in {id(p): p for p, _, _ in changed}.values():
        for t in p.tables:
            tables.refresh(t, [l for q, l, _ in changed if q is p], p.lines)
        p.text = page_text(p.regions, p.tables)
    new = collect_fields(doc.pages)
    for k, old in doc.fields.items():                       # LayoutLM is not run again, so carry over what it found
        if "LayoutLM" not in old.source:
            continue
        if k in new:
            if new[k].value == old.value:
                new[k].source, new[k].confidence = old.source, max(old.confidence, new[k].confidence)
            continue
        hit = next(((l, was) for p, l, was in changed if p.number == old.page and l.box == old.box), None)
        if hit and old.text not in hit[0].text:
            value = clean_value(k, hit[0].text) if old.text == hit[1] else None
            if value is None:
                continue
            old.value, old.text, old.confidence = value, hit[0].text, max(old.confidence, 0.9)
        new[k] = old
    doc.fields = new


def correct(doc: Document, page: Page, line: Line, text: str) -> None:
    """Set the right text for a line. The same text confirms the reading, and empty text removes the line."""
    text, was = tidy_text(text), line.text
    _store(doc, page, line, text)                           # first, so that a full disk does not look like a saved correction
    _apply(line, text)
    _refresh(doc, [(page, line, was)])


def undo(doc: Document, page: Page, line: Line) -> None:
    was, f = line.text, _file(page, line)
    f.unlink(missing_ok=True)
    f.with_suffix(".png").unlink(missing_ok=True)
    _apply(line, None)
    _refresh(doc, [(page, line, was)])


def restore(doc: Document) -> int:
    """Put back the corrections that were made when this file was read before. Returns how many."""
    changed = []
    for page in doc.pages:
        for line in page.lines:
            f = _file(page, line)
            if not page.key or line.before or not f.exists():
                continue
            try:
                text = json.loads(f.read_text(encoding="utf-8"))["text"]
                if not isinstance(text, str):
                    continue
            except (OSError, ValueError, KeyError, TypeError):
                continue
            changed.append((page, line, line.text))
            _apply(line, tidy_text(text))
    if changed:
        _refresh(doc, changed)
    return len(changed)
