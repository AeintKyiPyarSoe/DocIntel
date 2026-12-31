"""Web API and page. Results are kept in memory only, for the last few documents. Corrections are saved to disk."""
from __future__ import annotations
import logging
import threading
import uuid
from collections import OrderedDict
from dataclasses import replace
from pathlib import Path
from urllib.parse import quote, urlsplit

import cv2
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, Field

from . import corrections
from .config import LANGUAGES, ROOT, Settings
from .export import to_csv_zip, to_json
from .pipeline import Document, DocumentError, process

MAX_BYTES = 25 * 1024 * 1024
KEEP, KEEP_PAGES = 10, 40                 # a page takes about 15 MB of memory
LOCAL = {"127.0.0.1", "localhost", "::1"}
WEB = Path(__file__).with_name("web")
SAMPLES = ROOT / "samples"
log = logging.getLogger("docintel")

app = FastAPI(title="Document Intelligence", docs_url=None, redoc_url=None, openapi_url=None)       # its help pages load scripts from the internet
local_only = True                         # `serve --host` with another address turns this off
_docs: OrderedDict[str, Document] = OrderedDict()
_lock = threading.Lock()
_editing = threading.Lock()


@app.middleware("http")
async def own_page_only(request: Request, call_next):
    """Other websites open in the same browser can send requests to this computer. Answer only DocIntel's own page."""
    host, origin = request.headers.get("host", ""), request.headers.get("origin")
    if (local_only and urlsplit(f"//{host}").hostname not in LOCAL) or (origin and urlsplit(origin).netloc != host):
        return JSONResponse({"detail": "This address is not allowed."}, 403)
    return await call_next(request)


class Correction(BaseModel):
    text: str = Field(max_length=corrections.MAX_TEXT)


def _get(doc_id: str) -> Document:
    with _lock:
        if doc_id not in _docs:
            raise HTTPException(404, "This result is no longer available. Read the document again.")
        return _docs[doc_id]


@app.get("/")
def index():
    return FileResponse(WEB / "index.html")


@app.get("/api/samples")
def samples():
    return sorted(p.name for p in SAMPLES.glob("*_photo.jpg"))


@app.get("/api/samples/{name}")
def sample(name: str):
    if name not in samples():
        raise HTTPException(404, "No such sample.")
    return FileResponse(SAMPLES / name)


@app.post("/api/documents")
def read_document(file: UploadFile = File(...), language: str = Form("auto"), fast: bool = Form(False), handwriting: bool = Form(False)):
    if language != "auto" and language not in LANGUAGES:
        raise HTTPException(422, "Unknown language.")
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "This file is larger than 25 MB.")
    cfg = replace(Settings(), language=language, fast_layout=fast, use_layoutlm=not fast, handwriting=handwriting)
    try:
        doc = process(data, Path(file.filename or "document").name, cfg)
        corrections.restore(doc)
    except DocumentError as e:
        raise HTTPException(422, str(e)) from e
    except Exception as e:
        log.exception("Reading failed")
        raise HTTPException(500, "Something went wrong while reading this document. The server log has the details.") from e
    doc_id = uuid.uuid4().hex
    with _lock:
        _docs[doc_id] = doc
        while len(_docs) > KEEP or (len(_docs) > 1 and sum(len(d.pages) for d in _docs.values()) > KEEP_PAGES):
            _docs.popitem(last=False)
    return JSONResponse({"id": doc_id, **doc.to_dict()})


@app.get("/api/documents/{doc_id}/pages/{number}.jpg")
def page_image(doc_id: str, number: int):
    doc = _get(doc_id)
    if not 1 <= number <= len(doc.pages):
        raise HTTPException(404, "No such page.")
    return Response(cv2.imencode(".jpg", doc.pages[number - 1].image, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes(), media_type="image/jpeg")


def _line(doc_id: str, number: int, index: int):
    doc = _get(doc_id)
    if not 1 <= number <= len(doc.pages) or not 0 <= index < len(doc.pages[number - 1].lines):
        raise HTTPException(404, "No such line.")
    page = doc.pages[number - 1]
    return doc, page, page.lines[index]


def _edit(doc_id: str, number: int, index: int, change):
    doc, page, line = _line(doc_id, number, index)
    with _editing:
        try:
            change(doc, page, line)
        except OSError as e:
            log.exception("A correction could not be saved")
            raise HTTPException(500, "This correction could not be saved. Check that the disk is not full, then try again.") from e
        return JSONResponse({"id": doc_id, **doc.to_dict()})


@app.get("/api/documents/{doc_id}/pages/{number}/lines/{index}.png")
def line_image(doc_id: str, number: int, index: int):
    _, page, line = _line(doc_id, number, index)
    return Response(cv2.imencode(".png", corrections.line_image(page, line))[1].tobytes(), media_type="image/png")


@app.put("/api/documents/{doc_id}/pages/{number}/lines/{index}")
def correct_line(doc_id: str, number: int, index: int, body: Correction):
    return _edit(doc_id, number, index, lambda d, p, l: corrections.correct(d, p, l, body.text))


@app.delete("/api/documents/{doc_id}/pages/{number}/lines/{index}")
def undo_line(doc_id: str, number: int, index: int):
    return _edit(doc_id, number, index, corrections.undo)


@app.get("/api/documents/{doc_id}/export/{fmt}")
def export(doc_id: str, fmt: str):
    doc = _get(doc_id)
    if fmt not in ("json", "csv"):
        raise HTTPException(404, "Choose json or csv.")
    body, ext, mime = (to_json(doc), "json", "application/json") if fmt == "json" else (to_csv_zip(doc), "zip", "application/zip")
    name = quote(f"{Path(doc.name).stem or 'document'}.{ext}")
    return Response(body, media_type=mime, headers={"Content-Disposition": f"attachment; filename*=UTF-8''{name}"})
