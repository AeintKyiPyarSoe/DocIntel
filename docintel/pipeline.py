"""The whole flow: clean -> regions and tables -> text -> fields."""
from __future__ import annotations
import hashlib
import io
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import engines, preprocess, tables
from .config import Settings
from .fields import Field, extract_fields
from .recognize import read_lines
from .surya import reread
from .types import Box, Line, Region, Table, inside, inter, rows_of

log = logging.getLogger("docintel")
HANDWRITTEN = 0.8      # printed Burmese is read with a confidence of 0.95 or more, handwriting with about 0.6
MAX_PIXELS = 120_000_000                # a small file can hold a huge picture that would fill the memory


class DocumentError(ValueError):
    """The file cannot be read as a document. The message is safe to show to the user."""


@dataclass
class Page:
    number: int
    image: np.ndarray
    language: str
    steps: list[dict]
    regions: list[Region]
    tables: list[Table]
    lines: list[Line]
    text: str
    photo: bytes | None = None          # JPEG of the page straightened but not cleaned
    key: str = ""                       # the same for every reading of the same picture

    def to_dict(self) -> dict:
        h, w = self.image.shape[:2]
        return {"page": self.number, "width": w, "height": h, "language": self.language, "preprocessing": self.steps, "text": self.text,
                "regions": [r.to_dict() for r in self.regions], "tables": [t.to_dict() for t in self.tables], "lines": [l.to_dict() for l in self.lines]}


@dataclass
class Document:
    name: str
    pages: list[Page]
    fields: dict[str, Field]
    seconds: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"file": self.name, "fields": {k: f.to_dict() for k, f in self.fields.items()}, "pages": [p.to_dict() for p in self.pages],
                "seconds": {k: round(v, 2) for k, v in self.seconds.items()}}


def _on_white(img: np.ndarray) -> np.ndarray:
    """See-through parts of a picture are paper. Without this they turn black and hide black text."""
    a = img[..., 3:].astype(np.float32) / np.iinfo(img.dtype).max
    return (img[..., :3].astype(np.float32) * (255 / np.iinfo(img.dtype).max) * a + 255 * (1 - a)).round().astype(np.uint8)


def _load_images(data: bytes, cfg: Settings) -> list[np.ndarray]:
    from PIL import Image, UnidentifiedImageError
    try:
        with Image.open(io.BytesIO(data)) as head:              # reads the size only
            pixels, count = head.width * head.height, getattr(head, "n_frames", 1) if head.format == "TIFF" else 1
    except Image.DecompressionBombError:
        pixels, count = MAX_PIXELS + 1, 1
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError):
        return []
    if pixels > MAX_PIXELS:
        raise DocumentError(f"This picture is too large. The limit is {MAX_PIXELS // 1_000_000} megapixels.")
    if count > cfg.max_pages:
        raise DocumentError(f"This file has {count} pages. The limit is {cfg.max_pages}.")
    buf = np.frombuffer(data, np.uint8)
    try:
        if count > 1:
            return list(cv2.imdecodemulti(buf, cv2.IMREAD_COLOR)[1])
        raw = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
        if raw is not None and raw.ndim == 3 and raw.shape[2] == 4 and raw.dtype in (np.uint8, np.uint16) and raw[..., 3].min() < np.iinfo(raw.dtype).max:
            return [_on_white(raw)]
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)               # also turns photos the way the camera was held
    except cv2.error as e:
        raise DocumentError("This image is damaged and could not be opened.") from e
    return [] if img is None else [img]


def load_pages(data: bytes, name: str, cfg: Settings) -> list[np.ndarray]:
    if data[:5] == b"%PDF-" or name.lower().endswith(".pdf"):
        import pypdfium2 as pdfium
        try:
            pdf = pdfium.PdfDocument(data)
        except pdfium.PdfiumError as e:
            raise DocumentError("This PDF could not be opened. It may be damaged or password protected.") from e
        try:
            if len(pdf) > cfg.max_pages:
                raise DocumentError(f"This PDF has {len(pdf)} pages. The limit is {cfg.max_pages}.")
            out = []
            for p in pdf:
                scale = min(cfg.pdf_dpi / 72, 4000 / max(p.get_size()))
                out.append(cv2.cvtColor(np.asarray(p.render(scale=scale).to_pil().convert("RGB")), cv2.COLOR_RGB2BGR))
            return out
        finally:
            pdf.close()
    images = _load_images(data, cfg)
    if not images:
        raise DocumentError("This file is not a readable image or PDF.")
    if min(min(i.shape[:2]) for i in images) < 32:
        raise DocumentError("This image is too small to read.")
    return images


def _split_at_cells(boxes: list[Box], found: list[Table], img: np.ndarray) -> tuple[list[Box], list[Box | None]]:
    """Keep text inside its own cell: cut boxes that cross a drawn border and add cells the detector missed."""
    out: list[tuple[Box, Box | None]] = []
    covered: set[tuple[int, int]] = set()
    for b in boxes:
        hits = [(ti, ci, c) for ti, t in enumerate(found) if inter(b, t.box) for ci, c in enumerate(t.cells)
                if (min(b[2], c.box[2]) - max(b[0], c.box[0])) > min(12, 0.3 * (b[2] - b[0])) and
                (min(b[3], c.box[3]) - max(b[1], c.box[1])) > 0.5 * (b[3] - b[1])]
        if not hits:
            out.append((b, None))
        for ti, ci, c in hits:
            m = (c.box[0] + 4, c.box[1] + 4, c.box[2] - 4, c.box[3] - 4)
            part = (max(b[0], m[0]), max(b[1], m[1]), min(b[2], m[2]), min(b[3], m[3]))
            if len(hits) > 1:
                ink = tables.ink_box(img, (part[0] - 5, c.box[1], part[2] + 5, c.box[3]))
                if ink is None:
                    continue
                part = ink
            covered.add((ti, ci))
            out.append((part, m))
    for ti, t in enumerate(found):
        for ci, c in enumerate(t.cells):
            if (ti, ci) not in covered and (ink := tables.ink_box(img, c.box)):
                out.append((ink, (c.box[0] + 4, c.box[1] + 4, c.box[2] - 4, c.box[3] - 4)))
    return [o[0] for o in out], [o[1] for o in out]


def _reading_order(items: list, box=lambda i: i.box) -> list:
    """Recursive XY cut: split into bands top to bottom, and into columns where a band has no horizontal gap."""
    if len(items) < 2:
        return list(items)
    for axis in (1, 0):
        s = sorted(items, key=lambda i: box(i)[axis])
        end, groups = box(s[0])[axis + 2], [[s[0]]]
        for it in s[1:]:
            b = box(it)
            slack = 0.25 * (b[axis + 2] - b[axis]) if axis == 1 else 0       # descenders may overlap the next line a little
            if b[axis] >= end - min(slack, 8):
                groups.append([it])
            else:
                groups[-1].append(it)
            end = max(end, b[axis + 2])
        if len(groups) > 1:
            return [x for g in groups for x in _reading_order(g, box)]
    return sorted(items, key=lambda i: (box(i)[1], box(i)[0]))


def _join(lines: list[Line]) -> str:
    return "\n".join("\t".join(l.text for l in r) for r in rows_of([l for l in lines if l.text]))


def page_text(regions: list[Region], found: list[Table]) -> str:
    """Plain text in reading order. Regions that share a row (a label and its value) stay on one line."""
    text, prev = [], None
    for o in _reading_order([*regions, *found]):
        s = "\n".join("\t".join(x.replace("\n", " ") for x in row) for row in o.grid()) if isinstance(o, Table) else _join(o.lines)
        if not s:
            continue
        same = prev is not None and min(prev[3], o.box[3]) - max(prev[1], o.box[1]) > 0.5 * min(prev[3] - prev[1], o.box[3] - o.box[1])
        text.append(("\t" if same else "\n" if text else "") + s)
        prev = o.box
    return "".join(text)


def looks_handwritten(lines: list[Line]) -> bool:
    """The printed-text reader is clearly unsure about most of the Burmese on the page."""
    size = [len(l.text) for l in lines if l.language == "my" and len(l.text) > 5]
    conf = [l.confidence for l in lines if l.language == "my" and len(l.text) > 5]
    return sum(size) >= 20 and float(np.average(conf, weights=size)) < HANDWRITTEN


class _Handwriting:
    """Starts the Burmese handwriting reader for the first page that needs it and stops it after the document."""

    def __init__(self):
        self.reader, self.tried = None, False

    def __enter__(self):
        return self

    def __exit__(self, *_):
        if self.reader:
            self.reader.close()

    def read(self, img: np.ndarray, lines: list[Line], found: list[Table]) -> list[Line]:
        try:
            if not self.tried:
                self.tried = True
                self.reader = engines.burmese_handwriting()
            return reread(self.reader, img, lines, found) if self.reader else lines
        except (OSError, RuntimeError, ValueError):           # the page still has its first reading
            log.exception("The Burmese handwriting reader failed")
            return lines


def process_page(img: np.ndarray, number: int, cfg: Settings, clock: dict[str, float], writing: _Handwriting) -> Page:
    def tick(name: str, t: float) -> float:
        now = time.perf_counter()
        clock[name] = clock.get(name, 0) + now - t
        return now

    key = hashlib.sha1(repr(img.shape).encode() + img.tobytes()).hexdigest()[:16]
    t = time.perf_counter()
    c = preprocess.clean(img, perspective=cfg.perspective, denoise=cfg.denoise, deskew=cfg.deskew,
                         orientation=engines.orientation if cfg.orientation else None)
    original, img = img, c.image
    t = tick("clean", t)
    ruled = tables.find_ruled_tables(img)
    layout = engines.detect_layout(img, cfg.fast_layout)
    t = tick("layout", t)
    boxes, bounds = _split_at_cells(engines.detect_text(img), ruled, img)
    lines, language = read_lines(img, boxes, bounds, cfg)
    # Handwriting is read better from the untouched photo than from the cleaned page, so only straighten that.
    flat = cv2.warpPerspective(original, c.matrix, img.shape[1::-1], flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    if language == "my" and (cfg.handwriting or looks_handwritten(lines)):
        lines = writing.read(flat, lines, ruled)
    lines = [l for l in lines if l.text and l.confidence > 0.3]
    t = tick("text", t)

    used: set[int] = set()
    for tb in ruled:
        used |= tables.fill(tb, lines)
    found = list(ruled)
    for label, _, box in layout:
        if label == "table" and not any(inside(box, r.box) > 0.5 or inside(r.box, box) > 0.5 for r in found):
            tb = tables.table_from_alignment(box, lines)
            if tb:
                found.append(tb)
                used |= {id(l) for l in lines if inside(l.box, box) > 0.5}

    regions = [Region(lab, box, s) for lab, s, box in sorted(layout, key=lambda r: -r[1]) if lab != "table"]
    kept: list[Region] = []
    for r in regions:
        if not any(inside(r.box, k.box) > 0.7 for k in kept) and not any(inside(r.box, t_.box) > 0.7 for t_ in found):
            kept.append(r)
    for l in lines:
        if id(l) in used:
            continue
        best = max(kept, key=lambda r: inside(l.box, r.box), default=None)
        if best is not None and inside(l.box, best.box) > 0.5:
            best.lines.append(l)
        else:
            kept.append(Region("text", l.box, l.confidence, [l]))
    kept = [r for r in kept if r.lines or r.label in ("image", "chart", "figure", "seal", "formula")]
    for r in kept:
        r.lines = [l for row in rows_of(r.lines) for l in row]
    ordered = _reading_order(kept + found)
    tick("structure", t)
    ok, jpg = cv2.imencode(".jpg", flat, [cv2.IMWRITE_JPEG_QUALITY, 92])
    photo = jpg.tobytes() if ok else None
    return Page(number, img, language, c.steps, [o for o in ordered if isinstance(o, Region)],
                [o for o in ordered if isinstance(o, Table)], [l for r in rows_of(lines) for l in r], page_text(kept, found), photo, key)


def collect_fields(pages: list[Page], use_layoutlm: bool = False) -> dict[str, Field]:
    found: dict[str, Field] = {}
    for p in pages:
        got = extract_fields(p.lines, [tb.box for tb in p.tables])
        if use_layoutlm and p.language == "en" and got and (reader := engines.layoutlm()):
            reader.fill(got, p.lines, (p.image.shape[1], p.image.shape[0]))
        for k, f in got.items():
            f.page = p.number
            if k not in found or (k in ("total", "subtotal", "tax") and f.confidence > 0.6):
                found[k] = f
        if "currency" in got and found.get("total") is got.get("total", 0):       # the currency belongs to the total that was kept
            found["currency"] = got["currency"]
    return found


def process(data: bytes, name: str, cfg: Settings | None = None) -> Document:
    cfg = cfg or Settings()
    clock: dict[str, float] = {}
    start = time.perf_counter()
    images = load_pages(data, name, cfg)
    with engines.LOCK, _Handwriting() as writing:
        pages = [process_page(img, i + 1, cfg, clock, writing) for i, img in enumerate(images)]
        t = time.perf_counter()
        found = collect_fields(pages, cfg.use_layoutlm)
        clock["fields"] = time.perf_counter() - t
    clock["total"] = time.perf_counter() - start
    return Document(name, pages, found, clock)


def process_file(path: str | Path, cfg: Settings | None = None) -> Document:
    path = Path(path)
    return process(path.read_bytes(), path.name, cfg)
