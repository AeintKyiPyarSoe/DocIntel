"""Write results as JSON or CSV."""
from __future__ import annotations
import csv
import io
import json
import re
import zipfile
from pathlib import Path

from .pipeline import Document


def safe_cell(v) -> str:
    """Stop Excel from running scanned text as a formula, while leaving plain numbers such as -5.00 alone."""
    s = "" if v is None else str(v)
    if s[:1] in ("=", "+", "-", "@", "\t", "\r") and not re.fullmatch(r"[+-]?[\d.,\s]+%?", s):
        return "'" + s
    return s


def _csv(rows) -> bytes:
    buf = io.StringIO(newline="")
    csv.writer(buf).writerows([safe_cell(c) for c in r] for r in rows)
    return buf.getvalue().encode("utf-8-sig")            # the BOM lets Excel show Thai, Japanese and Burmese correctly


def to_json(doc: Document) -> bytes:
    out = doc.to_dict()
    for p in out["pages"]:
        p["lines"] = [l for l in p["lines"] if l["text"]]                 # leave out lines that the user removed
    return json.dumps(out, ensure_ascii=False, indent=2).encode("utf-8")


def csv_files(doc: Document) -> dict[str, bytes]:
    out = {"fields.csv": _csv([["field", "value", "text on page", "confidence", "found by"]] +
                              [[k, f.value, f.text, round(f.confidence, 3), f.source] for k, f in doc.fields.items()]),
           "lines.csv": _csv([["page", "line", "text", "language", "confidence", "engine", "x0", "y0", "x1", "y1", "corrected", "read as"]] +
                             [[p.number, i + 1, l.text, l.language, round(l.confidence, 3), l.engine, *map(round, l.box),
                               "yes" if l.before else "", l.before[0] if l.before else ""]
                              for p in doc.pages for i, l in enumerate(l for l in p.lines if l.text)])}
    for p in doc.pages:
        for i, t in enumerate(p.tables):
            out[f"page{p.number}_table{i + 1}.csv"] = _csv(t.grid())
    return out


def to_csv_zip(doc: Document) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in csv_files(doc).items():
            z.writestr(name, data)
    return buf.getvalue()


def save(doc: Document, folder: Path, formats: tuple[str, ...] = ("json", "csv"), taken: set[str] | None = None) -> list[Path]:
    """`taken` collects the names used so far, so that bill.jpg and bill.pdf read together do not overwrite each other."""
    folder.mkdir(parents=True, exist_ok=True)
    stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", Path(doc.name).stem) or "document"
    if taken is not None:
        base, n = stem, 1
        while stem.lower() in taken:
            n += 1
            stem = f"{base}_{n}"
        taken.add(stem.lower())
    files = {}
    if "json" in formats:
        files[f"{stem}.json"] = to_json(doc)
    if "csv" in formats:
        files.update({f"{stem}_{n}": d for n, d in csv_files(doc).items()})
    for n, d in files.items():
        (folder / n).write_bytes(d)
    return [folder / n for n in files]
