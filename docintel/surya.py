"""Burmese handwriting: Surya OCR fine-tuned for Burmese, run by llama.cpp's own small server on this computer only.

It reads a whole page at once, so its text is afterwards divided over the lines that the detector found."""
from __future__ import annotations
import base64
import html
import json
import logging
import math
import re
import shutil
import socket
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from rapidfuzz import fuzz

from .recognize import tidy
from .types import Box, Line, Table, inside, rows_of

log = logging.getLogger("docintel")
NAME = "Surya Burmese"
PROMPT = "OCR this image to HTML. Each block is a div with data-label and data-bbox (x0 y0 x1 y1, normalized 0-1000)."
PAGE_LINE, STRIP_LINE = 62, 90          # line height in pixels that read best, for a page and for a few rows
MAX_SIDE = 2000
TRUST = 0.8                             # it reports 0.95 and more even on lines with mistakes, so never call a line certain
_BLOCK = re.compile(r'<div[^>]*data-bbox="(\d+) (\d+) (\d+) (\d+)"[^>]*>(.*?)</div>', re.S)
_LOOP = re.compile(r"(.{1,12}?)\1{11,}$|(.{13,120}?)\2{3,}$", re.S)
_START = re.compile(r"(?<!\u1039)[\u1000-\u102a\u103f-\u104f(](?![\u1037]?[\u103a\u1039])")      # where a syllable can begin


@dataclass
class Block:
    text: str
    probs: list[float]                  # log probability of each character
    box: Box                            # 0 to 1


def find_loop(text: str) -> int | None:
    """Where the model started to repeat itself, or None. Generative readers do this on parts they cannot read."""
    tail = text[-600:]
    m = _LOOP.search(tail)
    return len(text) - len(tail) + m.start() if m and len(m[0]) >= 24 else None


def parse(raw: str, probs: list[float]) -> list[Block]:
    out = []
    for m in _BLOCK.finditer(raw):
        text, p, at = "", [], m.start(5)
        for part in re.split(r"(<[^>]*>|&#?\w+;)", m[5]):
            seen = "\n" if re.match(r"<(br|/p|/tr|/li)", part) else " " if part.startswith("<") else html.unescape(part)
            text += seen
            p += probs[at:at + len(part)] if seen == part else [probs[at]] * len(seen)
            at += len(part)
        if text.strip():
            out.append(Block(text, p, tuple(int(v) / 1000 for v in m.groups()[:4])))
    return out


def _end_together(process: subprocess.Popen) -> int | None:
    """Closing the DocIntel window ends it without warning, which would leave llama-server and its 1 GB behind. Windows
    stops everything in a job when the last handle to it closes, and that happens however this program ends."""
    if sys.platform != "win32":
        return None
    import ctypes
    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateJobObjectW.restype = ctypes.c_void_p
    job = k.CreateJobObjectW(None, None)
    limits = struct.pack("@qqI4xNNI4xNII", 0, 0, 0x2000, 0, 0, 0, 0, 0, 0) + bytes(6 * 8 + 4 * struct.calcsize("N"))     # KILL_ON_JOB_CLOSE
    if not (job and k.SetInformationJobObject(ctypes.c_void_p(job), 9, limits, len(limits))
            and k.AssignProcessToJobObject(ctypes.c_void_p(job), ctypes.c_void_p(int(process._handle)))):
        log.warning("llama-server may keep running if DocIntel is closed while it reads (error %s)", ctypes.get_last_error())
    return job


class SuryaReader:
    """Holds about 1 GB while it runs, so the pipeline closes it after each document."""

    def __init__(self, exe: Path, folder: Path, threads: int = 4):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"
        model, eyes = next(folder.glob("*Q8_0.gguf")), next(folder.glob("*mmproj*.gguf"))
        self.process = subprocess.Popen(
            [str(exe), "-m", str(model), "--mmproj", str(eyes), "--host", "127.0.0.1", "--port", str(port), "-c", "8192", "-np", "1",
             "-ngl", "99", "-t", str(threads), "--no-webui"],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        self.job = _end_together(self.process)
        try:
            self._wait(150)
        except BaseException:
            self.close()
            raise

    def _wait(self, seconds: float) -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if self.process.poll() is not None:
                raise RuntimeError(f"llama-server stopped with code {self.process.returncode}")
            try:
                with urllib.request.urlopen(self.url + "/health", timeout=5) as r:
                    if r.status == 200:
                        return
            except (urllib.error.URLError, OSError):
                time.sleep(0.3)
        raise TimeoutError("llama-server did not start in time")

    def close(self) -> None:
        if self.process.poll() is None:
            self.process.kill()
            self.process.wait(10)
        if self.job:
            import ctypes
            ctypes.WinDLL("kernel32").CloseHandle(ctypes.c_void_p(self.job))
            self.job = None

    def read(self, img: np.ndarray, max_tokens: int = 3000) -> tuple[list[Block], bool]:
        """The finished blocks of text, and whether the model reached the end of the image."""
        picture = base64.b64encode(cv2.imencode(".png", img)[1]).decode()
        body = {"temperature": 0, "max_tokens": max_tokens, "stream": True, "logprobs": True, "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + picture}}, {"type": "text", "text": PROMPT}]}]}
        req = urllib.request.Request(self.url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        raw, probs, done, n = "", [], False, 0
        with urllib.request.urlopen(req, timeout=180) as r:
            for line in r:
                if not line.startswith(b"data: {"):
                    continue
                choice = (json.loads(line[6:]).get("choices") or [{}])[0]
                piece = (choice.get("delta") or {}).get("content") or ""
                if piece:
                    lp = [t["logprob"] for t in (choice.get("logprobs") or {}).get("content") or []]
                    raw += piece
                    probs += [min(lp, default=0.0)] * len(piece)
                    n += 1
                    if n % 16 == 0 and (cut := find_loop(raw)) is not None:
                        return parse(raw[:cut], probs), False
                done = done or choice.get("finish_reason") == "stop"
        cut = find_loop(raw)
        return parse(raw[:cut], probs), done and cut is None


def divide(blocks: list[Block], hints: list[str], widths: list[float]) -> list[tuple[str, float]]:
    """Share the text of the blocks out over the lines, in order. `hints` are the weak readings of the first reader: often
    wrong, but near enough to show where a line ends. Returns text and confidence for each line."""
    text = "\n".join(b.text for b in blocks)
    probs = [p for b in blocks for p in b.probs + [0.0]][:len(text)]
    n, rows = len(text), len(hints)
    if not n or not rows:
        return [("", 0.0)] * rows
    cuts = sorted({0, n} | {m.start() for m in _START.finditer(text)} | {i + 1 for i, c in enumerate(text) if c in " \n"})
    total, done = sum(widths), 0.0
    best: dict[int, tuple[float, tuple]] = {0: (0.0, ())}
    for row, (hint, w) in enumerate(zip(hints, widths)):
        want = n * w / total
        done += want
        slack = 25 + 0.15 * n
        ends = [n] if row == rows - 1 else [c for c in cuts if abs(c - done) <= slack]
        nxt: dict[int, tuple[float, tuple]] = {}
        for e in ends:
            edge = 0.15 if e == n or text[e - 1] == "\n" else 0.05 if text[e - 1] == " " else 0.0
            for s, (score, path) in best.items():
                size = e - s
                if size < 0 or (rows > 1 and not 0.4 * want - 6 <= size <= 1.8 * want + 6):
                    continue
                v = score + fuzz.ratio(text[s:e], hint) / 100 - 0.4 * abs(size - want) / max(want, 6) + edge
                if e not in nxt or v > nxt[e][0]:
                    nxt[e] = (v, path + (e,))
        if not nxt:                                     # nothing fits: fall back to line widths alone
            return _slices(text, probs, [min(cuts, key=lambda c: abs(c - n * sum(widths[:i + 1]) / total)) for i in range(rows)])
        best = nxt
    return _slices(text, probs, list(best[n][1]))


def _slices(text: str, probs: list[float], ends: list[int]) -> list[tuple[str, float]]:
    out, s = [], 0
    for e in ends:
        t, p = " ".join(text[s:e].split()), [q for c, q in zip(text[s:e], probs[s:e]) if not c.isspace()]
        out.append((t, math.exp(sum(p) / len(p)) if t and p else 0.0))
        s = e
    return out


def _blank(img: np.ndarray, boxes: list[Box]) -> np.ndarray:
    """Cover parts that confuse the reader with the colour of the paper around them."""
    img = img.copy()
    for x0, y0, x1, y1 in ((max(0, int(b[0]) - 4), max(0, int(b[1]) - 4), int(b[2]) + 4, int(b[3]) + 4) for b in boxes):
        part = img[y0:y1, x0:x1]
        if part.size:
            img[y0:y1, x0:x1] = np.percentile(part.reshape(-1, 3), 70, axis=0)
    return img


def _scaled(img: np.ndarray, line_height: float, target: int) -> np.ndarray:
    f = min(max(target / max(line_height, 8), 0.4), 4.0, MAX_SIDE / max(img.shape[:2]))
    return cv2.resize(img, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC if f > 1 else cv2.INTER_AREA)


def reread(reader: SuryaReader, img: np.ndarray, lines: list[Line], found: list[Table]) -> list[Line]:
    """Replace the readings of a handwritten page. Lines that this reader could not reach keep their first reading."""
    H, W = img.shape[:2]
    in_table = {id(l) for l in lines if any(inside(l.box, t.box) > 0.5 for t in found)}
    upright = {id(l) for l in lines if l.box[3] - l.box[1] > 2 * (l.box[2] - l.box[0]) and len(l.text) > 1}
    todo = [l for l in lines if id(l) not in in_table | upright]
    if not todo:
        return lines
    img = _blank(img, [t.box for t in found] + [l.box for l in lines if id(l) in upright])
    height = float(np.median([l.box[3] - l.box[1] for l in todo]))
    rows = rows_of(todo)
    main = [max(r, key=lambda l: l.box[2] - l.box[0]) for r in rows]
    new: dict[int, Line] = {}
    gone: set[int] = set()

    def place(blocks: list[Block], targets: list[tuple[Line, Box, str]]) -> None:
        got = divide(blocks, [h for _, _, h in targets], [b[2] - b[0] for _, b, _ in targets])
        for (line, box, _), (text, conf) in zip(targets, got):
            if text:
                new[id(line)] = Line(tidy(text, "my"), min(conf, TRUST), "my", NAME, box)

    blocks, whole = reader.read(_scaled(img, height, PAGE_LINE))
    reached = H if whole else max((b.box[3] for b in blocks), default=0) * H
    top = [i for i, m in enumerate(main) if (m.box[1] + m.box[3]) / 2 < reached]
    if blocks and top:
        targets = []
        for i in top:
            r = rows[i]
            box = (min(l.box[0] for l in r), min(l.box[1] for l in r), max(l.box[2] for l in r), max(l.box[3] for l in r))
            targets.append((main[i], box, " ".join(l.text for l in r)))
            gone |= {id(l) for l in r if l is not main[i]}
        place(blocks, targets)
    rest = [m for i, m in enumerate(main) if i not in set(top) and m.box[2] - m.box[0] > 0.2 * W]
    if rest:
        x0, x1 = min(l.box[0] for l in rest) - 6, max(l.box[2] for l in rest) + 6
        y0, y1 = min(l.box[1] for l in rest) - 6, max(l.box[3] for l in rest) + 6
        part = img[max(0, int(y0)):int(y1), max(0, int(x0)):int(x1)]
        blocks, whole = reader.read(_scaled(part, float(np.median([l.box[3] - l.box[1] for l in rest])), STRIP_LINE), 900)
        if blocks and whole:
            place(blocks, [(l, l.box, l.text) for l in rest])
    return [new.get(id(l), l) for l in lines if id(l) not in gone or id(l) in new]


def find_server(models: Path) -> Path | None:
    exe = next((p for p in (models / "llama" / "llama-server.exe", models / "llama" / "llama-server") if p.exists()), None)
    return exe or (Path(w) if (w := shutil.which("llama-server")) else None)
