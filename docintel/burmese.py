"""Burmese line recognition.

PaddleOCR has no Burmese model, so this runs PG-OCR Burmese (Apache-2.0, ONNX, CPU):
https://huggingface.co/loay/pg-ocr-burmese-v1
It is a CTC line reader: grayscale, 80 px high, scaled to [-1, 1], class 0 is the blank.

A second small model, solstone (Apache-2.0, https://huggingface.co/solpbc/solstone-ocr-burmese), re-reads lines that contain
digits. PG-OCR can drop a digit and still report full confidence. In a test of 85 number lines the two models never agreed on
a wrong number, so a disagreement lowers the confidence and the value is marked for checking.
"""
from __future__ import annotations
import json
import re
from pathlib import Path

import cv2
import numpy as np


DIGITS = re.compile("[၀-၉]")
DISAGREE = 0.6               # highest confidence for a number the two models read differently


def _session(path: Path, threads: int):
    import onnxruntime as ort
    o = ort.SessionOptions()
    o.intra_op_num_threads = threads
    o.log_severity_level = 3
    return ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"])


def digits_only(text: str) -> str:
    return "".join(DIGITS.findall(text.replace("ဝ", "၀")))          # the letter wa and the digit zero look the same


class DigitChecker:
    """solstone: colour, 48 px high, scaled to [-1, 1]; class 0 is the blank and the last class is a space."""

    def __init__(self, folder: Path, threads: int):
        self.chars = (folder / "dictionary.txt").read_text(encoding="utf-8").split("\n")
        self.session = _session(folder / "recognizer.onnx", threads)
        self.input = self.session.get_inputs()[0].name

    def digits(self, crop: np.ndarray) -> str:
        m = int(0.12 * crop.shape[0])
        c = cv2.copyMakeBorder(crop, m, m, 2 * m, 2 * m, cv2.BORDER_CONSTANT, value=(245, 245, 245))
        h, w = c.shape[:2]
        x = cv2.resize(c, (max(16, round(w * 48 / h)), 48), interpolation=cv2.INTER_AREA).astype(np.float32) / 127.5 - 1
        best = self.session.run(None, {self.input: x.transpose(2, 0, 1)[None]})[0][0].argmax(-1)
        keep = (best != 0) & (best != np.concatenate([[0], best[:-1]]))
        return digits_only("".join(self.chars[b - 1] for b in best[keep] if b - 1 < len(self.chars)))


class BurmeseRecognizer:
    name = "pg-ocr-burmese"

    def __init__(self, folder: Path, weights: str = "model_int8.onnx", threads: int = 4):
        v = json.loads((folder / "vocab.json").read_text(encoding="utf-8"))
        self.chars, self.height, self.max_width = v["chars"], v["img_height"], v["max_width"]
        self.session = _session(folder / weights, threads)
        second = folder.parent / "solstone"
        self.checker = DigitChecker(second, threads) if (second / "recognizer.onnx").exists() else None

    def _prepare(self, crop: np.ndarray) -> np.ndarray:
        g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        # The model was trained on lines with some space around them. Without it, short tight crops such as a lone
        # digit are misread: on our samples a quarter line of padding cut errors from 1.4% to 0.2%.
        m = int(0.25 * g.shape[0])
        g = cv2.copyMakeBorder(g, m, m, m, m, cv2.BORDER_CONSTANT, value=int(np.percentile(g, 90)))
        h, w = g.shape
        nw = max(16, min(self.max_width, round(w * self.height / h)))
        nw = (nw + 3) // 4 * 4
        shrink = nw < w
        g = cv2.resize(g, (nw, self.height), interpolation=cv2.INTER_AREA if shrink else cv2.INTER_CUBIC)
        return g.astype(np.float32) / 127.5 - 1.0

    def read(self, crops: list[np.ndarray], batch: int = 8) -> list[tuple[str, float]]:
        arrs = [self._prepare(c) for c in crops]
        out: list[tuple[str, float]] = [("", 0.0)] * len(arrs)
        order = sorted(range(len(arrs)), key=lambda i: arrs[i].shape[1])
        for s in range(0, len(order), batch):
            ids = order[s:s + batch]
            width = max(arrs[i].shape[1] for i in ids)
            x = np.ones((len(ids), 1, self.height, width), np.float32)
            for k, i in enumerate(ids):
                x[k, 0, :, :arrs[i].shape[1]] = arrs[i]
            logits = self.session.run(["logits"], {"image": x})[0]
            for k, i in enumerate(ids):
                out[i] = self._decode(logits[k, :max(1, arrs[i].shape[1] // 4)])
        if self.checker:
            for i, (text, conf) in enumerate(out):
                if conf > DISAGREE and DIGITS.search(text) and self.checker.digits(crops[i]) != digits_only(text):
                    out[i] = (text, DISAGREE)
        return out

    def _decode(self, logits: np.ndarray) -> tuple[str, float]:
        p = np.exp(logits - logits.max(-1, keepdims=True))
        p /= p.sum(-1, keepdims=True)
        best, prob = p.argmax(-1), p.max(-1)
        keep = (best != 0) & (best != np.concatenate([[0], best[:-1]]))
        text = "".join(self.chars[b - 1] for b in best[keep] if b - 1 < len(self.chars))
        return " ".join(text.split()), float(prob[keep].mean()) if keep.any() else 0.0
