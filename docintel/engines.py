"""Lazy, shared model instances. Nothing loads until a document needs it."""
from __future__ import annotations
import threading
from functools import lru_cache

import numpy as np

from .config import MODELS

LOCK = threading.RLock()          # Paddle predictors are not safe to call from two threads
OFFICIAL = MODELS / "paddlex" / "official_models"
THREADS = 4

PADDLE_MODELS = {"detect": "PP-OCRv6_small_det", "main": "PP-OCRv6_small_rec", "th": "th_PP-OCRv5_mobile_rec",
                 "layout": "PP-DocLayoutV3", "layout-fast": "PP-DocLayout-M",
                 "orientation": "PP-LCNet_x1_0_doc_ori"}
NO_ONEDNN = {"layout", "layout-fast"}      # known to fail, so skip the trial


def _paddle(cls_name: str, role: str):
    import paddleocr
    name = PADDLE_MODELS[role]
    kw = dict(model_name=name, device="cpu", cpu_threads=THREADS)
    if (OFFICIAL / name / "inference.yml").exists():
        kw["model_dir"] = str(OFFICIAL / name)
    cls = getattr(paddleocr, cls_name)
    # oneDNN makes most models several times faster on CPU, but paddlepaddle 3.3 cannot run some of them with it
    # ("ConvertPirAttribute2RuntimeAttribute not support"). A tiny trial run finds out which.
    if role not in NO_ONEDNN:
        model = cls(**kw, enable_mkldnn=True)
        try:
            model.predict(np.full((64, 256, 3), 255, np.uint8))
            return model
        except (NotImplementedError, RuntimeError):
            model.close()
    return cls(**kw, enable_mkldnn=False)


@lru_cache(None)
def detector():
    return _paddle("TextDetection", "detect")


@lru_cache(None)
def layout_model(fast: bool = False):
    return _paddle("LayoutDetection", "layout-fast" if fast else "layout")


@lru_cache(None)
def orientation_model():
    return _paddle("DocImgOrientationClassification", "orientation")


@lru_cache(None)
def recognizer(role: str):
    """role: main (English, Japanese), th (Thai, English), my (Burmese)."""
    if role == "my":
        from .burmese import BurmeseRecognizer
        return BurmeseRecognizer(MODELS / "burmese" / "pg-ocr", threads=THREADS)
    return _paddle("TextRecognition", role)


@lru_cache(None)
def trocr(lang: str):
    from .trocr import TrOCR
    folder = MODELS / f"trocr-{lang}"
    return TrOCR(folder) if (folder / "config.json").exists() else None


@lru_cache(None)
def layoutlm():
    from .layoutlm import LayoutLMReader
    folder = MODELS / "layoutlm-qa"
    return LayoutLMReader(folder) if (folder / "model.safetensors").exists() else None


def burmese_handwriting():
    """A new Surya reader, or None if it is not installed. The caller closes it."""
    from .surya import SuryaReader, find_server
    folder, exe = MODELS / "burmese" / "surya", find_server(MODELS)
    return SuryaReader(exe, folder, THREADS) if exe and all(any(folder.glob(p)) for p in ("*Q8_0.gguf", "*mmproj*.gguf")) else None


def engine_name(role: str) -> str:
    return "PG-OCR Burmese" if role == "my" else PADDLE_MODELS[role]


def recognize(role: str, crops: list[np.ndarray]) -> list[tuple[str, float]]:
    if not crops:
        return []
    m = recognizer(role)
    if role == "my":
        return m.read(crops)
    order = sorted(range(len(crops)), key=lambda i: crops[i].shape[1] / crops[i].shape[0])
    out: list = [None] * len(crops)
    for i, r in zip(order, m.predict([crops[i] for i in order], batch_size=8)):
        out[i] = (r["rec_text"], float(r["rec_score"]))
    return out


def orientation(img: np.ndarray) -> int:
    r = orientation_model().predict(img)[0]
    return int(r["label_names"][0]) if float(r["scores"][0]) >= 0.6 else 0


def detect_text(img: np.ndarray) -> list[tuple[float, float, float, float]]:
    polys = detector().predict(img, batch_size=1)[0]["dt_polys"]
    boxes = [(float(p[:, 0].min()), float(p[:, 1].min()), float(p[:, 0].max()), float(p[:, 1].max())) for p in map(np.asarray, polys)]
    return [b for b in boxes if b[2] - b[0] > 5 and b[3] - b[1] > 7]


def detect_layout(img: np.ndarray, fast: bool = False, min_score: float = 0.4) -> list[tuple[str, float, tuple]]:
    boxes = layout_model(fast).predict(img, batch_size=1)[0]["boxes"]
    return [(b["label"], float(b["score"]), tuple(float(v) for v in b["coordinate"])) for b in boxes if b["score"] >= min_score]


def warm_up() -> None:
    """Load the models that every document needs, so that the first one does not wait for them."""
    for load in (detector, lambda: recognizer("main"), layout_model, lambda: recognizer("th"), lambda: recognizer("my"), orientation_model, layoutlm):
        with LOCK:                    # released between models, so a document that is already waiting can start
            load()
