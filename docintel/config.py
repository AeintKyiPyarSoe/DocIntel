"""Paths and tunable settings. Import this before paddle so model files stay inside the project."""
from __future__ import annotations
import os
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path

FROZEN = getattr(sys, "frozen", False)      # running as the installed Windows app
ROOT = Path(__file__).resolve().parents[1]


def _data() -> Path:
    """Where models, results and corrections go. An update replaces the program folder, so the Windows app keeps them outside it."""
    return Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "DocIntel" if FROZEN else ROOT


DATA = _data()
MODELS = Path(os.environ.get("DOCINTEL_MODELS", DATA / "models"))
OUTPUT = Path(os.environ.get("DOCINTEL_OUTPUT", DATA / "output"))
CORRECTIONS = Path(os.environ.get("DOCINTEL_CORRECTIONS", DATA / "corrections"))

os.environ.setdefault("PADDLE_PDX_CACHE_HOME", str(MODELS / "paddlex"))
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("GLOG_minloglevel", "2")                      # messages for developers of Paddle
warnings.filterwarnings("ignore", message="No ccache found")
warnings.filterwarnings("ignore", message="Image size")             # pipeline.py has its own limit
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

LANGUAGES = {"en": "English", "th": "Thai", "ja": "Japanese", "my": "Burmese"}


@dataclass(frozen=True)
class Settings:
    language: str = "auto"            # auto, en, th, ja, my
    perspective: bool = True
    denoise: bool = True
    deskew: bool = True
    orientation: bool = True
    fast_layout: bool = False         # smaller layout model: about 4x faster, finds fewer regions
    handwriting: bool = False         # TrOCR for English and Thai, Surya for Burmese; slow, and no help on print
    use_layoutlm: bool = True
    pdf_dpi: int = 200
    max_pages: int = 20
