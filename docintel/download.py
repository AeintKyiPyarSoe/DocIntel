"""Download every model into the models folder (about 2.3 GB). Files already there are kept."""
from __future__ import annotations
import hashlib
import io
import sys
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

from .config import MODELS                      # first, because it sets where Hugging Face and Paddle keep files
from .engines import OFFICIAL, PADDLE_MODELS
from huggingface_hub import snapshot_download

DONE = MODELS / ".complete"          # written once everything is there, so the Windows app can start without the internet
TEXT = ["*.json", "*.txt", "*.model", "README.md"]
JOBS = [(f"PaddlePaddle/{n}", OFFICIAL / n, None) for n in PADDLE_MODELS.values()] + [
    ("loay/pg-ocr-burmese-v1", MODELS / "burmese" / "pg-ocr", ["model_int8.onnx", "vocab.json", "config.json", "README.md", "LICENSE"]),
    ("solpbc/solstone-ocr-burmese", MODELS / "burmese" / "solstone", ["recognizer.onnx", "dictionary.txt", "LICENSE", "NOTICE"]),
    ("pndaza/surya-ocr-burmese-8bit-GGUF", MODELS / "burmese" / "surya", ["*.gguf", "README.md"]),
    ("microsoft/trocr-small-handwritten", MODELS / "trocr-en", TEXT + ["pytorch_model.bin"]),
    ("openthaigpt/thai-trocr", MODELS / "trocr-th", TEXT + ["model.safetensors"]),
    ("impira/layoutlm-document-qa", MODELS / "layoutlm-qa", TEXT + ["model.safetensors"]),
]


# llama.cpp runs the Burmese handwriting model. On other systems install it yourself so that `llama-server` is on the PATH.
LLAMA = "https://github.com/ggml-org/llama.cpp/releases/download/b13729/llama-b13729-bin-win-vulkan-x64.zip"
LLAMA_SHA256 = "7d44fb73f38344cdcf69d92e1617586d34074e32ac7ec53c9c27d924f772edb2"


def get_llama() -> str:
    folder = MODELS / "llama"
    if sys.platform != "win32" or (folder / "llama-server.exe").exists():
        return "ok      llama.cpp" if sys.platform == "win32" else "skipped llama.cpp: install llama-server for handwritten Burmese"
    try:
        with urllib.request.urlopen(LLAMA, timeout=120) as r:
            data = r.read()
        if hashlib.sha256(data).hexdigest() != LLAMA_SHA256:
            return "FAILED  llama.cpp: the download does not match its checksum"
        zipfile.ZipFile(io.BytesIO(data)).extractall(folder)
        return "ok      llama.cpp"
    except Exception as e:
        return f"FAILED  llama.cpp: {e}"


def get(job) -> str:
    repo, folder, allow = job
    try:
        snapshot_download(repo, local_dir=folder, allow_patterns=allow)
        return f"ok      {repo}"
    except Exception as e:                              # report every failure at the end instead of stopping at the first
        return f"FAILED  {repo}: {e}"


def download_all() -> list[str]:
    """One line of result for each model. Those that failed start with FAILED."""
    with ThreadPoolExecutor(4) as ex:
        llama = ex.submit(get_llama)
        return [*ex.map(get, JOBS), llama.result()]


def main() -> int:
    results = download_all()
    print("\n".join(results))
    failed = any(r.startswith("FAILED") for r in results)
    if not failed:
        DONE.touch()
    return int(failed)
