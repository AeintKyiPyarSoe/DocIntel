"""Download every model into ./models (about 2.3 GB). Files already there are kept."""
from __future__ import annotations
import hashlib
import io
import sys
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from docintel.config import MODELS                      # noqa: E402
from docintel.engines import OFFICIAL, PADDLE_MODELS    # noqa: E402
from huggingface_hub import snapshot_download           # noqa: E402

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


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as ex:
        llama = ex.submit(get_llama)
        results = [*ex.map(get, JOBS), llama.result()]
    print("\n".join(results))
    sys.exit(any(r.startswith("FAILED") for r in results))
