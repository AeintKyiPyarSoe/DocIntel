"""Download every model into the models folder (about 2.3 GB). Files already there are kept."""
from __future__ import annotations
import hashlib
import io
import shutil
import sys
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

from .config import MODELS                      # first, because it sets where Hugging Face and Paddle keep files
from .engines import OFFICIAL, PADDLE_MODELS
from huggingface_hub import snapshot_download

DONE = MODELS / ".complete"          # written once everything is there, so the Windows app can start without the internet
TEXT = ["*.json", "*.txt", "*.model", "README.md"]
# The exact versions that DocIntel was tested with, so that a later change by a model's author cannot reach users unseen.
VERSIONS = {
    "PaddlePaddle/PP-OCRv6_small_det": "106c97591b235f607453300d9fc8c1cad1b25488",
    "PaddlePaddle/PP-OCRv6_small_rec": "bd619643acac4b9650c040234da8d944476ee3f1",
    "PaddlePaddle/th_PP-OCRv5_mobile_rec": "9e25080455925d3943f5db885fddc79db6a07ca3",
    "PaddlePaddle/PP-DocLayoutV3": "241f8bdfc77a7c7bee915a5057aaee58c235a8d3",
    "PaddlePaddle/PP-DocLayout-M": "7dbfcce3154a55776dc71ca026a4a2a8388dad8d",
    "PaddlePaddle/PP-LCNet_x1_0_doc_ori": "d3b95a6dff5fe8a94f2748e12b61cb26818a0df8",
    "loay/pg-ocr-burmese-v1": "c2623cd2882ddc974474f6ced04fdb9a4421c842",
    "solpbc/solstone-ocr-burmese": "05060bdfffebb90620a5ce486a0a0b638d68eafc",
    "pndaza/surya-ocr-burmese-8bit-GGUF": "c19a63fa30893a99640795f688cf0f140e121291",
    "microsoft/trocr-small-handwritten": "b4648cfa171985a6745f37ddd637e98c0da958ac",
    "openthaigpt/thai-trocr": "ce167339d2eaa48137cd6ed3efd65bac1ec45430",
    "impira/layoutlm-document-qa": "beed3c4d02d86017ebca5bd0fdf210046b907aa6",
}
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
        part = folder.with_name("llama.part")               # moved when complete, in case the window is closed half way
        shutil.rmtree(part, ignore_errors=True)
        zipfile.ZipFile(io.BytesIO(data)).extractall(part)
        shutil.rmtree(folder, ignore_errors=True)
        part.rename(folder)
        return "ok      llama.cpp"
    except Exception as e:
        return f"FAILED  llama.cpp: {e}"


def get(job) -> str:
    repo, folder, allow = job
    try:
        snapshot_download(repo, revision=VERSIONS[repo], local_dir=folder, allow_patterns=allow)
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
