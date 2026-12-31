# PyInstaller recipe for the Windows app: pyinstaller packaging/docintel.spec
import sys
from pathlib import Path
from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_dynamic_libs, collect_submodules, copy_metadata

root = Path(SPECPATH).parent
sys.path.insert(0, str(root))            # so that collect_submodules finds docintel, which uvicorn loads by name
datas = [(str(root / "docintel" / "web"), "docintel/web"), (str(root / "samples"), "samples"), (str(root / "LICENSE"), ".")]
binaries, hidden = [], collect_submodules("docintel")

# These load parts of themselves by name or read their own files, which PyInstaller cannot see from the imports.
for package in ("paddle", "paddleocr", "paddlex", "transformers"):
    d, b, h = collect_all(package)
    datas, binaries, hidden = datas + d, binaries + b, hidden + h
for package in ("onnxruntime", "pypdfium2_raw", "kernels"):       # transformers stops without the data file of kernels
    datas += collect_data_files(package)
binaries += collect_dynamic_libs("torchvision", search_patterns=["*.pyd", "*.dll", "*.so"])     # PyInstaller looks for their old names

# PaddleX looks up its own dependencies by package metadata. It also carries the licence of every package.
for line in (root / "requirements.txt").read_text().splitlines():
    name = line.split("==")[0].strip()
    if name and name != "pytest":
        datas += copy_metadata(name, recursive=True)
datas += copy_metadata("paddlex", recursive=True)
for name in ("imagesize", "opencv-contrib-python", "pyclipper", "pypdfium2", "python-bidi", "shapely"):   # the extra paddlex[ocr-core]
    datas += copy_metadata(name)
hidden += ["imagesize", "pyclipper", "bidi", "bidi.algorithm", "shapely", "shapely.geometry", "uvicorn.lifespan.on"]

a = Analysis([str(root / "packaging" / "launcher.py")], pathex=[str(root)], datas=datas, binaries=binaries, hiddenimports=hidden,
             excludes=["pytest", "tkinter", "tensorboard", "IPython"])
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, exclude_binaries=True, name="DocIntel", console=True, icon=str(root / "packaging" / "docintel.ico"))
COLLECT(exe, a.binaries, a.datas, name="DocIntel")
