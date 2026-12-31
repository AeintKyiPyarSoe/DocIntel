"""Install the finished Windows installer like a user would, then check that the installed app works. Used by the build."""
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP = Path(os.environ["LOCALAPPDATA"]) / "Programs" / "DocIntel"
URL = "http://127.0.0.1:8765"
SAMPLES = ["en_invoice_photo.jpg", "my_invoice_scan.png", "th_invoice_scan.png", "ja_invoice_scan.png"]

subprocess.run([str(Path(sys.argv[1]).resolve()), "/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART"], check=True)
exe = APP / "DocIntel.exe"
print("Installed:", round(sum(f.stat().st_size for f in APP.rglob("*") if f.is_file()) / 1e6), "MB")

# Without Python on the PATH, so that nothing is borrowed from the build machine.
env = {k: v for k, v in os.environ.items() if not k.upper().startswith("PYTHON")}
env["PATH"] = os.pathsep.join([r"C:\Windows\System32", r"C:\Windows"])
out = Path(os.environ["RUNNER_TEMP"]) / "read"


def run(*args):
    print(">", *args, flush=True)
    subprocess.run([str(exe), *map(str, args)], check=True, env=env, cwd=APP.anchor, timeout=2400)


# The first command also downloads the models. --handwriting loads the readers that print does not need.
run("read", *[ROOT / "samples" / s for s in SAMPLES], "-o", out)
run("read", ROOT / "samples" / "en_invoice_scan.png", ROOT / "samples" / "my_letter_scan.png", "--handwriting", "-o", out / "hand")

for s in SAMPLES:
    name = Path(s).stem
    found = next(out.rglob(f"{name}*.json"))
    fields = json.loads(found.read_text(encoding="utf-8"))["fields"]
    truth = json.loads((ROOT / "samples" / f"{name.rsplit('_', 1)[0]}.json").read_text(encoding="utf-8"))["fields"]
    print(name, "total:", fields.get("total", {}).get("value"), "expected:", truth.get("total"))
    assert fields["total"]["value"] == truth["total"], f"{name}: wrong total"

# Started with no arguments, as by a double click.
app = subprocess.Popen([str(exe)], env=env, cwd=APP.anchor)
try:
    for _ in range(120):
        try:
            page = urllib.request.urlopen(URL, timeout=5).read()
            break
        except OSError:
            assert app.poll() is None, f"the app stopped with code {app.returncode}"
            time.sleep(1)
    else:
        sys.exit("The web app did not start")
    assert b"Document reader" in page
    assert len(json.load(urllib.request.urlopen(URL + "/api/samples"))) >= 9
finally:
    app.kill()
print("The installed app works.")
