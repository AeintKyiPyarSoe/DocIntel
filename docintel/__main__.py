"""Command line: python -m docintel read FILE... | serve | download"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

from .config import FROZEN, LANGUAGES, OUTPUT, Settings


def ensure_models() -> bool:
    """The Windows app fetches the models the first time it starts. From source, scripts/download_models.py does it."""
    from . import download
    if not FROZEN or download.DONE.exists():
        return True
    print(f"The models are missing. Downloading them (about 2.3 GB, only this once) to {download.MODELS}")
    if download.main() == 0:
        return True
    print("\nSome models could not be downloaded. Check your internet connection and free disk space, then start DocIntel again. "
          "It continues where it stopped.", file=sys.stderr)
    return False


def _is_docintel(url: str) -> bool:
    import http.client
    import urllib.request
    try:
        with urllib.request.urlopen(url, timeout=2) as r:
            return b"<title>Document reader</title>" in r.read(2000)
    except (OSError, http.client.HTTPException):          # nothing there, or another program
        return False


def port_is_free(host: str, port: int) -> bool:
    import socket
    with socket.socket(socket.AF_INET6 if ":" in host else socket.AF_INET) as s:
        if sys.platform != "win32":                 # there, a port that was closed a moment ago still counts as taken
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((host, port))
            return True
        except OSError:
            return False


def open_when_ready(url: str) -> None:
    import time
    import webbrowser
    for _ in range(120):
        if _is_docintel(url):
            webbrowser.open(url)
            return
        time.sleep(0.5)


def main(argv: list[str] | None = None) -> int:
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(prog="docintel", description="Read Burmese, Thai, Japanese and English documents.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("read", help="read images or PDFs and save JSON and CSV")
    r.add_argument("files", nargs="+", type=Path)
    r.add_argument("-o", "--out", type=Path, default=OUTPUT)
    r.add_argument("-l", "--language", choices=["auto", *LANGUAGES], default="auto")
    r.add_argument("-f", "--format", choices=["json", "csv", "both"], default="both")
    r.add_argument("--fast", action="store_true", help="smaller layout model and no LayoutLM")
    r.add_argument("--handwriting", action="store_true", help="use the handwriting readers (slow); handwritten Burmese is noticed without this")
    r.add_argument("--no-clean", action="store_true", help="skip perspective, noise and skew correction")
    s = sub.add_parser("serve", help="open the web app")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8765)
    s.add_argument("--open", action="store_true", help="also open it in the browser")
    sub.add_parser("download", help="download the models (about 2.3 GB)")
    a = ap.parse_args(argv)

    if a.cmd == "download":
        from .download import main as download
        return download()
    if a.cmd == "serve":
        import threading
        import uvicorn
        port = a.port
        while not port_is_free(a.host, port):
            if a.open and _is_docintel(f"http://{a.host}:{port}"):       # started twice: show the one that is already running
                open_when_ready(f"http://{a.host}:{port}")
                return 0
            if not a.open or port >= a.port + 9:
                print(f"Port {port} is used by another program. Choose another one, for example: docintel serve --port {port + 1}", file=sys.stderr)
                return 1
            port += 1
        url = f"http://{a.host}:{port}"
        if not ensure_models():
            return 1
        from . import api
        from .engines import warm_up
        api.local_only = a.host in api.LOCAL
        if a.open:
            threading.Thread(target=open_when_ready, args=(url,), daemon=True).start()

        def load() -> None:
            warm_up()
            print(f"\nDocIntel is ready: {url}", flush=True)           # again, because loading fills the window with messages

        threading.Thread(target=load, daemon=True).start()
        print(f"Open {url} in your browser. Press Ctrl+C to stop.", flush=True)
        uvicorn.run(api.app, host=a.host, port=port, log_level="warning")
        return 0

    if not ensure_models():
        return 1
    from .corrections import restore
    from .export import save
    from .pipeline import DocumentError, process_file
    on = not a.no_clean
    cfg = Settings(language=a.language, fast_layout=a.fast, handwriting=a.handwriting, use_layoutlm=not a.fast,
                   perspective=on, denoise=on, deskew=on, orientation=on)
    failed, taken = 0, set()
    for f in a.files:
        try:
            doc = process_file(f, cfg)
        except (DocumentError, OSError) as e:
            print(f"{f}: {e}", file=sys.stderr)
            failed += 1
            continue
        except Exception as e:                      # the other files can still be read
            print(f"{f}: something went wrong while reading this file ({type(e).__name__}: {e})", file=sys.stderr)
            failed += 1
            continue
        restored = restore(doc)
        paths = save(doc, a.out, ("json", "csv") if a.format == "both" else (a.format,), taken)
        langs = ", ".join(sorted({LANGUAGES.get(p.language, p.language) for p in doc.pages}))
        print(f"\n{f.name}: {len(doc.pages)} page(s), {langs}, {doc.seconds['total']:.1f} s")
        if restored:
            print(f"  {restored} of your earlier corrections were put back")
        for k, v in doc.fields.items():
            print(f"  {k:16} {v.value}")
        print(f"  {sum(len(p.tables) for p in doc.pages)} table(s). Saved {len(paths)} file(s) in {a.out}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
