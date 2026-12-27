"""Score the pipeline against the sample ground truth.

python scripts/evaluate.py [--fast] [--only en_invoice,th_letter] [--kind scan|photo]
CER is character edits divided by true characters (spaces ignored). Lines are matched by position on the page.
"""
from __future__ import annotations
import argparse, json, re, sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from rapidfuzz.distance import Levenshtein

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from docintel.config import Settings                                 # noqa: E402
from docintel.pipeline import load_pages, process                     # noqa: E402
from docintel import preprocess                                       # noqa: E402

norm = lambda s: re.sub(r"\s", "", s).replace("：", ":").replace("ํา", "ำ")


def page_matrix(photo_h: np.ndarray, steps_img: np.ndarray, cfg: Settings) -> np.ndarray:
    c = preprocess.clean(steps_img, perspective=cfg.perspective, denoise=cfg.denoise, deskew=cfg.deskew)
    return c.matrix @ photo_h


def score(name: str, kind: str, cfg: Settings) -> dict:
    gt = json.loads((ROOT / "samples" / f"{name}.json").read_text(encoding="utf-8"))
    f = ROOT / "samples" / (f"{name}_scan.png" if kind == "scan" else f"{name}_photo.jpg")
    data = f.read_bytes()
    doc = process(data, f.name, cfg)
    p = doc.pages[0]
    M = page_matrix(np.eye(3) if kind == "scan" else np.array(gt["photo_homography"]), load_pages(data, f.name, cfg)[0], cfg)
    boxes = []
    for l in gt["lines"]:
        x0, y0, x1, y1 = l["box"]
        q = cv2.perspectiveTransform(np.float32([[[x0, y0]], [[x1, y0]], [[x1, y1]], [[x0, y1]]]), M)[:, 0]
        boxes.append((*q.min(0), *q.max(0)))
    got, extra = defaultdict(list), []
    for l in p.lines:
        cx, cy = (l.box[0] + l.box[2]) / 2, (l.box[1] + l.box[3]) / 2
        hit = [i for i, b in enumerate(boxes) if b[0] - 6 <= cx <= b[2] + 6 and b[1] <= cy <= b[3]]
        (got[min(hit, key=lambda i: abs((boxes[i][1] + boxes[i][3]) / 2 - cy))] if hit else extra).append(l)
    cer, errors = defaultdict(lambda: [0, 0]), []
    for i, l in enumerate(gt["lines"]):
        read = "".join(x.text for x in sorted(got[i], key=lambda x: x.box[0]))
        a, b = norm(l["text"]), norm(read)
        n = Levenshtein.distance(a, b)
        cer[l["lang"]][0] += n
        cer[l["lang"]][1] += len(a)
        if n:
            errors.append((l["text"], read, [(x.engine, round(x.confidence, 2)) for x in got[i]]))
    for l in extra:
        cer[gt["lang"]][0] += len(norm(l.text))
        errors.append(("(nothing here)", l.text, [(l.engine, round(l.confidence, 2))]))
    want = gt["fields"]
    have = {k: doc.fields[k].value if k in doc.fields else None for k in want}
    wrong = {k: (v, have[k]) for k, v in want.items() if (norm(str(v)) != norm(str(have[k])))}
    cells = None
    if gt["cells"]:
        g = p.tables[0].grid() if p.tables else []
        shape = (len(g), len(g[0]) if g else 0) == (len(gt["cells"]), len(gt["cells"][0]))
        flat = [c for r in gt["cells"] for c in r]
        cells = (sum(norm(a) == norm(b) for a, b in zip(flat, [c for r in g for c in r])) if shape else 0, len(flat), len(p.tables))
    return dict(name=name, kind=kind, cer={k: tuple(v) for k, v in cer.items()}, errors=errors, fields=(len(want) - len(wrong), len(want)),
                wrong=wrong, cells=cells, seconds=doc.seconds, language=p.language)


def report(rows: list[dict], show: bool = True) -> None:
    tot, fl, ce = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
    for r in rows:
        for k, (a, b) in r["cer"].items():
            tot[k, r["kind"]][0] += a; tot[k, r["kind"]][1] += b
        fl[r["kind"]][0] += r["fields"][0]; fl[r["kind"]][1] += r["fields"][1]
        if r["cells"]:
            ce[r["kind"]][0] += r["cells"][0]; ce[r["kind"]][1] += r["cells"][1]
        if show:
            print(f"{r['name']}/{r['kind']} [{r['language']}] fields {r['fields']} cells {r['cells']} {r['seconds']['total']:.1f}s", r["wrong"] or "")
            for e in r["errors"]:
                print("     ", *e, sep="  ")
    print("\nCharacter error rate")
    for (k, kind), (a, b) in sorted(tot.items()):
        print(f"  {k:3} {kind:6} {100 * a / b:5.1f}%   ({a} of {b})")
    for title, d in (("Fields correct", fl), ("Table cells exactly right", ce)):
        print(title, {k: f"{a}/{b}" for k, (a, b) in d.items()})


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--only")
    ap.add_argument("--kind", choices=["scan", "photo"])
    a = ap.parse_args()
    names = a.only.split(",") if a.only else sorted(p.stem for p in (ROOT / "samples").glob("*.json"))
    cfg = Settings(fast_layout=a.fast, use_layoutlm=not a.fast)
    report([score(n, k, cfg) for n in names for k in ([a.kind] if a.kind else ["scan", "photo"])])
