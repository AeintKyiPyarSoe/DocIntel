"""Read detected lines, choosing the right recogniser for each one so languages can be mixed on a page."""
from __future__ import annotations
import re
from collections import Counter

import cv2
import numpy as np
from rapidfuzz import fuzz

from . import engines
from .config import Settings
from .types import Box, Line

_SCRIPTS = [("my", re.compile(r"[\u1000-\u109f\uaa60-\uaa7f]")), ("th", re.compile(r"[\u0e00-\u0e7f]")),
            ("ja", re.compile(r"[\u3040-\u30ff\u3400-\u9fff]")), ("en", re.compile(r"[A-Za-z]"))]
# Simplified Chinese shapes that Japanese never uses. The main model knows both scripts and sometimes mixes them.
_TO_JA = str.maketrans(
    "电话号码请书发币价额单数纸银签齐东车门间问题时员务业实个们说记访费资开关级红经给结约线终组练细绍统绩续维买卖贩财货质购贸贺赛"
    "长张门闻阅飞马鱼鸟龙齿语读课调谈议证设评词译试该详误谢让讲论许诉识订计认图书馆园围国铁钱钟针钢镜录错键",
    "電話号碼請書発幣価額単数紙銀簽斉東車門間問題時員務業実個們説記訪費資開関級紅経給結約線終組練細紹統績続維買売販財貨質購貿賀賽"
    "長張門聞閲飛馬魚鳥竜歯語読課調談議証設評詞訳試該詳誤謝譲講論許訴識訂計認図書館園囲国鉄銭鐘針鋼鏡録錯鍵")


def script_of(text: str) -> str | None:
    n = Counter({k: len(p.findall(text)) for k, p in _SCRIPTS})
    for k in ("my", "th", "ja"):
        if n[k] and n[k] >= 0.25 * max(1, sum(n.values())):
            return k
    return "en" if n["en"] else None


def tidy(text: str, role: str) -> str:
    text = " ".join(text.split())
    if role == "th":
        text = text.replace("\u0e4d\u0e32", "\u0e33")                       # two code points -> sara am
    if role == "my":                                                        # letter wa printed inside a number is a zero
        text = re.sub(r"(?<![\u1000-\u103f])[၀-၉ဝ][၀-၉ဝ,.\-/:]*(?![\u1000-\u103f])",
                      lambda m: m[0].replace("ဝ", "၀") if re.search("[၀-၉]", m[0]) else m[0], text)
    return text


def crop_line(img: np.ndarray, box: Box, bounds: Box | None = None) -> np.ndarray:
    """Cut out a line, growing up or down until blank paper so stacked vowels and tone marks are not cut off."""
    H, W = img.shape[:2]
    bx0, by0, bx1, by1 = bounds or (0, 0, W, H)
    x0, x1 = int(max(bx0, box[0] - 3)), int(min(bx1, box[2] + 3))
    y0, y1 = int(max(by0, box[1])), int(min(by1, box[3]))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return np.full((32, 32, 3), 255, np.uint8)
    reach = int(0.3 * (y1 - y0))
    top, bot = int(max(by0, y0 - reach)), int(min(by1, y1 + reach))
    g = cv2.cvtColor(img[top:bot, x0:x1], cv2.COLOR_BGR2GRAY)
    lo, hi = np.percentile(g, 1), np.percentile(g, 90)
    ink = (g < (lo + hi) / 2).any(1) if hi - lo > 40 else np.zeros(len(g), bool)
    a, b = y0 - top, y1 - top - 1
    while a > 0 and ink[a]:
        a -= 1
    while b < len(ink) - 1 and ink[b]:
        b += 1
    rows = np.flatnonzero(ink[a:b + 1])
    if len(rows):
        a, b = a + rows[0], a + rows[-1]
    pad = max(3, int(0.08 * (b - a)))
    a, b = max(0, a - pad), min(len(ink) - 1, b + pad)
    return img[top + a:top + b + 1, x0:x1]


def _score(role: str, text: str, conf: float, prior: dict[str, float]) -> float:
    if not text:
        return 0.0
    s = script_of(text)
    if role in ("th", "my") and s != role:          # plain Latin or digits: the main model reads those best
        return conf - (0.05 if role == "th" else 0.2)
    if role == "my" and re.fullmatch(r"[၀-၉ဝ\s,.:/\-]+", text):       # its confidence may have been capped by the digit check
        conf = max(conf, 0.75)
    return conf + 0.3 * prior.get(s or "", 0.0)


def read_lines(img: np.ndarray, boxes: list[Box], bounds: list[Box | None], cfg: Settings) -> tuple[list[Line], str]:
    crops = [crop_line(img, b, c) for b, c in zip(boxes, bounds)]
    got: list[dict[str, tuple[str, float]]] = [{} for _ in crops]

    def run(role: str, ids: list[int]) -> None:
        ids = [i for i in ids if role not in got[i]]
        for i, (t, c) in zip(ids, engines.recognize(role, [crops[i] for i in ids])):
            got[i][role] = (tidy(t, role), c)

    everyone = list(range(len(crops)))
    prior: dict[str, float] = {}

    def pick(i: int) -> str:
        return max(got[i], key=lambda r: _score(r, *got[i][r], prior))

    if cfg.language == "auto":
        run("main", everyone)
        unsure = [i for i in everyone if got[i]["main"][1] < 0.92]
        for role in ("th", "my"):
            run(role, unsure)
        votes = Counter()
        for i in everyone:
            r = pick(i)
            t, c = got[i][r]
            if (s := script_of(t)) and c > 0.6:
                votes[s] += len(t) * c
        total = sum(votes.values()) or 1
        prior = {k: v / total for k, v in votes.items()}
        # A page that has Thai or Burmese needs that reader everywhere: Burmese digits look like Latin letters.
        for role in ("th", "my"):
            if prior.get(role, 0) > 0.05:
                run(role, everyone)
    elif cfg.language in ("th", "my"):
        run(cfg.language, everyone)
        prior = {cfg.language: 1.0}
        if cfg.language == "my":
            run("main", [i for i in everyone if got[i]["my"][1] < 0.9])
    else:
        run("main", everyone)
        prior = {cfg.language: 1.0}

    page = cfg.language if cfg.language != "auto" else max(prior, key=prior.get) if prior else "en"
    lines = []
    for i, b in enumerate(boxes):
        r = pick(i)
        text, conf = got[i][r]
        lang = script_of(text) or page
        if r == "main" and page == "ja":
            text = text.translate(_TO_JA)
        lines.append(Line(text, conf, lang, engines.engine_name(r), b))
    if cfg.handwriting:
        _read_handwriting(lines, crops)
    return lines, page


def _read_handwriting(lines: list[Line], crops: list[np.ndarray]) -> None:
    """Add TrOCR for handwritten English and Thai. On 16 handwritten test lines it beat PaddleOCR (3.2% against 4.0%
    character errors) but failed on different ones, so it must be confident and roughly agree to replace a reading:
    a generative reader can otherwise invent fluent text that is not on the page."""
    for lang in ("en", "th"):
        ids = [i for i, l in enumerate(lines) if l.language == lang and len(l.text) >= 3 and l.engine != engines.engine_name("my")]
        reader = engines.trocr(lang) if ids else None
        if reader is None:
            continue
        for i, (text, conf) in zip(ids, reader.read([crops[i] for i in ids])):
            text = tidy(text, lang)
            if conf >= 0.9 and fuzz.ratio(text, lines[i].text) >= 60:
                lines[i].text, lines[i].engine, lines[i].confidence = text, "TrOCR", conf
