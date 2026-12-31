"""Turn local digits, dates and money into plain values."""
from __future__ import annotations
import re
import unicodedata
from datetime import date

_DIGITS = str.maketrans("၀၁၂၃၄၅၆၇၈၉๐๑๒๓๔๕๖๗๘๙", "01234567890123456789")

_MONTHS: dict[str, int] = {}
for names in (
    "january february march april may june july august september october november december",
    "มกราคม กุมภาพันธ์ มีนาคม เมษายน พฤษภาคม มิถุนายน กรกฎาคม สิงหาคม กันยายน ตุลาคม พฤศจิกายน ธันวาคม",
    "ม.ค. ก.พ. มี.ค. เม.ย. พ.ค. มิ.ย. ก.ค. ส.ค. ก.ย. ต.ค. พ.ย. ธ.ค.",
    "ဇန်နဝါရီ ဖေဖော်ဝါရီ မတ် ဧပြီ မေ ဇွန် ဇူလိုင် ဩဂုတ် စက်တင်ဘာ အောက်တိုဘာ နိုဝင်ဘာ ဒီဇင်ဘာ",
):
    _MONTHS.update({n: i + 1 for i, n in enumerate(names.split())})
_ERAS = {"令和": 2018, "平成": 1988, "昭和": 1925}

CURRENCIES = [
    ("THB", r"฿|บาท|THB|baht"), ("JPY", r"[¥￥]|円|JPY|yen"), ("MMK", r"ကျပ်|MMK|\bKs\b|kyat"),
    ("SGD", r"(?<![A-Z])S\$|SGD"), ("USD", r"US\$|USD|(?<![A-Z])\$"), ("EUR", r"€|EUR"), ("GBP", r"£|GBP"),
]


def digits(text: str) -> str:
    """Half-width, ASCII digits. NFKC is limited to full-width forms because it would split Thai sara am."""
    text = "".join(unicodedata.normalize("NFKC", c) if "\uff00" <= c <= "\uffef" else c for c in text)
    return text.translate(_DIGITS)


def _iso(y: int, m: int, d: int) -> str | None:
    if y < 100:                      # 69 is the Thai year 2569, 98 is 1998 and 26 is 2026
        y += 2000 if y < 60 else 2500 if y < 80 else 1900
    if 2400 <= y <= 2700:            # Thai Buddhist year
        y -= 543
    try:
        return date(y, m, d).isoformat() if 1900 <= y <= 2100 else None
    except ValueError:
        return None


def _month(word: str) -> int | None:
    w = word.lower().strip()
    if w in _MONTHS:
        return _MONTHS[w]
    if w.isascii():
        w = w.rstrip(".")
        return next((v for k, v in _MONTHS.items() if k.isascii() and len(w) >= 3 and k.startswith(w)), None)
    from rapidfuzz import process, fuzz
    hit = process.extractOne(w, list(_MONTHS), scorer=fuzz.ratio, score_cutoff=80)
    return _MONTHS[hit[0]] if hit else None


def parse_date(text: str) -> str | None:
    """ISO date, or None. Numeric day/month order is read as day first unless that is impossible."""
    t = digits(text)
    if m := re.search(r"(令和|平成|昭和)\s*(\d{1,2}|元)\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})", t):
        return _iso(_ERAS[m[1]] + (1 if m[2] == "元" else int(m[2])), int(m[3]), int(m[4]))
    if m := re.search(r"(\d{4})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})", t):
        return _iso(*map(int, m.groups()))
    if m := re.search(r"\b(\d{4})\s*[-/.]\s*(\d{1,2})\s*[-/.]\s*(\d{1,2})\b", t):
        return _iso(*map(int, m.groups()))
    if m := re.search(r"\b(\d{1,2})\s*[-/.]\s*(\d{1,2})\s*[-/.]\s*(\d{4}|\d{2})\b", t):
        d, mo, y = map(int, m.groups())
        return _iso(y, mo, d) or _iso(y, d, mo)
    if m := re.search(r"(\d{1,2})(?:st|nd|rd|th)?\s*([^\d\s,]+(?:\.[^\d\s,]+)*)\s*,?\s*(?:พ\.?ศ\.?\s*)?(\d{4}|\d{2})(?![\d:])", t):
        if mo := _month(m[2]):
            return _iso(int(m[3]), mo, int(m[1]))
    if m := re.search(r"([A-Za-z]{3,9})\.?\s+(\d{1,2})(?:st|nd|rd|th)?\s*,?\s+(\d{4})", t):
        if mo := _month(m[1]):
            return _iso(int(m[3]), mo, int(m[2]))
    return None


def parse_amount(text: str) -> float | None:
    t = re.sub(r"\d+(?:\.\d+)?\s*%", " ", digits(text))
    if m := re.search(r"(?<![\d.,])-?\d{1,3}(?:\.\d{3})*,\d{2}(?![\d.,])", t):                  # 1.234,50 as written in much of Europe
        return float(m[0].replace(".", "").replace(",", "."))
    hits = re.findall(r"-?\d{1,3}(?:[,，]\s?\d{3})+(?:\.\d+)?|-?\d+(?:\.\d+)?", t)
    return float(re.sub(r"[,，\s]", "", hits[-1])) if hits else None


def parse_currency(text: str) -> str | None:
    return next((c for c, p in CURRENCIES if re.search(p, text, re.I)), None)
