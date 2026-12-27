"""Find labelled values such as invoice number, dates and totals in any of the four languages.

Labels are matched with a little tolerance because one wrong vowel mark should not lose a field.
The value is taken from the same line after the label, then from the right, then from below.
"""
from __future__ import annotations
import re
from dataclasses import dataclass

from rapidfuzz import fuzz

from .normalize import digits, parse_amount, parse_currency, parse_date
from .types import Box, Line, rows_of

LABELS: dict[str, list[str]] = {
    "document_number": ["invoice no", "invoice number", "invoice #", "receipt no", "receipt number", "document no", "reference no",
                        "เลขที่", "เลขที่ใบแจ้งหนี้", "เลขที่เอกสาร", "เลขที่ใบเสร็จ", "請求書番号", "請求番号", "領収書番号", "伝票番号", "文書番号",
                        "ပြေစာအမှတ်", "ဘောက်ချာအမှတ်", "ငွေတောင်းခံလွှာအမှတ်", "စာအမှတ်"],
    "date": ["date", "invoice date", "issue date", "date of issue", "วันที่", "วันที่ออก", "ลงวันที่", "発行日", "請求日", "日付",
             "ရက်စွဲ", "နေ့စွဲ", "ထုတ်ပေးသည့်ရက်စွဲ"],
    "due_date": ["due date", "payment due", "pay by", "ครบกำหนดชำระ", "วันครบกำหนด", "กำหนดชำระ", "支払期限", "お支払期限", "支払期日",
                 "ပေးချေရမည့်ရက်", "နောက်ဆုံးရက်"],
    "seller": ["from", "seller", "supplier", "vendor", "ผู้ขาย", "ผู้ออกใบแจ้งหนี้", "請求元", "発行者", "ရောင်းသူ"],
    "buyer": ["bill to", "billed to", "customer", "buyer", "sold to", "ลูกค้า", "ผู้ซื้อ", "ชื่อลูกค้า", "請求先", "お客様名", "ဝယ်သူ", "ဝယ်သူအမည်"],
    "tax_id": ["tax id", "vat no", "tax registration no", "เลขประจำตัวผู้เสียภาษี", "登録番号", "အခွန်မှတ်ပုံတင်အမှတ်"],
    "phone": ["phone", "tel", "telephone", "โทรศัพท์", "โทร", "เบอร์โทร", "電話番号", "電話", "TEL", "ဖုန်း", "ဖုန်းနံပါတ်"],
    "email": ["email", "e-mail", "อีเมล", "メール", "メールアドレス", "အီးမေးလ်"],
    "subtotal": ["subtotal", "sub total", "รวมเงิน", "รวมเป็นเงิน", "小計", "ခွဲစုစုပေါင်း"],
    "tax": ["tax", "vat", "sales tax", "gst", "ภาษีมูลค่าเพิ่ม", "ภาษี", "消費税", "税額", "အခွန်", "ကုန်သွယ်လုပ်ငန်းခွန်"],
    "total": ["total", "total due", "amount due", "grand total", "total amount", "balance due", "ยอดรวมทั้งสิ้น", "ยอดรวม", "รวมทั้งสิ้น",
              "จำนวนเงินรวมทั้งสิ้น", "合計", "合計金額", "ご請求金額", "請求金額", "総額", "စုစုပေါင်း", "စုစုပေါင်းငွေ", "ကျသင့်ငွေစုစုပေါင်း"],
}
DATES, MONEY = {"date", "due_date"}, {"subtotal", "tax", "total"}
TEXT = {"seller", "buyer"}


@dataclass
class Field:
    key: str
    value: str | float | None         # None: the label was found but its value could not be understood
    text: str
    confidence: float
    source: str
    box: Box | None = None
    page: int | None = None

    def to_dict(self) -> dict:
        return {"value": self.value, "text": self.text, "confidence": round(self.confidence, 3), "source": self.source,
                "box": [round(v) for v in self.box] if self.box else None, "page": self.page}


def _norm(s: str) -> str:
    s = digits(s).lower()
    s = re.sub(r"\(?\d+(?:\.\d+)?\s*%\)?", "", s)
    return re.sub(r"[\s:.\-_()]+", "", s)


_LOOKUP = [(key, _norm(w)) for key, words in LABELS.items() for w in words]


def match_label(text: str) -> tuple[str, float] | None:
    n = _norm(text)
    if not n or len(n) > 32:
        return None
    best = None
    for key, w in _LOOKUP:
        s = 100.0 if n == w else fuzz.ratio(n, w) if min(len(n), len(w)) >= 4 else 0.0
        if s >= 80 and (best is None or s > best[1]):
            best = (key, s)
    return (best[0], best[1] / 100) if best else None


def clean_value(key: str, text: str) -> str | float | None:
    """Return the typed value, or None when the text cannot be a value for this field."""
    t = text.strip(" :：-")
    if not t:
        return None
    if key in DATES:
        return parse_date(t)
    if key in MONEY:
        return parse_amount(t)
    if key == "document_number":
        t = re.sub(r"\s+", "", digits(t))
        return t if re.search(r"\d", t) and len(t) <= 40 else None
    if key == "tax_id":
        t = digits(t)
        return t if len(re.findall(r"\d", t)) >= 6 else None
    if key == "phone":
        t = digits(t)
        return t if 6 <= len(re.findall(r"\d", t)) <= 15 else None
    if key == "email":
        t = t.replace(" ", "")
        return t if re.fullmatch(r"[^@]+@[^@]+\.[^@]+", t) else None
    return t if len(t) <= 80 and not match_label(t) else None


def _split_inline(text: str):
    """Yield (label, value) splits such as 'Date: 1 May 2026' or 'Total 95.00'."""
    if m := re.match(r"^(.{1,40}?)\s*[:：]\s*(.+)$", text):
        yield m[1], m[2]
    words = text.split()
    for i in range(min(4, len(words) - 1), 0, -1):
        yield " ".join(words[:i]), " ".join(words[i:])


def extract_fields(lines: list[Line], skip: list[Box] = ()) -> dict[str, Field]:
    """`skip` holds item tables: a column headed 'Amount' is not the document total."""
    from .types import inside
    lines = [l for l in lines if l.text and not any(inside(l.box, s) > 0.6 for s in skip)]
    found: dict[str, Field] = {}

    def put(key, value, text, conf, label_score, box):
        c = conf * label_score
        old = found.get(key)
        # Totals: the last line wins, since 'Total' is often printed again after tax.
        if old is None or c > old.confidence + 0.05 or (key == "total" and box[1] > old.box[1]):
            found[key] = Field(key, value, text.strip(" :："), c, "labels", box)

    rows = rows_of(lines)
    for ri, row in enumerate(rows):
        for ci, l in enumerate(row):
            hit = match_label(l.text)
            if hit:
                key, s = hit
                cands = row[ci + 1:ci + 2]
                if ri + 1 < len(rows):
                    h = l.box[3] - l.box[1]
                    cands = cands + [b for b in rows[ri + 1] if abs(b.box[0] - l.box[0]) < 2 * h and b.box[1] - l.box[3] < 1.5 * h]
                for v in cands:
                    val = clean_value(key, v.text)
                    if val is not None:
                        put(key, val, v.text, min(l.confidence, v.confidence), s, v.box)
                        break
                    if key in DATES and key not in found and len(re.findall(r"\d", digits(v.text))) >= 4:
                        found[key] = Field(key, None, v.text, 0.1, "labels", v.box)
                if key in found or s == 1.0:       # the whole line is the label, so there is nothing to split
                    continue
            for lab, val_text in _split_inline(l.text):
                hit = match_label(lab)
                if hit and (val := clean_value(hit[0], val_text)) is not None:
                    put(hit[0], val, val_text, l.confidence, hit[1], l.box)
                    break
    money = [found[k].text for k in ("total", "subtotal", "tax") if k in found] + [l.text for l in lines]
    cur = next(((c, t) for t in money if (c := parse_currency(t))), None)
    if cur and any(k in found for k in MONEY):  # a currency only means something next to an amount
        found["currency"] = Field("currency", cur[0], cur[1], found.get("total", next(iter(found.values()))).confidence, "labels", None)
    return found
