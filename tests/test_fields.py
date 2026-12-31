import pytest
from docintel.fields import extract_fields, match_label
from docintel.normalize import digits, parse_amount, parse_currency, parse_date
from docintel.types import Line


@pytest.mark.parametrize("text,want", [
    ("15 March 2026", "2026-03-15"), ("Mar 5, 2026", "2026-03-05"), ("15 มีนาคม 2569", "2026-03-15"),
    ("๑๕ มี.ค. ๒๕๖๙", "2026-03-15"), ("2026年3月15日", "2026-03-15"), ("令和8年3月15日", "2026-03-15"),
    ("၁၅-၃-၂၀၂၆", "2026-03-15"), ("03/15/2026", "2026-03-15"), ("2026-13-45", None), ("no date here", None),
    ("31/02/2026", None), ("15/3/69", "2026-03-15"), ("15 มี.ค. 69", "2026-03-15"), ("31/12/26", "2026-12-31"), ("1/5/98", "1998-05-01"),
    ("1 May 10:30", None),
])
def test_dates(text, want):
    assert parse_date(text) == want


@pytest.mark.parametrize("text,want", [
    ("USD 198.00", 198.0), ("3,798.50 บาท", 3798.5), ("22,440円", 22440.0), ("၄၉,၀၀၀ ကျပ်", 49000.0),
    ("￥１，２００", 1200.0), ("Tax 10% 18.00", 18.0), ("-5.00", -5.0), ("none", None),
    ("1.234,50 €", 1234.5), ("12,50", 12.5), ("1,234,567.89", 1234567.89),
])
def test_amounts(text, want):
    assert parse_amount(text) == want


def test_digits_keep_thai_vowels():
    assert digits("จำนวน ๑๒") == "จำนวน 12"      # sara am must stay one character


@pytest.mark.parametrize("t,c", [("3 บาท", "THB"), ("¥500", "JPY"), ("၅၀၀ ကျပ်", "MMK"), ("$5", "USD"), ("US$ 5", "USD"), ("S$ 5", "SGD"), ("HK$ 5", None), ("5", None)])
def test_currency(t, c):
    assert parse_currency(t) == c


@pytest.mark.parametrize("text,key", [
    ("Invoice Date:", "date"), ("ครบกำหนดชำระ:", "due_date"), ("消費税 10%", "tax"), ("စုစုပေါင်း", "total"),
    ("Subtotal", "subtotal"), ("ภาษีมูลค่าเพิม 7%", "tax"), ("Description", None), ("Opening hours", None),
])
def test_labels(text, key):
    hit = match_label(text)
    assert (hit[0] if hit else None) == key


def L(text, x, y, w=150, h=30):
    return Line(text, 0.95, "en", "t", (x, y, x + w, y + h))


def test_value_right_below_and_inline():
    f = extract_fields([L("Invoice No", 0, 0), L("A-17", 300, 2), L("Bill To", 0, 60), L("Oak School", 0, 95), L("Date: 1 May 2026", 0, 150)])
    assert f["document_number"].value == "A-17" and f["buyer"].value == "Oak School" and f["date"].value == "2026-05-01"


def test_last_total_wins_and_table_is_skipped():
    f = extract_fields([L("Total", 0, 0), L("5.00", 300, 0), L("Total", 0, 500), L("180.00", 300, 500), L("Total", 0, 700), L("$198.00", 300, 700)],
                       skip=[(0, -10, 600, 60)])
    assert f["total"].value == 198.0 and f["currency"].value == "USD"


def test_label_is_not_taken_as_a_name():
    assert "buyer" not in extract_fields([L("Bill To", 0, 0), L("Phone", 300, 0)])


def test_empty():
    assert extract_fields([]) == {}


def test_unreadable_date_is_reported_not_dropped():
    f = extract_fields([L("ရက်စွဲ:", 0, 0), L("၁၅-၃၂၀၆", 300, 0)])
    assert f["date"].value is None and f["date"].text == "၁၅-၃၂၀၆" and f["date"].confidence < 0.5
