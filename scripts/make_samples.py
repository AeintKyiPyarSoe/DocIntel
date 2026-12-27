"""Generate fictional sample documents with exact ground truth.

Pages are rendered with headless Edge/Chrome because Burmese and Thai need real text
shaping. For every page we store:
  <id>_scan.png    clean render
  <id>_photo.jpg   the same page as a tilted, shadowed, noisy phone photo
  <id>.json        text and box of every line, table cells, expected fields, homography
"""
from __future__ import annotations
import html, json, re, shutil, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

OUT = Path(__file__).resolve().parents[1] / "samples"
W, H = 1240, 1754
FONTS = {
    "en": "'Segoe UI', Arial", "th": "'Leelawadee UI', Tahoma",
    "ja": "'Yu Gothic', Meiryo", "my": "'Myanmar Text'",
}

DOCS = [
    dict(id="en_invoice", lang="en", title="INVOICE", seller="Harbour Lane Supplies Ltd.",
         kv=[("Invoice No", "INV-2026-0148"), ("Invoice Date", "15 March 2026"), ("Due Date", "14 April 2026"),
             ("Bill To", "Northfield Primary School"), ("Phone", "02-555-0142"), ("Email", "accounts@example.com")],
         table=[["No", "Description", "Qty", "Unit Price", "Amount"], ["1", "A4 copy paper, 80 gsm", "20", "4.50", "90.00"],
                ["2", "Whiteboard markers", "12", "1.25", "15.00"], ["3", "Desk lamp, white", "4", "18.75", "75.00"]],
         totals=[("Subtotal", "180.00"), ("Tax 10%", "18.00"), ("Total Due", "USD 198.00")], ruled=True,
         fields=dict(document_number="INV-2026-0148", date="2026-03-15", due_date="2026-04-14",
                     buyer="Northfield Primary School", total=198.0, currency="USD")),
    dict(id="th_invoice", lang="th", title="ใบแจ้งหนี้", seller="บริษัท สวนมะลิ จำกัด",
         kv=[("เลขที่", "TH-69-0032"), ("วันที่", "15 มีนาคม 2569"), ("ครบกำหนดชำระ", "14 เมษายน 2569"),
             ("ลูกค้า", "โรงเรียนบ้านทุ่งนา"), ("โทรศัพท์", "02-555-0177")],
         table=[["ลำดับ", "รายการ", "จำนวน", "ราคาต่อหน่วย", "จำนวนเงิน"], ["1", "กระดาษถ่ายเอกสาร", "20", "120.00", "2,400.00"],
                ["2", "ปากกาลูกลื่น", "50", "8.00", "400.00"], ["3", "สมุดบันทึก", "30", "25.00", "750.00"]],
         totals=[("รวมเงิน", "3,550.00"), ("ภาษีมูลค่าเพิ่ม 7%", "248.50"), ("ยอดรวมทั้งสิ้น", "3,798.50 บาท")], ruled=True,
         fields=dict(document_number="TH-69-0032", date="2026-03-15", due_date="2026-04-14",
                     buyer="โรงเรียนบ้านทุ่งนา", total=3798.5, currency="THB")),
    dict(id="ja_invoice", lang="ja", title="請求書", seller="株式会社みどり文具",
         kv=[("請求書番号", "JP-2026-071"), ("発行日", "2026年3月15日"), ("支払期限", "2026年4月14日"),
             ("請求先", "青空小学校"), ("電話番号", "03-5550-0118")],
         table=[["番号", "品名", "数量", "単価", "金額"], ["1", "コピー用紙", "20", "450", "9,000"],
                ["2", "ボールペン", "50", "120", "6,000"], ["3", "ノート", "30", "180", "5,400"]],
         totals=[("小計", "20,400"), ("消費税 10%", "2,040"), ("合計金額", "22,440円")], ruled=True,
         fields=dict(document_number="JP-2026-071", date="2026-03-15", due_date="2026-04-14",
                     buyer="青空小学校", total=22440.0, currency="JPY")),
    dict(id="my_invoice", lang="my", title="ငွေတောင်းခံလွှာ", seller="ရွှေပန်းခြံ ကုမ္ပဏီ",
         kv=[("ပြေစာအမှတ်", "၂၀၂၆-၀၀၄၅"), ("ရက်စွဲ", "၁၅-၃-၂၀၂၆"), ("ဝယ်သူ", "ပညာရေးကျောင်း"),
             ("ဖုန်း", "၀၉-၅၅၅၀၁၃၄")],
         table=[["စဉ်", "ပစ္စည်းအမည်", "အရေအတွက်", "ဈေးနှုန်း", "သင့်ငွေ"], ["၁", "စာရေးစက္ကူ", "၂၀", "၅၀၀", "၁၀,၀၀၀"],
                ["၂", "ဘောပင်", "၅၀", "၃၀၀", "၁၅,၀၀၀"], ["၃", "မှတ်စုစာအုပ်", "၃၀", "၈၀၀", "၂၄,၀၀၀"]],
         totals=[("စုစုပေါင်း", "၄၉,၀၀၀ ကျပ်")], ruled=True,
         fields=dict(document_number="2026-0045", date="2026-03-15", buyer="ပညာရေးကျောင်း", total=49000.0, currency="MMK")),
    dict(id="en_report", lang="en", title="Quarterly Library Report",
         paras=["This report covers visits, loans and new members between January and March. "
                "The reading room was closed for repairs during the second week of February.",
                "Loans rose in every month of the quarter, and most new members joined after the school visits in March."],
         table=[["Month", "Visits", "Loans", "New members"], ["January", "1,204", "863", "41"],
                ["February", "987", "902", "38"], ["March", "1,515", "1,120", "96"]], ruled=False, fields={}),
    dict(id="th_letter", lang="th", title="ประกาศจากห้องสมุด",
         paras=["ห้องสมุดจะปิดทำการเพื่อปรับปรุงอาคารตั้งแต่วันจันทร์ถึงวันศุกร์ของสัปดาห์หน้า สมาชิกสามารถคืนหนังสือได้ที่ตู้รับคืนด้านหน้าอาคารตลอดเวลา",
                "หากมีข้อสงสัยกรุณาติดต่อเจ้าหน้าที่ในเวลาทำการ ขอขอบคุณทุกท่านที่ให้ความร่วมมือ"], fields={}),
    dict(id="ja_letter", lang="ja", title="図書館からのお知らせ",
         paras=["来週の月曜日から金曜日まで、建物の改修工事のため図書館を休館いたします。本の返却は、正面入口にある返却ポストをいつでもご利用いただけます。",
                "ご不明な点がございましたら、開館時間内に職員までお問い合わせください。ご理解とご協力をお願いいたします。"], fields={}),
    dict(id="my_letter", lang="my", title="စာကြည့်တိုက် ကြေညာချက်",
         paras=["စာကြည့်တိုက်ကို ပြုပြင်ရန်အတွက် လာမည့်အပတ် တနင်္လာနေ့မှ သောကြာနေ့အထိ ပိတ်ထားပါမည်။ စာအုပ်များကို အဆောက်အအုံရှေ့ရှိ သေတ္တာတွင် အချိန်မရွေး ပြန်အပ်နိုင်ပါသည်။",
                "မေးမြန်းလိုသည်များရှိပါက ရုံးချိန်အတွင်း ဝန်ထမ်းများကို ဆက်သွယ်ပါ။ ပူးပေါင်းဆောင်ရွက်မှုအတွက် ကျေးဇူးတင်ပါသည်။"], fields={}),
    dict(id="mixed_notice", lang="mixed", title="Visitor Notice",
         lines=[("en", "Please sign in at the front desk."), ("th", "กรุณาลงชื่อที่เคาน์เตอร์ด้านหน้า"),
                ("ja", "受付でお名前をご記入ください。"), ("my", "ကျေးဇူးပြု၍ ဧည့်ကြိုကောင်တာတွင် လက်မှတ်ထိုးပါ။"),
                ("en", "Opening hours: 09:00 - 17:00"), ("th", "เวลาทำการ 09:00 - 17:00"),
                ("ja", "開館時間 09:00 - 17:00"), ("my", "ဖွင့်ချိန် ၀၉:၀၀ - ၁၇:၀၀")], fields={}),
]

MEASURE = """
const out=[];document.querySelectorAll('.t').forEach(el=>{
 const w=document.createTreeWalker(el,NodeFilter.SHOW_TEXT);let n,ls=[];
 while(n=w.nextNode()){for(const g of new Intl.Segmenter(undefined,{granularity:'grapheme'}).segment(n.data)){
  const r=document.createRange();r.setStart(n,g.index);r.setEnd(n,g.index+g.segment.length);
  const b=r.getBoundingClientRect();if(!b.height)continue;const m=(b.top+b.bottom)/2;
  let l=ls[ls.length-1];if(!l||Math.abs(l.m-m)>b.height*0.5){l={m:m,text:'',b:[b.left,b.top,b.right,b.bottom]};ls.push(l)}
  l.text+=g.segment;if(g.segment.trim())l.b=[Math.min(l.b[0],b.left),Math.min(l.b[1],b.top),Math.max(l.b[2],b.right),Math.max(l.b[3],b.bottom)];}}
 ls.forEach(l=>{if(l.text.trim())out.push({text:l.text.trim(),box:l.b,lang:el.lang||document.documentElement.lang,role:el.dataset.role||'text'})})});
const t=document.querySelector('table.grid');const p=document.createElement('pre');p.id='gt';
p.textContent=JSON.stringify({lines:out,table:t?(b=>[b.left,b.top,b.right,b.bottom])(t.getBoundingClientRect()):null});
p.style.display='none';document.body.appendChild(p);
"""


def page_html(d: dict) -> str:
    e = html.escape
    font = FONTS.get(d["lang"], "Arial")
    b = [f'<h1 class="t" data-role="title">{e(d["title"])}</h1>']
    if d.get("seller"):
        b.append(f'<p class="t seller">{e(d["seller"])}</p>')
    if d.get("kv"):
        b.append('<div class="kv">' + "".join(
            f'<div><span class="t k">{e(k)}:</span><span class="t v">{e(v)}</span></div>' for k, v in d["kv"]) + "</div>")
    b += [f'<p class="t para">{e(p)}</p>' for p in d.get("paras", [])]
    b += [f'<p class="t para" lang="{l}" style="font-family:{FONTS[l]}">{e(t)}</p>' for l, t in d.get("lines", [])]
    if d.get("table"):
        cls = "grid ruled" if d.get("ruled") else "grid plain"
        rows = "".join("<tr>" + "".join(f'<td><span class="t" data-role="cell">{e(c)}</span></td>' for c in r) + "</tr>" for r in d["table"])
        b.append(f'<table class="{cls}">{rows}</table>')
    if d.get("totals"):
        b.append('<div class="tot">' + "".join(
            f'<div><span class="t k">{e(k)}</span><span class="t v">{e(v)}</span></div>' for k, v in d["totals"]) + "</div>")
    return f"""<!doctype html><html lang="{d['lang']}"><meta charset="utf-8"><style>
*{{box-sizing:border-box}}body{{margin:0;width:{W}px;height:{H}px;overflow:hidden;background:#fff;color:#111;font:27px/1.75 {font}}}
main{{padding:110px 105px}}h1{{font-size:50px;line-height:1.6;margin:0 0 14px}}p{{margin:0 0 26px}}.seller{{font-size:31px;font-weight:600}}
.kv{{margin:26px 0 44px}}.kv>div{{display:flex;gap:26px;margin:7px 0}}.kv .k{{width:300px}}h1,p,.t{{width:fit-content}}.para{{max-width:1030px}}
table{{border-collapse:collapse;width:100%;margin:20px 0 34px}}td{{padding:9px 16px}}.ruled td{{border:2px solid #222}}
.plain tr:first-child td{{border-bottom:2px solid #222}}tr:first-child{{font-weight:600}}td:nth-child(n+3){{text-align:right}}
.tot{{margin-left:460px}}.tot>div{{display:flex;justify-content:space-between;margin:8px 0}}</style>
<body><main>{''.join(b)}</main><script>{MEASURE}</script></body></html>"""


def browser() -> str:
    for p in (r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Google\Chrome\Application\chrome.exe"):
        if Path(p).exists():
            return p
    for n in ("google-chrome", "chromium", "chromium-browser", "microsoft-edge"):
        if shutil.which(n):
            return shutil.which(n)
    sys.exit("Edge or Chrome is needed to regenerate the samples.")


def photo(img: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Simulate a phone photo. Returns the image and the page-to-photo homography."""
    rng = np.random.default_rng(seed)
    w, h = 1700, 2250
    j = lambda s: rng.uniform(-s, s, 2)
    dst = np.float32([np.array([240, 190]) + j(70), np.array([1450, 230]) + j(70),
                      np.array([1540, 2060]) + j(70), np.array([150, 2020]) + j(70)])
    M = cv2.getPerspectiveTransform(np.float32([[0, 0], [W, 0], [W, H], [0, H]]), dst)
    grain = cv2.GaussianBlur(rng.normal(0, 28, (h, w)).astype(np.float32), (0, 0), sigmaX=40, sigmaY=1.2) * 4
    desk = np.clip(np.stack([62 + grain, 84 + grain, 108 + grain], -1), 0, 255).astype(np.float32)
    page = cv2.warpPerspective(img, M, (w, h), flags=cv2.INTER_AREA).astype(np.float32)
    mask = cv2.warpPerspective(np.full(img.shape[:2], 255, np.uint8), M, (w, h)).astype(np.float32)[..., None] / 255
    out = desk * (1 - mask) + page * mask
    yy, xx = np.mgrid[0:h, 0:w]
    light = 1.0 - 0.38 * np.clip((xx / w * rng.uniform(.5, 1) + yy / h * rng.uniform(.5, 1)) / 1.6, 0, 1)
    out = cv2.GaussianBlur(out * light[..., None], (0, 0), 0.8) + rng.normal(0, 9, out.shape)
    sp = rng.random((h, w)); out[sp < .0015] = 10; out[sp > .9985] = 245
    return np.clip(out, 0, 255).astype(np.uint8), M


def build(args) -> str:
    i, d, exe = args
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        src, png = Path(tmp) / "p.html", Path(tmp) / "p.png"
        src.write_text(page_html(d), encoding="utf-8")
        base = [exe, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=1",
                f"--user-data-dir={tmp}/u", f"--window-size={W},{H}"]
        subprocess.run(base + [f"--screenshot={png}", src.as_uri()], capture_output=True, timeout=60)
        dom = subprocess.run(base + ["--dump-dom", src.as_uri()], capture_output=True, timeout=60).stdout.decode("utf-8")
        gt = json.loads(html.unescape(re.search(r'<pre id="gt"[^>]*>(.*?)</pre>', dom, re.S).group(1)))
        img = cv2.imdecode(np.fromfile(png, np.uint8), cv2.IMREAD_COLOR)
    page = np.full((H, W, 3), 255, np.uint8); hh, ww = min(H, img.shape[0]), min(W, img.shape[1]); page[:hh, :ww] = img[:hh, :ww]
    ph, M = photo(page, 100 + i)
    cv2.imencode(".png", page)[1].tofile(OUT / f"{d['id']}_scan.png")
    cv2.imencode(".jpg", ph, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(OUT / f"{d['id']}_photo.jpg")
    gt.update(id=d["id"], lang=d["lang"], title=d["title"], fields=d["fields"], cells=d.get("table"), ruled=d.get("ruled"), photo_homography=M.tolist())
    (OUT / f"{d['id']}.json").write_text(json.dumps(gt, ensure_ascii=False, indent=1), encoding="utf-8")
    return f"{d['id']}: {len(gt['lines'])} lines, screenshot {img.shape}"


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True); exe = browser()
    with ThreadPoolExecutor(4) as ex:
        for r in ex.map(build, [(i, d, exe) for i, d in enumerate(DOCS)]):
            print(r)
