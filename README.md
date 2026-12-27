# Multilingual document intelligence

Reads photos, scans and PDFs in **Burmese, Thai, Japanese and English**, also mixed on one page, and saves the text, tables and
key fields as JSON or CSV. Everything runs on your own computer, on the CPU. No document leaves it.

## Set up

Built and tested with Python 3.12 on Windows. Needs about 3 GB for packages and 2.3 GB for models.

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt -e .
.venv\Scripts\python scripts\download_models.py
```

## Use

Web page, at http://127.0.0.1:8765:

```powershell
.venv\Scripts\docintel serve
```

Command line. Results go to `output\` unless you add `-o folder`:

```powershell
.venv\Scripts\docintel read samples\my_invoice_photo.jpg
```

| Option | What it does |
|---|---|
| `-l my` (`th`, `ja`, `en`) | Fix the language instead of detecting it line by line |
| `-f json` or `-f csv` | Save one format only |
| `--fast` | Smaller layout model and no LayoutLM |
| `--handwriting` | Use the handwriting readers (slow). Handwritten Burmese is usually noticed without it |
| `--no-clean` | Skip the image corrections |

From Python:

```python
from docintel.pipeline import process_file
doc = process_file("samples/th_invoice_photo.jpg")
doc.fields["total"].value        # 3798.5
doc.pages[0].tables[0].grid()    # rows of text
```

## Correcting the text

In the web app, click a line on the picture or in the Text tab, or choose **Correct** next to a field. The line is shown enlarged above a text
box. Enter saves and opens the next line, Escape cancels. Saving without a change marks the line as checked. **Remove line** is for marks that
are not text. The fields, tables, JSON and CSV all use the corrected text, and the exports also keep what the reader first saw.

Each correction is saved in `corrections/` as a picture of the line and a small JSON file. Nothing is sent anywhere. Reading the same file again,
in the app or on the command line, puts the corrections back. They are also examples a reader could later be trained on; that is not built yet.
The folder holds parts of your documents, so treat it as private. Delete it to forget every correction.

## How it works

| Step | File | Technology |
|---|---|---|
| Remove specks, find the page, flatten perspective, reduce noise, even out light, turn upright, deskew | `preprocess.py` | OpenCV, PP-LCNet (orientation) |
| Find titles, paragraphs, tables, figures | `engines.py` | PP-DocLayoutV3 |
| Table rows and columns, merged cells | `tables.py` | OpenCV for drawn lines, text alignment for borderless tables |
| Find lines and read them | `recognize.py` | PaddleOCR PP-OCRv6 (English, Japanese), PP-OCRv5 Thai, PG-OCR (Burmese) |
| Handwriting | `surya.py`, `trocr.py` | Surya OCR fine-tuned for Burmese (run by llama.cpp), TrOCR (English), Thai-TrOCR |
| Number, dates, customer, total and so on | `fields.py`, `normalize.py` | Label dictionary in four languages |
| Check and complete fields on English pages | `layoutlm.py` | LayoutLM document question answering |
| Corrections made in the app | `corrections.py` | |
| Save | `export.py` | JSON, CSV |

Each line is read by every reader that could suit it, and the best supported result wins, which is how mixed pages work.
Values are normalised: `15 มีนาคม 2569`, `令和8年3月15日` and `၁၅-၃-၂၀၂၆` all become `2026-03-15`, and `၄၉,၀၀၀ ကျပ်` becomes `49000` with currency `MMK`.

### Why these choices

- **PaddleOCR has no Burmese model**, and there is no public Burmese TrOCR. Three Burmese readers were compared on the same line crops:
  PG-OCR made 1.4% character errors, solstone 4 to 5%, Tesseract 14 to 27%. Adding a small margin around each line brought PG-OCR to 0.2%.
- **TrOCR is not used for print.** On 12 uncertain printed Thai lines it fixed one, broke two and once invented a sentence.
  On 16 handwritten English lines it did better than PaddleOCR (3.2% against 4.0%), so it is a separate mode. Combining the two, as
  `--handwriting` does, took a page of 8 of those lines from 4.6% to 1.9%.
- **Handwritten Burmese has its own reader.** PG-OCR only knows print. When its average confidence on a page is under 0.8 (print scores 0.95
  or more, handwriting about 0.6), Surya Burmese reads the page instead. It can get stuck repeating itself, so that is detected, cut off,
  and the remaining rows are tried once more on their own.
- **Burmese numbers are read twice.** PG-OCR can drop a digit and still be fully confident. On 85 number lines, PG-OCR and solstone never
  agreed on a wrong number, so when they differ the value is marked for checking.
- **LayoutLM only runs on English pages** because the model was trained on English. The label dictionary covers all four languages.

## Accuracy

Measured end to end on the 9 sample documents, each as a clean scan and as a simulated phone photo (tilted, shadowed, noisy):

| Character errors | Scan | Photo |
|---|---|---|
| English | 0.0% | 0.0% |
| Japanese | 0.0% | 0.0% |
| Thai | 0.2% | 0.8% |
| Burmese | 0.4% | 0.9% |

| Exactly right | Scan | Photo |
|---|---|---|
| Fields | 23 of 23 | 22 of 23 |
| Table cells | 96 of 96 | 95 of 96 |

The one missed field is a Burmese date on a photo, where a digit was dropped. It is reported as unreadable, not as a wrong date.
A page took 12 to 24 seconds on a busy Ryzen 7 laptop with no graphics card, plus loading time for the first page.

### Burmese handwriting

| Character errors, spaces and full stops ignored | PG-OCR (print reader) | Surya Burmese |
|---|---|---|
| One neat handwritten page, 22 lines | 61% | 6% |
| 25 sentences by 25 other writers (Burmese Handwritten Sentence Dataset), model alone | 56% | 22% |

The page was compared with a transcription made by Claude, not by its writer, so that figure is approximate. Handwriting is never reported with
more than 0.8 confidence, because the model claims 0.95 even for lines with mistakes.

Run it yourself:

```powershell
.venv\Scripts\python scripts\evaluate.py
```

**Read these numbers with care.** The samples are generated pages with clear fonts, and the "photos" are simulated. The label dictionary
and the Burmese margin were tuned while looking at them. Expect more errors on real creased, faded or handwritten paper. Test on your own
documents before relying on it, and check amounts: a wrong digit can still come with high confidence.

## Limits

- Not tested on real handwriting in Thai. There is no handwriting reader for Japanese.
- Handwritten Burmese needs checking: roughly 1 character in 5 can be wrong for an average writer. Fractions, small side notes, sideways
  text and handwriting inside ruled tables still go to the print reader and are mostly wrong.
- The Surya weights are free for research, personal use and small companies only. Read their licence before commercial use.
- Fields suit invoices, receipts and similar forms. Add labels in `LABELS` in `docintel/fields.py`.
- Burmese text must be modern Unicode print. Old Zawgyi-font documents have not been tested.
- A line that was not found at all cannot be added in the app; only lines with a box can be corrected.
- Corrections come back only for the same file. A new photo of the same page counts as a new document.
- Dates such as `03/04/2026` are read as day first.
- The web app has no login. It listens on this computer only, so do not expose it to a network as it is.

## Tests

```powershell
.venv\Scripts\python -m pytest
```

## Licences

Models keep their own licences: PaddleOCR, PG-OCR Burmese, solstone and Thai-TrOCR are Apache-2.0, LayoutLM document QA is MIT. Check the TrOCR model
page before commercial use. The sample documents are invented.
