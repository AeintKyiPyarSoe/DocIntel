# DocIntel

[![Windows app build](https://github.com/AeintKyiPyarSoe/DocIntel/actions/workflows/windows.yml/badge.svg)](https://github.com/AeintKyiPyarSoe/DocIntel/actions/workflows/windows.yml)
[![Tests](https://github.com/AeintKyiPyarSoe/DocIntel/actions/workflows/tests.yml/badge.svg)](https://github.com/AeintKyiPyarSoe/DocIntel/actions/workflows/tests.yml)
[![Latest release](https://img.shields.io/github/v/release/AeintKyiPyarSoe/DocIntel?label=release)](https://github.com/AeintKyiPyarSoe/DocIntel/releases/latest)
[![Licence: MIT](https://img.shields.io/github/license/AeintKyiPyarSoe/DocIntel?label=licence)](LICENSE)
[![Last commit](https://img.shields.io/github/last-commit/AeintKyiPyarSoe/DocIntel)](https://github.com/AeintKyiPyarSoe/DocIntel/commits/main)
[![Open issues](https://img.shields.io/github/issues/AeintKyiPyarSoe/DocIntel)](https://github.com/AeintKyiPyarSoe/DocIntel/issues)

[![Python 3.11, 3.12 or 3.13](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-3776AB?logo=python&logoColor=white)](#from-source)
[![Windows 10 or 11](https://img.shields.io/badge/Windows-10%20%7C%2011-0078D4)](#windows-app)
[![Languages: Burmese, Thai, Japanese and English](docs/badges/languages.svg)](#accuracy)
[![Documents stay on your computer](docs/badges/privacy.svg)](#how-it-works)

Reads photos, scans and PDFs in **Burmese, Thai, Japanese and English**, also mixed on one page, and saves the text, tables and
key fields as JSON or CSV. Everything runs on your own computer, without a graphics card. No document leaves it.

- **Four languages on one page**, detected line by line
- **Photos as well as scans**: perspective, shadows, noise and tilt are corrected first
- **Tables** with or without drawn lines, including merged cells
- **Fields** such as invoice number, dates, customer and total, with local dates and digits turned into plain values
- **Burmese handwriting**, noticed automatically
- **A web app** where you can check and correct every line

![The start page of the web app, with sample documents in all four languages](docs/start-page.png)

[Set up](#set-up) · [Use](#use) · [Output](#output) · [How it works](#how-it-works) · [Accuracy](#accuracy) · [Limits](#limits) · [Licence](#licence)

## Set up

### Windows app

You need 64-bit Windows 10 (1809 or later) or Windows 11, and about 4 GB of free disk space. You do not need Python or administrator rights.

1. Download `DocIntel-…-windows-x64-setup.exe` (about 310 MB) from the [latest release](https://github.com/AeintKyiPyarSoe/DocIntel/releases/latest)
   and run it. It is not signed, so Windows may warn about it: choose **More info**, then **Run anyway**.
2. Start **DocIntel** from the Start menu. The first start downloads 2.3 GB of models, so it takes a while. After that it works offline.
3. DocIntel opens in your browser. Keep its black window open while you use it, and close it to stop. If the page does not open, use the address
   that the window shows.

**Check the download** (optional). This should print the same code as `SHA256SUMS.txt` in the release:

```powershell
(Get-FileHash .\DocIntel-*-setup.exe).Hash.ToLower()
```

**Update** by running the installer of a newer release. Your models, results and corrections stay, because they are kept apart from the program in
`%LOCALAPPDATA%\DocIntel`. Uninstalling leaves that folder too, so delete it yourself if you no longer need them.

What changed in each version is in the [changelog](CHANGELOG.md).

### From source

You need Python 3.11, 3.12 or 3.13, about 3 GB for packages and 2.3 GB for models. The internet is only needed for this step.

DocIntel was built and tested with Python 3.12 on Windows. The packages also exist for Linux and for Macs with Apple silicon
(macOS 14 or later), but reading documents there has not been tested. Intel Macs are not supported.

**Windows**

```powershell
git clone https://github.com/AeintKyiPyarSoe/DocIntel.git
cd DocIntel
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt -e .
python scripts\download_models.py
```

If PowerShell says that running scripts is disabled, run `Set-ExecutionPolicy -Scope Process RemoteSigned` first. It applies to that window only.

**Linux and macOS**

```bash
git clone https://github.com/AeintKyiPyarSoe/DocIntel.git
cd DocIntel
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -e .
python scripts/download_models.py
```

For handwritten Burmese on Linux or macOS, also install [llama.cpp](https://github.com/ggml-org/llama.cpp) so that `llama-server` is on
your PATH. On Windows the download script does this for you. Everything else works without it.

Keep the `-e` in the install command: the models, samples and results live in the project folder.

## Use

### Web app

The Windows app opens it for you. From source, activate the environment as above and start it with:

```
docintel serve
```

Then open http://127.0.0.1:8765. Drop in a file, paste a picture or try one of the samples. `--port` picks another port.

### Command line

```
docintel read samples/my_invoice_photo.jpg
```

With the Windows app, use the installed program in place of `docintel`:

```powershell
& "$env:LOCALAPPDATA\Programs\DocIntel\DocIntel.exe" read photo.jpg -o results
```

You can give several files at once. Without `-o folder`, results go to the output folder [below](#folders).
Files with the same name, such as `bill.jpg` and `bill.pdf`, are saved as `bill` and `bill_2`.

| Option | What it does |
|---|---|
| `-l my` (`th`, `ja`, `en`) | Fix the language instead of detecting it line by line |
| `-f json` or `-f csv` | Save one format only |
| `--fast` | Smaller layout model and no LayoutLM |
| `--handwriting` | Use the handwriting readers (slow). Handwritten Burmese is usually noticed without it |
| `--no-clean` | Skip the image corrections |

### Python

This needs the installation from source.

```python
from docintel.pipeline import process_file
doc = process_file("samples/th_invoice_photo.jpg")
doc.fields["total"].value        # 3798.5
doc.pages[0].tables[0].grid()    # rows of text
```

### Files it accepts

PDF, PNG, JPEG, WebP, BMP and TIFF. The limits are 20 pages for a PDF or TIFF, 120 megapixels for a picture and, in the web app, 25 MB for a file.
HEIC photos from an iPhone need to be saved as JPEG first.

### Folders

Set these environment variables to keep files somewhere else:

| Variable | What it holds | From source | Windows app |
|---|---|---|---|
| `DOCINTEL_MODELS` | The models | `models/` | `%LOCALAPPDATA%\DocIntel\models` |
| `DOCINTEL_OUTPUT` | Results from the command line | `output/` | `%LOCALAPPDATA%\DocIntel\output` |
| `DOCINTEL_CORRECTIONS` | Your corrections | `corrections/` | `%LOCALAPPDATA%\DocIntel\corrections` |

## Output

The JSON file holds the fields, then each page with its text, regions, tables and lines. This is the shape for `samples/my_invoice_scan.png`,
shortened. The confidence and box numbers are only examples:

```json
{
  "file": "my_invoice_scan.png",
  "fields": {
    "date": {"value": "2026-03-15", "text": "၁၅-၃-၂၀၂၆", "confidence": 0.98, "source": "labels", "box": [431, 336, 557, 386], "page": 1},
    "total": {"value": 49000.0, "text": "၄၉,၀၀၀ ကျပ်", "confidence": 0.97, "source": "labels", "box": [987, 841, 1135, 891], "page": 1}
  },
  "pages": [{"page": 1, "language": "my", "text": "…", "regions": [], "tables": [], "lines": []}]
}
```

CSV gives `fields.csv`, `lines.csv` and one file for each table. They open correctly in Excel.

The fields it looks for are `document_number`, `date`, `due_date`, `seller`, `buyer`, `tax_id`, `phone`, `email`, `subtotal`, `tax`,
`total` and `currency` (THB, JPY, MMK, USD, EUR, GBP or SGD). A `value` of `null` means that the label was found but its value could not be read.

## Correcting the text

In the web app, click a line on the picture or in the Text tab, or choose **Correct** next to a field. The line is shown enlarged above a text
box. Enter saves and opens the next line, Escape cancels. Saving without a change marks the line as checked. **Remove line** is for marks that
are not text. The fields, tables, JSON and CSV all use the corrected text, and the exports also keep what the reader first saw.

Each correction is saved in the [corrections folder](#folders) as a picture of the line and a small JSON file. Nothing is sent anywhere. Reading the same file again,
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

```
python scripts/evaluate.py
```

**Read these numbers with care.** The samples are generated pages with clear fonts, and the "photos" are simulated. The label dictionary
and the Burmese margin were tuned while looking at them. Expect more errors on real creased, faded or handwritten paper. Test on your own
documents before relying on it, and check amounts: a wrong digit can still come with high confidence.

## Limits

- Not tested on real handwriting in Thai. There is no handwriting reader for Japanese.
- Handwritten Burmese needs checking: roughly 1 character in 5 can be wrong for an average writer. Fractions, small side notes, sideways
  text and handwriting inside ruled tables still go to the print reader and are mostly wrong.
- One file is treated as one document. Put separate invoices in separate files, or their fields are mixed.
- Fields suit invoices, receipts and similar forms. Add labels in `LABELS` in `docintel/fields.py`.
- Burmese text must be modern Unicode print. Old Zawgyi-font documents have not been tested.
- A line that was not found at all cannot be added in the app; only lines with a box can be corrected.
- Corrections come back only for the same file. A new photo of the same page counts as a new document.
- Dates such as `03/04/2026` are read as day first. In dates with a short year, 60 to 79 is taken as a Thai year, so `15/3/69` is 2026.
- The web app has no login. It answers only its own page on this computer, so do not open it to a network with `--host`.

## Development

```
python -m pytest
```

The tests take a few seconds and need no models. GitHub runs them for every push to `main` and every pull request. After changing how pages are read, also run `scripts/evaluate.py`, which does need them.

The version of each model is fixed in `docintel/download.py`. Before changing one, compare the scores with it and without it.

`scripts/make_samples.py` draws the sample documents again. It needs Edge or Chrome, and was written for the fonts that come with Windows.

Bug reports and pull requests are welcome. Useful places to start are new field labels, and results on real documents.
**Please do not attach private documents to an issue.** Use a sample or an invented page that shows the same problem.

### Windows installer

`.github/workflows/windows.yml` builds it with PyInstaller and Inno Setup, installs it and reads sample documents with it. This takes about 20 minutes.

To publish a release:

1. Change the version in `pyproject.toml`, and describe the changes in `CHANGELOG.md` and `packaging/release_notes.md`.
2. Push a tag with the same number, such as `v1.0.1`. The release appears only if the installed app reads the samples correctly.

## Licence

The code and the sample documents are under the [MIT licence](LICENSE). The sample documents, with their names and numbers, are invented.

The models are not part of this repository or the installer. They are downloaded from their authors, and each keeps its own licence:

| Model | Used for | Licence |
|---|---|---|
| [PaddleOCR models](https://huggingface.co/PaddlePaddle) | Layout, finding text, English, Japanese, Thai | Apache-2.0 |
| [PG-OCR Burmese](https://huggingface.co/loay/pg-ocr-burmese-v1) | Printed Burmese | Apache-2.0 |
| [solstone](https://huggingface.co/solpbc/solstone-ocr-burmese) | Checking Burmese numbers | Apache-2.0 |
| [Thai-TrOCR](https://huggingface.co/openthaigpt/thai-trocr) | Handwritten Thai | Apache-2.0 |
| [LayoutLM document QA](https://huggingface.co/impira/layoutlm-document-qa) | Fields on English pages | MIT |
| [TrOCR small](https://huggingface.co/microsoft/trocr-small-handwritten) | Handwritten English | None stated on the model page |
| [Surya Burmese](https://huggingface.co/pndaza/surya-ocr-burmese-8bit-GGUF) | Handwritten Burmese | Modified OpenRAIL-M, **limits commercial use** |

**Before commercial use**, read the last two. The Surya weights are free for research, personal use and small startups only; wider commercial use
needs a licence from Datalab. To leave them out, delete `burmese/surya` and `trocr-en` in the [models folder](#folders). DocIntel then reads with the other models.
