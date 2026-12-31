# Changelog

## [1.0.1](https://github.com/AeintKyiPyarSoe/DocIntel/releases/tag/v1.0.1) - 2026-12-31

Fixed:

- Every page of a TIFF file is read. Before, only the first page was, without a warning.
- Pictures with a see-through background are readable. They used to turn black.
- Closing the DocIntel window while it reads handwriting also stops its helper program, which used to stay behind and take 1 GB of memory.
- If another program uses the port, the Windows app takes the next free one. Its window used to close at once.
- `bill.jpg` and `bill.pdf` read together no longer overwrite each other's results, and one unreadable file no longer stops the rest.
- Thai short years such as `15/3/69`, amounts such as `1.234,50`, and Singapore dollars are understood.
- In a file with several totals, the currency comes from the same page as the total.
- Long documents no longer pile up in memory, and very large pictures are refused instead of filling it.

Safer:

- Other websites open in the same browser can no longer send files to DocIntel.
- Each model is downloaded in the exact version that was tested.

## [1.0.0](https://github.com/AeintKyiPyarSoe/DocIntel/releases/tag/v1.0.0) - 2026-12-31

The first public release.

- Reads photos, scans and PDFs in Burmese, Thai, Japanese and English, also mixed on one page.
- Finds tables and fields such as invoice number, dates and total, and saves them as JSON or CSV.
- Notices handwritten Burmese and reads it with its own model. Handwriting still needs checking, see [Limits](README.md#limits).
- Has a web app where every line can be checked and corrected, and a command line.
- Comes with a Windows installer that needs no Python or administrator rights.
