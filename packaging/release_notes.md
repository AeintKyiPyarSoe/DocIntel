DocIntel for Windows: reads photos, scans and PDFs in Burmese, Thai, Japanese and English, and saves the text, tables and key fields as JSON or CSV. Documents stay on your computer.

**Install**

1. Download the `-windows-x64-setup.exe` file below and run it. It needs 64-bit Windows 10 (1809 or later) or Windows 11, and no administrator rights or Python.
2. The installer is not signed, so Windows may say that it protected your PC. Choose **More info**, then **Run anyway**. `SHA256SUMS.txt` lets you check the download.
3. Start **DocIntel**. The first start downloads about 2.3 GB of models, so it needs the internet once and takes a while. After that it works offline and opens in your browser.

Keep the black DocIntel window open while you use the app, and close it to stop.

**New in 1.0.1**

- Reads every page of a TIFF, and pictures with a see-through background.
- Understands Thai short years such as `15/3/69`, amounts such as `1.234,50`, and Singapore dollars.
- Closing the window now stops everything, and a port used by another program is no longer a problem.
- Other websites cannot send files to DocIntel, and models are downloaded in fixed versions.

The [changelog](https://github.com/AeintKyiPyarSoe/DocIntel/blob/main/CHANGELOG.md) has the full list. To update, run the new installer. Your models, results and corrections stay.

**Good to know**

- Check amounts and handwritten text before relying on them. The [README](https://github.com/AeintKyiPyarSoe/DocIntel#accuracy) has the measured accuracy and the limits.
- The models keep their own licences. The one for handwritten Burmese limits commercial use, see [Licence](https://github.com/AeintKyiPyarSoe/DocIntel#licence).
