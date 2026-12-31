from docintel import __main__ as cli
from docintel import download


def test_marks_the_models_complete_only_when_all_arrived(monkeypatch, tmp_path):
    monkeypatch.setattr(download, "DONE", tmp_path / ".complete")
    monkeypatch.setattr(download, "download_all", lambda: ["ok      a", "FAILED  b: offline"])
    assert download.main() == 1 and not download.DONE.exists()
    monkeypatch.setattr(download, "download_all", lambda: ["ok      a", "ok      b"])
    assert download.main() == 0 and download.DONE.exists()


def test_windows_app_downloads_models_once(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(cli, "FROZEN", True)
    monkeypatch.setattr(download, "DONE", tmp_path / ".complete")
    monkeypatch.setattr(download, "download_all", lambda: calls.append(1) or ["ok      a"])
    assert cli.ensure_models() and cli.ensure_models()
    assert len(calls) == 1
