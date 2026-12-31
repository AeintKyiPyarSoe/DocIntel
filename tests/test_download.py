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


def test_every_model_has_a_fixed_version():
    assert {repo for repo, _, _ in download.JOBS} == set(download.VERSIONS)


def test_a_half_unpacked_download_is_not_used(monkeypatch, tmp_path):
    import hashlib, io, zipfile
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("llama-server.exe", "x")
    monkeypatch.setattr(download.sys, "platform", "win32")
    monkeypatch.setattr(download, "MODELS", tmp_path)
    monkeypatch.setattr(download, "LLAMA_SHA256", hashlib.sha256(buf.getvalue()).hexdigest())
    monkeypatch.setattr(download.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(buf.getvalue()))
    (tmp_path / "llama.part").mkdir()
    (tmp_path / "llama.part" / "old.dll").write_text("half")
    assert download.get_llama().startswith("ok")
    assert [p.name for p in tmp_path.rglob("*") if p.is_file()] == ["llama-server.exe"]
