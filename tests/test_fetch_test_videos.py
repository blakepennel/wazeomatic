import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("fetch_test_videos", ROOT / "tools" / "fetch_test_videos.py")
ftv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ftv)


@pytest.fixture
def no_download(tmp_path, monkeypatch):
    out = tmp_path / "videos"
    monkeypatch.setattr(ftv, "OUT", out)
    monkeypatch.setattr(ftv, "download_file", lambda *a: pytest.fail("a download started"))
    return out


def test_help_prints_the_usage_and_downloads_nothing(no_download, capsys):
    with pytest.raises(SystemExit) as e:
        ftv.main(["--help"])
    assert e.value.code == 0
    assert "CC0" in capsys.readouterr().out
    assert not no_download.exists()


def test_an_unknown_option_is_refused_before_any_download(no_download):
    with pytest.raises(SystemExit) as e:
        ftv.main(["--bogus"])
    assert e.value.code == 2
    assert not no_download.exists()
