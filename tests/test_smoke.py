from pathlib import Path

from mic3.data import resolve_data_dir


def test_resolve_data_dir_env(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("MIC3_DATA_DIR", str(tmp_path))
    assert resolve_data_dir() == tmp_path.resolve()
