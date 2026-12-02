"""Offline tests for tools/fetch_dataset.py (Drive listing and downloads mocked)."""

from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("fetch_dataset", ROOT / "tools" / "fetch_dataset.py")
fetch_dataset = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fetch_dataset)

WAV = b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 32


@pytest.mark.parametrize("stem,source,group", [
    ("a0001", "a", "a0001"),
    ("e00004", "e", "e00004"),
    ("112_1306243000964_B", "pascal", "112_1306243000964"),
    ("201106141148", "pascal", "201106141148"),
])
def test_source_and_patient_group(stem, source, group):
    assert fetch_dataset.source_of(stem) == source
    assert fetch_dataset.patient_group(stem) == group


def test_is_valid_wav(tmp_path):
    good, bad = tmp_path / "g.wav", tmp_path / "b.wav"
    good.write_bytes(WAV)
    bad.write_bytes(b"<html>quota exceeded</html>")
    assert fetch_dataset.is_valid_wav(good)
    assert not fetch_dataset.is_valid_wav(bad)
    assert not fetch_dataset.is_valid_wav(tmp_path / "missing.wav")


def _fake_drive():
    """Two recordings; r1 is tested in fold 1, r2 in folds 2 and 3."""
    membership = {
        "train_kfold1": {"normal": ["r2"], "abnormal": []},
        "test_kfold1": {"normal": [], "abnormal": ["r1"]},
        "train_kfold2": {"normal": [], "abnormal": ["r1"]},
        "test_kfold2": {"normal": ["r2"], "abnormal": []},
        "train_kfold3": {"normal": [], "abnormal": ["r1"]},
        "test_kfold3": {"normal": ["r2"], "abnormal": []},
    }
    tree = {"ROOT": [("folder", name, name) for name in membership]}
    for folder, classes in membership.items():
        tree[folder] = [("folder", cls, f"{folder}/{cls}") for cls in ("normal", "abnormal")]
        for cls, stems in classes.items():
            tree[f"{folder}/{cls}"] = [("file", f"{s}.wav", f"id-{s}") for s in stems] + [
                ("file", f"{s}.png", f"png-{s}") for s in stems]
    return tree


def test_main_writes_fold_membership_and_downloads_each_wav_once(tmp_path, monkeypatch):
    tree = _fake_drive()
    downloads = []
    monkeypatch.setattr(fetch_dataset, "list_folder", lambda fid: tree[fid])

    def fake_download(path, file_id):
        downloads.append(file_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(WAV)
        return "ok"

    monkeypatch.setattr(fetch_dataset, "download", fake_download)
    monkeypatch.setattr(sys, "argv", ["fetch_dataset", "--out", str(tmp_path), "--root-folder-id", "ROOT"])

    assert fetch_dataset.main() == 0

    assert sorted(downloads) == ["id-r1", "id-r2"]  # PNGs ignored, each WAV fetched once
    assert (tmp_path / "wav" / "abnormal" / "r1.wav").is_file()
    assert (tmp_path / "wav" / "normal" / "r2.wav").is_file()
    with (tmp_path / "folds.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 6
    assert {(r["name"], r["fold"], r["split"]) for r in rows if r["name"] == "r1"} == {
        ("r1", "1", "test"), ("r1", "2", "train"), ("r1", "3", "train")}
    assert all(r["label"] == ("1" if r["class"] == "abnormal" else "0") for r in rows)


def test_missing_fold_directory_is_an_error(tmp_path, monkeypatch):
    tree = _fake_drive()
    tree["ROOT"] = [entry for entry in tree["ROOT"] if entry[1] != "test_kfold3"]
    monkeypatch.setattr(fetch_dataset, "list_folder", lambda fid: tree[fid])
    monkeypatch.setattr(sys, "argv", ["fetch_dataset", "--out", str(tmp_path), "--root-folder-id", "ROOT"])
    with pytest.raises(SystemExit, match="test_kfold3"):
        fetch_dataset.main()
