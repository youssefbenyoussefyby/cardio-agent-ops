"""Fetch the course PCG dataset and record its official 3-fold protocol.

The dataset lives in a public Google Drive folder laid out as::

    train/
      train_kfold{1,2,3}/{normal,abnormal}/<name>.{wav,data,png}
      test_kfold{1,2,3}/{normal,abnormal}/<name>.{wav,data,png}

Each WAV appears in several fold folders, so this tool downloads every unique
recording once into ``<out>/wav/<class>/<name>.wav`` and writes the fold
membership to ``<out>/folds.csv``::

    name,class,label,source,patient_group,fold,split

``split`` is ``train`` or ``test`` for fold ``1..3``; one recording therefore
has up to three rows. ``source`` is the PhysioNet 2016 set letter (``a``-``f``)
or ``pascal``. ``patient_group`` joins PASCAL recordings from the same patient
(``112_1306243000964_B`` and ``_D`` -> ``112_1306243000964``) so internal
validation can split by patient; other recordings are their own group.

Only the WAV files are downloaded: features are recomputed from audio with the
service preprocessor, so training and serving share one code path. The run is
resumable (valid files on disk are skipped) and ``--migrate`` reuses WAVs that
an earlier download stored under ``<out>/test_kfold*/<class>/``.

Usage::

    python tools/fetch_dataset.py --out data/dset [--migrate]
"""

from __future__ import annotations

import argparse
import csv
import html
import re
import shutil
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DEFAULT_ROOT_FOLDER_ID = "1v6KxZqbZ5ti4km48jlRPy49zBkGc9JWY"
FOLDERS = [f"{split}_kfold{k}" for k in (1, 2, 3) for split in ("train", "test")]
CLASSES = {"normal": 0, "abnormal": 1}
LIST_URL = "https://drive.google.com/embeddedfolderview?id={id}"
FILE_URL = "https://drive.usercontent.google.com/download?id={id}&export=download"
ENTRY = re.compile(
    r'href="(https://drive.google.com/[^"]+)"[^>]*>.*?flip-entry-title">([^<]+)<', re.S
)
PASCAL_GROUP = re.compile(r"^(\d+_\d+)_[A-Za-z]$")


def list_folder(folder_id: str) -> list[tuple[str, str, str]]:
    """Return ``(kind, name, id)`` for a public Drive folder; kind is folder/file."""
    last_error: Exception | None = None
    for attempt in range(5):
        try:
            with urllib.request.urlopen(LIST_URL.format(id=folder_id), timeout=120) as resp:
                page = resp.read().decode("utf-8", "ignore")
            entries = []
            for url, name in ENTRY.findall(page):
                kind = "folder" if "/folders/" in url else "file"
                item_id = re.search(r"/(?:folders|d)/([^/?]+)", url).group(1)
                entries.append((kind, html.unescape(name), item_id))
            return entries
        except Exception as exc:  # network hiccup: back off and retry
            last_error = exc
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"Cannot list Drive folder {folder_id}: {last_error}")


def source_of(stem: str) -> str:
    """PhysioNet 2016 names start with the set letter a-f; PASCAL names do not."""
    return stem[0] if re.match(r"^[a-f]\d", stem) else "pascal"


def patient_group(stem: str) -> str:
    match = PASCAL_GROUP.match(stem)
    return match.group(1) if match else stem


def is_valid_wav(path: Path) -> bool:
    try:
        with path.open("rb") as handle:
            header = handle.read(12)
        return len(header) == 12 and header[:4] == b"RIFF" and header[8:12] == b"WAVE"
    except OSError:
        return False


def download(path: Path, file_id: str) -> str:
    if is_valid_wav(path):
        return "skip"
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(6):
        try:
            with urllib.request.urlopen(FILE_URL.format(id=file_id), timeout=180) as resp:
                payload = resp.read()
            if payload[:4] != b"RIFF":
                raise ValueError("response is not a WAV (Drive quota page?)")
            tmp = path.with_suffix(".part")
            tmp.write_bytes(payload)
            tmp.replace(path)
            return "ok"
        except Exception:
            time.sleep(5 * (attempt + 1))
    return "fail"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=Path("data/dset"))
    parser.add_argument("--root-folder-id", default=DEFAULT_ROOT_FOLDER_ID)
    parser.add_argument("--migrate", action="store_true",
                        help="move WAVs from an earlier <out>/test_kfold*/<class>/ layout")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    out: Path = args.out

    top = {name: fid for kind, name, fid in list_folder(args.root_folder_id) if kind == "folder"}
    missing = [name for name in FOLDERS if name not in top]
    if missing:
        raise SystemExit(f"Drive folder is missing fold directories: {missing}")

    rows: list[dict[str, object]] = []
    files: dict[tuple[str, str], str] = {}  # (class, stem) -> Drive file id
    for folder in FOLDERS:
        split, k = folder.split("_kfold")
        classes = {n: f for kind, n, f in list_folder(top[folder]) if kind == "folder"}
        for class_name, label in CLASSES.items():
            if class_name not in classes:
                raise SystemExit(f"{folder} has no {class_name}/ directory")
            for kind, name, fid in list_folder(classes[class_name]):
                if kind != "file" or not name.lower().endswith(".wav"):
                    continue
                stem = name[:-4]
                files.setdefault((class_name, stem), fid)
                rows.append({
                    "name": stem, "class": class_name, "label": label,
                    "source": source_of(stem), "patient_group": patient_group(stem),
                    "fold": int(k), "split": split,
                })
        print(f"listed {folder}", flush=True)

    rows.sort(key=lambda r: (r["fold"], r["split"], r["class"], r["name"]))
    out.mkdir(parents=True, exist_ok=True)
    with (out / "folds.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out / 'folds.csv'}: {len(rows)} fold rows, {len(files)} unique recordings")

    if args.migrate:
        moved = 0
        for old in out.glob("test_kfold*/*/*.wav"):
            target = out / "wav" / old.parent.name / old.name
            if not is_valid_wav(target) and is_valid_wav(old):
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(old), str(target))
                moved += 1
        for leftover in out.glob("test_kfold*"):
            shutil.rmtree(leftover, ignore_errors=True)
        print(f"migrated {moved} WAVs into {out / 'wav'}")

    jobs = [(out / "wav" / cls / f"{stem}.wav", fid) for (cls, stem), fid in files.items()]
    counts = {"ok": 0, "skip": 0, "fail": 0}
    with ThreadPoolExecutor(args.workers) as pool:
        for i, result in enumerate(pool.map(lambda job: download(*job), jobs), 1):
            counts[result] += 1
            if i % 500 == 0:
                print(f"{i}/{len(jobs)} {counts}", flush=True)
    print("download", counts)
    return 1 if counts["fail"] else 0


if __name__ == "__main__":
    sys.exit(main())
