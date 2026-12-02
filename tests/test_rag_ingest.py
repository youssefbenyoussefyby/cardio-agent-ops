"""guidelines/manifest.json -> POST /documents ingestion (no network: the poster is faked)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("rag_ingest", ROOT / "services" / "rag-engine" / "src" / "ingest.py")
ingest = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ingest)


def _manifest(tmp_path: Path, sha: str | None = None) -> Path:
    (tmp_path / "a.pdf").write_bytes(b"%PDF-1.4 guideline A")
    doc = {"file": "a.pdf", "title": "Guideline A", "source_url": "https://doi.org/10/a", "version": "2021",
           "sha256": sha}
    missing = {"file": "b.pdf", "title": "Guideline B", "source_url": "https://doi.org/10/b", "version": "2023",
               "sha256": None}
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"documents": [doc, missing]}), encoding="utf-8")
    return path


def test_ingest_posts_metadata_records_hash_and_reports_missing(tmp_path):
    calls = []

    def fake_post(pdf, form):
        calls.append((pdf.name, form))
        return {"status": "indexed", "chunks_indexed": 7}

    path = _manifest(tmp_path)
    results = ingest.ingest(path, fake_post, record_sha256=True)
    assert calls == [("a.pdf", {"title": "Guideline A", "source_url": "https://doi.org/10/a", "version": "2021"})]
    assert [r["status"] for r in results] == ["indexed", "missing"]
    recorded = json.loads(path.read_text(encoding="utf-8"))["documents"][0]["sha256"]
    assert recorded == ingest.file_sha256(tmp_path / "a.pdf")


def test_ingest_refuses_a_changed_pdf(tmp_path):
    path = _manifest(tmp_path, sha="0" * 64)
    results = ingest.ingest(path, lambda pdf, form: pytest.fail("must not post"))
    assert results[0]["status"] == "sha256_mismatch"


def test_manifest_entries_need_citation_fields(tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"documents": [{"file": "a.pdf", "title": "A"}]}), encoding="utf-8")
    with pytest.raises(ValueError, match="source_url"):
        ingest.load_manifest(path)


def test_committed_manifest_is_valid():
    manifest = ingest.load_manifest(ROOT / "guidelines" / "manifest.json")
    assert all(doc["source_url"].startswith("https://doi.org/") for doc in manifest["documents"])
