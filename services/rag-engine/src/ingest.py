"""Index the ESC guideline PDFs listed in guidelines/manifest.json into the RAG engine.

Each PDF is posted to the running service's ``POST /documents`` endpoint with
its title, DOI URL and version, so every retrieved passage can be cited.
Re-running is safe: the service keys documents by title + source URL and
replaces an existing document instead of duplicating it.

The PDFs are not committed (copyright). The manifest pins what was indexed:
``--record-sha256`` writes each file's hash on first ingestion, and later runs
refuse a file whose hash differs from the recorded one.

Usage::

    python services/rag-engine/src/ingest.py --base-url http://127.0.0.1:8003 \
        --manifest guidelines/manifest.json --record-sha256
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Callable

import httpx


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_manifest(path: Path) -> dict[str, Any]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    documents = manifest.get("documents")
    if not isinstance(documents, list) or not documents:
        raise ValueError(f"{path} has no documents")
    for doc in documents:
        missing = {"file", "title", "source_url", "version"} - set(doc)
        if missing:
            raise ValueError(f"manifest entry {doc.get('file')!r} is missing {sorted(missing)}")
    return manifest


def ingest(manifest_path: Path, post: Callable[[Path, dict[str, Any]], dict[str, Any]],
           record_sha256: bool = False) -> list[dict[str, Any]]:
    """Post every manifest document; returns one result row per document."""
    manifest = load_manifest(manifest_path)
    folder = manifest_path.parent
    results, changed = [], False
    for doc in manifest["documents"]:
        pdf = folder / doc["file"]
        if not pdf.is_file():
            results.append({"file": doc["file"], "status": "missing"})
            continue
        sha = file_sha256(pdf)
        if doc.get("sha256") and doc["sha256"] != sha:
            results.append({"file": doc["file"], "status": "sha256_mismatch", "sha256": sha})
            continue
        if not doc.get("sha256") and record_sha256:
            doc["sha256"] = sha
            changed = True
        response = post(pdf, {"title": doc["title"], "source_url": doc["source_url"], "version": doc["version"]})
        results.append({"file": doc["file"], "status": "indexed", "sha256": sha, **response})
    if changed:
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return results


def http_poster(base_url: str, timeout: float) -> Callable[[Path, dict[str, Any]], dict[str, Any]]:
    def post(pdf: Path, form: dict[str, Any]) -> dict[str, Any]:
        with pdf.open("rb") as handle:
            response = httpx.post(f"{base_url.rstrip('/')}/documents", data=form,
                                  files={"file": (pdf.name, handle, "application/pdf")}, timeout=timeout)
        response.raise_for_status()
        return response.json()

    return post


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-url", required=True, help="RAG engine URL, e.g. http://127.0.0.1:8003")
    parser.add_argument("--manifest", type=Path, default=Path("guidelines/manifest.json"))
    parser.add_argument("--record-sha256", action="store_true", help="write missing hashes into the manifest")
    parser.add_argument("--timeout-seconds", type=float, default=600.0,
                        help="per PDF; the first ingestion also downloads the embedding model")
    args = parser.parse_args(argv)
    results = ingest(args.manifest, http_poster(args.base_url, args.timeout_seconds), args.record_sha256)
    for row in results:
        detail = f"{row.get('chunks_indexed', row.get('chunks', ''))} chunks" if row["status"] == "indexed" else ""
        print(f"{row['status']:16s} {row['file']} {detail}")
    return 0 if all(row["status"] == "indexed" for row in results) else 1


if __name__ == "__main__":
    sys.exit(main())
