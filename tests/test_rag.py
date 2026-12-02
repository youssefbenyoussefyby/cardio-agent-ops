import importlib.util
import io
import sys
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
RAG_PATH = ROOT / "services" / "rag-engine" / "src" / "main.py"


def _load_rag():
    spec = importlib.util.spec_from_file_location("rag_engine_main", RAG_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class _FakeVector:
    def __init__(self, values):
        self.values = values

    def __len__(self):
        return len(self.values)

    def tolist(self):
        return self.values


class _FakeEmbedder:
    def passage_embed(self, texts, batch_size=256):
        self.batch_size = batch_size
        return [_FakeVector([0.1, 0.2]) for _ in texts]

    def query_embed(self, query):
        return iter([_FakeVector([0.1, 0.2])])


class _FakeQdrant:
    def __init__(self):
        self.exists = False
        self.points = []
        self.hits = []
        self.search_filter = None

    def get_collections(self):
        return SimpleNamespace(collections=[])

    def collection_exists(self, collection):
        return self.exists

    def create_collection(self, **kwargs):
        self.exists = True

    def upsert(self, **kwargs):
        self.points.extend(kwargs["points"])

    def delete(self, **kwargs):
        self.deleted_with = kwargs["points_selector"]

    def search(self, **kwargs):
        self.search_filter = kwargs["query_filter"]
        return self.hits


def _fake_qdrant_models():
    def factory(**kwargs):
        return SimpleNamespace(**kwargs)
    return SimpleNamespace(
        Distance=SimpleNamespace(COSINE="cosine"),
        VectorParams=factory,
        PointStruct=factory,
        Filter=factory,
        FieldCondition=factory,
        MatchValue=factory,
        HasIdCondition=factory,
    )


def test_ingest_pdf_indexes_chunks_and_tracks_only_safe_metadata(monkeypatch):
    rag = _load_rag()
    qdrant = _FakeQdrant()
    tracked = []
    monkeypatch.setattr(rag, "_read_pdf_pages", lambda contents: ["guideline passage"])
    monkeypatch.setattr(
        rag,
        "_chunks_for_pages",
        lambda pages: [{"text": pages[0], "page": 1, "start_index": 0}],
    )
    embedder = _FakeEmbedder()
    monkeypatch.setattr(rag, "_get_embedding_model", lambda: embedder)
    monkeypatch.setattr(rag, "_get_qdrant_client", lambda: qdrant)
    monkeypatch.setattr(rag, "_qdrant_models", _fake_qdrant_models)
    monkeypatch.setattr(
        rag,
        "_track_mlflow",
        lambda operation, metrics, report: tracked.append((operation, metrics, report)),
    )

    response = TestClient(rag.app).post(
        "/documents",
        files={"file": ("guideline.pdf", io.BytesIO(b"%PDF-test"), "application/pdf")},
        data={"title": "Clinical guideline", "version": "2025"},
    )

    assert response.status_code == 201
    # Small embedding batches keep ingestion of 100-page guidelines inside 1 GB.
    assert embedder.batch_size == rag.EMBED_BATCH_SIZE <= 32
    assert response.json()["chunks_indexed"] == 1
    assert len(qdrant.points) == 1
    # Re-ingestion removes all other points of the document, not only other PDF versions.
    assert qdrant.deleted_with.must_not[0].has_id == [qdrant.points[0].id]
    assert qdrant.points[0].payload["text"] == "guideline passage"
    assert tracked[0][0] == "document-ingestion"
    assert "guideline passage" not in repr(tracked)
    assert "Clinical guideline" not in repr(tracked)


def test_retrieval_returns_citations_and_does_not_track_query_or_passage(monkeypatch):
    rag = _load_rag()
    qdrant = _FakeQdrant()
    qdrant.exists = True
    qdrant.hits = [
        SimpleNamespace(
            score=0.91,
            payload={
                "text": "Retrieved guideline text",
                "title": "Clinical guideline",
                "source_url": "https://example.org/guideline",
                "version": "2025",
                "page": 7,
            },
        )
    ]
    tracked = []
    monkeypatch.setattr(rag, "_get_embedding_model", lambda: _FakeEmbedder())
    monkeypatch.setattr(rag, "_get_qdrant_client", lambda: qdrant)
    monkeypatch.setattr(rag, "_qdrant_models", _fake_qdrant_models)
    monkeypatch.setattr(
        rag,
        "_track_mlflow",
        lambda operation, metrics, report: tracked.append((operation, metrics, report)),
    )

    response = TestClient(rag.app).post(
        "/retrieve",
        json={"query": "heart sound guideline query", "top_k": 2},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "retrieved"
    assert data["results"][0]["title"] == "Clinical guideline"
    assert data["results"][0]["page"] == 7
    assert tracked[0][0] == "guideline-retrieval"
    assert "heart sound guideline query" not in repr(tracked)
    assert "Retrieved guideline text" not in repr(tracked)


def test_ingest_rejects_non_pdf_upload():
    rag = _load_rag()
    response = TestClient(rag.app).post(
        "/documents",
        files={"file": ("guideline.txt", io.BytesIO(b"not a PDF"), "text/plain")},
        data={"title": "Clinical guideline"},
    )
    assert response.status_code == 400


_CLINICAL = ("Transthoracic echocardiography is recommended in patients with a heart murmur suggestive of "
             "valvular heart disease to assess severity, aetiology and ventricular function. " * 6)
_REFERENCES = " ".join(f"{i}. Author A, Author B. Title of trial {i}. Eur Heart J 20{10 + i % 10};{30 + i}:{100 + i}-{110 + i}."
                       for i in range(1, 25))
_SOCIETIES = "; ".join(f"Country{i}: National Society of Cardiology, Person {i}" for i in range(12))
_CONTENTS = "\n".join(f"{i}. Section {i} ........................................ {i * 3}" for i in range(1, 15))


def test_boilerplate_pages_are_recognised():
    rag = _load_rag()
    assert rag._boilerplate_reason(_REFERENCES) == "references"
    assert rag._boilerplate_reason(_SOCIETIES) == "society_list"
    assert rag._boilerplate_reason(_CONTENTS) == "contents"
    assert rag._boilerplate_reason(_CLINICAL) is None
    # A clinical paragraph citing one trial is kept.
    assert rag._boilerplate_reason(_CLINICAL + " (Eur Heart J 2021;42:3599-3726)") is None


def test_chunking_skips_boilerplate_pages_but_keeps_page_numbers():
    rag = _load_rag()
    chunks = rag._chunks_for_pages([_CONTENTS, _CLINICAL, _REFERENCES, _SOCIETIES])
    assert chunks and {chunk["page"] for chunk in chunks} == {2}
