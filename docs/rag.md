# RAG

The RAG Engine ingests approved PDF documents, extracts page-aware passages, embeds locally, indexes vectors and citation metadata in Qdrant, and serves retrieval to the orchestrator. It does not crawl or ingest content automatically. Review the [RAG service README](../services/rag-engine/README.md) for the implementation and operational details.

Retrieval evaluation is available through `services/rag-engine/src/evaluate.py`.
It requires a user-supplied JSONL gold set with query text and exact relevant
source URLs or titles; it does not create evaluation questions or relevance
labels. It reports macro precision@k, recall@k, reciprocal rank, and NDCG@k.
No retrieval-quality result is claimed until a real approved corpus and gold
set are supplied and evaluated.
