# RAG integration point

Qdrant is currently launched by the root `docker-compose.yml`; this directory is reserved for the document ingestion and retrieval code. There is no guideline ingestion or search endpoint yet, so the explanation orchestrator must not claim it consulted ESC sources.

Planned interface for the next stage:

1. Ingest approved guideline documents and preserve title, section, URL/version, and page metadata.
2. Chunk and embed them with a documented embedding model and vector dimension.
3. Create a Qdrant collection with the same vector size and distance metric.
4. Expose a retrieval function/API returning passage text plus source metadata.
5. Add retrieved passages to the orchestrator's `/explain` prompt and return citations with the explanation.

`requirements.txt` lists candidate Qdrant, sentence-transformers, and PDF dependencies. Pin the selected embedding model and its revision before building the index; changing it requires re-embedding the collection.
