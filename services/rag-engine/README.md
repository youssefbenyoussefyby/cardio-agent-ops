# RAG engine

The RAG engine accepts approved PDF guidelines through an API, extracts
page-aware text chunks, embeds them locally with Qdrant's lightweight FastEmbed
ONNX runtime, and stores vectors and citation metadata in Qdrant. The default
model is `sentence-transformers/all-MiniLM-L6-v2`; it runs locally without
installing the full PyTorch stack. It does not crawl URLs or scan repository files.

## Run with Docker Compose

From the repository root:

```powershell
docker compose up --build -d
```

The API is available at `http://localhost:8003`; OpenAPI docs are at
`http://localhost:8003/docs`. The first ingestion downloads the configured model and keeps it in the
`embedding_model_cache` volume.

## Ingest a PDF

```powershell
curl.exe -F "file=@C:\path\to\guideline.pdf;type=application/pdf" `
  -F "title=Clinical guideline title" `
  -F "source_url=https://example.org/guideline" `
  -F "version=2025" `
  http://localhost:8003/documents
```

`title` is required; `source_url` and `version` are optional. Only text-based,
unencrypted PDFs are supported. Uploads are limited to 25 MB, 500 pages, and
five million extracted characters. Re-uploading the same title and URL replaces
its older chunks.

## Retrieve passages

```powershell
Invoke-RestMethod http://localhost:8003/retrieve `
  -Method Post `
  -ContentType "application/json" `
  -Body '{"query":"heart sound clinical guideline","top_k":4}'
```

`top_k` is limited to 1–10. Results contain passage text and citation metadata.
The orchestrator calls this endpoint and returns citations with its explanation.
The embedding model identifier is included in Qdrant payloads so retrieval does
not mix vectors from different models. Re-embed the corpus when changing the
model or FastEmbed version.

## Evaluate retrieval quality

The evaluator requires a gold JSONL supplied by the project owner. Each line
must contain a `query` and a non-empty `relevant_sources` list of exact source
URLs or titles as returned by `/retrieve`; an optional per-row `k` overrides
the command's default. Example schema (replace with reviewed, real labels):

```json
{"query":"<reviewed retrieval query>","relevant_sources":["<exact source URL or title>"]}
```

Run it after ingesting the evaluation corpus:

```powershell
python services/rag-engine/src/evaluate.py `
  --base-url http://localhost:8003 `
  --gold-jsonl C:\path\to\reviewed-gold.jsonl `
  --output-json C:\path\to\rag-evaluation.json `
  --top-k 4 `
  --mlflow-tracking-uri http://localhost:5000
```

The report includes macro precision@k, recall@k, reciprocal rank, and NDCG@k.
Matching is exact (source URL when present, otherwise title); no fuzzy matching
or synthetic relevance labels are used. The report omits query and source text;
MLflow receives the gold-file SHA-256, case count, and aggregate metrics. This
tool has not produced project results until a real corpus and reviewed gold set
are supplied and run.

## Tracking and privacy

MLflow is required for successful ingestion and retrieval requests. Runs in the
`cardio-rag` experiment record operation names, embedding configuration,
document/page/chunk counts, retrieval counts, similarity scores, and latency.
Only operational parameters and metrics are logged; PDF text, source
titles/URLs, retrieval queries, and patient data are not sent to MLflow. The PDF
passages are stored in Qdrant for retrieval.

For production, protect the ingestion endpoint with authentication and ingest
only approved guideline documents.
