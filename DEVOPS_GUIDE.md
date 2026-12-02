# CardioAgent-Ops: local ONNX + Qdrant RAG + Groq runbook

This guide prepares the repository for a local end-to-end demonstration with an ONNX audio classifier, Qdrant-backed guideline retrieval, and a Groq-hosted LLM (default `openai/gpt-oss-120b`). PDF guideline documents are added through the RAG API; no documents are indexed automatically.

## Current request path

```text
Browser → api-gateway:8000 → audio-engine:8001/analyze
                                  ↓ ONNX prediction
Browser ← api-gateway ← agent-orchestrator:8002/explain
                                      │  LangGraph: Analyst → Cardiologist (RAG) → Auditor
                                      ├→ rag-engine:8003/retrieve → Qdrant
                                      └→ Groq API (api.groq.com)
```

The RAG service extracts text from uploaded PDFs, splits it into overlapping chunks, embeds them locally with FastEmbed's ONNX runtime and `sentence-transformers/all-MiniLM-L6-v2`, and indexes them in Qdrant. This avoids installing the full PyTorch stack. The orchestrator runs a LangGraph chain (Analyst → Cardiologist → Auditor): the Analyst structures the acoustic output deterministically, the Cardiologist retrieves passages and writes the explanation, and the Auditor applies guardrails with one bounded revision loop. Retrieved passages are treated as untrusted context and returned as source citations. The explanation is decision support, not a diagnosis. If retrieval is unavailable, the orchestrator can still generate an explanation without guideline claims. If Groq is unavailable or unconfigured, the gateway still returns the acoustic model result.

## 1. Canonical 26-feature ONNX artifact (migration pending)

The current Audio Engine requires `models/cardio_model_26.onnx` and `models/cardio_model_26.json`, both mounted read-only into the service. This repository does not yet contain that real-data artifact: the confirmed dataset and official validation/model-selection rules are not available in this checkout. Compose therefore leaves the audio-engine unready until the gated artifact is produced. It never falls back to the historical model.

The old `models/cardio_model.onnx` is preserved as a 29-feature legacy artifact with unrecoverable training provenance. Do not rename/copy it into the 26-feature slot.

Once the official fold protocol, train-only validation procedure, and selection criterion are confirmed, generate a candidate from a training fold with `services/audio-engine/src/train_canonical.py`. Candidate output is not production promotion. See [the contract and remaining gates](docs/feature-contract-26.md) and [model lifecycle](MODEL_REPLACEMENT_GUIDE.md).

## 2. Configure the Groq API key

The orchestrator calls Groq's OpenAI-compatible Chat Completions API. Create a key at <https://console.groq.com/keys>, then put it in a root `.env` file (which is git-ignored and read automatically by Docker Compose):

```dotenv
GROQ_API_KEY=gsk_your_key_here
GROQ_BASE_URL=https://api.groq.com/openai/v1
GROQ_MODEL=openai/gpt-oss-120b
```

Only `GROQ_API_KEY` is required; `GROQ_BASE_URL` and `GROQ_MODEL` default to the values above. Because the endpoint is OpenAI-compatible, pointing `GROQ_BASE_URL`/`GROQ_MODEL` at any other OpenAI-compatible provider works without code changes. The key is read by the `agent-orchestrator` container only; it is never sent to the browser or the audio engine.

## 3. Build and start the Compose stack

From the repository root. A valid `GROQ_API_KEY` is needed for generated explanations. Until the versioned 26-feature ONNX and matching metadata are produced and installed under `models/`, the audio-engine health check intentionally reports not ready.

```powershell
docker compose config
docker compose up --build -d
docker compose ps
```

Compose builds the API gateway, audio engine, RAG engine, and orchestrator; starts Qdrant and MLflow; and serves the mounted `./models` ONNX. FastEmbed's model weights are downloaded on the first PDF ingestion and cached in a named Docker volume. The LLM is the Groq cloud API, so no local LLM server is started. Service-name DNS (`audio-engine`, `rag-engine`, `agent-orchestrator`, `vector-db`, `mlflow-server`) works within the Compose network; the orchestrator reaches Groq over the public internet.

Every folder under `models/variants/<name>/` that holds a `cardio_model.{onnx,json}` (deep models) or `cardio_model_26.{onnx,json}` (DT/SVM) pair is loaded as a selectable variant; `models/cardio_model_26.*` is the default. To serve a different set of models, point the mount at another folder; `docker-compose.model.yml` is equivalent to the default mount:

```powershell
docker compose -f docker-compose.yml -f docker-compose.model.yml up --build -d
```

To promote a benchmark winner into the default slot instead:

```powershell
cd ML
python promote.py --run-id <winner-run-id> --apply   # register + champion + deploy
python promote.py --run-id <winner-run-id> --verify  # sha256 gate
```

## 4. Check readiness and send an audio file

```powershell
Invoke-RestMethod http://localhost:8005/health
Invoke-RestMethod http://localhost:8001/health
Invoke-RestMethod http://localhost:8001/model
Invoke-RestMethod http://localhost:8002/health
Invoke-RestMethod http://localhost:8003/health
Invoke-RestMethod http://localhost:6333/readyz
```

Open `http://localhost:8005` and upload a WAV. Or call the API directly:

```powershell
curl.exe -F "file=@C:\path\to\recording.wav" http://localhost:8005/analyze_pcg
```

Ingest an approved, text-based PDF guideline. The title is required; URL and version are optional citation metadata:

```powershell
curl.exe -F "file=@C:\path\to\guideline.pdf;type=application/pdf" `
  -F "title=Clinical guideline title" `
  -F "source_url=https://example.org/guideline" `
  -F "version=2025" `
  http://localhost:8003/documents
```

The first ingestion downloads the embedding model; later ingestions use the cached copy. Scanned/image-only and encrypted PDFs are not supported. The response includes a stable document ID and indexed page/chunk counts. Retrieve passages directly for diagnostics:

```powershell
Invoke-RestMethod http://localhost:8003/retrieve `
  -Method Post `
  -ContentType "application/json" `
  -Body '{"query":"heart sound clinical guideline","top_k":4}'
```

The gateway response includes `acoustic_result`, `explanation`, `rag_status`, and `citations`. The direct engine endpoint is also available at `http://localhost:8001/analyze` for debugging.

### Verified end-to-end on this machine (2026-11-12)

The historical end-to-end run below used the eight-service Compose stack before
Redis prediction caching was added. The current Compose file adds an internal,
ephemeral Redis cache (ninth container); that cache has not been included in
the historical run's verification results:

The API gateway uses Redis as a best-effort cache for acoustic predictions.
Its key combines the audio-byte SHA-256 and a serving-contract version digest.
That digest covers the served ONNX hash, threshold, model input/output metadata,
preprocessing settings, and inference/preprocessor source hashes. Entries expire
after `REDIS_CACHE_TTL_SECONDS` (default 3600); Redis uses an in-memory LRU
policy, has no host-published port or persistent volume, and can be unavailable
without blocking inference.
Cache outcomes are exposed in the gateway Prometheus metrics.

| Check | Result |
|---|---|
| Gateway, audio engine, RAG, orchestrator health | 200 |
| `/model` | candidate, threshold 0.29, recall/precision/specificity, `onnx_sha256` = committed file |
| Real abnormal WAV via `analyze_pcg` | `analyzed`, `pathological`, `p=0.674`, `svm_rbf` |
| Per-prediction provenance | each response carries `model_sha256` + `threshold` |
| Warm inference latency | ~5–35 ms (one-off ~30 s ONNX warmup on first call) |
| Explanation | `explanation_status: generated`, ~2–4 k chars |
| 3-agent graph | `graph_mode: multi`, `agents: [analyst, cardiologist, auditor]`, `audit_status: approved` |
| Auditor revision loop (live) | first draft rejected (`no_unsafe_claims`), revised by the Cardiologist, second draft approved |
| RAG ingest → `/retrieve` → citations | `201`, hit with `score=0.63`, `rag_status: retrieved`, `citations: 1` |
| MLflow | `FINISHED` runs for inference (`model_sha256`, `threshold` params), retrieval, orchestration |
| Cold restart | `docker compose down` + `up -d` → all healthy, volumes/data preserved |

Two environment notes:

- **Host port 8000 may already be taken** (on this machine by `wslrelay` / a k8s
  ingress). Compose then publishes the gateway only inside the network, and
  `docker ps` shows `8000/tcp` with no host mapping. Confirm with
  `Get-NetTCPConnection -LocalPort 8000 -State Listen`; free the port or test
  from inside the network.
- **`qdrant-client` (1.20.0) and the server image (`qdrant/qdrant:v1.20.3`)
  move together.** A client newer than the server calls endpoints the server
  may not have (the old 1.8 pair failed with 404 on `/points/query`), and
  retrieval then fails with `Guideline retrieval is unavailable`.
- **Dependency audit:** CI runs `pip-audit -r requirements-dev.txt`. FastAPI
  0.165 / Starlette 1.x, python-multipart 0.0.34, qdrant-client 1.20,
  MLflow 3.18 and protobuf >= 5.29.6 clear the advisories that failed it.
  The MLflow server runs `mlflow db upgrade` before starting, so a database
  created by the old 2.11 server is migrated in place, and uses one worker to
  stay inside its 1 GB memory limit.
- **The embedding model is warmed during rag-engine startup** (`lifespan`).
  Without it the first retrieval after a restart takes 30–60 s and the
  orchestrator's 30 s timeout degrades the response to
  `rag_status: unavailable`, `citations: []`.

## 5. Monitoring with Prometheus + Grafana (Docker only)

Both tools are **Compose services** - there is nothing to install on the host.

| Service | URL | Credentials | Purpose |
|---|---|---|---|
| `cardio-prometheus` | http://localhost:9090 | none | metric store + scraper (`/targets` shows what is UP) |
| `cardio-grafana` | http://localhost:3000 | `admin` / `GRAFANA_ADMIN_PASSWORD` in `.env` | dashboards |

```powershell
docker compose up -d prometheus grafana
docker compose ps prometheus grafana
```

### 5.1 What is scraped

`docker/prometheus/prometheus.yml` scrapes six jobs over the compose network:

| Job | Target | Metrics |
|---|---|---|
| `api-gateway` | `api-gateway:8000/metrics` | `http_requests_total`, `cardio_gateway_analyses_total`, `cardio_gateway_pipeline_seconds`, `cardio_gateway_explanations_total` |
| `audio-engine` | `audio-engine:8001/metrics` | `cardio_analysis_seconds`, `cardio_model_inference_ms`, `cardio_predictions_total`, `cardio_model_info` |
| `agent-orchestrator` | `agent-orchestrator:8002/metrics` | `cardio_graph_runs_total`, `cardio_graph_revisions`, `cardio_audit_failed_checks_total`, `cardio_rag_status_total`, `cardio_citations` |
| `rag-engine` | `rag-engine:8003/metrics` | `cardio_documents_ingested_total`, `cardio_chunks_indexed_total`, `cardio_retrievals_total`, `cardio_retrieval_seconds` |
| `qdrant` | `vector-db:6333/metrics` | Qdrant's built-in exporter (`app_info`, collection stats) |
| `prometheus` | `localhost:9090` | self-monitoring |

MLflow 2.11 has **no** Prometheus endpoint, so it is not a target; its runs stay
in the MLflow UI. Every FastAPI service exposes `/metrics` through
`prometheus-fastapi-instrumentator` (`/health`, `/ready`, `/metrics` and
`/static` are excluded so probes do not pollute the graphs).

### 5.2 Check it live

```powershell
# Prometheus target health
curl.exe -s "http://localhost:9090/api/v1/targets?state=active" |
  ConvertFrom-Json | Select-Object -ExpandProperty data |
  Select-Object -ExpandProperty activeTargets |
  Select-Object @{n='job';e={$_.labels.job}}, health, lastError

# One service's metrics
curl.exe -s http://localhost:8001/metrics | Select-String "cardio_model_info"

# Grafana health + the provisioned dashboard
curl.exe -s http://localhost:3000/api/health
curl.exe -s -u "admin:$((Get-Content .env | Select-String GRAFANA_ADMIN_PASSWORD).ToString().Split('=')[1])" `
  http://localhost:3000/api/dashboards/uid/cardio-overview
```

Open **http://localhost:3000** -> folder `CardioAgent-Ops` -> dashboard
**CardioAgent-Ops Overview** (provisioned automatically from
`docker/grafana/dashboards/cardio-overview.json`).

### 5.3 Dashboard contents

| Panel | Answers |
|---|---|
| Services Up (of 5) | is the stack fully scraped? |
| Requests/min, p95 latency, 5xx/min | RED health of the whole stack |
| Request rate / p95 by service | which service is slow or busy |
| Audio analysis p95 (ms) | is ONNX inference still in the 5-35 ms band? |
| Predictions by class | live normal vs pathological mix |
| Served model | candidate, algorithm, threshold and `onnx_sha256` of the deployed model |
| Agent-orchestrator runs by audit status | approved vs rejected explanations |
| Auditor guardrail failures | which guardrail check fired |
| RAG status seen by the cardiologist | retrieved / no_results / unavailable |
| Revision rounds per run | is the guardrail loop converging? |
| Guideline retrievals, Gateway analyses | RAG and edge traffic |

### 5.4 Notes

- The Grafana password comes from `cardio/.env`
  (`GRAFANA_ADMIN_USER`, `GRAFANA_ADMIN_PASSWORD`); **never** commit it.
  `.env.example` carries the placeholders.
- Prometheus keeps 15 days of samples (`PROMETHEUS_RETENTION`) in the
  `prometheus_data` volume; Grafana keeps its database in `grafana_data`.
- Both services drop **all** Linux capabilities (`cap_drop: ALL`) and are
  memory-limited (768 MB / 512 MB).
- Changing the scrape list: edit `docker/prometheus/prometheus.yml`, then
  `curl.exe -X POST http://localhost:9090/-/reload` (the compose command
  enables `--web.enable-lifecycle`).
- Changing a dashboard: edit `docker/grafana/dashboards/cardio-overview.json`;
  Grafana re-reads it every 30 s (`updateIntervalSeconds`).

## 6. Operate and stop the stack

```powershell
docker compose logs -f api-gateway audio-engine agent-orchestrator
docker compose logs -f rag-engine vector-db mlflow-server
docker compose down
```

## Run MLflow without Docker Compose

The audio-engine records benchmark results and inference metrics when
`MLFLOW_TRACKING_URI` points at a reachable tracking server. Start MLflow
locally on Windows in a separate terminal:

```powershell
cd C:\Users\Dell\Desktop\cardio-agent-ops\cardio
py -3.11 -m venv .mlflow-venv
.\.mlflow-venv\Scripts\Activate.ps1
python -m pip install "mlflow==3.18.0"
New-Item -ItemType Directory -Force .mlflow-data | Out-Null
$mlflowData = (Resolve-Path .mlflow-data).Path -replace '\\', '/'
mlflow server --backend-store-uri "sqlite:///$mlflowData/mlflow.db" --default-artifact-root "$mlflowData/artifacts" --host 127.0.0.1 --port 5000
```

Open <http://localhost:5000> to view the tracking UI and keep this terminal
open. In the audio-engine terminal, set the tracking URI before training or
starting Uvicorn:

```powershell
$env:MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"
```

To retrain on the real dataset, fetch it once with
`python tools/fetch_dataset.py --out data/dset` (WAVs + `folds.csv`, gitignored),
then from `services/audio-engine` run
`python -m src.train_benchmark --dataset ../../data/dset --export-dir ../../models --report ../../models/benchmark_report.json`.
It benchmarks Decision Tree and RBF-SVM on the official 3-fold protocol and
exports the recall-selected winner to `models/cardio_model_26.*` (both models
also go to `models/variants/<name>/`).
Successful inference requests appear under `audio-engine-inference`; benchmark
runs appear under `audio-benchmark`. The RAG engine records PDF indexing
and retrieval metrics under `cardio-rag`; the orchestrator records model,
retrieval status, citation counts, token counts, latency, graph mode, audit
status (`approved`/`rejected`), revision count, and analyst severity band under
`cardio-orchestrator`. These services log operational metrics and safe metadata
only: source passages, search queries, audio recordings, and patient data are
not sent to MLflow. MLflow proxies artifact uploads (including audio-engine
model artifacts) through the tracking server. The local
`.mlflow-data` folder stores the database and artifacts.

Named volumes preserve Qdrant, MLflow, uploaded-file state, and the FastEmbed model cache. `docker compose down -v` deletes those volumes. The served model lives in the host `models/` directory (tracked in git) and is mounted read-only, so it is not deleted by `down`.

Useful local interfaces:

- App/API: `http://localhost:8005`
- API schema: `http://localhost:8005/docs`
- Audio-engine schema: `http://localhost:8001/docs`
- RAG API schema: `http://localhost:8003/docs`
- MLflow: `http://localhost:5000`
- Qdrant: `http://localhost:6333/dashboard`
- Groq API (cloud): `https://api.groq.com/openai/v1`

## 7. CI/CD workflow in this repository

`.github/workflows/mlops-ci-cd.yml` runs on pushes and pull requests to `main` or `master`, and has five jobs: `tests` (pytest, including the deployed-model contract), `ml-contract` (fail-fast ONNX contract + sha256 provenance, no Docker), `compose-smoke` (builds the stack, asserts the served `/model.onnx_sha256` equals the committed file, then sends a WAV through the gateway), `build-push` (GHCR images tagged by commit SHA, `push` only), and `deploy` (manual-approval `production` environment, enabled with repository variable `DEPLOY_ENABLED=true`). The first three are CI/build validation; the last two are release/deploy. Push the repository to GitHub and check the Actions tab.

CI does not set `GROQ_API_KEY`, so no key leaves the repository. The smoke test checks that the orchestrator service is up and that the analysis still returns a prediction when the LLM is unconfigured; it does not validate text generation. To exercise real explanations, provide a `GROQ_API_KEY` (locally via `.env`, or in a protected deployment as a secret), run the Compose stack, upload a WAV, and check that `explanation_status` is `generated` and `explanation` is non-empty. If you want CI to validate generation too, add a `GROQ_API_KEY` repository secret and pass it into the orchestrator step.

The deployed ONNX in `models/` is tracked in git on purpose: it is the single source of truth CI verifies and Compose mounts. Generated variants (`models_variants/`) and the legacy synthetic output (`services/audio-engine/models_synthetic/`) stay out of Git. The Groq API key must never be committed — keep it in `.env` locally and in a secrets manager for deployment. For hosted deployment, publish images to a registry, provide the model through a protected artifact/object store or the tracked `models/` mount, and inject `GROQ_API_KEY` as a runtime secret.

## Next stages

1. **RAG quality:** ingest only approved, authoritative guideline PDFs and evaluate retrieval relevance and citation coverage. The service does not crawl URLs or index files automatically.
2. **Fine-tuning:** prepare and validate the instruction dataset, train an adapter/model, evaluate it, and serve it behind any OpenAI-compatible endpoint, then select it through `GROQ_BASE_URL`/`GROQ_MODEL`. Fine-tuning changes response behavior; it does not replace the ONNX audio classifier.
3. **Production hardening:** add authentication to document ingestion, access controls, request retention policy, TLS, secrets handling, model/version provenance, and deployment-specific health/monitoring before handling real patient data.
