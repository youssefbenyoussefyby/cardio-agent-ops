# CardioAgent-Ops — end-to-end test guide

> **Model migration status: PARTIAL.** Existing Docker test commands and expected model details in this guide describe the historical 29-feature deployment. The Audio Engine now requires `models/cardio_model_26.onnx`, which is not present until the dataset and official preprocessing/evaluation rules are reconciled. See [the current contract and blockers](docs/feature-contract-26.md). Unit/API tests pass, but a real-model Compose smoke test cannot pass until that artifact exists.

Everything below runs on **Docker only** (9 containers). PowerShell, from
`C:\Users\Dell\Desktop\cardio-agent-ops\cardio`.

| Container | Host URL | Health |
|---|---|---|
| `cardio-api-gateway` | http://localhost:8000 | `/health` |
| `cardio-audio-engine` | http://localhost:8001 | `/health` |
| `cardio-agent-orchestrator` | http://localhost:8002 | `/health` |
| `cardio-rag-engine` | http://localhost:8003 | `/health` |
| `cardio-vector-db` | http://localhost:6333 | `/readyz` |
| `cardio-mlflow-server` | http://localhost:5000 | `/health` |
| `cardio-prometheus` | http://localhost:9090 | `/-/healthy` |
| `cardio-grafana` | http://localhost:3000 | `/api/health` |
| `cardio-redis` | internal only, port 6379 | `redis-cli ping` |

```powershell
$REPO = "C:\Users\Dell\Desktop\cardio-agent-ops"
$py   = "$REPO\cardio\venv\Scripts\python.exe"
$TMP  = "C:\Users\Dell\AppData\Local\Temp\opencode"
cd "$REPO\cardio"
```

---

## Phase 1 — the stack is up

```powershell
docker compose ps
```

Expect **9 containers**, 8 of them `healthy` (Qdrant has no healthcheck by
design — its image ships no `curl`/`wget`).

If something is not up:

```powershell
docker compose up -d          # start without rebuilding
docker compose logs --tail 40 <service>
```

---

## Phase 2 — every service answers

```powershell
curl.exe -s http://localhost:8001/health   # audio-engine
curl.exe -s http://localhost:8002/health   # agent-orchestrator
curl.exe -s http://localhost:8003/health   # rag-engine
curl.exe -s http://localhost:5000/health   # mlflow-server
curl.exe -s http://localhost:6333/readyz   # qdrant
```

The orchestrator's `/health` must report the 3-agent chain:

```json
{"status":"healthy","graph_mode":"multi","agents":"analyst,cardiologist,auditor","llm_configured":"true",...}
```

The gateway sits on host port 8000, which on this machine is held by
`wslrelay`. If `curl http://localhost:8000/health` fails, run the gateway
checks from inside the network instead (Phase 6).

---

## Phase 3 — Prometheus is scraping

```powershell
# 1. is Prometheus itself healthy?
curl.exe -s http://localhost:9090/-/healthy

# 2. which targets are UP?
curl.exe -s "http://localhost:9090/api/v1/targets?state=active" |
  ConvertFrom-Json | Select-Object -ExpandProperty data |
  Select-Object -ExpandProperty activeTargets |
  Select-Object @{n='job';e={$_.labels.job}}, health, lastError
```

Expect **6 jobs, all `health = up`**:

`prometheus`, `api-gateway`, `audio-engine`, `agent-orchestrator`,
`rag-engine`, `qdrant`.

If a target is `down`, the reason is in `lastError`; the usual cause is that
the service is still starting (wait 30 s) or the metrics endpoint 500s.

### 3.1 Query a metric by hand

```powershell
curl.exe -s "http://localhost:9090/api/v1/query?query=up" |
  ConvertFrom-Json | Select-Object -ExpandProperty data |
  Select-Object -ExpandProperty result |
  Select-Object @{n='job';e={$_.metric.job}}, value
```

```powershell
# which model is being served right now?
curl.exe -s "http://localhost:9090/api/v1/query?query=cardio_model_info" |
  ConvertFrom-Json | Select-Object -ExpandProperty data |
  Select-Object -ExpandProperty result |
  Select-Object -ExpandProperty metric
```

Expect `candidate=tp3_svm_c2`, `threshold=0.29` and the served
`onnx_sha256`.

---

## Phase 4 — Grafana

```powershell
curl.exe -s http://localhost:3000/api/health
```

```powershell
# the provisioned dashboard (default password from .env: cardio-local)
curl.exe -s -u "admin:cardio-local" http://localhost:3000/api/search?query=CardioAgent
curl.exe -s -u "admin:cardio-local" http://localhost:3000/api/datasources
```

Open **http://localhost:3000** → log in (`admin` / `GRAFANA_ADMIN_PASSWORD`
from `.env`) → folder **CardioAgent-Ops** → dashboard
**CardioAgent-Ops Overview**.

The dashboard should show: *Services Up = 5*, request rate and p95 latency per
service, the served model table, and empty (zero) agent/RAG panels until you
generate traffic in Phase 6.

---

## Phase 5 — exercise each service on its own

### 5.1 audio-engine (model + provenance)

```powershell
curl.exe -s http://localhost:8001/model
curl.exe -s http://localhost:8001/ready
curl.exe -s -X POST -F "file=@$TMP\sample.wav" http://localhost:8001/analyze
```

Expect `candidate=tp3_svm_c2`, `threshold=0.29`, the `onnx_sha256`, and
`predicted_class=pathological` with `pathological_probability=0.674`.
Every response echoes `model_sha256` + `threshold` (provenance).

Negative test (must be 400):

```powershell
curl.exe -s -o NUL -w "%{http_code}`n" -X POST -F "file=@C:\Windows\win.ini" http://localhost:8001/analyze
```

### 5.2 rag-engine (ingest + retrieve)

```powershell
curl.exe -s -X POST -F "file=@$TMP\guideline.pdf" -F "title=Test guideline" -F "version=2026" http://localhost:8003/documents
curl.exe -s -X POST http://localhost:8003/retrieve -H "Content-Type: application/json" -d "{\"query\":\"when is a systolic murmur pathological?\",\"top_k\":3}"
```

Expect `201` with `chunks_indexed > 0`, then a retrieve with a non-empty
`results` array and a `score`.

> If the vector store is empty, retrieve returns `results: []` — that is not a
> failure, it just means no PDF has been ingested yet.

### 5.3 agent-orchestrator (LangGraph chain)

```powershell
$body = @{
  acoustic_result = @{
    predicted_class = "pathological"
    confidence = 0.674
    pathological_probability = 0.674
    detected_features = @("low_mfcc0")
    algorithm = "svm_rbf"
    sampling_rate_hz = 2000
    window_seconds = 2.0
  }
} | ConvertTo-Json -Depth 5

Invoke-RestMethod -Method Post -Uri http://localhost:8002/explain `
  -ContentType "application/json" -Body $body |
  Select-Object status, graph_mode, agents, audit_status, rag_status, model
```

Expect `status=generated`, `graph_mode=multi`,
`agents=[analyst,cardiologist,auditor]`, `audit_status=approved` (or
`rejected` if the guardrails fired — both are valid outcomes).

### 5.4 vector-db

```powershell
curl.exe -s http://localhost:6333/collections
```

Expect the `cardio_guidelines` collection after the Phase 5.2 ingest.

### 5.5 mlflow-server (service traces)

```powershell
Invoke-RestMethod -Method Post -Uri http://localhost:5000/api/2.0/mlflow/experiments/search `
  -ContentType "application/json" -Body '{"max_results":50}' |
  Select-Object -ExpandProperty experiments | Select-Object name
```

Expect `audio-engine-inference`, `cardio-rag`, `cardio-orchestrator`.

---

## Phase 6 — end to end through the gateway

```powershell
docker run --rm --network cardio_docker-network `
  -v "${TMP}\e2e_graph.py:/tmp/e2e.py:ro" `
  -v "${TMP}\sample.wav:/data/sample.wav:ro" `
  python:3.11-slim python /tmp/e2e.py
```

Expected:

```text
status: analyzed
predicted_class: pathological
pathological_probability: 0.674
model_sha256: d58de19afabd8faf ...
threshold: 0.29
explanation_status: generated
rag_status: retrieved | no_results
citations: 0 or 1
graph_mode: multi
agents: ['analyst', 'cardiologist', 'auditor']
audit_status: approved
```

This single request produces traffic on **every** service, so afterwards the
Grafana panels and the Prometheus graphs light up:

- *Predictions by class* → pathological
- *Agent-orchestrator runs by audit status* → approved
- *RAG status seen by the cardiologist* → retrieved / no_results
- *Guideline retrievals*, *Gateway analyses by status* → analysed

To verify Redis caching, send the same WAV a second time, then inspect the
gateway's cache counter. The cache key includes the recording hash and the
audio-engine serving-contract version (ONNX, threshold, and preprocessing):

```powershell
curl.exe --fail --silent --show-error -F "file=@$TMP\sample.wav" `
  http://localhost:8000/analyze_pcg -o NUL
$cacheMetrics = (Invoke-WebRequest http://localhost:8000/metrics).Content
if ($cacheMetrics -notmatch 'cardio_gateway_prediction_cache_total\{outcome="hit"\}\s+[1-9]') {
  throw "No Redis prediction-cache hit was recorded."
}
```

Changing the served model or its threshold/preprocessing contract produces a
different cache version and causes a miss.

### 6.1 Full gateway audit (8 checks)

```powershell
(Get-FileHash "$REPO\cardio\models\cardio_model.onnx" -Algorithm SHA256).Hash.ToLower() |
  Set-Content "$TMP\committed_sha.txt" -NoNewline -Encoding ascii

docker run --rm --network cardio_docker-network `
  -v "${TMP}\audit_gateway.py:/tmp/a.py:ro" `
  -v "${TMP}\committed_sha.txt:/data/committed_sha.txt:ro" `
  -v "${TMP}\sample.wav:/data/sample.wav:ro" `
  python:3.11-slim python /tmp/a.py
```

Expect **8/8 passed** (health, reject non-WAV / empty / bad RIFF, accept a real
WAV, provenance, explanation, citations).

### 6.2 Monitoring audit (metrics + targets + Grafana)

```powershell
docker run --rm --network cardio_docker-network `
  -v "${TMP}\audit_monitoring.py:/tmp/a.py:ro" `
  -e GRAFANA_ADMIN_PASSWORD=cardio-local `
  python:3.11-slim python /tmp/a.py
```

Expect **all checks PASS**: every `/metrics` endpoint exposes its metric
families, all 6 Prometheus targets are `up`, the series exist, Grafana is
healthy with the datasource and the `cardio-overview` dashboard provisioned.

---

## Phase 7 — MLflow: model experiments vs service traces

Two different stores — keep them apart:

| Store | Where | Contains |
|---|---|---|
| **Model experiments** | `ML\mlflow.db` (SQLite) | benchmark runs, candidates, `cardio` registry + `champion` alias |
| **Service traces** | Docker MLflow on **:5000** | inference / retrieval / orchestration runs |

Model experiments (start the UI from the `ML` folder):

```powershell
cd "$REPO\ML"
& $py -m mlflow ui --backend-store-uri "sqlite:///C:/Users/Dell/Desktop/cardio-agent-ops/ML/mlflow.db" --port 5050
```

Open http://127.0.0.1:5050 → experiment `cardio-model-pool` → compare the
candidates (`params.candidate`, `metrics.roc_auc`). Port 5050 avoids the
Docker MLflow server on 5000.

Service traces: open http://localhost:5000 → experiments
`audio-engine-inference`, `cardio-rag`, `cardio-orchestrator` → the newest
runs must be `FINISHED`, with `model_sha256`/`threshold` on the inference run
and `graph_mode`/`audit_status`/`revision_count` on the orchestration run.

---

## Phase 8 — cold restart (data must survive)

```powershell
cd "$REPO\cardio"
docker compose down
docker compose up -d
Start-Sleep -Seconds 60
docker compose ps
```

All 9 containers must come back up (8 report healthy; Qdrant has no
healthcheck). The Phase 6 request must still work: the ONNX model, the Qdrant
collection and the MLflow runs live in volumes, not in the container filesystem.

---

## Phase 9 — the test suite

```powershell
cd "$REPO\cardio"
& $py -m pytest -q
```

Expected: **37 passed**.

---

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `docker compose build` fails with `ReadTimeoutError` | PyPI download timeout | the Dockerfiles now use `--timeout 120 --retries 10`; just re-run the build |
| Prometheus target `down` | service not started yet | wait 30 s, check `docker compose logs <service>` |
| Prometheus target `down`, `connection refused` | the service has no `/metrics` | it must be one of the four FastAPI services or Qdrant |
| Grafana login rejected | password changed | read `GRAFANA_ADMIN_PASSWORD` from `.env` |
| Grafana panels empty | no traffic yet | run the Phase 6 request, then wait one scrape (15 s) |
| Gateway unreachable from the host | `wslrelay` owns port 8000 | run the gateway checks inside `cardio_docker-network` (Phase 6) |
| `/explain` returns 503 | provider is not configured or local model name is empty | configure `LLM_PROVIDER` and model/key settings in `.env`; for Ollama, register the GGUF and start `docker compose --profile local-llm up -d --force-recreate agent-orchestrator ollama` |
| `citations: 0` | vector store empty | ingest a PDF (Phase 5.2) |
| First inference ~30 s | ONNX warmup | later calls are 5–35 ms |
