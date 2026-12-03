# CardioAgent-Ops

> **ML status:** the audio engine serves a 2 kHz, 26-feature RBF-SVM selected on the official 3-fold protocol (test recall 0.817 ± 0.019, specificity 0.840 ± 0.004). See [docs/feature-contract-26.md](docs/feature-contract-26.md) and [AUDIT_AND_PLAN.md](AUDIT_AND_PLAN.md) for the audit, results and remaining plan (deep models, LLM fine-tuning, RAG evaluation).

End-to-end containerized MLOps pipeline for heart-sound (phonocardiogram / PCG) classification with ONNX Runtime inference, Redis prediction caching, Qdrant guideline RAG, LangGraph multi-agent clinical explanations, and Prometheus/Grafana/MLflow observability.

[![CI/CD Pipeline](https://github.com/youssefbenyoussefyby/cardio-agent-ops/actions/workflows/mlops-ci-cd.yml/badge.svg)](.github/workflows/mlops-ci-cd.yml)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

> **Research & Decision-Support Disclaimer:** CardioAgent-Ops is an automated audio classification and plain-language explanation prototype. It is **not a medical device**, is not clinically validated, and does not provide medical diagnoses or treatment recommendations.

---

## Table of Contents

1. [Overview](#overview)
2. [Architecture](#architecture)
3. [Quick Start](#quick-start)
4. [Services](#services)
5. [ML Pipeline](#ml-pipeline)
6. [Model Details](#model-details)
7. [Dataset](#dataset)
8. [Redis Caching](#redis-caching)
9. [LangGraph Agent Chain](#langgraph-agent-chain)
10. [RAG Engine](#rag-engine)
11. [Monitoring](#monitoring)
12. [Testing](#testing)
13. [CI/CD](#cicd)
14. [Model Replacement](#model-replacement)
15. [Environment Variables](#environment-variables)
16. [Project Structure](#project-structure)
17. [Contributing](#contributing)
18. [License](#license)

---

## Overview

CardioAgent-Ops combines acoustic machine learning, retrieval-augmented generation (RAG), and multi-agent guardrails inside a single Docker Compose stack. A user or client submits a `.wav` phonocardiogram (PCG) recording through the FastAPI gateway (`api-gateway`), which validates the RIFF/WAVE payload, checks a version-isolated Redis prediction cache, and routes uncached audio to the `audio-engine` microservice for deterministic 2 kHz preprocessing (band-pass 25–400 Hz, 26 MFCC mean/std features) and ONNX Runtime classification (`normal` vs. `pathological`).

Once an acoustic prediction is produced, `api-gateway` forwards the structured inference output to `agent-orchestrator`, a LangGraph `StateGraph` service running three sequential agents: **Analyst** (deterministic severity-band triage), **Cardiologist** (guideline retrieval from `rag-engine` backed by Qdrant, then an OpenAI-compatible chat call), and **Auditor** (deterministic safety guardrails with a bounded revision loop). The provider is configurable for local Ollama, vLLM, or hosted Groq. The optional Ollama container is wired, but the medically fine-tuned quantized model artifact remains pending the ML phase. If an LLM or Qdrant is unavailable, the gateway still returns the ONNX prediction with a clear unavailable status.

For MLOps governance and reproducibility, the deployed ONNX model (`models/cardio_model_26.onnx`) and its contract (`models/cardio_model_26.json`) are mounted read-only into `audio-engine` rather than baked into Docker images. At startup the engine refuses any model whose SHA-256, feature contract version or input shape does not match its metadata. Operational metrics and experiment traces flow to Prometheus, Grafana, and MLflow, while GitHub Actions validates tests, ONNX contract provenance, and full Compose end-to-end execution on every push and pull request.

---

## Architecture

The Compose stack runs **8 exposed-port services plus 1 internal-only Redis prediction cache** (`9` containers total) on a shared bridge network (`docker-network`).

```mermaid
flowchart TD
    User["User / Browser / API Client"] -->|"POST /analyze_pcg (.wav)"| GW["api-gateway (:8000)"]
    GW <-->|"SHA-256 Prediction Cache (TTL)"| Redis["redis (:6379 internal)"]
    GW -->|"POST /analyze & GET /model"| AE["audio-engine (:8001, ONNX Runtime)"]
    AE -.->|"Read-Only Mount ./models:/app/models:ro"| ModelVol["cardio_model_26.onnx + cardio_model_26.json"]
    GW -->|"POST /explain"| Orch["agent-orchestrator (:8002, LangGraph)"]

    subgraph LangGraph["LangGraph Clinical Chain"]
        Analyst["Analyst Agent (Deterministic Triage)"] --> Cardio["Cardiologist Agent (RAG + Prompt)"]
        Cardio --> Auditor["Auditor Agent (Guardrails)"]
        Auditor -->|"Revise (<= GRAPH_MAX_REVISIONS)"| Cardio
    end

    Orch --> Analyst
    Cardio -->|"POST /retrieve"| RAG["rag-engine (:8003, FastEmbed)"]
    RAG <-->|"Cosine Vector Search"| Qdrant["vector-db / Qdrant (:6333)"]
    Cardio -->|"Local OpenAI-compatible API"| Ollama["Ollama (optional local-llm profile)"]

    AE -.->|"Inference Logs"| MLflow["mlflow-server (:5000)"]
    RAG -.->|"Ingest / Retrieval Logs"| MLflow
    Orch -.->|"Orchestration Logs"| MLflow

    Prom["prometheus (:9090)"] -->|"Scrape /metrics (15s)"| GW
    Prom -->|"Scrape /metrics"| AE
    Prom -->|"Scrape /metrics"| Orch
    Prom -->|"Scrape /metrics"| RAG
    Prom -->|"Scrape /metrics"| Qdrant
    Grafana["grafana (:3000)"] -->|"PromQL Queries"| Prom
```

---

## Quick Start

### Prerequisites

- Docker Engine & Docker Compose v2 (`docker compose`)
- **Python 3.11** for running tests or training locally (pinned in `.python-version`). The services and CI run 3.11; other versions are not tested. With `uv`: `uv venv --python 3.11 && uv pip install -r requirements-dev.txt`.
- A local, registered Ollama model for explanations (pending the ML artifact). Groq is an optional hosted fallback; the ONNX prediction path works without either LLM.

### 1. Clone and configure environment

```bash
git clone https://github.com/youssefbenyoussefyby/cardio-agent-ops.git
cd cardio-agent-ops
cp .env.example .env
```

Edit `.env` to choose the LLM provider and change `GRAFANA_ADMIN_PASSWORD`. For local Ollama, keep `LLM_PROVIDER=ollama`; set `OLLAMA_MODEL` after registering the trained GGUF. To use Groq instead, set `LLM_PROVIDER=groq` and provide its API key. **With no LLM configured the stack still works end to end:** the Cardiologist falls back to an offline, Auditor-checked template writer that cites the retrieved guideline pages.

```dotenv
LLM_PROVIDER=ollama
OLLAMA_MODEL=
GRAFANA_ADMIN_PASSWORD=your-strong-local-password
```

### 2. Build and start the stack

One script runs the whole project (Git Bash on Windows, or `.\run.ps1 <command>` from PowerShell; Linux and macOS):

```bash
./run.sh up          # build + start Compose, index the guidelines, sync MLflow, pre-flight check (prints READY)
./run.sh check       # 8 services healthy + 3 real analyses through the agent chain
./run.sh status      # containers and health;  ./run.sh logs [service];  ./run.sh down
./run.sh test        # pytest suite
./run.sh train       # re-run the classical benchmark (DT, SVM, Random Forest, XGBoost) and merge all results
./run.sh k8s         # deploy the same images on the current Kubernetes context (k8s/, kustomize)
./run.sh k8s-status  # pods, services, volumes;  ./run.sh k8s-down removes the namespace
```

`./run.sh k8s` needs `kubectl` and a cluster (Docker Desktop → Settings → Kubernetes → Enable, or kind/minikube).
It builds the images plus a `cardio-agent-ops/models` image carrying the ONNX models, creates the Secret from
`.env`, applies `k8s/`, waits for every rollout and port-forwards each UI at its Compose port + 10000
(gateway http://localhost:18005). See [`docs/REPORT.md` §9](docs/REPORT.md).

The manual equivalent of `./run.sh up`:

```bash
docker compose up --build -d
docker compose ps
```

This starts the core stack. Ollama is optional and does not download model
weights unless its profile is selected. After the trained GGUF is available,
register it as described in [`models/llm/README.md`](models/llm/README.md), then run:

```bash
docker compose --profile local-llm up -d
```

### 3. Open the UI or call the API

- **Upload UI:** Open [http://localhost:8005](http://localhost:8005) and upload a `.wav` PCG recording.
- **API request:**

```bash
curl -F "file=@sample.wav" http://localhost:8005/analyze_pcg
```

- **Pre-flight check:** `python tools/demo_check.py` checks every service and runs three held-out recordings through the full chain (prints `READY`). The presentation runbook is [`docs/PRESENTATION.md`](docs/PRESENTATION.md).
- **Swagger / OpenAPI docs:** `http://localhost:8005/docs` (`api-gateway`), `http://localhost:8001/docs` (`audio-engine`), `http://localhost:8003/docs` (`rag-engine`).

---

## Services

| Service | Port | Description | Tech |
|---|---|---|---|
| `api-gateway` | `8000` | Public entry point, upload UI (`/`), RIFF/WAVE validation, upload persistence, Redis cache lookup, downstream orchestration (`/analyze_pcg`, `/api/gateway/audio`) | Python 3.11, FastAPI, Uvicorn, `httpx`, `redis.asyncio` |
| `audio-engine` | `8001` | 2 kHz preprocessing, 26-D MFCC mean/std contract (`mfcc_mean_std_26_2k_v2`), ONNX Runtime inference with shape and SHA-256 validation (`/analyze`, `/infer`, `/model`, `/benchmark`) | Python 3.11, FastAPI, ONNX Runtime, NumPy, SciPy, Librosa |
| `agent-orchestrator` | `8002` | Multi-agent clinical explanation chain (`Analyst -> Cardiologist -> Auditor`) with bounded revision guardrails and configurable Ollama/vLLM/Groq provider (`/explain`, `/health`) | Python 3.11, FastAPI, LangGraph, LangChain Core, Pydantic, `httpx` |
| `ollama` | `11434` internal | Optional local LLM server, enabled with Compose profile `local-llm`; user-supplied GGUF model only | Official `ollama/ollama` image |
| `rag-engine` | `8003` | Text-based PDF guideline ingestion, page-aware chunking, local FastEmbed embedding, Qdrant indexing & retrieval (`/documents`, `/retrieve`) | Python 3.11, FastAPI, FastEmbed, `pypdf`, `langchain-text-splitters`, `qdrant-client` |
| `vector-db` | `6333` (HTTP), `6334` (gRPC) | Vector database storing embedded guideline chunks and metadata in the `cardio_guidelines` collection | Qdrant (`qdrant/qdrant:v1.20.3`) |
| `mlflow-server` | `5000` | Central experiment tracking and HTTP artifact proxy backed by SQLite (`/mlflow/mlflow.db`) | MLflow (`ghcr.io/mlflow/mlflow:v2.11.3`) |
| `prometheus` | `9090` | Scrapes `/metrics` from all 4 FastAPI services and Qdrant every 15 seconds using `docker/prometheus/prometheus.yml` | Prometheus (`prom/prometheus:v3.5.0`) |
| `grafana` | `3000` | Pre-provisioned monitoring UI with Prometheus datasource and 15-panel `CardioAgent-Ops Overview` dashboard | Grafana (`grafana/grafana:12.3.1`) |
| `redis` | `6379` *(internal only)* | Ephemeral in-memory LRU cache (`192mb`, `allkeys-lru`, no disk persistence) for `api-gateway` acoustic predictions | Redis (`redis:8.2.0-alpine`) |

> **Note on `services/llm-finetuning/`:** This directory includes an explicit-config QLoRA/PEFT adapter training script and instruction data. No adapter has been trained, and it is not a running Compose service; see [`services/llm-finetuning/README.md`](services/llm-finetuning/README.md).

---

## ML Pipeline

Training runs from two versioned, tested scripts on the official 3-fold protocol (patient-grouped inner splits,
test fold scored once):

- [`services/audio-engine/src/train_benchmark.py`](services/audio-engine/src/train_benchmark.py): Decision Tree, SVM-RBF, Random Forest, XGBoost on 26 MFCC statistics (`./run.sh train`);
- [`services/audio-engine/src/train_deep.py`](services/audio-engine/src/train_deep.py): Custom CNN, ResNet18 transfer, Transformer-CNN on 2 s log-mel windows;
- [`tools/merge_benchmark.py`](tools/merge_benchmark.py) merges every model into [`models/benchmark_report.json`](models/benchmark_report.json) and applies the selection rule (highest pathological recall; within 0.02, best specificity).

| Model | Recall (pathological) | Specificity | ROC-AUC |
|---|---|---|---|
| XGBoost | 0.836 ± 0.020 | 0.801 ± 0.012 | 0.900 |
| Random Forest | 0.819 ± 0.012 | 0.810 ± 0.007 | 0.899 |
| **SVM-RBF (selected, default)** | 0.817 ± 0.019 | 0.840 ± 0.004 | 0.912 |
| Custom CNN | 0.791 ± 0.050 | 0.830 ± 0.027 | 0.898 |
| Transformer-CNN | 0.776 ± 0.054 | 0.896 ± 0.019 | 0.928 |
| Decision Tree | 0.772 ± 0.039 | 0.746 ± 0.045 | 0.838 |
| ResNet18 transfer | 0.766 ± 0.065 | 0.902 ± 0.026 | 0.929 |

All six finished models are served as variants (`GET /api/models`, the UI's model menu). The executed notebooks
[`20_train_classical_models`](notebooks/20_train_classical_models.ipynb), [`21_train_deep_models`](notebooks/21_train_deep_models.ipynb)
and [`22_benchmark_selection_serving`](notebooks/22_benchmark_selection_serving.ipynb) walk through training,
selection, MLflow and serving with the real code. The full write-up is [`docs/REPORT.md`](docs/REPORT.md) §3.

**Earlier exploration (not the source of the served models).** The **8 Google Colab notebooks** below came first (see also [`notebooks/README.md`](notebooks/README.md)):

1. [`01_dataset_validation.ipynb`](notebooks/01_dataset_validation.ipynb) — Optional comprehensive Drive audit: validates directory layout and `.wav`/`.data`/`.png` triplets, scans file integrity/duplicates/overlaps, and writes a manifest and report.
2. [`02_preprocessing.ipynb`](notebooks/02_preprocessing.ipynb) — Fast path: uses the user-confirmed `.data` MFCC sidecars for classical models and `.png` Mel-spectrograms for deep models, pairs exact base names, and packages `cardio_feature_cache.zip`. It does not set a WAV window size.
3. [`03_baseline_models.ipynb`](notebooks/03_baseline_models.ipynb) — Trains Decision Tree, RBF SVM, Custom 2D CNN, ResNet18 transfer learning, and Transformer-CNN on one explicitly selected exploratory train/test directory pair. It does not infer official fold pairing.
4. [`04_three_fold_experiments.ipynb`](notebooks/04_three_fold_experiments.ipynb) — Aggregates 3-fold metrics (`mean`, `std`, `min`, `max`) and ranks single models.
5. [`05_hyperparameter_tuning.ipynb`](notebooks/05_hyperparameter_tuning.ipynb) — Leakage-safe bounded hyperparameter search on train-only validation splits for both classical (Decision Tree, RBF SVM) and PyTorch deep models.
6. [`06_ensemble_experiments.ipynb`](notebooks/06_ensemble_experiments.ipynb) — Evaluates hard voting, soft voting, and weighted voting on aligned out-of-fold validation probabilities.
7. [`07_model_comparison.ipynb`](notebooks/07_model_comparison.ipynb) — Compares best single model vs. best ensemble on identical out-of-fold records to produce `model_selection.json`.
8. [`08_final_training_and_onnx.ipynb`](notebooks/08_final_training_and_onnx.ipynb) — Reproducibly fits and exports an unselected 26-feature SVM candidate from a training fold and verifies conversion parity; it does not use test folds or promote a production model.

For full step-by-step Colab instructions (Drive paths, GPU usage, MLflow setup, troubleshooting), see **[COLAB_GUIDE.md](COLAB_GUIDE.md)**.

---

## Model Details

The deployed model in [`models/`](models/) is mounted read-only into `audio-engine` (`./models:/app/models:ro`). It was trained and selected by [`services/audio-engine/src/train_benchmark.py`](services/audio-engine/src/train_benchmark.py) on the official 3-fold protocol (3,783 recordings: PhysioNet/CinC 2016 sets a–f + PASCAL). Full results, including a 44.1 kHz control run and per-source recall, are in [`models/benchmark_report.json`](models/benchmark_report.json) and [AUDIT_AND_PLAN.md §8](AUDIT_AND_PLAN.md#8-runtime-verification).

| Property | Value |
|---|---|
| **Algorithm** | `svm_rbf`: `StandardScaler` → `SVC(kernel="rbf", C=3.0, gamma=0.1, class_weight="balanced")`, embedded in ONNX |
| **Input Contract** | `mfcc_vector`, shape `[None, 26]` (`float32`), contract `mfcc_mean_std_26_2k_v2` |
| **Output Contract** | `probabilities`, shape `[None, 2]`, `class_names: ["normal", "pathological"]` |
| **Operating Threshold** | `0.278`: best specificity at out-of-fold recall ≥ 0.80 (computed on training data only) |
| **Selection Rule** | Highest mean pathological recall over the 3 test folds; near-ties (±0.02) go to specificity |
| **3-fold test metrics** | recall `0.817 ± 0.019`, specificity `0.840 ± 0.004`, precision `0.600 ± 0.009`, F1 `0.692 ± 0.011`, ROC-AUC `0.912 ± 0.002` |
| **Variants** | `models/variants/{svm_rbf,decision_tree}/` (Decision Tree: recall `0.772`, specificity `0.746`) |
| **ONNX** | opset 17; sklearn↔ONNX parity checked on 512 rows; SHA-256 recorded in `cardio_model_26.json` |

`models/cardio_model.onnx` (29 features, `legacy_29`) is the historical model, preserved for provenance and never served.

### Preprocessing & 26 Features

Every recording passes through [`services/audio-engine/src/preprocessor.py`](services/audio-engine/src/preprocessor.py). Details are in [docs/feature-contract-26.md](docs/feature-contract-26.md).

- **Audio conditioning:** WAV decode → mono `float32` → resample to **2000 Hz** → Butterworth band-pass **25–400 Hz** → peak-normalise to `[-1, 1]`. The complete recording is used, with no crop or padding.
- **MFCC:** 13 coefficients, mel bank 64 bands over 20–1000 Hz, `n_fft=256`, `hop_length=32`.
- **26 features:** `mfcc_1_mean … mfcc_13_mean`, then `mfcc_1_std … mfcc_13_std` (population std).

### Provenance Enforcement

`AudioEngine._load()` requires `/app/models/cardio_model_26.onnx` and verifies its 26-feature metadata and SHA-256. There is no fallback to the legacy model. Any mismatch raises a `RuntimeError`, refusing to serve an unverified artifact. Every inference response and `GET /model` call includes `model_sha256` / `onnx_sha256` and `threshold`.

---

## Dataset

The committed benchmark report and deployed ONNX model are **historical artifacts** from an earlier dataset/run. They are not verified statistics for the newly confirmed Drive tree at `/content/drive/MyDrive/Colab Notebooks/dset/train`. In particular, no patient/session grouping or overlap conclusion from that historical benchmark is applied to the confirmed dataset. Run [`01_dataset_validation.ipynb`](notebooks/01_dataset_validation.ipynb) for current file-level results.

---

## Redis Caching

`api-gateway` uses an internal Redis container (`redis://redis:6379/0`) as a best-effort acoustic prediction cache so repeated uploads of identical `.wav` bytes skip redundant preprocessing and ONNX inference:

- **Key derivation (`prediction_cache_key`):**
  ```text
  cardio:prediction:v1:{sha256(audio_bytes)}:{sha256(model_version)}
  ```
  where `model_version` is fetched from `GET audio-engine:8001/model` (`model_version_digest`), which hashes the served `onnx_sha256`, `algorithm`, `input_type`, `output_type`, `n_features`, `class_names`, `threshold`, preprocessing parameters, and `inference.py`/`preprocessor.py` code digests. Replacing the ONNX file, threshold, or preprocessing automatically invalidates old keys.
- **Write-time safety check:** Before calling `SET`, the gateway checks that `acoustic_result["model_sha256"]` equals the `onnx_sha256` returned earlier by `/model`.
- **TTL & memory policy:** Controlled by `REDIS_CACHE_TTL_SECONDS` (default `3600` seconds). Redis runs with `--save "" --appendonly no --maxmemory 192mb --maxmemory-policy allkeys-lru` and exposes no host port.
- **Graceful degradation:** If Redis is unreachable, unconfigured (`REDIS_URL` empty), or returns an error, `api-gateway` logs a warning, bypasses the cache, and calls `audio-engine` normally. Cache outcomes (`hit`, `miss`, `unavailable`, `disabled`) are exported via `cardio_gateway_prediction_cache_total`.

---

## LangGraph Agent Chain

`services/agent-orchestrator/src/graph.py` compiles a LangGraph `StateGraph` (`GRAPH_MODE=multi`, default) backed by Pydantic schemas (`AcousticResult`, `ExplainRequest`, `ExplainResponse`, `Citation`) and typed graph state (`ClinicalState`):

```text
START ──▶ Analyst ──▶ Cardiologist (RAG + configured LLM) ──▶ Auditor ──▶ END
                           ▲                               │
                           └────── revise (<= max) ────────┘
```

1. **Analyst (`_analyst_node`):** Deterministic triage with zero LLM calls. Maps `pathological_probability` to a `severity_band` (`low` `< 0.30`, `borderline` `< 0.50`, `elevated` `< 0.75`, `high` `>= 0.75`), populates `risk_flags`, and sets `referral_suggested` for `elevated`/`high` bands.
2. **Cardiologist (`_cardiologist_node`):** Queries `rag-engine` (`POST /retrieve`, `top_k=4`) for guideline context, formats retrieved passages explicitly marked as untrusted reference text, and calls the configured provider's OpenAI-compatible `/chat/completions` endpoint using a LangChain `ChatPromptTemplate`. Local Ollama uses `OLLAMA_MODEL`; vLLM uses `LLM_BASE_URL` and `LLM_MODEL`; Groq remains an optional hosted provider.
3. **Auditor (`_auditor_node`):** Runs deterministic safety guardrails (`_audit_explanation`):
   - `non_trivial`: length `>= 80` characters
   - `states_predicted_class`: explicitly names `normal` or `pathological`
   - `states_not_a_diagnosis`: includes an explicit non-diagnosis disclaimer
   - `mentions_clinician`: advises review by a qualified clinician/doctor/cardiologist
   - `probability_consistent`: any quoted `%` value is within `±5.0` percentage points of `pathological_probability * 100`
   - `no_unsafe_claims`: blocks phrases such as `"you have "`, `"diagnosis is "`, `"i diagnose"`, `"prescribe"`, `"take medication"`, `"start medication"`
   - `citations_supported`: when guideline passages were retrieved, confirms the explanation references a guideline/source/citation

If any check fails and `revision_count < GRAPH_MAX_REVISIONS` (default `1`), the graph routes back to the Cardiologist with the failed check names attached. If it still fails after reaching `GRAPH_MAX_REVISIONS`, the orchestrator returns `audit_status: "rejected"` and replaces the draft with a fixed safe template rather than looping indefinitely. When no LLM is configured, or the provider call fails, the Cardiologist writes a deterministic explanation from the model output and the citations (`model: "template"`); the Auditor checks it like any other draft. Setting `GRAPH_MODE=single` restores the one-shot Cardiologist pass (`audit_status: "not_run"`).

---

## RAG Engine

`services/rag-engine/src/main.py` manages clinical guideline ingestion and semantic retrieval without requiring PyTorch in the runtime image:

- **Ingestion (`POST /documents`):** Accepts text-based, unencrypted `.pdf` uploads (validated `%PDF-` header, max `25 MB`, `500` pages, `5,000,000` extracted characters) with required `title` and optional `source_url` / `version`. Extracts page text with `pypdf`, splits into chunks (`RecursiveCharacterTextSplitter`, `chunk_size=900`, `chunk_overlap=120`), embeds locally using FastEmbed (`sentence-transformers/all-MiniLM-L6-v2`, pre-warmed during app lifespan), and upserts vectors into Qdrant (`cardio_guidelines`, Cosine distance) while replacing stale chunks for the same document key.
- **Retrieval (`POST /retrieve`):** Embeds the query (`top_k` `1–10`), filters Qdrant points by `embedding_model` to prevent cross-model vector mixing, and returns passages with `title`, `source_url`, `version`, `page`, and cosine `score`. (`qdrant-client` is pinned to `1.8.2` to match `qdrant/qdrant:v1.8.4`.)
- **MLflow privacy:** Operational counts, latencies, and scores are logged to the `cardio-rag` MLflow experiment; raw PDF text, source titles/URLs, and retrieval queries are never sent to MLflow.

Example ingestion and retrieval:

```bash
curl -F "file=@guideline.pdf;type=application/pdf" \
  -F "title=Heart Sound Guideline" \
  -F "version=2025" \
  http://localhost:8003/documents

curl -X POST http://localhost:8003/retrieve \
  -H "Content-Type: application/json" \
  -d '{"query":"heart sound clinical guideline","top_k":4}'
```

---

## Monitoring

### Prometheus & Grafana

Every FastAPI service exposes `/metrics` via `prometheus-fastapi-instrumentator` (each with a private `CollectorRegistry`), excluding `/health`, `/ready`, `/metrics`, and `/static.*` from HTTP RED metrics. [`docker/prometheus/prometheus.yml`](docker/prometheus/prometheus.yml) scrapes 6 jobs every 15 seconds:

- `api-gateway` (`api-gateway:8000/metrics`): `cardio_gateway_analyses_total`, `cardio_gateway_pipeline_seconds`, `cardio_gateway_explanations_total`, `cardio_gateway_prediction_cache_total`
- `audio-engine` (`audio-engine:8001/metrics`): `cardio_model_info`, `cardio_analysis_seconds`, `cardio_model_inference_ms`, `cardio_predictions_total`, `cardio_analysis_errors_total`
- `agent-orchestrator` (`agent-orchestrator:8002/metrics`): `cardio_graph_runs_total`, `cardio_graph_seconds`, `cardio_graph_revisions`, `cardio_audit_failed_checks_total`, `cardio_rag_status_total`, `cardio_citations`
- `rag-engine` (`rag-engine:8003/metrics`): `cardio_documents_ingested_total`, `cardio_chunks_indexed_total`, `cardio_ingest_seconds`, `cardio_retrievals_total`, `cardio_retrieval_seconds`, `cardio_retrieved_passages`
- `qdrant` (`vector-db:6333/metrics`): Qdrant built-in exporter
- `prometheus` (`localhost:9090`): self-monitoring

Grafana (`http://localhost:3000`) automatically provisions the Prometheus datasource and the 15-panel **CardioAgent-Ops Overview** dashboard from [`docker/grafana/dashboards/cardio-overview.json`](docker/grafana/dashboards/cardio-overview.json) (showing service availability, global RED request rate/latency/5xx, ONNX latency, predicted class mix, served model identity, LangGraph audit verdicts, guardrail failure breakdown, RAG retrieval status, and revision rounds).

### MLflow Tracking

MLflow (`http://localhost:5000`) stores SQLite metadata and artifacts in the `mlflow_data` Docker volume, recording runs across `audio-engine-inference`, `cardio-rag`, `cardio-rag-evaluation` and `cardio-orchestrator` without logging raw WAV audio, PDF text, or patient data. Training runs (`audio-benchmark`, `llm-qlora`) are logged to the committed file store `mlruns/`; `python tools/sync_mlruns.py` copies them to the server so one UI shows training and serving.

---

## Testing

Run the unit, contract, and mocked integration test suite locally (no Docker or `GROQ_API_KEY` required):

```bash
python -m pytest tests/ -v
```

There are **9 test files** (`66` collected tests in total; configured via `pytest.ini`):

| File | Tests | Scope |
|---|---|---|
| [`tests/test_api.py`](tests/test_api.py) | 10 | Gateway `/health`, `/analyze_pcg` validation (non-`.wav`, empty, bad RIFF/WAVE header), `/api/gateway/audio` compatibility, agent metadata forwarding, and gateway Redis prediction-cache hit & invalidation |
| [`tests/test_audio.py`](tests/test_audio.py) | 7 | PCM decode/downmix/resampling, Librosa reference extraction, exact 26-feature vector order, and diagnostics excluded from the model vector |
| [`tests/test_e2e.py`](tests/test_e2e.py) | 7 | Mocked end-to-end `api-gateway -> audio-engine -> agent-orchestrator` pipeline: normal/pathological predictions, orchestrator fallback, audio-engine 502/503 propagation, `PCGAnalysisResponse` schema, provenance (`model_sha256`, `threshold`), and multi-agent metadata |
| [`tests/test_llm_finetuning.py`](tests/test_llm_finetuning.py) | 4 | QLoRA input formatting, required JSONL fields, train/validation path separation, stable SHA-256 helper |
| [`tests/test_ml_contract.py`](tests/test_ml_contract.py) | 8 | Default 26-feature model path, preserved legacy artifact hash and `[None,29]` contract; synthetic candidate ONNX `[None,26]` shape and parity, `[N, 2]` `probabilities` output, threshold & `onnx_sha256` match, dummy inference sum-to-1, per-prediction `model_sha256`, `model_version_digest` invalidation |
| [`tests/test_orchestrator.py`](tests/test_orchestrator.py) | 14 | Health, mocked Groq/Ollama endpoint calls, RAG citations & untrusted-context prompt wrapping, LangGraph 3-node topology, Analyst triage, Auditor approval/rejection/bounded revision loop, `GRAPH_MODE=single` fallback |
| [`tests/test_rag.py`](tests/test_rag.py) | 3 | PDF ingestion & Qdrant indexing (mocked), citation retrieval, non-PDF 400 rejection, verification that MLflow logs safe metadata only |
| [`tests/test_rag_evaluation.py`](tests/test_rag_evaluation.py) | 5 | Exact source matching and ranking metrics for a supplied RAG gold set; no invented queries or labels |
| [`tests/test_redis.py`](tests/test_redis.py) | 8 | Redis prediction-cache key determinism, audio & model-version isolation, `cardio:prediction:v1:<audio>:<version>` format, disabled-Redis fallback, graceful degradation on Redis read/write errors, configurable `REDIS_CACHE_TTL_SECONDS`, JSON serialization |

> **Live Docker Stack Verification:** Multi-container end-to-end tests (including live Redis hits and full `/analyze_pcg` execution) also run in the CI `compose-smoke` job ([`.github/workflows/mlops-ci-cd.yml`](.github/workflows/mlops-ci-cd.yml)) and are documented in [`TESTING_GUIDE.md`](TESTING_GUIDE.md).

---

## CI/CD

[`.github/workflows/mlops-ci-cd.yml`](.github/workflows/mlops-ci-cd.yml) runs on pushes to `main`, `master`, and `v*` tags, and on pull requests to `main` and `master`:

1. **`tests`:** Checks `docker compose config --quiet`, installs `requirements-dev.txt` on Python 3.11, runs Ruff lint and pytest with terminal/XML coverage, and uploads `coverage.xml` as an artifact.
2. **`dependency-audit`:** Runs `pip-audit` against `requirements-dev.txt`. The local environment could not reach the package advisory service, so no vulnerability result is claimed here.
3. **`ml-contract`:** Fast no-Docker gate installing minimal inference dependencies, running `pytest tests/test_ml_contract.py -q`, and asserting `sha256(models/cardio_model_26.onnx) == models/cardio_model_26.json["onnx_sha256"]`.
3. **`compose-smoke`:** Depends on `tests` and `ml-contract`; builds and launches the Compose stack (`docker compose up --build -d`), polls `:8000/health`, `:8001/health`, `:8002/health`, `:8003/health`, `:6333/readyz`, and `:5000/`, verifies `redis-cli ping`, checks `GET :8001/model` matches the committed ONNX SHA-256, sends a generated 2 s WAV twice to `POST :8000/analyze_pcg` to confirm ONNX prediction + Redis cache hit metric (`cardio_gateway_prediction_cache_total{outcome="hit"}`), and tears down the stack.
4. **`build-push`:** Runs on `push` after the 3 validation jobs pass; builds `audio-engine`, `api-gateway`, `agent-orchestrator`, and `rag-engine` and pushes them to `ghcr.io` tagged by short commit SHA (plus `latest` on the default branch).
6. **`deploy`:** Runs on `push` to `main` only when repository variable `DEPLOY_ENABLED == 'true'`, gated by the manual-approval `production` GitHub environment; template job pulling the SHA-tagged GHCR images.

---

## Model Replacement

Because `models/cardio_model_26.onnx` and `models/cardio_model_26.json` (plus `models/variants/`) are mounted at runtime (`./models:/app/models:ro`) instead of baked into Docker images, you can upgrade or roll back the classifier without rebuilding service images. Every model under `models/variants/` is loaded too and can be chosen per request in the upload UI.

See **[MODEL_REPLACEMENT_GUIDE.md](MODEL_REPLACEMENT_GUIDE.md)** for the full replacement, SHA-256 verification, metadata schema, rollback, and CI contract workflow.

---

## Environment Variables

### User-Configurable Variables (`.env.example`)

| Variable | Default | Required | Service(s) | Description |
|---|---|---|---|---|
| `LLM_PROVIDER` | `ollama` in `.env.example` | No | `agent-orchestrator` | `ollama`, `vllm`, or `groq` OpenAI-compatible provider |
| `OLLAMA_MODEL` | *(empty until model is available)* | For local explanations | `agent-orchestrator` | Registered Ollama name for the user-supplied quantized model |
| `LLM_BASE_URL` | *(empty)* | For vLLM | `agent-orchestrator` | OpenAI-compatible vLLM endpoint base URL |
| `LLM_MODEL` | *(empty)* | For vLLM | `agent-orchestrator` | Served model name |
| `LLM_API_KEY` | *(empty)* | For authenticated vLLM | `agent-orchestrator` | Optional provider key |
| `GROQ_API_KEY` | *(empty)* | For Groq fallback | `agent-orchestrator` | API key from Groq Console; used only with `LLM_PROVIDER=groq` |
| `GROQ_BASE_URL` / `GROQ_MODEL` | Groq defaults | For Groq | `agent-orchestrator` | Hosted fallback endpoint and model name |
| `GRAPH_MODE` | `multi` | No | `agent-orchestrator` | `multi` (Analyst → Cardiologist → Auditor LangGraph) or `single` (one-shot explainer) |
| `GRAPH_MAX_REVISIONS` | `1` | No | `agent-orchestrator` | Maximum Auditor → Cardiologist revision loops before marking `audit_status: "rejected"` |
| `REDIS_CACHE_TTL_SECONDS` | `3600` | No | `api-gateway` | Expiration time in seconds for cached prediction entries |
| `QDRANT_COLLECTION` | `cardio_guidelines` | No | `rag-engine` | Target Qdrant vector collection name |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | No | `rag-engine` | FastEmbed model name used for document and query embeddings |
| `GRAFANA_ADMIN_USER` | `admin` | No | `grafana` | Grafana admin username |
| `GRAFANA_ADMIN_PASSWORD` | `change-me-cardio-local` | Recommended | `grafana` | Grafana admin password (Compose fallback: `cardio-local`) |
| `PROMETHEUS_RETENTION` | `15d` | No | `prometheus` | Time-series retention duration (`--storage.tsdb.retention.time`) |

### Compose-Managed Service Variables

`docker-compose.yml` wires internal service URLs and model settings automatically:
- `api-gateway`: `AUDIO_ENGINE_URL=http://audio-engine:8001`, `ORCHESTRATOR_URL=http://agent-orchestrator:8002`, `REDIS_URL=redis://redis:6379/0`, `UPLOAD_DIR=/data/uploads` (default in code)
- `audio-engine`: `MODEL_DIR=/app/models`, `MODEL_PATH=/app/models/cardio_model_26.onnx`, `MODEL_META_PATH=/app/models/cardio_model_26.json`, `MLFLOW_TRACKING_URI=http://mlflow-server:5000`
- `agent-orchestrator`: `RAG_ENGINE_URL=http://rag-engine:8003`, `AUDIO_ENGINE_HOST=http://audio-engine:8001`, `MLFLOW_TRACKING_URI=http://mlflow-server:5000`
- `rag-engine`: `QDRANT_URL=http://vector-db:6333`, `MLFLOW_TRACKING_URI=http://mlflow-server:5000`, `HF_HOME=/home/appuser/.cache/huggingface`

---

## Project Structure

```text
cardio/
├── .github/workflows/
│   └── mlops-ci-cd.yml                  # 5-job GitHub Actions CI/CD workflow
├── data/
│   ├── processed/
│   └── raw/{pascal,physionet}/
├── docker/
│   ├── grafana/
│   │   ├── dashboards/cardio-overview.json
│   │   └── provisioning/{dashboards,datasources}/
│   ├── ollama/Modelfile                  # placeholder template; no weights bundled
│   └── prometheus/prometheus.yml
├── guidelines/                          # Local placeholder for guideline PDFs
├── models/                              # Tracked ONNX artifact mounted into audio-engine
│   ├── benchmark_report.json            # 3-fold benchmark of the deployed contract (+ 44.1 kHz control)
│   ├── benchmark_report_legacy_29.json  # report of the historical 29-feature model
│   ├── cardio_model.example.json
│   ├── cardio_model_26.{onnx,json}      # served model (selected SVM-RBF, 2 kHz contract)
│   ├── cardio_model.{onnx,json}         # historical 29-feature model, never served
│   ├── variants/{svm_rbf,decision_tree}/ # both benchmarked models, selectable per request
│   └── llm/README.md                     # GGUF registration after ML phase
├── models_variants/                     # Optional git-ignored variant mounts
├── notebooks/                           # 8 canonical Colab notebooks; 09–12 are guarded legacy files
│   ├── 01_dataset_validation.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_baseline_models.ipynb
│   ├── 04_three_fold_experiments.ipynb
│   ├── 05_hyperparameter_tuning.ipynb
│   ├── 06_ensemble_experiments.ipynb
│   ├── 07_model_comparison.ipynb
│   ├── 08_final_training_and_onnx.ipynb
│   └── README.md
├── services/
│   ├── agent-orchestrator/              # LangGraph 3-agent service (:8002)
│   │   ├── Dockerfile
│   │   ├── requirements.txt
│   │   └── src/{graph.py,metrics.py}
│   ├── api-gateway/                     # FastAPI gateway + upload UI + Redis cache (:8000)
│   │   ├── Dockerfile
│   │   ├── requirements.txt
│   │   ├── app/{main.py,metrics.py,schemas.py}
│   │   ├── screens/upload.html
│   │   └── static/{upload.css,upload.js}
│   ├── audio-engine/                    # Preprocessing + ONNX inference (:8001)
│   │   ├── Dockerfile
│   │   ├── requirements.txt
│   │   ├── requirements-train.txt
│   │   └── src/{dl_models.py,inference.py,inference_server.py,metrics.py,preprocessor.py,schemas.py,selection.py,train_benchmark.py,train_canonical.py}
│   ├── llm-finetuning/                  # Configurable QLoRA adapter training (not yet run)
│   │   ├── README.md
│   │   ├── train_qlora.py
│   │   ├── requirements.txt
│   │   └── dataset/manifest.json  # build_dataset.py output hashes
│   └── rag-engine/                      # FastEmbed + Qdrant RAG service (:8003)
│       ├── Dockerfile
│       ├── README.md
│       ├── requirements.txt
│       └── src/{main.py,metrics.py}
├── tests/                               # Pytest suite (66 tests across 9 files)
│   ├── conftest.py
│   ├── test_api.py
│   ├── test_audio.py
│   ├── test_e2e.py
│   ├── test_llm_finetuning.py
│   ├── test_ml_contract.py
│   ├── test_orchestrator.py
│   ├── test_rag.py
│   └── test_redis.py
├── .env.example
├── COLAB_GUIDE.md
├── DEVOPS_GUIDE.md
├── IMPLEMENTATION.md
├── LICENSE                              # Apache License 2.0
├── MODEL_REPLACEMENT_GUIDE.md
├── TESTING_GUIDE.md
├── docker-compose.yml
├── docker-compose.model.yml
├── docs/                                # Architecture, data, experiments, and operations guides
├── main.py
├── pytest.ini
├── README.md
├── requirements.txt
└── requirements-dev.txt
```

---

## Contributing

1. Create a feature branch from `main` (e.g., `git checkout -b feat/your-change`).
2. Keep secrets out of Git — never commit `.env` or API keys.
3. Validate locally before opening a pull request:
   ```bash
   docker compose config --quiet
   python -m pytest tests/ -v
   ```
4. If updating `models/cardio_model_26.onnx`, regenerate it with `src/train_benchmark.py` and commit the matching `models/cardio_model_26.json` (including updated `onnx_sha256` and `threshold`) — see [MODEL_REPLACEMENT_GUIDE.md](MODEL_REPLACEMENT_GUIDE.md).
5. Open a pull request against `main` or `master`. All three CI validation jobs (`tests`, `ml-contract`, `compose-smoke`) must pass before merging.

---

## License

This project is licensed under the **Apache License 2.0**. See [LICENSE](LICENSE) for full terms.


## Colab notebooks

The canonical, guarded Colab workflow is documented in [`notebooks/README.md`](notebooks/README.md) and [`COLAB_GUIDE.md`](COLAB_GUIDE.md). Only notebooks 01–08 are part of the current workflow. Notebooks 09–12 are legacy references that stop immediately because they contain unconfirmed assumptions.
