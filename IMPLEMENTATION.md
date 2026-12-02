# CardioAgent-Ops — implementation and current state

Reference for anyone picking up this repository. It describes what is actually
built and running today, and separates that from what is scaffolded or still
planned. For step-by-step local setup see [DEVOPS_GUIDE.md](DEVOPS_GUIDE.md);
for the original project brief see [Context.MD](Context.MD).

> **ML migration status: PARTIAL.** Sections below describing the old 2000-Hz/29-feature SVM and threshold are historical. The canonical source path now uses a sidecar-aligned 26-feature contract at 44.1 kHz, but the project brief excerpt says 2 kHz; reconcile this with the official fold/validation protocol and selection metric before final training. No production 26-feature model has been exported. See [docs/feature-contract-26.md](docs/feature-contract-26.md).

**Last updated:** 2026-11-26

> **Not a medical device.** The pipeline produces an automated classification and
> a plain-language rendering of that output. It does not diagnose. The model
> shipped by default is trained on a small open PCG research corpus, is not
> clinically validated, and has no clinical validity
> (see [Model status](#model-status)).

---

## 1. Architecture

Five application services plus five infrastructure containers, orchestrated by
Docker Compose on a single user-defined bridge network (`docker-network`).

| # | Service | Port | Status | Role |
|---|---------|------|--------|------|
| 1 | `api-gateway` | 8000 | **Implemented** | Entry point, WAV validation, upload storage, fan-out |
| 2 | `audio-engine` | 8001 | **Implemented** | PCG preprocessing + ONNX inference |
| 3 | `agent-orchestrator` | 8002 | **Implemented** | LangGraph chain (Analyst -> Cardiologist RAG -> Auditor) with configurable Ollama, vLLM, or Groq provider |
| 4 | `rag-engine` | 8003 | **Implemented** | PDF ingestion, local embeddings, Qdrant retrieval, MLflow metrics |
| 5 | `llm-finetuning` | — | **Training code added, unrun** | Explicit-config QLoRA adapter training; model/data/validation/hyperparameters/MLflow URI remain caller supplied |
| 6 | `redis` | internal | **Implemented** | Best-effort acoustic prediction cache keyed by audio digest + model version |
| 7 | `vector-db` (Qdrant 1.8.4) | 6333/6334 | Running | Vector store for uploaded guideline passages |
| 8 | `mlflow-server` (2.11.3) | 5000 | Running | Tracking / registry, SQLite backend |
| 9 | `prometheus` (3.5.0) | 9090 | Running | Scrapes `/metrics` of every service + Qdrant |
| 10 | `grafana` (12.3.1) | 3000 | Running | Provisioned dashboards over Prometheus |

### Observability path

```
api-gateway ─┐
audio-engine ┤
rag-engine ──┼── /metrics (prometheus-fastapi-instrumentator) ──> prometheus:9090 ──> grafana:3000
orchestrator ┤
qdrant ──────┘ (built-in exporter on :6333/metrics)
```

Every service exposes a `/metrics` endpoint with RED metrics
(`http_requests_total`, `http_request_duration_seconds`) plus domain metrics
(`cardio_*`). Prometheus is a Docker service; the scrape list lives in
`docker/prometheus/prometheus.yml`, the Grafana datasource and dashboard are
provisioned from `docker/grafana/`. See `DEVOPS_GUIDE.md` section 5.

### Request path

```
Browser ──POST /analyze_pcg──> api-gateway:8000
                                    │
                                    ├──POST /analyze──> audio-engine:8001
                                    │                     └─ ONNX prediction
                                    │
                                    └──POST /explain──> agent-orchestrator:8002
                                                          ├─ Analyst (deterministic triage)
                                                          ├─ Cardiologist → rag-engine:8003 → Qdrant
                                                          ├─ Auditor (guardrails, bounded revise loop)
                                                          └─ Ollama (optional local Docker profile), vLLM, or Groq
Browser <── JSON: acoustic_result + explanation + citations ─┘
```

Services address each other by Compose DNS name (`http://audio-engine:8001`,
`http://rag-engine:8003`, `http://agent-orchestrator:8002`). PDF passage text
and vectors remain in local Qdrant; local FastEmbed generates vectors. The
orchestrator sends its explanation request and retrieved guideline context to
the configured OpenAI-compatible provider (Ollama is the `.env.example` choice; model files remain pending the ML phase).

### Failure isolation

The gateway treats the two downstreams differently, which is deliberate:

- **audio-engine failure is fatal** to the request — the prediction *is* the
  product, so a 502 is returned.
- **orchestrator failure is non-fatal** — the gateway catches it, sets
  `explanation_status` to `unavailable`, and still returns the prediction.
- **RAG failure is non-fatal to explanation generation** — the orchestrator
  marks `rag_status` as `unavailable`, does not claim guideline support, and
  can still ask the LLM to explain the audio model result.

This is why the stack is useful with no LLM credentials at all, and why CI can
exercise the full path without a secret.

---

## 2. Service detail

### api-gateway (`services/api-gateway`)

FastAPI. Serves the browser upload screen at `/` plus static assets.

| Endpoint | Purpose |
|----------|---------|
| `GET /` | Upload UI (`screens/upload.html`) |
| `GET /health` | Liveness |
| `POST /analyze_pcg` | Primary pipeline entry point |
| `POST /api/gateway/audio` | Legacy upload, kept for backward compatibility |

Validation, in order — each failure is a distinct status code:

1. `.wav` extension → else 400
2. non-empty → else 400
3. ≤ 50 MB → else 413
4. RIFF/WAVE magic bytes (`contents[:4] == b"RIFF"`, `contents[8:12] == b"WAVE"`) → else 400

Extension checks alone are trivially bypassed, so the header check is the one
that matters. Accepted files are stored as
`{uuid4().hex}_{sanitized_original_name}` under `UPLOAD_DIR`; the original name
is regex-sanitized and reduced to its basename, so a caller cannot influence
the write path via traversal or collision.

### audio-engine (`services/audio-engine`)

FastAPI + ONNX Runtime (CPU execution provider).

| Endpoint | Purpose |
|----------|---------|
| `GET /health` | **503 when the model is not loaded** — gates Compose startup |
| `GET /ready` | Readiness + resolved model path |
| `GET /model` | Model contract metadata |
| `GET /benchmark` | Benchmark report, if one was generated |
| `POST /analyze`, `POST /infer` | Inference |

Preprocessing (`src/preprocessor.py`) — must match training or predictions are
meaningless even when the ONNX file loads cleanly:

1. decode WAV → mono float32
2. resample to **2000 Hz**
3. peak-normalize to [-1, 1]
4. window/pad to **2 s** (4000 samples)
5. features: a **29-value MFCC vector** (13 means + 13 std-devs + ZCR, RMS,
   spectral centroid) or a 64×64 log-mel image

Every librosa call has a NumPy-only fallback (`try: import librosa / except:`).
That is why the test suite passes in CI with only `numpy` and `scipy`
installed, and it should be preserved.

The model contract lives in `cardio_model.json` beside the `.onnx` file:

| Field | Meaning |
|-------|---------|
| `input_type` | `mfcc_vector` (29 values) or `mel_image` (1×64×64) |
| `output_type` | `logits`, `probabilities`, or `class_labels` |
| `class_names` | exactly two, **index 0 `normal`, index 1 `pathological`** |
| `n_features` | expected vector length for `mfcc_vector` |

Class order is load-bearing: `pathological_probability` is read from index 1.
Reversing the names silently inverts every result.

Inference and benchmark runs are logged best-effort to MLflow by the audio-engine.

### agent-orchestrator (`services/agent-orchestrator`)

FastAPI on top of a compiled **LangGraph `StateGraph`** with three agents,
calling the configured provider's OpenAI-compatible Chat Completions API through a LangChain
prompt template (`ChatPromptTemplate`) and plain `httpx`.

```
Analyst ──> Cardiologist (RAG) ──> Auditor
                    ^                    |
                    +── revise ───────+
```

| Endpoint | Behaviour |
|----------|-----------|
| `GET /health` | **Never contacts the LLM.** Returns provider, model, `graph_mode`, agents, `llm_configured` |
| `POST /explain` | Findings in → 3-agent chain → cautious explanation + citations; **503** if unconfigured or upstream fails |

The agents:

1. **Analyst** — deterministic triage of the acoustic output: probability
   band (`low` / `borderline` / `elevated` / `high`), risk flags, referral hint.
   No LLM call, so no invented evidence at this stage.
2. **Cardiologist** — retrieves guideline passages from `rag-engine` and makes
   one LLM call grounded in the analyst report and those passages. Retrieved
   text is explicitly labelled untrusted.
3. **Auditor** — deterministic guardrails over the draft: it must name the
   predicted class, state that it is not a diagnosis, mention a clinician, keep
   any quoted percentage consistent with the model output, avoid prescriptive
   or diagnostic claims, and reference a guideline when passages were
   retrieved. A failure is sent back to the Cardiologist once
   (`GRAPH_MAX_REVISIONS`) with the audit notes; a second failure is returned
   honestly as `audit_status: rejected`.

The response keeps the original five fields (`status`, `model`, `explanation`,
`rag_status`, `citations`) and adds `graph_mode`, `agents`, and `audit_status`,
so the gateway needs no change. `GRAPH_MODE=single` restores the original
one-shot explainer.

Design points:

- **`/health` is LLM-independent.** The gateway waits on
  `condition: service_healthy`, so if health depended on the LLM, a missing key
  would block the gateway from ever starting — and would hang CI, which runs
  with no key.
- **`/explain` returns 503 rather than degrading silently.** The gateway owns
  the fallback decision; the orchestrator just reports that it cannot help.
- **The revision loop is bounded.** `GRAPH_MAX_REVISIONS` prevents an
  LLM/auditor disagreement from looping; the graph stops and reports the
  rejection instead.

Because the endpoint is OpenAI-compatible, `GROQ_BASE_URL` + `GROQ_MODEL` can
be repointed at any compatible provider (including a self-hosted fine-tune)
with no code change.

### rag-engine and llm-finetuning

The `rag-engine` accepts approved PDF guidelines through `POST /documents`,
extracts page-aware chunks, embeds locally with FastEmbed using
`sentence-transformers/all-MiniLM-L6-v2`, and indexes the vectors and citation
metadata in Qdrant. `POST /retrieve` returns top-k passages; the orchestrator
adds them to its prompt and forwards citations through the gateway. No documents
are crawled or indexed automatically. Ingestion and retrieval runs are tracked
in the `cardio-rag` MLflow experiment without logging source text or queries.

- **`llm-finetuning`** — instruction dataset, QLoRA training script and
  requirements. Training has not been run; adapter inference, GGUF conversion,
  and serving are not implemented.

---

## 3. Configuration

| Variable | Default | Used by |
|----------|---------|---------|
| `LLM_PROVIDER` | `ollama` in `.env.example` | orchestrator — `ollama`, `vllm`, or `groq` |
| `OLLAMA_MODEL` | *(empty until ML artifact is registered)* | orchestrator — required for local explanations |
| `LLM_BASE_URL` / `LLM_MODEL` | *(empty)* | orchestrator — vLLM endpoint and served model |
| `LLM_API_KEY` | *(empty)* | orchestrator — optional vLLM key |
| `GROQ_API_KEY` | *(empty)* | orchestrator — required only when provider is `groq` |
| `GROQ_BASE_URL` | `https://api.groq.com/openai/v1` | orchestrator |
| `GROQ_MODEL` | `openai/gpt-oss-120b` | orchestrator |
| `GRAPH_MODE` | `multi` | orchestrator — `multi` (3-agent LangGraph) or `single` (one-shot) |
| `GRAPH_MAX_REVISIONS` | `1` | orchestrator — bounded Auditor → Cardiologist revision loop |
| `AUDIO_ENGINE_URL` | `http://audio-engine:8001` | gateway |
| `ORCHESTRATOR_URL` | `http://agent-orchestrator:8002` | gateway |
| `RAG_ENGINE_URL` | `http://rag-engine:8003` | orchestrator |
| `QDRANT_URL` | `http://vector-db:6333` | RAG engine |
| `QDRANT_COLLECTION` | `cardio_guidelines` | RAG engine |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | RAG engine |
| `UPLOAD_DIR` | `/data/uploads` | gateway |
| `REDIS_URL` / `REDIS_CACHE_TTL_SECONDS` | Compose Redis / `3600` | gateway — best-effort prediction cache |
| `MODEL_PATH` / `MODEL_META_PATH` / `MODEL_DIR` | `/app/models/...` | audio-engine |
| `TARGET_SR` / `WINDOW_SECONDS` | `2000` / `2` | audio-engine |
| `MLFLOW_TRACKING_URI` | `http://mlflow-server:5000` | audio-engine, RAG engine, orchestrator |
| `GRAFANA_ADMIN_USER` | `admin` | grafana |
| `GRAFANA_ADMIN_PASSWORD` | `cardio-local` | grafana — **set it in `.env`, never commit it** |
| `PROMETHEUS_RETENTION` | `15d` | prometheus — time-series retention |

RAG and orchestrator MLflow experiments contain operational metrics and safe
configuration only; they do not contain PDF passages, retrieval queries, WAV
recordings, or patient data. RAG ingestion/retrieval require MLflow tracking;
audio-engine tracking remains best-effort. Compose configures MLflow's HTTP
artifact proxy so new experiments can upload model/report artifacts without
requiring client containers to write to the server's filesystem.

Put secrets in a root `.env` (git-ignored). **Never commit `GROQ_API_KEY`**; in
deployment inject it as a runtime secret. It is read only by the orchestrator
container — never sent to the browser or the audio engine.

`UPLOAD_DIR` is read at **import time**, and its `/data/uploads` default is a
*container* path. The gateway image creates it owned by `appuser`; outside a
container it is usually unwritable, so `tests/conftest.py` overrides it to a
temp directory before importing the app.

---

## 4. Model status

The default stack serves a **real, mounted model**: `cardio/models/` contains
`cardio_model.onnx` + `cardio_model.json` (the pool winner `tp3_svm_c2`, a TP3
SVM-family RBF, threshold 0.29), tracked in git and mounted read-only at
`/app/models`. Nothing is trained at image build time.

The deployment is provenance-checked: `AudioEngine` re-hashes the served ONNX
and compares it with `onnx_sha256` in the metadata; with
`MODEL_SHA256_ENFORCE=1` a mismatch is fatal, and `GET /model` returns the hash
it is serving.

The committed model and its reported benchmark are historical artifacts from a separate repaired PCG dataset/run. They are not results from the newly confirmed Google Drive dataset, and their fold or grouping methodology must not be transferred to the new Colab experiments. The reported metrics are research numbers, not clinical validation.

To serve a different model, either promote a run:

```bash
cd ML
python promote.py --run-id <winner-run-id> --apply
```

or mount a published variant:

```bash
docker compose -f docker-compose.yml -f docker-compose.variant.yml up -d
```

Verify `GET /model` reflects your metadata, and confirm the preprocessing in
§2 matches what the model was trained on. A mismatched model loads happily and
returns confident nonsense.

---

## 5. Tests

66 tests, run with `python -m pytest` in the project virtual environment.

| File | Count | Covers |
|------|-------|--------|
| `tests/test_api.py` | 10 | Gateway health/upload validation, legacy endpoint, graph metadata forwarding, Redis cache behavior |
| `tests/test_audio.py` | 7 | Normalization (incl. all-zero divide-by-zero), pad/truncate, feature extraction, 2 s windowing, 1-D MFCC shape |
| `tests/test_e2e.py` | 7 | Mocked gateway → audio → orchestration response and failure paths |
| `tests/test_llm_finetuning.py` | 4 | QLoRA JSONL formatting, validation split guard, SHA-256 helper |
| `tests/test_redis.py` | 8 | Cache key isolation, TTL configuration, fallback and Redis errors |
| `tests/test_orchestrator.py` | 14 | Health, missing-provider handling, mocked Groq/Ollama endpoint calls, citations, graph sequencing, auditor checks/revision, single-pass fallback |
| `tests/test_rag.py` | 3 | PDF upload, safe MLflow metadata, retrieval citations, validation |
| `tests/test_ml_contract.py` | 8 | Deployed ONNX contract, threshold/hash provenance, model-version invalidation |

Two things to know before editing tests:

- **`conftest.py` sets `UPLOAD_DIR` before importing the app.** It must stay
  before the import, since the gateway reads the variable at module scope.
- **The orchestrator tests load `graph.py` by file path** via `importlib` and
  register it in `sys.modules`. Both the orchestrator and audio-engine use a
  package named `src`, so a plain `import src.graph` resolves to the wrong
  service; and `graph.py` uses `from __future__ import annotations`, so the
  module must be in `sys.modules` for FastAPI to resolve its forward refs.

No test contacts Groq or Ollama — provider calls are mocked.

---

## 6. CI/CD

`.github/workflows/mlops-ci-cd.yml`, on push/PR to `main` or `master`. The
first three jobs are build validation; the last two are release/deploy.

**Job `tests`** — validates Compose config, installs `requirements-dev.txt`,
runs focused Ruff lint and pytest with terminal/XML coverage (66 tests,
including Redis, mocked end-to-end, QLoRA utility guards, RAG retrieval
evaluation metrics, model contract, and the 3-agent graph). Coverage XML is
uploaded as a workflow artifact.

**Job `dependency-audit`** — runs `pip-audit` against the declared development
and runtime requirements. Review the CI result; this local environment cannot
reach the package advisory service.

**Job `ml-contract`** — fail-fast (no Docker): runs
`tests/test_ml_contract.py` and asserts the committed ONNX sha256 equals the
`onnx_sha256` declared in `cardio_model.json`.

**Job `compose-smoke`** — waits for tests, dependency audit, and model-contract
validation, builds and starts the whole stack, waits for the
gateway, audio engine, RAG engine, orchestrator, Qdrant, and MLflow, asserts
`/model.onnx_sha256` equals the committed file, posts a generated WAV through
the gateway, and asserts a real ONNX prediction comes back. Dumps
`docker compose logs` on failure.

**Job `build-push`** (push only) — builds each service image and pushes to
GHCR tagged by commit SHA (`latest` on the default branch), so a deploy can be
rolled back by tag.

**Job `deploy`** — gated behind the `production` environment (manual approval)
and repository variable `DEPLOY_ENABLED=true`; pulls the SHA-tagged images. It
is a template: wire `DEPLOY_HOST`/a self-hosted runner to actually apply it.

CI runs without an LLM model or API key, so no secret leaves the repository.
The smoke test asserts the prediction path while explanation generation
degrades cleanly; it does **not** validate text generation. After the ML phase,
install/register the project GGUF as described in `models/llm/README.md` and
run the Ollama profile to verify local generation.

### Pitfalls already fixed — do not regress these

1. **Publish every port the probe waits on.** The orchestrator declared only
   `expose: 8002`, which is reachable inside the Compose network but *not* from
   the host, so `localhost:8002/health` could never succeed.
2. **Readiness probes must catch the whole transient family.** A starting
   container accepts the TCP connection before its app listens, so a probe can
   fail with `ConnectionResetError` mid-response. `urllib` wraps *connect*-phase
   errors in `URLError` but a reset during the *response-read* phase propagates
   raw, so a narrow `except (URLError, TimeoutError)` crashes the step. Catch
   `(OSError, http.client.HTTPException)`.
3. **Don't assume container paths exist on a runner.** `UPLOAD_DIR` defaulting
   to `/data/uploads` fails on Linux CI with `PermissionError`. Note this
   passes on Windows, where `/data/uploads` resolves to `C:\data\uploads` —
   a green local run does not prove a green CI run.

---

## 7. Current state summary

**Implemented pipeline:** browser or API upload → validation → storage →
2000 Hz preprocessing → ONNX inference → optional Qdrant guideline retrieval →
Groq explanation and citations → JSON response.

**Verified end to end in Docker (2026-11-12):** all six containers start; the
gateway, audio engine, RAG engine, and orchestrator report healthy; `/model`
reports the same sha256 as the committed ONNX; a real abnormal PCG recording
returns `status: analyzed`, `predicted_class: pathological`,
`pathological_probability: 0.674`, `algorithm: svm_rbf` at ~5–35 ms warm
latency; `explanation_status: generated` with `openai/gpt-oss-120b`; the
response reports `graph_mode: multi`, `agents: [analyst, cardiologist, auditor]`
and `audit_status: approved`, and the live run exercised the revision loop (the
first draft was rejected by the Auditor, the Cardiologist rewrote it, the second
draft passed); a PDF ingested through `/documents` is retrieved by `/retrieve`
and appears as a citation; MLflow records the inference, retrieval, and
orchestration runs, including `graph_mode`, `audit_status`, `revision_count` and
the Analyst's severity band. One
false positive out of three normal recordings is consistent with the model's
0.84 specificity.

Two environment constraints: host port 8000 can be occupied by another process
(then the gateway is reachable only inside the Compose network), and
`qdrant-client` must stay pinned to 1.8.2 for the pinned `qdrant/qdrant:v1.8.4`
server (newer clients call `/points/query`, which returns 404 there). The RAG
engine also warms the embedding model at startup, because otherwise the first
retrieval after a restart exceeds the orchestrator's 30 s timeout.

**Not executed:** the QLoRA training utility and validation guards are
implemented, but training still requires explicitly supplied model/data paths,
a GPU-capable Colab/runtime, hyperparameters, and MLflow destination. No
trained adapter is claimed. No guideline corpus or reviewed RAG gold set is
included; approved PDFs and owner-reviewed query/source labels must be supplied
before retrieval relevance results can be reported. The exact-match evaluator
is available at `services/rag-engine/src/evaluate.py`.

**Not production-ready.** Before any real patient data: the research model must
be clinically validated on an external cohort, and the system needs
authentication, authorization, TLS, a retention/deletion policy for uploaded
recordings, secrets management, audit logging, and monitoring. Model provenance
(model registry alias + served sha256) and versioning are now implemented. There
is currently **no authentication of any kind** — every endpoint is open, and
uploaded recordings are stored unencrypted under `UPLOAD_DIR`.

## 8. Suggested next steps

1. **Validate the model externally** — the deployed `tp3_svm_c2` was selected on
   an internal 3-fold split (ROC-AUC 0.913); confirm it on an independent cohort
   before any claim. Export/provenance are already wired (`ML/promote.py`).
2. **RAG quality** — upload approved guideline documents, prepare reviewed
   gold JSONL with exact source URLs/titles, then run the RAG evaluator and
   review aggregate metrics; re-embed when changing the model.
3. **Extend the Auditor** — add guideline-grounded claim checks (the current
   guardrails are lexical/deterministic; a second LLM judge is optional).
4. **Harden** — authentication, TLS, upload retention policy, and the rest of
   §7 before any non-synthetic data.
