# CardioAgent-Ops — implementation and current state

Reference for anyone picking up this repository. It describes what is actually
built and running today, and separates that from what is scaffolded or still
planned. For step-by-step local setup see [DEVOPS_GUIDE.md](DEVOPS_GUIDE.md);
for the original project brief see [Context.MD](Context.MD).

**Last updated:** 2026-10-21

> **Not a medical device.** The pipeline produces an automated classification and
> a plain-language rendering of that output. It does not diagnose. The model
> shipped by default is trained on synthetic data and has no clinical validity
> (see [Model status](#model-status)).

---

## 1. Architecture

Five application services plus two infrastructure containers, orchestrated by
Docker Compose on a single user-defined bridge network (`docker-network`).

| # | Service | Port | Status | Role |
|---|---------|------|--------|------|
| 1 | `api-gateway` | 8000 | **Implemented** | Entry point, WAV validation, upload storage, fan-out |
| 2 | `audio-engine` | 8001 | **Implemented** | PCG preprocessing + ONNX inference |
| 3 | `agent-orchestrator` | 8002 | **Implemented** | Turns findings into cautious prose via Groq LLM |
| 4 | `rag-engine` | — | **Stub only** | Guideline retrieval (not built) |
| 5 | `llm-finetuning` | — | **Data only** | Instruction dataset, no training code |
| 6 | `vector-db` (Qdrant 1.8.4) | 6333/6334 | Running, **empty** | Vector store for future RAG |
| 7 | `mlflow-server` (2.11.3) | 5000 | Running | Tracking / registry, SQLite backend |

### Request path

```
Browser ──POST /analyze_pcg──> api-gateway:8000
                                    │
                                    ├──POST /analyze──> audio-engine:8001
                                    │                     └─ ONNX prediction
                                    │
                                    └──POST /explain──> agent-orchestrator:8002
                                                          └─ Groq API (cloud)
Browser <──── JSON: acoustic_result + explanation ────────┘
```

Services address each other by Compose DNS name (`http://audio-engine:8001`,
`http://agent-orchestrator:8002`). The orchestrator reaches Groq over the
public internet; nothing else leaves the host.

### Failure isolation

The gateway treats the two downstreams differently, which is deliberate:

- **audio-engine failure is fatal** to the request — the prediction *is* the
  product, so a 502 is returned.
- **orchestrator failure is non-fatal** — the gateway catches it, sets
  `explanation_status` to `unavailable`, and still returns the prediction.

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

MLflow logging is best-effort — wrapped in `try/except: pass` so a tracking
outage cannot fail an inference request.

### agent-orchestrator (`services/agent-orchestrator`)

FastAPI, calls **Groq**'s OpenAI-compatible Chat Completions API with plain
`httpx` (no vendor SDK, so there is no extra dependency to keep current).

| Endpoint | Behaviour |
|----------|-----------|
| `GET /health` | **Never contacts the LLM.** Returns provider, model, and `llm_configured` |
| `POST /explain` | Findings in → cautious explanation out; **503** if unconfigured or upstream fails |

Two deliberate design points:

- **`/health` is LLM-independent.** The gateway waits on
  `condition: service_healthy`, so if health depended on the LLM, a missing key
  would block the gateway from ever starting — and would hang CI, which runs
  with no key.
- **`/explain` returns 503 rather than degrading silently.** The gateway owns
  the fallback decision; the orchestrator just reports that it cannot help.

The prompt explicitly forbids diagnosing, recommending treatment, implying
guidelines were consulted, or inventing findings beyond the supplied JSON. The
response contract (`status`, `model`, `explanation`, `rag_status`) is unchanged
from the previous Ollama implementation, so swapping providers required no
gateway changes.

Because the endpoint is OpenAI-compatible, `GROQ_BASE_URL` + `GROQ_MODEL` can
be repointed at any compatible provider (including a self-hosted fine-tune)
with no code change.

> `src/guardrails.py` defines an `AcousticAssessment` model that is **not
> imported anywhere**. It is currently dead code — either wire it into
> `/explain` as response validation or delete it.

### rag-engine and llm-finetuning

Both are placeholders, and the running system does not call either.

- **`rag-engine`** — a README, a requirements file, and an empty
  `src/__init__.py`. Qdrant is up but **no corpus is indexed**, so
  `rag_status` is hardcoded `not_configured` on every response.
- **`llm-finetuning`** — `dataset/medical_instructions.jsonl` and
  requirements. No training, evaluation, or export code exists.

---

## 3. Configuration

| Variable | Default | Used by |
|----------|---------|---------|
| `GROQ_API_KEY` | *(empty)* | orchestrator — **required for explanations** |
| `GROQ_BASE_URL` | `https://api.groq.com/openai/v1` | orchestrator |
| `GROQ_MODEL` | `llama-3.3-70b-versatile` | orchestrator |
| `AUDIO_ENGINE_URL` | `http://audio-engine:8001` | gateway |
| `ORCHESTRATOR_URL` | `http://agent-orchestrator:8002` | gateway |
| `UPLOAD_DIR` | `/data/uploads` | gateway |
| `MODEL_PATH` / `MODEL_META_PATH` / `MODEL_DIR` | `/app/models/...` | audio-engine |
| `TARGET_SR` / `WINDOW_SECONDS` | `2000` / `2` | audio-engine |
| `MLFLOW_TRACKING_URI` | `http://mlflow-server:5000` | audio-engine |

Put secrets in a root `.env` (git-ignored). **Never commit `GROQ_API_KEY`**; in
deployment inject it as a runtime secret. It is read only by the orchestrator
container — never sent to the browser or the audio engine.

`UPLOAD_DIR` is read at **import time**, and its `/data/uploads` default is a
*container* path. The gateway image creates it owned by `appuser`; outside a
container it is usually unwritable, so `tests/conftest.py` overrides it to a
temp directory before importing the app.

---

## 4. Model status

The default stack is runnable because the audio-engine Dockerfile **trains a
synthetic placeholder during the image build**
(`python -m src.train --sklearn-only --n-per-class 32`), exporting a decision
tree to ONNX.

**This placeholder demonstrates plumbing only.** It is not trained on PASCAL,
PhysioNet, or any real recordings, and its predictions carry no clinical
meaning whatsoever. Treat any output from it as a wiring test.

To use a real model, drop `cardio_model.onnx` and a matching
`cardio_model.json` into `models/` and start with the override:

```bash
docker compose -f docker-compose.yml -f docker-compose.model.yml up --build -d
```

Verify `GET /model` reflects your metadata, and confirm the preprocessing in
§2 matches what the model was trained on. A mismatched model loads happily and
returns confident nonsense.

---

## 5. Tests

17 tests, run with `python -m pytest`.

| File | Count | Covers |
|------|-------|--------|
| `tests/test_api.py` | 7 | Gateway health, valid upload, rejection of non-WAV / empty / bad-RIFF, legacy endpoint |
| `tests/test_audio.py` | 7 | Normalization (incl. all-zero divide-by-zero), pad/truncate, feature extraction, 2 s windowing, 1-D MFCC shape |
| `tests/test_orchestrator.py` | 3 | LLM-independent health, keyless 503, mocked Groq success |

Two things to know before editing tests:

- **`conftest.py` sets `UPLOAD_DIR` before importing the app.** It must stay
  before the import, since the gateway reads the variable at module scope.
- **The orchestrator tests load `graph.py` by file path** via `importlib` and
  register it in `sys.modules`. Both the orchestrator and audio-engine use a
  package named `src`, so a plain `import src.graph` resolves to the wrong
  service; and `graph.py` uses `from __future__ import annotations`, so the
  module must be in `sys.modules` for FastAPI to resolve its forward refs.

No test contacts Groq — the success path is mocked.

---

## 6. CI/CD

`.github/workflows/mlops-ci-cd.yml`, on push/PR to `main` or `master`. This is
build validation, **not deployment**.

**Job `tests`** — validates Compose config, installs deps, runs pytest with
coverage.

**Job `compose-smoke`** — builds and starts the whole stack, waits for all five
health endpoints, posts a generated WAV through the gateway, and asserts a real
ONNX prediction comes back. Dumps `docker compose logs` on failure.

CI runs with **no `GROQ_API_KEY`**, so no secret leaves the repository. The
smoke test therefore asserts the prediction path and that the explanation
degrades to `unavailable`; it does **not** validate text generation. To cover
generation too, add a `GROQ_API_KEY` repository secret and pass it to the
orchestrator.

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

**Working end to end:** browser or API upload → validation → storage → 2000 Hz
preprocessing → ONNX inference → optional Groq explanation → JSON response,
with graceful degradation when the LLM is unconfigured.

**Scaffolded but not functional:** RAG retrieval (Qdrant empty,
`rag_status` always `not_configured`), LLM fine-tuning (dataset only),
`guardrails.py` (dead code).

**Not production-ready.** Before any real patient data: the placeholder model
must be replaced and clinically validated, and the system needs
authentication, authorization, TLS, a retention/deletion policy for uploaded
recordings, secrets management, model provenance and versioning, audit
logging, and monitoring. There is currently **no authentication of any kind** —
every endpoint is open, and uploaded recordings are stored unencrypted under
`UPLOAD_DIR`.

## 8. Suggested next steps

1. **Replace the placeholder model** — train on a real PCG corpus, export ONNX
   with accurate metadata, and record provenance in MLflow. Nothing downstream
   is meaningful until this is done.
2. **RAG** — ingest approved guideline documents, embed, populate Qdrant, and
   pass retrieved passages *plus source citations* into `/explain`, then return
   a real `rag_status`.
3. **Resolve `guardrails.py`** — wire it in as output validation or remove it.
4. **Harden** — authentication, TLS, upload retention policy, and the rest of
   §7 before any non-synthetic data.
