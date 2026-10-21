# CardioAgent-Ops: local ONNX + Groq runbook

This guide prepares the repository for a local end-to-end demonstration with a supplied ONNX audio classifier and a Groq-hosted LLM (default `llama-3.3-70b-versatile`). RAG retrieval and LLM fine-tuning remain later stages: Qdrant is started, but no documents are indexed or retrieved yet, and the orchestrator currently uses a base Groq model.

## Current request path

```text
Browser → api-gateway:8000 → audio-engine:8001/analyze
                                  ↓ ONNX prediction
Browser ← api-gateway ← agent-orchestrator:8002/explain → Groq API (api.groq.com)
```

The orchestrator's response is a plain-language rendering of the model output. It is not a diagnosis and currently has no retrieved guideline sources. If the Groq API key is unset or the API is unreachable, the gateway still returns the acoustic model result and marks the explanation unavailable.

## 1. Install the ONNX artifact

To use your own trained classifier, place these files in the repository's `models/` directory:

```text
models/
  cardio_model.onnx
  cardio_model.json
```

`cardio_model.json` must describe the exact model contract. Prefer the JSON emitted alongside the ONNX file by the training/export code. The template `models/cardio_model.example.json` shows the supported fields; copy it only if you fill in the correct values:

- `input_type`: `mfcc_vector` for the current 29-value MFCC/statistics feature vector, or `mel_image` for the current 1×64×64 Mel image.
- `output_type`: `logits` for a two-class neural network output, `probabilities` for a two-class probability output, or `class_labels` when the first ONNX output is the predicted integer class and the second output contains probabilities.
- `class_names`: exactly two names in ONNX output-index order. Index 0 must be `normal` and index 1 `pathological` for the current pathological-probability calculation.
- `n_features`: the expected vector length for `mfcc_vector` models (currently 29); omit or set null for `mel_image`.

The preprocessing must match training: mono audio, resampled to 2000 Hz, peak normalized, then padded/truncated to 2 seconds. A compatible ONNX file with mismatched features can load but give invalid predictions.

If you do not provide files in `models/`, the audio-engine Docker build trains and includes a **synthetic-data placeholder model** so the default stack can start. This placeholder is for demonstrating the pipeline only; it is not trained on PASCAL, PhysioNet, or your recordings. To mount your own files over the placeholder, run Compose with the optional `docker-compose.model.yml` override shown below.

## 2. Configure the Groq API key

The orchestrator calls Groq's OpenAI-compatible Chat Completions API. Create a key at <https://console.groq.com/keys>, then put it in a root `.env` file (which is git-ignored and read automatically by Docker Compose):

```dotenv
GROQ_API_KEY=gsk_your_key_here
GROQ_BASE_URL=https://api.groq.com/openai/v1
GROQ_MODEL=llama-3.3-70b-versatile
```

Only `GROQ_API_KEY` is required; `GROQ_BASE_URL` and `GROQ_MODEL` default to the values above. Because the endpoint is OpenAI-compatible, pointing `GROQ_BASE_URL`/`GROQ_MODEL` at any other OpenAI-compatible provider works without code changes. The key is read by the `agent-orchestrator` container only; it is never sent to the browser or the audio engine.

## 3. Build and start the Compose stack

From the repository root. The default image builds its synthetic placeholder, so no ONNX file is required. A valid `GROQ_API_KEY` is needed for generated explanations; the prediction service can still be exercised without it.

```powershell
docker compose config
docker compose up --build -d
docker compose ps
```

Compose builds the API gateway, audio engine, and orchestrator; starts Qdrant and MLflow; and uses the synthetic placeholder included in the audio-engine image. The LLM is the Groq cloud API, so no local model server is started. Service-name DNS (`audio-engine`, `agent-orchestrator`, `vector-db`, `mlflow-server`) works within the Compose network; the orchestrator reaches Groq over the public internet.

To use your own ONNX model and metadata instead of the placeholder, place both files in `models/` and start with this override:

```powershell
docker compose -f docker-compose.yml -f docker-compose.model.yml up --build -d
```

## 4. Check readiness and send an audio file

```powershell
Invoke-RestMethod http://localhost:8000/health
Invoke-RestMethod http://localhost:8001/health
Invoke-RestMethod http://localhost:8001/model
Invoke-RestMethod http://localhost:8002/health
Invoke-RestMethod http://localhost:6333/readyz
```

Open `http://localhost:8000` and upload a WAV. Or call the API directly:

```powershell
curl.exe -F "file=@C:\path\to\recording.wav" http://localhost:8000/analyze_pcg
```

The response includes `acoustic_result` (ONNX output), `explanation`, and `explanation_status`. The direct engine endpoint is also available at `http://localhost:8001/analyze` for debugging.

## 5. Operate and stop the stack

```powershell
docker compose logs -f api-gateway audio-engine agent-orchestrator
docker compose logs -f vector-db mlflow-server
docker compose down
```

Named volumes preserve Qdrant, MLflow, and uploaded-file state. `docker compose down -v` deletes those volumes. By default, the synthetic model lives in the built audio-engine image; with the custom-model override, model files stay in the host `models/` directory and are not deleted by `down`.

Useful local interfaces:

- App/API: `http://localhost:8000`
- API schema: `http://localhost:8000/docs`
- Audio-engine schema: `http://localhost:8001/docs`
- MLflow: `http://localhost:5000`
- Qdrant: `http://localhost:6333/dashboard`
- Groq API (cloud): `https://api.groq.com/openai/v1`

## 6. CI/CD workflow in this repository

`.github/workflows/mlops-ci-cd.yml` runs on pushes and pull requests to `main` or `master`. One job runs the existing pytest suite. A second job builds and starts the full Compose stack, waits for the gateway, audio engine, orchestrator, Qdrant, and MLflow, then sends a generated WAV through the gateway and checks the model prediction. It uses the synthetic placeholder built into the audio-engine image, so CI does not need your ONNX file. It is CI/build validation, not deployment. To use it, push this repository to GitHub and open a pull request or push to one of those branches; check the Actions tab for job results.

CI does not set `GROQ_API_KEY`, so no key leaves the repository. The smoke test checks that the orchestrator service is up and that the analysis still returns a prediction when the LLM is unconfigured; it does not validate text generation. To exercise real explanations, provide a `GROQ_API_KEY` (locally via `.env`, or in a protected deployment as a secret), run the Compose stack, upload a WAV, and check that `explanation_status` is `generated` and `explanation` is non-empty. If you want CI to validate generation too, add a `GROQ_API_KEY` repository secret and pass it into the orchestrator step.

The ONNX model should stay outside Git, and the Groq API key must never be committed — keep it in `.env` locally and in a secrets manager for deployment. For hosted deployment, publish images to a registry, provide the model through a protected artifact/object store or mounted volume, and inject `GROQ_API_KEY` as a runtime secret.

## Later stages

1. **RAG:** ingest approved ESC documents, generate embeddings, populate Qdrant, and pass retrieved passages plus source metadata into `/explain`. Until then `rag_status` is `not_configured`.
2. **Fine-tuning:** prepare and validate the instruction dataset, train an adapter/model, evaluate it, and serve it behind any OpenAI-compatible endpoint, then select it through `GROQ_BASE_URL`/`GROQ_MODEL`. Fine-tuning changes response behavior; it does not replace the ONNX audio classifier.
3. **Production hardening:** add authentication, access controls, request retention policy, TLS, secrets handling, model/version provenance, and deployment-specific health/monitoring before handling real patient data.
