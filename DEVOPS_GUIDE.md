# CardioAgent-Ops: local ONNX + Ollama runbook

This guide prepares the repository for a local end-to-end demonstration with a supplied ONNX audio classifier and the Ollama model `llama3.2:3b`. RAG retrieval and LLM fine-tuning remain later stages: Qdrant is started, but no documents are indexed or retrieved yet, and the orchestrator currently uses the base Ollama model.

## Current request path

```text
Browser → api-gateway:8000 → audio-engine:8001/analyze
                                  ↓ ONNX prediction
Browser ← api-gateway ← agent-orchestrator:8002/explain → host Ollama:11434
```

The orchestrator's response is a plain-language rendering of the model output. It is not a diagnosis and currently has no retrieved guideline sources. If Ollama is offline, the gateway still returns the acoustic model result and marks the explanation unavailable.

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

## 2. Start your existing Ollama model on the host

In PowerShell, first check that the model is installed:

```powershell
ollama list
```

If needed, download it once:

```powershell
ollama pull llama3.2:3b
```

Docker Desktop containers reach Windows-host services through `host.docker.internal`. Ollama must listen on an address reachable from Docker. Quit the Ollama tray application if it is already running, then start Ollama from a PowerShell window:

```powershell
$env:OLLAMA_HOST = "0.0.0.0:11434"
ollama serve
```

Keep that window open. In a second PowerShell window, verify the host API:

```powershell
Invoke-RestMethod http://localhost:11434/api/tags
```

The project defaults to `llama3.2:3b`. Optional settings go in a root `.env` file (which is git-ignored):

```dotenv
OLLAMA_BASE_URL=http://host.docker.internal:11434
OLLAMA_MODEL=llama3.2:3b
```

## 3. Build and start the Compose stack

From the repository root. The default image builds its synthetic placeholder, so no ONNX file is required. Ollama needs to be serving for generated explanations; the prediction service can still be exercised without Ollama.

```powershell
docker compose config
docker compose up --build -d
docker compose ps
```

Compose builds the API gateway, audio engine, and orchestrator; starts Qdrant and MLflow; and uses the synthetic placeholder included in the audio-engine image. Ollama remains the already-installed host service, so Compose does not download or start a second Ollama instance. Service-name DNS (`audio-engine`, `agent-orchestrator`, `vector-db`, `mlflow-server`) works within the Compose network. The host Ollama URL is the exception and uses `host.docker.internal`.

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
- Ollama API (host): `http://localhost:11434`

## 6. CI/CD workflow in this repository

`.github/workflows/mlops-ci-cd.yml` runs on pushes and pull requests to `main` or `master`. One job runs the existing pytest suite. A second job builds and starts the full Compose stack, waits for the gateway, audio engine, orchestrator, Qdrant, and MLflow, then sends a generated WAV through the gateway and checks the model prediction. It uses the synthetic placeholder built into the audio-engine image, so CI does not need your ONNX file or Ollama installation. It is CI/build validation, not deployment. To use it, push this repository to GitHub and open a pull request or push to one of those branches; check the Actions tab for job results.

GitHub Actions cannot access Ollama running on your personal computer. The smoke test checks that the orchestrator service is up and that the analysis still returns a prediction if Ollama is unavailable; it does not validate text generation. To exercise your local `llama3.2:3b`, start Ollama as described above, run the Compose stack locally, upload a WAV, and check that `explanation_status` is `generated` and `explanation` is non-empty.

The ONNX model and Ollama weights should stay outside Git. For hosted deployment, publish images to a registry and provide the model through a protected artifact/object store or mounted volume, then configure the LLM URL to a secured Ollama service. The current `host.docker.internal` address is for local development only.

## Later stages

1. **RAG:** ingest approved ESC documents, generate embeddings, populate Qdrant, and pass retrieved passages plus source metadata into `/explain`. Until then `rag_status` is `not_configured`.
2. **Fine-tuning:** prepare and validate the instruction dataset, train an adapter/model, evaluate it, and select it through `OLLAMA_MODEL` or a versioned model configuration. Fine-tuning changes response behavior; it does not replace the ONNX audio classifier.
3. **Production hardening:** add authentication, access controls, request retention policy, TLS, secrets handling, model/version provenance, and deployment-specific health/monitoring before handling real patient data.
