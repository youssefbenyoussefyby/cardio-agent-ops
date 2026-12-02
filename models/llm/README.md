# Local Ollama model files

This directory is mounted read-only at `/models` in the optional Ollama service.
Do not commit model weights or medical fine-tuning data here.

After the ML phase produces a reviewed, quantized GGUF model, copy the model
file into this directory. Copy `docker/ollama/Modelfile` here as `Modelfile`,
edit its `FROM` path to match the actual file, and keep the registered model
name consistent, for example:

```text
FROM /models/cardio-medical-q4.gguf
```

Then set `LLM_PROVIDER=ollama` and `OLLAMA_MODEL=cardio-medical-q4` in `.env`,
start the local runtime profile, and register the model:

```powershell
docker compose --profile local-llm up --build -d
docker compose exec ollama ollama create cardio-medical-q4 -f /models/Modelfile
docker compose exec ollama ollama list
```

The orchestrator calls Ollama through its OpenAI-compatible
`/v1/chat/completions` endpoint over the private Compose network. Compose does
not pull model weights automatically. CPU inference is available; GPU
passthrough must be configured for the host's Docker runtime if desired.

QLoRA adapter training, merging, and GGUF conversion remain part of the ML
phase. This directory intentionally contains no placeholder model artifact.
