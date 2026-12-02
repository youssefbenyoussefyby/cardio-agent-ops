# Local Ollama model files

This directory is mounted read-only at `/models` in the optional Ollama service
(`docker compose --profile local-llm`). Model weights are never committed: `*.gguf` is gitignored.

| File | Committed | What |
|---|---|---|
| `Modelfile` | yes | registers `cardio-qwen7b-q4_k_m.gguf` as `cardio-q4` (Qwen ChatML template, temperature 0.2) |
| `cardio-qwen7b-q4_k_m.gguf` | no (~4.7 GB) | output of `notebooks/13_qlora_qwen7b_kaggle.ipynb` |
| `run_summary.json` | yes | that run's config, dataset hashes, losses, peak VRAM, GGUF size and sha256 |
| `kaggle/generations_test.jsonl` | yes | base vs fine-tuned answers on the 50 held-out cases (no guideline text) |

## Register and use the fine-tuned model

```powershell
# 1. Check the download is the file the notebook produced
(Get-FileHash models/llm/cardio-qwen7b-q4_k_m.gguf -Algorithm SHA256).Hash.ToLower()
#    must equal "gguf.sha256" in models/llm/run_summary.json

# 2. Start Ollama and register the model
docker compose --profile local-llm up -d ollama
docker compose exec ollama ollama create cardio-q4 -f /models/Modelfile
docker compose exec ollama ollama run cardio-q4 "Say hello in one sentence."

# 3. Point the orchestrator at it (.env), then recreate the orchestrator
#    LLM_PROVIDER=ollama
#    OLLAMA_MODEL=cardio-q4
docker compose --profile local-llm up -d agent-orchestrator
```

With `LLM_PROVIDER=ollama` the explanation is generated on this machine: the audio, the model output and
the prompt never leave the Compose network. CPU generation takes about 1–2 minutes per explanation, so
compose raises `LLM_TIMEOUT_SECONDS` (240) and the gateway's `ORCHESTRATOR_TIMEOUT_SECONDS` (540).

For the base-model comparison: `docker compose exec ollama ollama pull qwen2.5:7b-instruct-q4_K_M`.
Evaluation commands are in `services/llm-finetuning/README.md`.
