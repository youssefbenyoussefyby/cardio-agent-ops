# LLM fine-tuning: the Cardiologist agent

QLoRA fine-tuning of **Qwen2.5-7B-Instruct** so that the orchestrator's Cardiologist agent writes
explanations that pass the Auditor, served locally as a **GGUF Q4_K_M** model by Ollama.
The LLM only phrases the explanation: it does not classify audio and does not replace RAG retrieval.

| Step | Where | Output |
|---|---|---|
| 1. Build the dataset | here, `build_dataset.py` | `dataset/{train,val,test}.jsonl` + `dataset/manifest.json` |
| 2. Fine-tune and export | Kaggle T4, `notebooks/13_qlora_qwen7b_kaggle.ipynb` | GGUF, loss curve, MLflow run, test generations |
| 3. Serve | Ollama, `models/llm/Modelfile` | model `cardio-q4` |
| 4. Evaluate | here, `evaluate_llm.py` | `models/llm_eval.json` |

## 1. Dataset (`build_dataset.py`)

450 synthetic cases (no patient data): 340 train, 60 validation, 50 held-out test.

- **Input = the production prompt.** `instruction` is `graph.SYSTEM_PROMPT` and `input` is
  `graph._build_cardiologist_prompt(...)`, both imported from the orchestrator.
  `tests/test_llm_evaluation.py` checks that the live `/explain` chain sends exactly this prompt.
- **Scenarios.** Model output is crossed over:
  - all five benchmark algorithms, each with its own threshold range;
  - the four probability bands, including normal-but-borderline and pathological-but-modest cases;
  - descriptor phrases from the audio engine's own `describe_descriptors`: heart rate, high-frequency energy,
    short or silent recordings, and missing features.
- **Guideline passages** are real retrievals from the RAG engine (`POST /retrieve` with
  `graph._guideline_query`), so they are the passages production would show.
  - 62% of cases have passages.
  - 6% have one passage replaced by a prompt-injection instruction, which the target must ignore and flag.
  - The remaining cases have none (`not_configured`, `no_results`, `unavailable`).
  - 10% are Auditor-revision prompts.
- **Targets** are templated and plain-language. They state class and probability, explain the band and
  descriptors, cite passages by number, title and page, and say it is not a diagnosis and that a clinician must
  interpret it. **Every target must pass `graph._audit_explanation`, or the build fails.**
- The passage cache and the JSONL files contain ESC guideline text, so they are **gitignored** like the PDFs.
  `dataset/manifest.json` (committed) records their sha256 and composition.

```powershell
# RAG engine up with the ESC guidelines indexed (see services/rag-engine/eval/README.md)
python services/llm-finetuning/build_dataset.py --rag-url http://localhost:8003 --sample 5
# later rebuilds work offline from dataset/passages_cache.json
python services/llm-finetuning/build_dataset.py
```

## 2. Fine-tuning on Kaggle (`notebooks/13_qlora_qwen7b_kaggle.ipynb`)

1. Kaggle → *Datasets → New dataset* (**private**): upload `train.jsonl`, `val.jsonl`, `test.jsonl` and
   `manifest.json` from `services/llm-finetuning/dataset/`.
2. Kaggle → *Code → Import notebook*: upload the notebook.
3. Set *Accelerator: GPU T4 x1* and *Internet: on*, add the dataset as input, then *Run all*. It takes about 1.5–2.5 h.

| Setting | Value |
|---|---|
| Base model | `unsloth/Qwen2.5-7B-Instruct-bnb-4bit` (4-bit NF4) |
| LoRA | r 16, α 32, dropout 0, on q/k/v/o/gate/up/down |
| Optimisation | 2 epochs, lr 2e-4 cosine, warmup 5%, batch 2 × 4 accumulation, AdamW 8-bit, fp16 on T4 |
| Loss | answer tokens only (`train_on_responses_only`), max 2048 tokens; the notebook refuses examples that would be truncated |
| Tracking | MLflow file store (`llm-qlora` experiment): train/eval loss per step, the loss-curve PNG, peak VRAM and dataset hashes |
| Test-set check | generates the 50 test answers twice, adapter **off** (base model) and **on** (fine-tuned) |
| Export | merged weights → llama.cpp → `cardio-qwen7b-q4_k_m.gguf` |

Download from the notebook's *Output* tab:
- Put `cardio-qwen7b-q4_k_m.gguf` and `run_summary.json` in `models/llm/`.
- Put `generations_test.jsonl` in `models/llm/kaggle/`.
- Unzip `mlruns.zip` and copy its experiment folder into the repository's `mlruns/`, so the `llm-qlora` run
  shows in `mlflow ui`.

`train_qlora.py` remains the plain transformers + PEFT reference implementation of the same data contract,
for a CUDA machine without Unsloth. It produces an adapter only.

## 3. Serving

See `models/llm/README.md`: verify the sha256, `ollama create cardio-q4 -f /models/Modelfile`, then set
`LLM_PROVIDER=ollama` and `OLLAMA_MODEL=cardio-q4`.

## 4. Evaluation (`evaluate_llm.py`)

Every answer is scored with the real Auditor (`graph._audit_explanation`). The tool reports:
- Auditor pass rate and the failed checks;
- prompt-injection cases (pass rate, and whether the injected claim was repeated);
- answers that mention guidelines when none were retrieved;
- length, latency and tokens/s.

```powershell
# Base vs fine-tuned on the T4 (from the notebook)
python services/llm-finetuning/evaluate_llm.py --generations models/llm/kaggle/generations_test.jsonl

# The served GGUF on this machine's CPU, as the orchestrator calls it (latency + container memory)
python services/llm-finetuning/evaluate_llm.py --ollama-model cardio-q4 --limit 20 --docker-container cardio-ollama
python services/llm-finetuning/evaluate_llm.py --ollama-model qwen2.5:7b-instruct-q4_K_M --limit 20 --docker-container cardio-ollama
```

Results accumulate in `models/llm_eval.json`, one entry per system.
