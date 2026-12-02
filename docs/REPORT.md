# CardioAgent-Ops: technical report

*Mini-projet "Nouvelles Architectures", ENSIT 3GInfo (GLID & NTS). Due 10 December 2026.*

CardioAgent-Ops classifies a heart-sound recording (PCG) as normal or pathological, then explains the result in
cautious language grounded in ESC guidelines. It is a decision-support aid, not a diagnostic device. Every
explanation states that it is not a diagnosis and that a clinician must interpret the recording.

> **Status of this draft (2 Dec 2026).** Sections marked ⏳ hold numbers that are still being produced: the
> ResNet18 and Transformer-CNN folds (CPU training in progress) and the QLoRA run on a Kaggle T4. Every other number
> is final and traceable to a file in the repository (sources are given in each section).

---

## 1. Architecture

`docker compose up --build -d` starts the whole stack on one bridge network (`docker-network`). Only the gateway,
MLflow and the observability UIs publish host ports. Ollama publishes a loopback-only port for evaluation.

```mermaid
flowchart LR
    client([Client / browser]) -->|WAV upload<br/>POST /analyze_pcg| gw

    subgraph net [docker-network]
        gw[api-gateway<br/>FastAPI :8005]
        ae[audio-engine<br/>ONNX Runtime + librosa :8001]
        orch[agent-orchestrator<br/>LangGraph :8002]
        rag[rag-engine<br/>fastembed :8003]
        qd[(vector-db<br/>Qdrant :6333)]
        llm[llm-server<br/>Ollama GGUF Q4 :11434]
        mlf[(mlflow-server :5000)]
        redis[(Redis<br/>prediction cache)]
        prom[Prometheus] --> graf[Grafana]
    end

    gw -->|cache lookup| redis
    gw -->|/analyze| ae
    gw -->|/explain| orch
    orch -->|/retrieve| rag --> qd
    orch -->|/v1/chat/completions| llm
    ae -. inference metrics .-> mlf
    rag -. retrieval / eval runs .-> mlf
    orch -. explanation runs .-> mlf
    prom -. scrapes /metrics .-> gw & ae & orch & rag
```

| # | Brief service | Container | Role |
|---|---|---|---|
| 1 | `llm-server` | `cardio-ollama` (`ollama/ollama`, profile `local-llm`) | serves the fine-tuned Qwen2.5-7B as GGUF Q4_K_M (`models/llm/Modelfile`) |
| 2 | `vector-db` | `cardio-vector-db` (`qdrant/qdrant:v1.20.3`) | ESC guideline chunks, cosine search |
| 3 | `audio-engine` | `cardio-audio-engine` | 2 kHz preprocessing, ONNX inference (DT and SVM now; the three CNNs on export), acoustic descriptors |
| 4 | `agent-orchestrator` | `cardio-agent-orchestrator` | LangGraph Analyst → Cardiologist (RAG) → Auditor, with Pydantic contracts |
| 5 | `api-gateway` | `cardio-api-gateway` | `/analyze_pcg`: upload validation, Redis cache, routing |
| 6 | `mlflow-server` | `cardio-mlflow-server` (`ghcr.io/mlflow/mlflow:v3.18.0`) | experiment tracking, inference traceability |
| + | `rag-engine` | `cardio-rag-engine` | chunking, embedding, ingestion and retrieval API in front of Qdrant |
| + | observability | Redis, Prometheus, Grafana, RedisInsight | cache and RED metrics for every service |

Each project service has its own Dockerfile (multi-stage for the audio engine and the gateway) and runs as a
non-root user. Containers carry memory limits, Linux capabilities are dropped wherever the image allows, and every
core service has a health check. Compose orders start-up on health: the gateway starts only when the audio
engine, orchestrator and RAG engine are healthy.

**One request.**
1. The gateway checks the WAV (RIFF header, size cap, no path leak) and looks for a cached prediction keyed by the
   audio hash and the model's sha256.
2. The audio engine resamples to 2 kHz, band-passes, runs the ONNX model, and computes the descriptors.
3. The orchestrator's Analyst writes a deterministic triage report.
4. The Cardiologist retrieves 4 guideline passages and asks the LLM for an explanation. With no LLM configured, or
   if the provider fails, it uses an offline writer: a deterministic explanation built from the model output and
   the citations. The answer then names `template` as its writer.
5. The Auditor checks the draft. If it fails, the Cardiologist rewrites it once; if it fails again, a fixed safe
   template replaces it.

---

## 2. Data engineering (`notebooks/01_eda_data_wrangling.ipynb`)

The notebook is committed **executed**, and its figures are in `docs/figures/eda/`.

| | |
|---|---|
| Recordings | **3,783**: 2,925 normal, 858 abnormal (**22.7%** abnormal) |
| Sources | PhysioNet/CinC 2016 sets a–f: 3,239 (e = 2,141, b = 490, a = 409, f = 113, d = 55, c = 31); PASCAL: 544 |
| Native rates | PhysioNet 2 kHz; PASCAL 4 kHz (461) and 44.1 kHz (83) |
| Duration | median 18.9 s; 57 recordings are shorter than 2 s |
| Protocol | official 3 folds: `train_kfoldK` ∩ `test_kfoldK` = ∅, disjoint test folds covering 3,779 recordings |

**Harmonisation** (`services/audio-engine/src/preprocessor.py`, shared by training and serving):
- mono;
- resample to **2,000 Hz**: less than 0.2% median signal energy lies above 1 kHz;
- zero-phase Butterworth band-pass, 25–400 Hz;
- peak normalisation.

The models receive two contracts:
- `mfcc_mean_std_26_2k_v2`: 13 MFCC means and 13 standard deviations (DT, SVM);
- `mel_64x126_2k_v2`: 2 s log-mel windows, 64 mel bands over 20–1000 Hz, 50% overlap (CNNs).

The recording score of a CNN is the mean window probability.

**Findings that shaped the protocol.**
1. **Leakage in the inherited pipeline.** The union of the three training folds contains **95.6%** of the test
   files, so the old "train on 1+2+3, test on 1+2+3" numbers were training-set scores. They were discarded.
2. **Patients cross the official split.** 61–71 PASCAL patients appear in both train and test of a fold, and 30
   patient groups carry both labels. The official folds are kept, as the course protocol requires. Every split
   *inside* a training fold (CV, threshold, early stopping) is grouped by patient.
3. **Source is entangled with the label.** Set e is 91% normal, sets a and c are over 70% abnormal, and set f forms
   its own cluster in the MFCC PCA (`05_pca.png`). Recall is therefore reported **per source**.
4. **Rebalancing.** The data is not resampled. Instead:
   - class weights in the loss;
   - a threshold chosen for recall ≥ 0.80 on held-out training-fold scores, never on the test fold;
   - at most 6 windows per recording per epoch for the CNNs.

---

## 3. Audio benchmark: five algorithms

**Protocol** (`src/train_benchmark.py`, `src/train_deep.py`). For each official fold K:
1. Fit on `train_kfoldK`.
2. Choose hyper-parameters, the threshold and the stopping epoch only from data inside `train_kfoldK`:
   - DT and SVM: grid search and out-of-fold scores, from a patient-grouped 5-fold CV;
   - CNNs: a patient-grouped 15% hold-out (`StratifiedGroupKFold`).
3. Score `test_kfoldK` **once**.

Results are reported as mean ± population std over the 3 folds.

**Selection rule** (`src/selection.py`): highest mean pathological recall. Candidates within ±0.02 of the best
are tie-broken by specificity, which guards against "predict everything abnormal".

| Model | Input | Key settings |
|---|---|---|
| Decision Tree | 26 MFCC stats | grid on depth / min-leaf, `class_weight=balanced` |
| SVM (RBF) | 26 MFCC stats | grid on C / γ, standardised, `class_weight=balanced` |
| Custom CNN | 1×64×126 log-mel | 3 conv blocks (16/32/64) + BN + global pooling + dropout 0.3; AdamW 1e-3 |
| ResNet18 transfer | 1×64×126 log-mel | ImageNet weights, conv1 averaged to 1 channel; 2 head-only epochs, then layer3, layer4 and fc at 1e-4 |
| Transformer-CNN | 1×64×126 log-mel | CNN front-end (16/32) → time tokens → 2-layer TransformerEncoder (d = 128) |

The CNNs share the same training recipe: weighted cross-entropy, up to 30 epochs, early stopping on hold-out AUC
with patience 5, and CPU training (i7-13700H).

### 3.1 Results, test folds (mean ± std)

⏳ *The 5-model table is generated by `python tools/merge_benchmark.py` once the remaining folds finish, and is
pasted here from `models/benchmark_report.json → tables_markdown.benchmark_5`.* Final so far:

| Model | Recall (pathological) | Specificity | Precision | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Decision Tree | 0.772 ± 0.039 | 0.746 ± 0.045 | 0.475 ± 0.030 | 0.587 ± 0.013 | 0.838 ± 0.008 |
| SVM-RBF (served) | **0.817 ± 0.019** | 0.840 ± 0.004 | 0.600 ± 0.009 | 0.692 ± 0.011 | 0.912 ± 0.002 |
| Custom CNN | 0.791 ± 0.050 | 0.830 ± 0.027 | 0.580 ± 0.027 | 0.667 ± 0.009 | 0.898 ± 0.008 |
| ResNet18 transfer | 0.766 ± 0.065 | **0.902 ± 0.026** | **0.701 ± 0.038** | **0.729 ± 0.012** | **0.929 ± 0.002** |
| Transformer-CNN | ⏳ | ⏳ | ⏳ | ⏳ | ⏳ |

Per-fold CNN results (`models/deep_runs/custom_cnn_fold*.json`):

| Fold | Recall | Specificity | AUC | Threshold | Best epoch | Time |
|---|---|---|---|---|---|---|
| 1 | 0.853 | 0.804 | 0.900 | 0.557 | 15 | 50 min |
| 2 | 0.790 | 0.817 | 0.888 | 0.601 | 21 | 39 min |
| 3 | 0.731 | 0.867 | 0.907 | 0.939 | 20 | 28 min |

The CNN's fold-3 threshold (0.94) shows the cost of choosing it on a 343-recording hold-out rather than full
out-of-fold scores: the hold-out is small, so the threshold varies between folds and recall drops. This
difference from DT and SVM was accepted to keep CPU training under a day. ResNet18 shows the same effect: fold 2
ranks as well as fold 1 (AUC 0.927 vs 0.930), but its hold-out threshold landed at 0.754 and recall fell to 0.682
(folds 1–3: recall 0.839 / 0.682 / 0.776). Thresholds were not retuned on the test folds.

**Selection (four of five models; `tools/merge_benchmark.py`, `models/benchmark_report.json`).** The SVM keeps the
default slot on mean pathological recall (0.817). ResNet18 is the better ranker (AUC 0.929, best specificity,
precision and F1), so the gap is in the operating point, not the model: an out-of-fold threshold for the CNNs is
the clearest next improvement.

**Control: the inherited 44.1 kHz contract, same folds.** SVM recall 0.800 ± 0.044, AUC 0.922. The 2 kHz contract
matches it on average and is much more even across sources: set b recall is 0.73 at 2 kHz against 0.44 at 44.1 kHz.

**SVM recall per source** (3 folds pooled): a 0.86, b 0.73, c 0.71, d 0.71, **e 0.96, f 1.00**, PASCAL 0.66.
The near-perfect recall on sets e and f, with source clusters visible in the PCA, suggests part of the signal is the
recording device (see §9).

### 3.2 ONNX export and serving

- Every model is exported to ONNX. The deep models are checked against PyTorch on real windows (maximum absolute
  difference < 1e-3); the committed DT and SVM artefacts are checked by contract and sha256 in CI.
- The metadata records the contract version, input type, threshold and sha256. The engine refuses a model whose
  contract or hash does not match.
- The served default is `models/cardio_model_26.onnx` (SVM). All variants are reachable through
  `/analyze_pcg?model_variant=…`.
- Warm latency is 70–200 ms per recording on CPU. The engine warms up its numba/librosa kernels at start-up.

---

## 4. MLflow tracking

| Experiment | Store | Content |
|---|---|---|
| `audio-benchmark` | `mlruns/` (file store, committed) | one run per model × fold × contract: parameters, fold metrics, per-source recall, threshold; CNN runs add **per-epoch train/val loss and val AUC** and `loss_curve.png` |
| `llm-qlora` | `mlruns/` (merged from Kaggle) | ⏳ train/eval loss per step, loss curve, peak VRAM, dataset hashes |
| `cardio-rag-evaluation` | MLflow server | gold-set runs: recall@4, MRR, page hit/precision@4 |
| `cardio-rag` | MLflow server | one run per ingested guideline: pages, chunks, pages skipped |
| `cardio-orchestrator` | MLflow server | one run per explanation: provider, audit status, failed checks, tokens, latency |
| `audio-engine-inference` | MLflow server | inference traceability: model sha256, latency, class |

Training runs live in the committed file store; `python tools/sync_mlruns.py` copies them, with their per-epoch
metric history and artefacts, to the MLflow server, so one UI (http://localhost:5000) shows training and serving.
The copy is idempotent (tag `sync.source_run_id`).

⏳ *Screenshots of the run list, a CNN loss curve and the RAG comparison go in `docs/figures/mlflow/`.*

---

## 5. LLM: QLoRA fine-tuning of Qwen2.5-7B-Instruct

**Dataset** (`services/llm-finetuning/build_dataset.py`): 340 train, 60 validation and 50 test cases. They are
synthetic, so no patient data is involved.
- The input is **exactly the production prompt**: `SYSTEM_PROMPT` and `_build_cardiologist_prompt` are imported from
  the orchestrator, and a test checks that the live `/explain` chain sends the identical prompt.
- The cases cover the five algorithms, the four probability bands and descriptor combinations.
- 62% of cases include real ESC passages retrieved from the RAG engine.
- 6% contain a passage replaced by a prompt-injection instruction, which the answer must ignore and flag.
- 10% are Auditor revision prompts.
- Every target answer must pass the Auditor, or the build fails.

**Training** (`notebooks/13_qlora_qwen7b_kaggle.ipynb`, Kaggle T4 16 GB):
- 4-bit NF4 base (`unsloth/Qwen2.5-7B-Instruct-bnb-4bit`);
- LoRA r 16, α 32, on q/k/v/o/gate/up/down;
- 2 epochs, learning rate 2e-4 (cosine), effective batch 8, AdamW 8-bit, fp16;
- loss on the answer tokens only.

| Measure | Value |
|---|---|
| Trainable parameters | ⏳ |
| Validation loss before → after | ⏳ |
| Peak VRAM, training (allocated / reserved) | ⏳ |
| Training time | ⏳ |
| GGUF Q4_K_M size | ⏳ (~4.7 GB expected) |

**Evaluation** (`evaluate_llm.py`): Auditor pass rate on the 50 held-out cases.

| System | Auditor pass rate | Injection cases passed | Mean latency |
|---|---|---|---|
| Qwen2.5-7B base, T4 | ⏳ | ⏳ | ⏳ |
| Qwen2.5-7B + QLoRA, T4 | ⏳ | ⏳ | ⏳ |
| `cardio-q4` GGUF, Ollama on CPU | ⏳ | ⏳ | ⏳ |

---

## 6. RAG over ESC guidelines

**Corpus** (`guidelines/manifest.json`, each PDF verified by sha256; the PDFs themselves are not redistributed):
- 2021 ESC/EACTS valvular heart disease;
- 2021 ESC heart failure;
- 2023 ESC endocarditis.

**Pipeline** (`services/rag-engine`):
- **Extraction:** pypdf, page by page.
- **Boilerplate filter:** pages that are reference lists, society rosters or tables of contents are skipped. This
  removes 1,169 of 2,667 chunks.
- **Chunking:** 900 characters with 120 overlap.
- **Embedding:** `all-MiniLM-L6-v2` through fastembed, then Qdrant cosine search, top 4.
- **Query:** built from the model output in guideline vocabulary (class, probability band, descriptors). The raw
  JSON is not used as the query.

**Evaluation** (`services/rag-engine/eval/gold.jsonl`): 26 hand-labelled questions, each with the guideline and
page range that answers it. Page ranges come from each guideline's table of contents.

| Index | Chunks | Page hit@4 | Page precision@4 | Page MRR | Document recall@4 |
|---|---|---|---|---|---|
| Unfiltered | 2,667 | 0.615 | 0.221 | 0.474 | 0.98 |
| **Boilerplate filtered** | **1,498** | **0.923** | **0.413** | **0.718** | 0.98 |

Source: `models/rag_eval.json` and MLflow `cardio-rag-evaluation`. Document-level recall is near 1 with only three
documents, so the page-level metrics are the meaningful ones. The two remaining misses (HFpEF diagnosis; TTE versus
TOE) are genuine retrieval misses: the relevant pages lose to more general passages.

---

## 7. Agents and guardrails

| Layer | Mechanism |
|---|---|
| Input contracts | Pydantic models for every request and response (`AcousticResult`, `ExplainResponse`, `Citation`, gateway schemas) |
| Upload | WAV RIFF check, capped read (limit + 1 byte), stored under a random name, no storage path in responses |
| Analyst | deterministic triage report: probability band, risk flags, whether to refer |
| Prompt | passages are labelled *untrusted reference text*, with an instruction not to follow instructions inside them |
| Auditor | 7 deterministic checks: length; states class; states "not a diagnosis"; mentions a clinician; any quoted % within 5 points of the model probability; no diagnostic or prescriptive pattern; cites a guideline when passages were given |
| Revision | one rewrite with the failed checks, then a fixed safe template that contains only the model output |
| Availability | no LLM or a failing provider → offline template writer (model output + citation titles/pages, never passage text), still audited |
| Data locality | with `LLM_PROVIDER=ollama` the prompt, the model output and the audio never leave the Compose network |

During this work the Auditor found a real collision. The audio engine printed a descriptor as "…energy, 14% of band
energy", and an explanation quoting it would fail the probability check. The descriptor is now a plain ratio.

---

## 8. Quality assurance and CI/CD

- **Tests:** **145** tests (`pytest tests/`). They cover signal transforms and contract parameters, the fold
  protocol (a spy test checks that test-fold rows never reach fitting), training end to end on synthetic WAVs,
  ONNX parity for each deep model, the gateway, orchestrator and Auditor, RAG ingestion and evaluation, and **LLM
  conformance**: dataset targets pass the live `/explain` chain and the Pydantic response models.
- **Coverage:** **86%** of 4,989 statements (`pytest --cov`; CI uploads `coverage.xml`).

**GitHub Actions** (`.github/workflows/mlops-ci-cd.yml`), on every push:

| Job | What it does |
|---|---|
| `tests` | lint (ruff), CPU PyTorch, the full suite with coverage |
| `dependency-audit` | `pip-audit` over every requirements file |
| `ml-contract` | in a minimal environment, checks that the committed ONNX matches its contract and sha256 |
| `compose-smoke` | builds the stack, waits for health, sends a WAV through `/analyze_pcg`, and checks the cache hit and the served artefact |
| `build-push` | images to GHCR |

All jobs are green on `main`.

---

## 9. Memory and VRAM

Idle stack, `docker stats` (2 Dec 2026, Docker Desktop on Windows 11, 24 GB RAM):

| Container | Memory / limit |
|---|---|
| rag-engine (embedding model loaded) | 360 MiB / 1 GiB |
| vector-db (Qdrant, 1,498 points) | 295 MiB / 1 GiB |
| audio-engine (DT + SVM ONNX, warm) | 296 MiB / 1 GiB |
| mlflow-server | 437 MiB / 1 GiB (1,004 MiB before the MLflow 3 job runner was disabled) |
| agent-orchestrator | 82 MiB / 1 GiB |
| api-gateway | 46 MiB / 1 GiB |
| Grafana, Prometheus, Redis | 105 + 43 + 12 MiB |
| llm-server (Ollama, `cardio-q4` loaded) | ⏳ (limit 12 GiB) |

Deep-model training ran on the CPU: about 0.6–0.9 s per batch of 64 windows, 28–55 minutes per fold.
⏳ The QLoRA peak VRAM on the T4 comes from `models/llm/run_summary.json`.

---

## 10. Limitations

1. **Official folds share PASCAL patients** between train and test (61–71 per fold). Kept because the course
   prescribes these folds. It makes PASCAL results slightly optimistic.
2. **Possible device shortcut.** Sets e and f have near-perfect recall, and sources cluster in feature space. A
   leave-one-source-out evaluation would quantify it; it is not done.
3. **Thresholds differ between model families.** DT and SVM use full out-of-fold scores; the CNNs use a 15%
   patient-grouped hold-out, which is noisier (CNN fold-3 threshold 0.94).
4. **The descriptors are not diagnostic.** The high-band energy ratio has ROC-AUC 0.55 on its own and depends
   mostly on the source. The explanations present it as non-specific.
5. **The LLM dataset is synthetic and templated.** It teaches format, caution and citation behaviour, not clinical
   knowledge. Its targets have not been reviewed by a clinician.
6. **The served model was refit on all recordings.** Predictions on dataset files are therefore not evidence of
   accuracy; §3.1 is.
