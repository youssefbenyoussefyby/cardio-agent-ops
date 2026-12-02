# CardioAgent-Ops: presentation guide

Runbook and talking points for the project defence. Every number below comes from a file in the repository; the
source is given so you can open it if the jury asks.

---

## 1. One hour before

```powershell
# 1. Docker Desktop running, then the whole stack (about 1 minute when images are built)
docker compose up -d
# 2. Copy the training runs (audio-benchmark, later llm-qlora) into the MLflow server: idempotent
python tools/sync_mlruns.py
# 3. Pre-flight: 8 services + 3 real analyses through the full chain. Must print READY.
python tools/demo_check.py
```

`demo_check.py` also warms every cache, so the first live request in front of the jury is fast.

Open these tabs in this order:

| Tab | URL | What it shows |
|---|---|---|
| 1. Upload UI | http://localhost:8005 | the product |
| 2. API docs | http://localhost:8005/docs | the contract (Pydantic schemas) |
| 3. MLflow | http://localhost:5000 | training and serving experiments |
| 4. Grafana | http://localhost:3000 (dashboard *CardioAgent-Ops Overview*) | live RED + domain metrics |
| 5. GitHub Actions | the repository's *Actions* tab | the CI/CD run on `main` |
| 6. `docs/REPORT.md` | in VS Code (Markdown preview renders the Mermaid diagram) | numbers and architecture |

Demo files (held-out PhysioNet recordings, test fold 3), in `data/dset/wav/`:

| File | Label | Served SVM says | Why show it |
|---|---|---|---|
| `normal/e00288.wav` | normal | normal, p = 0.01 | the easy case |
| `abnormal/a0004.wav` | abnormal | pathological, p = 0.96 | high band → "prompt review advisable" |
| `normal/a0351.wav` | normal | pathological, p = 0.67 | **a false positive**: why the output is not a diagnosis |

The served SVM was refit on all recordings, so these are illustrations, not evidence. The evidence is the
cross-validated benchmark (§4).

---

## 2. Talk plan (about 15 minutes + questions)

| Min | Part | Show |
|---|---|---|
| 0–1 | Problem: a heart-sound recording → normal or pathological, plus an explanation a patient can read, **without** pretending to diagnose | title |
| 1–4 | **Live demo** (§3) | tab 1 |
| 4–6 | Architecture: 6 microservices, one request end to end (§5) | REPORT §1 diagram |
| 6–9 | MLOps: data protocol, **how the models are trained**, 5-model benchmark, selection rule, MLflow (§7.1, §4, §7) | `train_deep.py`, tab 3 |
| 9–11 | LLM + RAG + guardrails (§7) | UI result, REPORT §5–7 |
| 11–13 | DevOps: Docker, CI/CD, monitoring (§6) | tabs 4, 5 |
| 13–15 | Decisions and limitations (§8, §9) | this file |

Start with the demo: it makes everything after it concrete.

---

## 3. Live demo script

1. **Tab 1, upload `abnormal/a0004.wav`**, model *SVM RBF (default)*. Read out, in order:
   - *Prediction*: pathological, probability 0.96, threshold 0.28. "The threshold is low on purpose: it was chosen so
     that at least 80% of abnormal recordings are caught. Missing a sick heart costs more than a false alarm."
   - *Descriptors*: heart rate, high-frequency energy ratio, length. "Computed for the explanation only; the classifier
     does not use them."
   - *Explanation* + the **Approved by Auditor** badge. "Three agents wrote and checked this: the Analyst triaged it,
     the Cardiologist wrote it with guideline passages, the Auditor ran 7 deterministic checks before it reached
     you."
   - *Retrieved guideline sources*: ESC 2021 valvular heart disease, page numbers, DOI links.
2. **Upload `normal/a0351.wav`**: a recording labelled normal comes out pathological at 0.67. "This is why every
   answer says it is not a diagnosis and that a clinician must interpret it. The system flags for review; it does
   not decide."
3. **Change the model menu** to Decision Tree and re-run the same file: different algorithm, different threshold,
   same contract. If the CNN/ResNet18 exports are loaded, they appear in this menu automatically.
4. **Tab 2 (`/docs`)**: `POST /analyze_pcg`, `GET /api/models`. "Every boundary between services is a Pydantic
   model; malformed input is rejected before it reaches a model."
5. **Tab 4 (Grafana)**: the requests you just made appear in *Predictions by class*, *Agent-orchestrator runs by
   audit status* and *Guideline retrievals*.

**Who writes the explanation today.** The fine-tuned Qwen2.5-7B is trained on Kaggle and served by Ollama once its
GGUF is downloaded. Until then the Cardiologist uses its **offline writer**: a deterministic template built from
the model output and the citations, the same structure the fine-tuning targets use. The result shows "written by
template". The point to make: the chain degrades instead of failing. No LLM key, a provider outage or a slow CPU
model still gives an audited answer. Switching is configuration only (`LLM_PROVIDER=ollama`,
`OLLAMA_MODEL=cardio-q4`, or `LLM_PROVIDER=groq` with a key).

---

## 4. MLflow walkthrough (tab 3)

Say first: **training runs** are logged to a file store committed in git (`mlruns/`), so the evidence travels with
the code. **Serving runs** go to the MLflow server. `tools/sync_mlruns.py` copies training runs to the server so
one UI shows the whole lifecycle.

| Experiment | Click | Say |
|---|---|---|
| `audio-benchmark` | table view; add columns `recall_pathological`, `specificity`, `roc_auc`; group by tag `model` | one run per model × fold. 3 official folds, test fold scored once. |
| ↳ a `custom_cnn-fold1-mel` run | *Model metrics* → `train_loss`, `val_loss`, `val_roc_auc` | the **loss curves** the brief asks for: train loss keeps falling, val loss turns up → early stopping on val AUC (patience 5) picked the best epoch. |
| ↳ same run | *Artifacts* → `loss_curve.png`, `fold_details.json` | per-source recall is in the details: we report it because sources are entangled with labels. |
| ↳ compare | tick the 3 `svm_rbf-fold*-v2` + 3 `custom_cnn-fold*-mel` → *Compare* | variance across folds; why we report mean ± std, not one number. |
| ↳ `*-v1` runs | search `tags.contract = 'mfcc_mean_std_26_v1'` | the 44.1 kHz control: same recall, much worse on set b (0.44 vs 0.73) → why 2 kHz. |
| `cardio-rag-evaluation` | compare the two runs | boilerplate filter: page hit@4 0.615 → **0.923**, MRR 0.474 → 0.718 on a 26-question hand-labelled gold set. |
| `cardio-rag` | one run per ingested guideline | pages, chunks, pages skipped: ingestion is traceable. |
| `cardio-orchestrator` | the runs from your demo requests | provider/writer, audit status, citations, latency for **every** explanation. |
| `audio-engine-inference` | the demo runs | which model sha256 answered, class, latency: inference traceability. |
| `llm-qlora` (after the Kaggle run) | train/eval loss per step | QLoRA training curve, peak VRAM, dataset hashes. |

---

## 5. Architecture talking points

- **Six services from the brief, one network** (REPORT §1). `api-gateway` → `audio-engine` (ONNX) → `agent-orchestrator`
  (LangGraph) → `rag-engine` + `vector-db` (Qdrant), with `llm-server` (Ollama) and `mlflow-server`. Plus Redis,
  Prometheus and Grafana.
- **One request**: upload checks → Redis cache lookup (key = audio hash + model sha256) → 2 kHz preprocessing and
  ONNX inference → Analyst triage → retrieval of 4 ESC passages → explanation → Auditor → response with citations.
- **Separation of concerns**: the classifier decides, the LLM only phrases. The LLM never sees audio and cannot
  change the prediction.
- **Failure isolation**: no LLM → template writer; no RAG → explanation without guideline claims (checked by the
  Auditor); no orchestrator → the gateway still returns the prediction. Only the audio engine is on the critical
  path.
- **Contracts everywhere**: Pydantic at every HTTP boundary; a feature-contract version + sha256 in each model's
  metadata; the engine refuses a model whose contract does not match its preprocessing.

## 6. DevOps talking points

- **Containers**: one Dockerfile per service, multi-stage for the audio engine and gateway, non-root users, dropped
  Linux capabilities, memory limits, health checks; Compose starts the gateway only once its dependencies are
  healthy.
- **CI/CD** (`.github/workflows/mlops-ci-cd.yml`, green on `main`): lint + full test suite with coverage (86%,
  141 tests) → `pip-audit` → **ML contract job** (proves the committed ONNX matches its declared sha256) →
  **Compose smoke test** (builds the stack, sends a real WAV, checks the cache hit) → images pushed to GHCR.
- **Observability**: Prometheus scrapes every service; the Grafana dashboard combines RED metrics (rate, errors,
  p95 latency) with **domain metrics**: predictions by class, audit outcomes, guardrail failures by check, RAG
  status, revision rounds.
- **Resource budget measured, not guessed** (REPORT §9): the whole idle stack fits in about 1.7 GB. MLflow 3 was
  sitting at 1,004 MiB of its 1 GiB limit; disabling its unused job runner brought it to 437 MiB.
- **Secrets**: `.env` is gitignored, `.env.example` documents every variable, nothing secret is baked into images.

## 7. MLOps talking points

- **Data protocol first** (EDA notebook `01`): the inherited pipeline tested on 95.6% of its training files.
  Those numbers were thrown away. Official 3 folds, test fold scored once; every inner split (CV, threshold,
  early stopping) is **grouped by patient**.
- **How the models are trained:** see §7.1 below, about 2 minutes.
- **Benchmark of 5 algorithms** on the same folds (REPORT §3): Decision Tree, SVM-RBF, Custom CNN, ResNet18 transfer,
  Transformer-CNN.
- **Selection rule written in code** (`src/selection.py`): the highest mean pathological recall; within ±0.02,
  higher specificity wins. The rule was fixed before the results.
- **Reproducible artefacts**: ONNX + JSON metadata (contract, threshold, CV metrics, sha256); deep models are
  checked against PyTorch on real windows.
- **LLM lifecycle**: dataset generated from the **production prompt** (a test proves the live chain sends the same
  prompt) → QLoRA on a Kaggle T4 → GGUF Q4_K_M → Ollama → evaluated with the same Auditor as production.
- **RAG lifecycle**: manifest with sha256 per guideline PDF → idempotent ingestion → gold set → MLflow comparison.

Current benchmark (mean ± std over the 3 test folds; `models/benchmark_report.json`, `models/deep_runs/`):

| Model | Recall | Specificity | ROC-AUC |
|---|---|---|---|
| Decision Tree | 0.772 ± 0.039 | 0.746 ± 0.045 | 0.838 |
| **SVM-RBF (served)** | **0.817 ± 0.019** | 0.840 ± 0.004 | 0.912 |
| Custom CNN | 0.791 ± 0.050 | 0.830 ± 0.027 | 0.898 |
| ResNet18 transfer | 0.766 ± 0.065 | **0.902 ± 0.026** | **0.929** |
| Transformer-CNN | training | | |

How to read ResNet18: it ranks recordings as well as or better than the SVM (AUC 0.93 vs 0.91), but its recall
moves with the threshold. That threshold is picked on a small patient hold-out (about 340 recordings); on fold 2
it landed at 0.75 and recall dropped to 0.68. The SVM's threshold comes from full out-of-fold scores, so it is
stabler (std 0.019 vs 0.065). The selection rule is on recall, so **the SVM stays served**, and ResNet18 is
offered in the model menu as the high-specificity alternative. We
did not retune thresholds on the test folds, which would have been leakage.

### 7.1 How the models are trained

Training runs from two versioned, tested scripts, not from notebooks. The notebooks were exploration, and they
are where the leakage was hiding.

| | Classical (DT, SVM) | Deep (Custom CNN, ResNet18, Transformer-CNN) |
|---|---|---|
| Script | `services/audio-engine/src/train_benchmark.py` | `services/audio-engine/src/train_deep.py` |
| Input | 26 numbers per recording: mean and std of 13 MFCCs | the log-mel spectrogram cut into 2 s windows of 64 × 126 |
| Where | local CPU, minutes | local CPU (i7, no GPU), hours; resumable per model × fold |

**1. The same signal for every model** (`preprocessor.py`, the "feature contract"):
resample to 2 kHz → 25–400 Hz band-pass (4th-order Butterworth, the heart-sound band) → normalise → features.
The contract is versioned (`mfcc_mean_std_26_2k_v2`, `mel_64x126_2k_v2`) and stored inside each model's JSON.
The audio engine **refuses** a model whose contract does not match. That is how we guarantee that serving computes
exactly the features the model was trained on.

**2. The evaluation protocol** (the same for all 5 models):
- The official PhysioNet 3 folds: train on `train_kfoldK`, score `test_kfoldK` **once**. We report mean ± std.
- Everything that is tuned (hyperparameters, early stopping, threshold) is tuned **inside** the training fold,
  on splits **grouped by patient**, so a patient's recordings never sit on both sides.
- Class imbalance (about 3 normal to 1 pathological) is handled with class weights, not by duplicating data.

**3. Classical models:**
- A pipeline of `StandardScaler` → classifier, with `class_weight="balanced"`.
- Grid search with 5-fold `StratifiedGroupKFold` by patient, scored on ROC-AUC.
  - DT: `max_depth` {3, 5, 8, None} × `min_samples_leaf` {1, 5, 20}.
  - SVM: `C` {0.3, 1, 3, 10} × `gamma` {scale, 0.01, 0.03, 0.1}.
- **Threshold:** from out-of-fold probabilities over the whole training fold. It is the highest threshold that
  still reaches **recall ≥ 0.80**, which gives the best specificity at that recall (`selection.pick_threshold`).
- **Final model:** the same search and threshold on all 3,783 recordings, refit, then exported with `skl2onnx`.

**4. Deep models:**
- **Split:** inside the training fold, 85% fit and 15% patient hold-out.
- **Loss and optimiser:** weighted cross-entropy (weight n_normal/n_pathological on the pathological class) and
  AdamW (weight decay 1e-4), batch 64.
- **Learning rates:** CNN 1e-3, ResNet 1e-4, Transformer 5e-4.
- **Each epoch:** a fresh random sample of up to 6 windows per recording, so long recordings don't dominate and
  an epoch stays affordable on CPU.
- **Recording score:** the mean of the window probabilities.
- **Early stopping:** on hold-out ROC-AUC, patience 5, max 30 epochs. We keep the best epoch's weights.
- **Threshold:** the same recall ≥ 0.80 rule, but on the 15% hold-out. That is smaller and noisier than the
  classical out-of-fold scores, which is why ResNet18's recall varies between folds.
- **The architectures:**
  - **Custom CNN:** 3 conv blocks + BatchNorm + global pooling + dropout. Small (96 KB ONNX).
  - **ResNet18 transfer:** ImageNet weights, the first conv reduced to 1 channel. 2 epochs training only the new
    head (lr 1e-3), then layer3, layer4 and the head are unfrozen. The stem and layer1–2 stay frozen: they hold
    generic edge filters, and freezing them makes a CPU epoch about 4× cheaper.
  - **Transformer-CNN:** a CNN front end turns the spectrogram into tokens, then 2 Transformer layers (d=128, 4
    heads) with a CLS token.
- **Final model and export:** a fit on all recordings with the same 85/15 hold-out, exported to ONNX (opset 17),
  then **checked against PyTorch on real windows**. The Custom CNN's maximum difference is 2.8e-6.

**5. What every training run leaves behind:**
- **MLflow** (`audio-benchmark`): params, train/val loss and val AUC per epoch (the loss curves), test metrics per
  fold and per source, plus confusion/ROC/loss PNGs.
- **`models/variants/<name>/`:** ONNX plus JSON metadata with the contract, threshold, CV metrics, git SHA,
  seed 42, `test_folds_used_for_tuning: false`, and the ONNX sha256.
- **`models/benchmark_report.json`:** all models; `selection.select_winner` applies the recall rule.

**How to show it** (about 3 minutes). Open Jupyter Lab before the talk (`jupyter lab notebooks/` from the
training env). The notebooks are committed **executed**, so scroll through them; don't re-run them live.
1. **`20_train_classical_models.ipynb`:** the source of `fit_with_oof_threshold`, then the SVM grid-search
   heatmap, the threshold curve (recall/specificity vs threshold with the 0.80 line) and the fold-1 confusion
   matrices. End on §5: the notebook reproduces the committed benchmark numbers, which shows the training is
   reproducible.
2. **`21_train_deep_models.ipynb`:** the mel windows, the architectures table, the training loop's source, the
   3-epoch smoke run, then **the 2×3 grid of loss curves** with each best epoch marked.
3. **`22_benchmark_selection_serving.ipynb`:** the benchmark chart (bars plus per-fold dots), the per-source
   heatmap, `select_winner` returning `svm_rbf`, the same runs read back from MLflow, and the 4 served models
   run by `AudioEngine` on the demo recordings.
4. Switch to MLflow (tab 3) and show that the same `custom_cnn-fold1-mel` curve is there.

If they ask for code: every notebook imports `services/audio-engine/src/`. Click from a function name in
the notebook into `train_benchmark.py` / `train_deep.py` in VS Code.

Notebooks `02`–`12` are earlier Colab exploration that was never executed. Don't open them. If asked: "we
explored in notebooks, then moved training into versioned, tested scripts. The notebooks you see now call
those scripts."

**Likely questions:**
- **Why not train in notebooks?** Scripts are versioned, tested in CI, resumable, and write the contract into the
  model, so serving cannot drift. In notebooks, the old pipeline tested on 95.6% of its own training files.
- **Why no data augmentation?** We kept every model on the same data so the benchmark is fair. SpecAugment on the
  deep models is the next step.
- **Why CPU?** No NVIDIA GPU on the machine. ResNet18 freezes its early layers and samples 6 windows per recording
  per epoch to fit the time budget. The LLM, which does need a GPU, is trained on a Kaggle T4.

---

## 8. Decisions and why

| Decision | Alternative rejected | Why |
|---|---|---|
| Resample everything to **2 kHz**, band-pass 25–400 Hz | keep 44.1 kHz | PhysioNet is natively 2 kHz; less than 0.2% of signal energy is above 1 kHz. Same mean recall, far more even across sources (set b 0.73 vs 0.44). |
| Discard the inherited results, use the **official folds** | keep the old high scores | train and test overlapped by 95.6%: those scores measured memorisation. |
| **Patient-grouped** inner splits | random splits | PASCAL patients have several recordings; random splits leak a patient into validation. |
| Select on **pathological recall**, tie-break on specificity | accuracy / F1 | 77% of the data is normal, so accuracy rewards saying "normal". A missed abnormal heart costs more than a referral. The ±0.02 tie-break blocks "everything is abnormal". |
| Threshold from training data only, target recall ≥ 0.80 | default 0.5, or tuned on test | 0.5 is meaningless with imbalance; tuning on test is leakage. |
| Class weights, no resampling | SMOTE / oversampling | synthetic audio features are not real heartbeats; weights keep the data honest. |
| **ONNX Runtime** for serving | PyTorch / scikit-learn in the container | one runtime for all 5 models, small image, sha256-pinned artefacts, parity checked. |
| **LangGraph** Analyst → Cardiologist → Auditor | one LLM call | each agent has one job; two of three are deterministic, so they are unit-tested; the revision loop is bounded. |
| **Deterministic Auditor** (7 rules) | an LLM judge | reproducible, testable, free, and it cannot be prompt-injected. It caught a real bug (a "%" descriptor that broke the probability check). |
| Offline **template writer** fallback | return 503 without an LLM | availability: the clinician always gets an audited answer; the demo does not depend on a network or a key. |
| **RAG** over 3 ESC guidelines, page-level gold set | no grounding, or LLM memory | citations with page numbers can be checked; the boilerplate filter was chosen by measurement (page hit 0.62 → 0.92). |
| fastembed MiniLM on CPU | a large embedding model / API | 360 MiB container, no GPU, no data leaves the machine. |
| **QLoRA** of Qwen2.5-7B on a Kaggle T4 → **GGUF Q4_K_M** on Ollama | a hosted API in production | the brief's sovereignty requirement: with Ollama the prompt, the audio result and the patient context never leave the Compose network. 4-bit makes a 7B model fit both the T4 and a CPU laptop. |
| Fine-tuning data built from the **production prompt**, targets must pass the Auditor | generic medical Q&A | the model learns exactly the task and format it will be asked in production; bad targets cannot enter the set. |
| MLflow **file store for training**, server for serving | everything on the server | the training evidence is versioned with the code and survives a fresh clone; the server is for live traceability. |
| Redis cache keyed by **audio hash + model sha256** | no cache / key by filename | the same recording is not recomputed; a new model can never serve a stale answer. |
| Deep models trained **on CPU**, resumable per fold | rent a GPU | no GPU available; resumable runs survived an interrupted session without losing finished folds. |

## 9. Limitations to state before they are asked

1. Official folds share 61–71 PASCAL patients between train and test; we keep them because the course prescribes
   them, and group every inner split.
2. Possible **recording-device shortcut**: sets e and f reach near-perfect recall and cluster in feature space. A
   leave-one-source-out evaluation would quantify it.
3. CNN thresholds come from a small hold-out, so they are noisier than the SVM's (ResNet18 fold 2).
4. The descriptors are not diagnostic (the high-band ratio alone has AUC 0.55).
5. The LLM dataset is synthetic and templated. It teaches format, caution and citing, not medicine, and no
   clinician reviewed it.
6. Not a medical device; no clinical validation.

## 10. Likely questions

- **"Why is the SVM served and not the deep model?"** The rule is mean recall over 3 folds, fixed in advance. The
  SVM has the best mean recall (0.817) with the smallest variance. ResNet18 has the better AUC; with an out-of-fold
  threshold it could win, and that is the next step.
- **"How do you know the LLM won't hallucinate a diagnosis?"** It cannot reach the user unchecked. The Auditor
  rejects diagnostic or prescriptive wording, a probability that differs from the model's, or guideline claims
  without retrieved passages. After one failed revision, a fixed safe template is shown instead.
- **"What if a guideline passage contains an injected instruction?"** Passages are labelled untrusted in the prompt;
  6% of the fine-tuning set trains the model to ignore and flag them; the template writer never quotes passage
  text.
- **"How would this go to production?"** Images are already built and pushed by CI. Add authentication on the
  gateway, TLS, a GPU or a bigger CPU for Ollama, a model registry stage on top of the MLflow runs, and a clinical
  validation study.
- **"Where is the VRAM figure?"** Peak VRAM of the QLoRA run is in `models/llm/run_summary.json` after the Kaggle
  run (REPORT §5, §9).

## 11. If something breaks live

| Symptom | Fix |
|---|---|
| UI says the audio engine is unavailable | `docker compose restart audio-engine`, wait until `docker ps` shows it healthy (it warms up its kernels first) |
| Explanation missing | `curl localhost:8002/health`; `docker compose restart agent-orchestrator` |
| No citations | `curl localhost:6333/collections/cardio_guidelines` must show 1,498 points; otherwise re-ingest (`services/rag-engine/eval/README.md`) |
| MLflow empty for `audio-benchmark` | `python tools/sync_mlruns.py`, or `mlflow ui --backend-store-uri ./mlruns --port 5001` |
| Anything else | show the cached results from `python tools/demo_check.py` and the REPORT tables |
