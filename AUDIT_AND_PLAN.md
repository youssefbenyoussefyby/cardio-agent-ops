# CardioAgent-Ops: audit and recovery plan

**Audited commit:** `986feda` ("cardio_models"), pulled 2026-12-02
**Measured against:** the brief in [Context.MD](Context.MD) (deliverables §6, constraints §7)
**Dataset inspected:** the shared Drive folder `dset/train` (structure, fold membership, sample WAV headers)
**Deadline:** 2026-12-10 (8 days)

Contents: [1 Verdict](#1-verdict) · [2 Scorecard](#2-scorecard-against-the-required-deliverables) · [3 Dataset facts](#3-dataset-facts-verified) · [4 Engineering problems](#4-engineering-problems) · [5 ML problems](#5-ml-problems-and-why-they-happen) · [6 Detailed fix per module](#6-detailed-fix-per-module) · [7 Day-by-day plan](#7-day-by-day-plan) · [8 Runtime verification](#8-runtime-verification)

> **Update 2026-12-02 (first fix pass):** Day 1 and the classical ML part are done and verified. Plain `docker compose up --build` works, 100 tests pass, and the 2 kHz SVM-RBF reaches test recall 0.817 ± 0.019 on the official protocol. Sections 1–5 record the state **at audit time**; each module in §6 carries its current status, and §8 has the evidence. One audit-time claim was wrong and is corrected in §5.1.

---

## 1. Verdict

The **software platform is strong**: the gateway, audio engine, LangGraph orchestrator, RAG engine, Redis cache, MLflow, Prometheus and Grafana are well engineered, hardened, and tested.

The **ML deliverables, which carry most of the grade, are not finished, not provable from the repo, and the current numbers are partly invalid**:
- No notebook has been executed.
- The current models were trained on 44.1 kHz features although every recording is natively 2 or 4 kHz, and the brief mandates 2 kHz. (Retraining showed this hurts robustness across sources, not average recall; see §5.1.)
- Two of them (SVM, ResNet18) were trained on data that **contains their own test files**, a confirmed leakage (§3).
- The best valid candidate catches only **37%** of pathological hearts, yet the brief's metric is pathological recall.
- The stack is configured to serve a model file that **does not exist**, so `docker compose up --build` and CI are broken.

All of this is fixable in 8 days. The dataset is complete, available, and has a clean 3-fold protocol.

---

## 2. Scorecard against the required deliverables

| # | Deliverable (Context.MD §6) | Status | Gap |
|---|---|---|---|
| 1 | EDA / data-wrangling notebook | 🟢 `notebooks/01_eda_data_wrangling.ipynb`, executed (2026-12-02). Was: 🔴 Not evidenced | `01_dataset_validation.ipynb`: **0 of 21 cells executed**. No plots or statistics committed. |
| 2 | Audio engine: 5+ algorithms, MLflow, ONNX | 🟡 In progress (2026-12-02): DT, SVM, CNN done on the valid protocol; ResNet18 and Transformer-CNN training. Was: 🟠 Partial, invalid | DT, SVM, CNN and ResNet exist, but each on a different input and sample count. 2 of 4 leak test data. The Transformer-CNN export fails. No MLflow runs. The served ONNX is missing. `benchmark.py` trains on **synthetic** heartbeats. |
| 3 | LLM fine-tuning: dataset, QLoRA, MLflow, GGUF | 🟡 Dataset (450 cases) and Kaggle notebook done; T4 run pending. Was: 🟠 Script only | `train_qlora.py` is good. The dataset has **3 rows**. Never run. No GGUF export. |
| 4 | Pytest suite | 🟢 Good: 139 tests now | 69 tests in 11 files. |
| 5 | GitHub Actions + coverage | 🟢 Green on GitHub. Was: 🔴 Broken | 3 failing jobs (§4.1). |
| 6 | RAG: chunk/embed/index + vector DB | 🟢 3 ESC guidelines indexed, 26-case gold set, page hit@4 0.923. Was: 🟠 No content | Code works. No ESC corpus, no gold set, no evaluation numbers. |
| 7 | LangGraph agents + Pydantic | 🟢 Good | 2 safety bugs (§4.4). |
| 8 | Docker + one-command compose | 🟢 `docker compose up --build -d` all healthy. Was: 🔴 Broken by default | Works only with `-f docker-compose.variant.yml`. |
| 9 | FastAPI `/analyze_pcg` | 🟢 Good | Minor hardening needed (§4.5). |
| 10 | Technical report (benchmark, MLflow, coverage, RAG eval, architecture, VRAM) | 🔴 Missing | Architecture is documented. None of the numbers or screenshots exist. |

| Constraint (Context.MD §7) | Status |
|---|---|
| Select on pathological **recall** | 🔴 Recall 0.37, threshold untuned. Docs call the metric "unconfirmed"; the brief settles it. |
| Resample to **2000 Hz** | 🔴 The contract uses 44,100 Hz. The brief settles it. |
| Quantized local LLM, no data leakage | 🟠 Ollama is wired but has no model, so explanations go to Groq (cloud) or are unavailable. |
| `docker compose up --build` works | 🔴 Broken. |

---

## 3. Dataset facts (verified)

Source: `https://drive.google.com/drive/folders/1v6KxZqbZ5ti4km48jlRPy49zBkGc9JWY` (public). Local copy: `data/dset/` (gitignored).

| Fact | Value | Consequence |
|---|---|---|
| Layout | `train_kfold{1,2,3}/` and `test_kfold{1,2,3}/`, each with `normal/` and `abnormal/`. Every recording has a `.wav`, a `.data` (NumPy MFCC) and a `.png` (mel image). | Labels come from the folder name. |
| Size | **3,783 recordings: 2,925 normal, 858 abnormal (22.7% abnormal)**; the three test folds hold 3,779 (4 normal recordings only appear in training folds) | Imbalanced, so recall needs class weights plus a tuned threshold. |
| Per fold | train ≈ 2,405 (1,833 N + 572 A), test ≈ 1,260 (974 N + 286 A) | Enough data for every model, including the CNNs. |
| Protocol | `train_kfoldK ∩ test_kfoldK = ∅`. `train_kfoldK ≈ test_kfoldJ ∪ test_kfoldL` (~1,200 files shared with each). The three test folds partition the data. | **Standard 3-fold CV.** Correct use: train on `train_kfoldK`, test on `test_kfoldK`, report mean ± std over K = 1..3. |
| ⚠️ Leakage confirmed | The union of `train_kfold1..3` contains **~96% of every test file**. | Any model trained on the union and scored on test folds (the current SVM "notebook08" and ResNet18 "train 1+2+3 / test 1+2+3") reports **training-set scores**. Discard those numbers. |
| Sources | PhysioNet/CinC 2016 sets a–f: **3,236** (e = 2,139, b = 489, a = 409, f = 113, d = 55, c = 31). PASCAL: **541**. | Exactly the two datasets the brief names. Set **e** is 57% of the data and mostly normal, so report recall per source to rule out a "which device" shortcut. |
| Native sample rate | PhysioNet: **2,000 Hz**. PASCAL: **4,000 Hz** (461) and **44,100 Hz** (83, dataset A). The EDA notebook measures ~0.1% median energy above 1 kHz. | Resampling to 2 kHz (Nyquist 1 kHz) loses almost nothing; up-sampling to 44.1 kHz only adds empty spectrum (§5.1). |
| Patient overlap inside official folds | 60–70 PASCAL patients (same ID, different chest site `_A/_B/_D…`) appear in both train and test of the same fold. 30 patient groups have recordings under both labels (EDA notebook §4). | Built-in mild leakage. Keep the official folds (they are the course protocol), but use **GroupKFold by patient** inside the training fold, and mention it in the report's limitations. |
| `kfold{1,2,3}_report.txt` | pycm confusion matrices: 40 samples, accuracy 0.55, TPR 0.75 | A reference baseline. Show it in the report as "what we beat". |
| Root `normal/`, `abnormal/` | 2,750 + 858 WAVs with `.npy` features: a deduplicated copy of the same recordings | Don't mix them with the fold folders. |

---

## 4. Engineering problems

### 4.1 Blocking: the stack and CI cannot pass

| Bug | Where | Effect |
|---|---|---|
| `models/cardio_model_26.onnx` and `.json` don't exist | `docker-compose.yml:146`, `audio-engine/Dockerfile:42` | audio-engine `/health` returns 503, so the gateway never starts |
| `ml-contract` opens that file | `.github/workflows/mlops-ci-cd.yml:92` | `FileNotFoundError` |
| The smoke test waits on `localhost:8000`, but the gateway publishes `127.0.0.1:8005:8000` | compose vs workflow | 600 s timeout |
| The smoke test runs plain `docker compose up`, without the variant file | workflow `compose-smoke` | No model loaded |
| Not installable on Python 3.13 | `mlflow-skinny==2.11.3` forces protobuf < 5, which forces an old `grpcio-tools` with no 3.13 wheel | `pip install -r requirements-dev.txt` fails |

### 4.2 Image models are shipped but never served
`docker-compose.variant.yml` copies the CNN and ResNet ONNX files to `/app/models/image_variants/`, but `inference.py` never reads them, and `prepare_signal()` no longer builds a mel image.

### 4.3 The legacy trainer is misleading
`src/benchmark.py` + `src/dataset.py` + `src/train.py` still run the "5-algorithm benchmark" on **synthetic** Gaussian beats.

### 4.4 Agent safety bugs
1. An explanation the Auditor rejected is still delivered to the user.
2. The UI doesn't show `audit_status`.
3. RAG queries are almost constant (`detected_features` is now always `[]`).
4. The guardrail phrase `"you have "` blocks harmless sentences.

### 4.5 Gateway hardening
- The whole upload is read before the size check.
- `storage_path` is leaked to clients.
- The legacy endpoint skips the RIFF/WAVE check.
- There is no authentication; acceptable for a course demo, but document it.

### 4.6 Hygiene
- ~25 MB of `.pt`/`.onnx` committed.
- `models_variants/Descion_tree` typo.
- Duplicate `notebooks/kaggle/`.
- `.coverage` and `__pycache__/` committed.

---

## 5. ML problems and why they happen

### 5.1 The 44.1 kHz contract: a hypothesis that the experiment **rejected**
> **Correction (2026-12-02, after retraining).** This section originally claimed the 44.1 kHz contract was the most likely cause of the 0.37 recall. The control experiment in §8 shows that claim was **wrong**. With the correct protocol and a tuned threshold, the 44.1 kHz features reach about the same mean recall as 2 kHz (SVM 0.800 vs 0.817). The 0.37 came from the **fixed 0.5 threshold** (§5.2) and the invalid protocol (§3), not from the sample rate.

What the experiment did confirm is a **robustness** difference across recording sources:

| SVM recall on PhysioNet set b (104 abnormal recordings) | Worst-source recall |
|---|---|
| 44.1 kHz: **0.44** | 0.44 |
| 2 kHz: **0.73** | 0.66 (PASCAL) |

The likely reason is the one originally given. At 44.1 kHz, ~95 of the 128 mel bands lie above the recordings' 1–2 kHz content, so the features are partly shaped by each device's bandwidth. 2 kHz is deployed because the brief mandates it **and** because it is more uniform across sources, not because it raises the average.

### 5.2 Recall is not optimised (this was the real cause of the 0.37)
| Model | Recall (pathological) | Threshold | Validity |
|---|---|---|---|
| Legacy SVM, 29 features, 2 kHz | **0.80** | 0.29, tuned on out-of-fold predictions | Valid, but provenance lost |
| Notebook 08 SVM, 26 features, 44.1 kHz | 0.37 | 0.50 fixed | **Leaked** (§3) |
| Decision Tree, 26 features | 0.52 | 0.50 | Training-set metric |

The legacy model shows that roughly 0.80 recall is reachable on this data.

### 5.3 The five models are not a benchmark
| Model | Input | Train size | Problem |
|---|---|---|---|
| Decision Tree | 26 MFCC stats | 1,417 | Metrics measured on training data; `class_weight=None` |
| SVM-RBF | 26 MFCC stats | 1,213 | Leaked; threshold untuned |
| Custom CNN | `.png`, generation settings unknown | 858 | Serving can't reproduce the input; 8 epochs; no class weights |
| ResNet18 | MFCC matrix resized to 64×64 | 2,845 | **From scratch, so not transfer learning**; leaked; "best_fold" chosen on test |
| Transformer-CNN | 128×128 (inferred from `pos_embed` = 8×8 + 1) | ? | Export fed 64×64, so the forward pass fails; source not in repo |

---

## 6. Detailed fix per module

Each fix lists **file → change → how to verify**. Code is a reference implementation to adapt, not pseudo-code.

### M1. `services/audio-engine/src/preprocessor.py`: a single 2 kHz feature contract
> **Status:** ✅ **Done (2026-12-02)**, with these differences from the sketch below: the contract is named `mfcc_mean_std_26_2k_v2`; MFCCs use `librosa.feature.mfcc(y=…, n_mels=64, fmin=20, fmax=1000)` (log-power with `ref=1.0`, not `ref=np.max`); `PREPROCESSING_CONTRACT` is exported for metadata. `mel_windows()` for the CNNs is built too (contract `mel_64x126_2k_v2`: 2 s log-mel windows, 50% overlap).


**Change:** replace the 44.1 kHz constants. Use one contract for training **and** serving, and bump the version so old artifacts are rejected.

```python
FEATURE_CONTRACT_VERSION = "pcg_2k_v2"
TARGET_SR   = 2_000
BANDPASS_HZ = (25.0, 400.0)      # standard PCG band (S1/S2 + most murmurs)
N_FFT, HOP_LENGTH = 256, 32      # 128 ms window, 16 ms hop at 2 kHz
N_MELS, FMIN, FMAX = 64, 20.0, 1_000.0
N_MFCC = 13
WINDOW_S, STRIDE_S = 2.0, 1.0    # CNN windows (brief: 2 s or 5 s)

def bandpass(x: np.ndarray, sr: int = TARGET_SR) -> np.ndarray:
    from scipy.signal import butter, sosfiltfilt
    sos = butter(4, BANDPASS_HZ, btype="band", fs=sr, output="sos")
    return sosfiltfilt(sos, x).astype(np.float32)

def load_pcg(payload: bytes) -> np.ndarray:
    x, sr = load_wav_bytes(payload)                      # mono float32
    x = librosa.resample(x, orig_sr=sr, target_sr=TARGET_SR) if sr != TARGET_SR else x
    x = bandpass(x)
    peak = np.max(np.abs(x)); return x / peak if peak > 0 else x

def log_mel(x):   # (64, frames)
    m = librosa.feature.melspectrogram(y=x, sr=TARGET_SR, n_fft=N_FFT, hop_length=HOP_LENGTH,
                                       n_mels=N_MELS, fmin=FMIN, fmax=FMAX, power=2.0)
    return librosa.power_to_db(m, ref=np.max).astype(np.float32)

def mfcc_vector(x):  # (26,) = 13 means + 13 population stds, recording level
    m = librosa.feature.mfcc(S=log_mel(x), n_mfcc=N_MFCC)
    return np.concatenate([m.mean(1), m.std(1)]).astype(np.float32)

def mel_windows(x):  # (n_windows, 1, 64, 126): 2 s windows, 1 s stride, zero-pad short recordings
    w, s = int(WINDOW_S*TARGET_SR), int(STRIDE_S*TARGET_SR)
    if len(x) < w: x = np.pad(x, (0, w-len(x)))
    starts = range(0, len(x)-w+1, s)
    imgs = [log_mel(x[i:i+w]) for i in starts]
    imgs = [(im - im.mean()) / (im.std() + 1e-6) for im in imgs]   # per-window standardisation
    return np.stack(imgs)[:, None].astype(np.float32)
```
**Why the MFCC comes from the same log-mel:** the vector features and the CNN images then share one filterbank, so there's nothing to drift.
**Verify:** `tests/test_audio.py` asserts the shapes `(26,)` and `(n, 1, 64, 126)`, that a 4 kHz and a 2 kHz WAV of the same tone give near-identical vectors, and that `FEATURE_CONTRACT_VERSION` is written into the model metadata.

### M2. New `services/audio-engine/src/build_features.py`: one feature cache from the WAVs
> **Status:** ✅ **Done differently:** no separate `build_features.py`. `tools/fetch_dataset.py` downloads the WAVs and writes `folds.csv` (with `source` and `patient_group`); `train_benchmark.build_features()` caches the vectors in `data/dset/features_<contract>.npz`. EDA notebook outputs are **not done yet**.

**Change:** walk `data/dset/{train,test}_kfold{1,2,3}/{normal,abnormal}/*.wav` and compute features **with M1** (ignore the `.data`/`.png` sidecars, whose settings are undocumented). Write `features.parquet` with one row per file: `fold, split, path, label, source (a–f/pascal), patient_group, sha1, n_samples, vec26[26]`. Write `mel/<sha1>.npy` holding the window stack.
- `patient_group` is the PASCAL `\d+_\d+` prefix, otherwise the file stem.
- `source` is the first letter for PhysioNet, or `pascal`.

**Verify:** a script prints 3,779 unique sha1s, train ∩ test = ∅ per fold, and class counts that match §3. Notebook 01 reads this parquet for the EDA figures.

### M3. New `services/audio-engine/src/train_benchmark.py`: the valid protocol (replaces `benchmark.py`/`dataset.py`/`train.py`)
> **Status:** ✅ **Done** for DT and SVM (`src/train_benchmark.py`, plus `--contract v1` control). Deep models: `src/train_deep.py` on the same folds; CNN done, ResNet18 and Transformer-CNN training (see §8.5).

```python
for k in (1, 2, 3):
    tr = df[(df.fold == k) & (df.split == "train")]; te = df[(df.fold == k) & (df.split == "test")]
    for name, make_model, space in CANDIDATES:            # DT, SVM, CNN, ResNet18-TL, TransformerCNN
        # 1) hyper-parameter search + OOF probabilities INSIDE the training fold only
        inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
        best_params = search(make_model, space, tr, inner, scoring=recall_at_spec)   # sklearn: GridSearchCV
        oof = cross_val_proba(make_model(**best_params), tr, inner)                 # out-of-fold P(abnormal)
        thr = pick_threshold(tr.label, oof, min_recall=0.80)                       # M4
        # 2) refit on the whole training fold, score the untouched test fold ONCE
        model = make_model(**best_params).fit(tr)
        p = model.predict_proba(te)
        metrics = report(te.label, p, thr, by=te.source)   # recall, spec, precision, F1, AUC, per-source recall
        log_to_mlflow(name, k, best_params, thr, metrics, confusion_png, roc_png, loss_curve)
```
- DT: `class_weight="balanced"`, `max_depth ∈ {3,5,8,None}`, `min_samples_leaf ∈ {1,5,20}`.
- SVM: `StandardScaler → SVC(rbf, class_weight="balanced", probability=True)`, `C ∈ {0.3,1,3,10}`, `gamma ∈ {"scale",0.01,0.03,0.1}`.
- Deep models: the inner split is a single grouped 80/20 holdout (not 5×) to save GPU time. Early stopping uses the holdout's pathological recall at spec ≥ 0.6; the threshold comes from the holdout.

**Verify:** a unit test feeds a toy dataframe and asserts that no test-fold row ever reaches `fit`/`search` (spy on the indices).

### M4. Threshold rule (put in `src/selection.py`, shared by training and the tests)
> **Status:** ✅ **Done** in `src/selection.py`. The implementation takes the k-th largest positive OOF score (k = ⌈0.8·n_pos⌉), which is equivalent to the `roc_curve` sketch below, and it keeps exact 0/1 thresholds.

```python
def pick_threshold(y, p, min_recall=0.80):
    """Highest threshold whose OOF recall ≥ min_recall (= best specificity at that recall)."""
    from sklearn.metrics import roc_curve
    fpr, tpr, thr = roc_curve(y, p)
    ok = np.where(tpr >= min_recall)[0]
    return float(thr[ok[0]]) if len(ok) else 0.5
```
**Selection rule for the final model** (state it in the report): the highest **mean test recall over 3 folds** at its own OOF threshold, with ties (±0.02) broken by mean specificity. That is the brief's metric, with a guard against "predict everything abnormal".

### M5. `services/audio-engine/src/dl_models.py`: all three architectures in the repo, fixed
> **Status:** ✅ **Done:** `dl_models.py` rewritten (CustomCNN, ResNet18 ImageNet transfer with a 1-channel stem, TransformerCNN with `MAX_TOKENS` 256), ONNX opset 17 with parity < 1e-3, 10 tests in `test_dl_models.py`. ResNet18 fine-tunes layer3, layer4 and fc only (full fine-tuning was ~8 min per epoch on CPU).

- **CustomCNN:** keep the notebook architecture (3 conv blocks + BN + AdaptiveAvgPool + dropout 0.3). It accepts `(1, 64, 126)` unchanged thanks to the adaptive pool.
- **ResNet18, real transfer learning:**
  ```python
  m = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
  w = m.conv1.weight.mean(dim=1, keepdim=True)            # RGB → 1 channel
  m.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False); m.conv1.weight.data = w
  m.fc = nn.Linear(512, 2)
  # 2 epochs head-only (freeze backbone), then unfreeze all with lr 1e-4
  ```
- **TransformerCNN:** the export fails because `pos_embed` has 65 positions (8×8 + cls), which was sized for 128×128 inputs. Make the patch grid dynamic so any window size works and ONNX traces cleanly:
  ```python
  self.pos_embed = nn.Parameter(torch.zeros(1, 1 + MAX_TOKENS, 128))   # MAX_TOKENS = 256
  tokens = self.patch_embed(self.cnn(x)).flatten(2).transpose(1, 2)      # (B, T, 128)
  tokens = torch.cat([self.cls_token.expand(len(x), -1, -1), tokens], 1) + self.pos_embed[:, : tokens.shape[1] + 1]
  ```
- **Training, all three:** `CrossEntropyLoss(weight=tensor([1.0, n_normal/n_abnormal]))`, AdamW, 40 epochs maximum, early stopping (patience 6), and train/val loss logged to MLflow every epoch (the brief asks for loss curves). Batches are windows; **validation and test are scored per recording** as the mean of window probabilities.
- **Export:** `torch.onnx.export(model, torch.zeros(1,1,64,126), path, opset_version=17, input_names=["mel_window"], output_names=["logits"], dynamic_axes={"mel_window":{0:"n"}, "logits":{0:"n"}})`, followed by a parity check against PyTorch on 64 real windows (max abs error < 1e-4).

**Verify:** tests build each model, run a forward pass on `(3,1,64,126)`, export it to a temp dir, and check ONNX Runtime parity.

### M6. `services/audio-engine/src/inference.py`: serve whichever model wins
> **Status:** 🟡 **Partly done:** the contract-version refusal already existed and is now tested (including refusing sidecar-trained models). `mel_windows` serving (`input_type: mel_windows`) and the explanation descriptors (heart rate, high-band energy ratio, duration, signal quality as `detected_features`) are done, plus a start-up warm-up. `image_variants/` is still copied by the overlay but not served.

- Add `input_type: "mel_windows"` next to `"mfcc_vector"`. For it, run `mel_windows(x)` through the session and return `p = softmax(logits)[:,1].mean()` (recording level, exactly as in training), then apply `meta["threshold"]`.
- Load `image_variants/*/cardio_model.onnx` the same way as `variants/`, or delete that copy step from `docker-compose.variant.yml`.
- **Refuse to start** if `meta["feature_contract_version"] != FEATURE_CONTRACT_VERSION` (prevents 44.1 kHz models from loading after M1).
- Return `detected_features` again from cheap, explanation-only descriptors: `heart_rate_bpm` (autocorrelation of the envelope), `systolic_diastolic_energy_ratio`, `duration_s`. These feed the agent prompt and RAG query (M10), **not** the model.

**Verify:** `tests/test_ml_contract.py` loads `models/cardio_model.onnx` and checks the input name and shape against the metadata, the sha256, the contract version, and that a known abnormal fixture WAV scores above its threshold.

### M7. Deployed artifact layout (fixes §4.1)
> **Status:** ✅ **Done with one deliberate change:** the filenames stay `models/cardio_model_26.{onnx,json}`, since renaming would have touched compose, the Dockerfile, CI and about 15 tests for no functional gain; the contract version lives in the metadata. Both models are in `models/variants/`. The legacy 29-feature model stays at `models/cardio_model.*`. The stopgap step became unnecessary once the retrained model was ready.

```
models/
  cardio_model.onnx      # the selected model (any input_type)
  cardio_model.json      # contract_version, input_type, threshold, class_names, metrics (mean±std), onnx_sha256, mlflow_run_id
  legacy/cardio_model_29.{onnx,json}   # moved, not served
```
- In `docker-compose.yml`, `audio-engine/Dockerfile`, CI and the tests, use the paths `/app/models/cardio_model.onnx` and `.json`. Drop the `_26` suffix: the contract version lives in the metadata, not the filename.
- **Day 1 stopgap:** copy `models_variants/cardioagent_notebook08_output/cardio_model_26.{onnx,json}` there (renamed to `cardio_model.*`) so the stack boots. It's a **placeholder**: its reported metrics are leaked (§3), so mark it `"lifecycle": "placeholder"` and don't quote its numbers. It will be replaced on Day 5.

### M8. MLflow: make the experiments provable
> **Status:** 🟡 **Partly done:** 13 runs (per model × fold × contract, plus the selection run with the ONNX artifact) are in `mlruns/` (local file store, experiment `audio-benchmark`). PNG plots, Colab-side tracking and registry aliases are **not done**.

- **Colab:** set `mlflow.set_tracking_uri("file:/content/drive/MyDrive/cardio/mlruns")` so runs survive the session.
- **Experiments:** `audio-benchmark` (one run per model × fold, nested under a parent run per model), `audio-selection` (the winner, refit and export), `llm-qlora`, `cardio-rag`.
- **Log per run:**
  - params, including `feature_contract_version` and the git SHA
  - `recall_pathological`, `specificity`, `precision`, `f1`, `roc_auc`, `threshold`, per-source recall
  - artifacts: confusion matrix PNG, ROC PNG, loss curve, and the ONNX for the winner
- **Locally:** copy `mlruns/` from Drive and run `mlflow server --backend-store-uri ./mlruns`, or replay the runs into the compose MLflow server with `mlflow-export-import`. Take screenshots of the runs list, the comparison chart and the model registry for the report.
- Register the winner as `cardio-pcg-classifier` with alias `champion`. `cardio_model.json` stores `mlflow_run_id`.

### M9. LLM fine-tuning (`services/llm-finetuning/`)
> **Status:** 🟡 **Dataset, notebook, Modelfile and evaluator done;** the T4 run is the user's step (Kaggle). See `services/llm-finetuning/README.md`.

1. **Dataset (`build_dataset.py`, new):** generate **300–500** examples from templates over what the system really produces: class × probability band (4) × detected descriptors × 0–2 retrieved ESC passages. Each target answer must pass the **Auditor's own checks** (`_audit_explanation`), which gives free label validation. Hand-review 50. Split 85/15 into `train.jsonl` and `val.jsonl`. No patient data.
2. **Train (Colab T4, ~30 min):**
   ```bash
   python train_qlora.py --base-model Qwen/Qwen2.5-1.5B-Instruct --train-file train.jsonl --validation-file val.jsonl \
     --output-dir out --lora-r 16 --lora-alpha 32 --target-modules q_proj,k_proj,v_proj,o_proj \
     --num-train-epochs 3 --learning-rate 2e-4 --per-device-train-batch-size 4 \
     --mlflow-tracking-uri file:/content/drive/MyDrive/cardio/mlruns --mlflow-experiment llm-qlora
   ```
   Check the real flag names in `train_qlora.py --help`. 7B doesn't fit comfortably on a free T4; use 1.5B or 3B and justify it in the report (VRAM table).
3. **Merge → GGUF → Ollama:**
   ```bash
   python -c "from peft import AutoPeftModelForCausalLM as M; m=M.from_pretrained('out/adapter'); m.merge_and_unload().save_pretrained('merged')"
   python llama.cpp/convert_hf_to_gguf.py merged --outfile cardio-f16.gguf
   llama.cpp/build/bin/llama-quantize cardio-f16.gguf models/llm/cardio-q4.gguf Q4_K_M
   ```
   Then edit `models/llm/Modelfile` to `FROM /models/cardio-q4.gguf`, run `ollama create cardio-q4`, and set `LLM_PROVIDER=ollama OLLAMA_MODEL=cardio-q4`. This **satisfies the "sovereign INT4" constraint**.
4. **Evaluate:** the Auditor pass rate on 50 held-out cases, base vs fine-tuned. This is a cheap, meaningful number for the report.

### M10. RAG (`services/rag-engine/`, orchestrator query)
> **Status:** ✅ **Done:** manifest-driven ingestion with sha256 checks, a page-level boilerplate filter, a guideline-vocabulary query built from the descriptors, and a 26-case page-labelled gold set (§8.5).

- **Corpus:** 2–3 freely downloadable ESC PDFs, for example the *2021 ESC/EACTS Guidelines for valvular heart disease*. Ingest them with `POST /documents`, passing `title`, `source_url` and `version`.
- **Query fix (`graph.py::_retrieve_guidelines`):** build the query from the analyst report and the M6 descriptors, for example `"pathological heart sound, high probability, systolic murmur energy elevated, heart rate 96 bpm: indications for echocardiography in suspected valvular disease"`.
- **Gold set:** 25 JSONL rows `{query, relevant_sources}`. Run `python -m src.evaluate --gold gold.jsonl --k 4` and report recall@4 and MRR. Track it in the `cardio-rag` experiment.

### M11. Orchestrator safety (`services/agent-orchestrator/src/graph.py`)
> **Status:** ✅ **Done** as specified, with tests.

```python
SAFE_TEMPLATE = ("The automated model classified this recording as {cls} "
                 "(pathological probability {p:.0%}). This is not a diagnosis. "
                 "Please have a qualified clinician review the recording.")
...
if audit_status == "rejected":
    explanation = SAFE_TEMPLATE.format(cls=findings["predicted_class"], p=findings["pathological_probability"])
```
```python
_UNSAFE_PATTERNS = [re.compile(p) for p in (
    r"\byou (?:have|suffer from) (?:a |an )?(?:disease|condition|murmur|stenosis|regurgitation|heart failure)",
    r"\b(?:the )?diagnosis is\b", r"\bi diagnose\b", r"\bprescri(?:be|ption)\b", r"\b(?:take|start|stop) (?:your )?medication\b")]
```
**Verify:** add a test where the mocked LLM always produces an unsafe draft. The response must equal the template and carry `audit_status == "rejected"`.

### M12. Gateway and UI (`services/api-gateway/`)
> **Status:** ✅ **Done** as specified (the capped read stops at limit + 1 byte), with tests for the limit, the boundary, the legacy RIFF check and no path leak.

- Chunked, capped read:
  ```python
  chunks, size = [], 0
  while chunk := await file.read(1 << 20):
      size += len(chunk)
      if size > MAX_FILE_SIZE_BYTES: raise HTTPException(413, ...)
      chunks.append(chunk)
  contents = b"".join(chunks)
  ```
- Remove `storage_path` from both response `details` blocks.
- Use `validate_wav_payload` in `/api/gateway/audio` as well.
- In `upload.js`, render an "Approved by Auditor" or "Rejected, safe summary shown" badge from `details.audit_status`.

### M13. Compose and CI (`docker-compose.yml`, `.github/workflows/mlops-ci-cd.yml`)
> **Status:** ✅ **Done:** port 8005 everywhere; CI asserts `mfcc_mean_std_26_2k_v2` and reads `models/cardio_model_26.*`; `.python-version` added (CI already pins 3.11 via `PYTHON_VERSION`); rag-engine `start_period: 300s` added after the live run exposed the first-start timeout. The `Descion_tree` folder is now `models_variants/decision_tree_legacy`. Pushed; GitHub Actions is green (after the pip-audit upgrades in `d031055`).

- Gateway port: go back to `"8000:8000"`, or change every `localhost:8000` in the workflow and docs to `8005`. One value everywhere.
- `ml-contract` and `compose-smoke`: point them at `models/cardio_model.onnx` (M7) and assert `feature_contract_version == "pcg_2k_v2"`.
- Add `python-version-file: .python-version` (containing `3.11`) to `setup-python`, and state "Python 3.11 required" in the README Quick Start.
- `docker-compose.variant.yml`: rename `Descion_tree` to `decision_tree`, and drop the `image_variants` copies unless M6 serves them.
- **Verify:** push and confirm all 5 jobs are green. Screenshot the run for the report.

### M14. Tests to add (`tests/`)
> **Status:** 🟡 **Mostly done:** `test_protocol.py`, `test_train_benchmark.py` (end to end on synthetic WAVs), `test_fetch_dataset.py`, audio contract tests, safety and gateway tests, and the deployed-model contract test. `test_dl_models.py`, the RAG ingest/evaluation tests and the LLM dataset/conformance tests are done too: 139 tests.

| Test | Asserts |
|---|---|
| `test_protocol.py` | `train_benchmark` never passes test-fold rows to `fit` or `search` |
| `test_audio.py` (extend) | 2 kHz contract shapes; a 4 kHz and a 2 kHz copy of the same signal give close features; band-pass removes a 1.5 kHz tone |
| `test_dl_models.py` | Forward pass, ONNX export and parity for the 3 nets (skipped if torch is missing) |
| `test_orchestrator.py` (extend) | A rejected draft is replaced by the safe template |
| `test_ml_contract.py` (update) | Single `cardio_model.onnx` path; contract version; abnormal fixture above threshold |

---

## 7. Day-by-day plan

A working system exists at the end of Day 1. Every later day improves it without breaking it.

| Day | Work | Modules | Done when |
|---|---|---|---|
| **1** (Dec 2–3) | Stopgap model in `models/`; port fix; pin Python 3.11; agent safety; gateway hardening | M7 (stopgap), M11, M12, M13 | `docker compose up --build` is healthy, the `/analyze_pcg` smoke test passes, CI is green |
| **2** | New 2 kHz preprocessor and feature cache; run EDA notebook 01 **with outputs saved** | M1, M2, M14 (audio) | `features.parquet` has 3,779 rows and the EDA figures are committed |
| **3** | Protocol script + DT and SVM over 3 folds with OOF thresholds, logged to MLflow | M3, M4, M8 | Classical rows of the benchmark table (mean ± std) |
| **4** | CNN, ResNet18-TL and Transformer-CNN on Colab GPU; record peak VRAM | M5, M8 | Deep rows of the table, loss curves in MLflow |
| **5** | Select the winner (M4 rule), refit, export, deploy; serve `mel_windows` if a CNN wins | M6, M7, M14 | CI green with the real model; `/model` shows the new sha256 |
| **6** | LLM dataset, QLoRA, GGUF, Ollama | M9 | `LLM_PROVIDER=ollama` explanations pass the Auditor |
| **7** | ESC corpus, query fix, gold-set evaluation | M10 | recall@4 and MRR numbers |
| **8** (Dec 9–10) | Technical report; hygiene; tag `v1.0` | §4.6 | Report contains the table, MLflow screenshots, coverage, RAG eval, architecture, VRAM, limitations |

**If time runs short, cut in this order:** LLM dataset size → RAG gold-set size → deep-model epochs → the Transformer-CNN (document why). **Never cut:** the per-fold protocol, threshold tuning, the 2 kHz contract, or green CI.

---

## 8. Runtime verification

Run on 2026-12-02 (Python 3.11, Docker Desktop 29.0.1, Windows 11). **Day 1 and the classical part of Days 2–3 and 5 are done**: M1–M4, M7, M11–M13 and part of M14.

### 8.1 Tests and CI steps
| Check | Before | After |
|---|---|---|
| `pytest tests/` | 69 passed, **3 failed** (stale Redis/API fakes expected `GET /model`, but the gateway calls `/models/<variant>`) | **100 passed, 0 failed** (after the review pass; 85 at first) |
| `ruff check services tests tools --select E4,E7,E9,F` | clean | clean |
| CI `ml-contract` job: its minimal environment (gateway requirements + numpy, onnxruntime, pytest) recreated, tests plus the provenance snippet executed verbatim | would crash (`cardio_model_26.onnx` missing) | `provenance OK: 9b3c754f…` |
| CI `compose-smoke` assertions, replayed against the live stack | would time out (port 8000 vs 8005) | silent 44.1 kHz WAV → `analyzed`; repeat upload identical; `cache_total{outcome="hit"}` counted; Redis `PONG` |

New tests: rejected drafts are replaced by the safe template; harmless "you have…" sentences pass; upload size cap (413); legacy endpoint RIFF check; no `storage_path` leak; 2 kHz contract parameters; an independent librosa reference; 2 kHz vs 4 kHz consistency; band-pass attenuation; gain invariance; **test-fold rows never reach fitting** (spy test); overlapping fold definitions are refused; threshold rule; selection rule; the committed model matches its contract and sha256.

**Review pass (same day): bugs found and fixed in the new code**
1. `train_canonical.py` (the sidecar trainer used by notebook 08) stamped its 44.1 kHz-trained models with the new 2 kHz contract version, so the engine would have accepted them and served them mismatched features. It now stamps `mfcc_mean_std_26_v1`, and a test asserts that the engine refuses them.
2. `selection.pick_threshold` silently replaced exact 0.0/1.0 thresholds (common with pure decision-tree leaves) with 0.5. Removed. The real benchmark was unaffected: every fold threshold lies strictly between 0 and 1.
3. A training fold without enough pathological cases crashed deep in scikit-learn with an `IndexError`. It now fails early with a clear message.
4. Coverage of the new code went from `train_benchmark.py` 33% and `fetch_dataset.py` 0% to 91% and 63%, through an end-to-end trainer test on synthetic WAVs and offline fetch tests.
5. Stale docs updated: README, IMPLEMENTATION, TESTING_GUIDE, MODEL_REPLACEMENT_GUIDE, COLAB_GUIDE, notebooks/README, and `docs/{model-selection,onnx,preprocessing,dataset}.md`.

### 8.2 Plain `docker compose up --build -d` (no override file)
All services healthy: gateway, audio engine, orchestrator, RAG, MLflow, Prometheus, Grafana, Redis, Qdrant.
- `GET 127.0.0.1:8005/health` → healthy.
- `GET :8001/model` → `svm_rbf`, contract `mfcc_mean_std_26_2k_v2`, threshold 0.278, sha `9b3c754f…`.
- `/models` lists `decision_tree` and `svm_rbf`.
- Real recordings through `/analyze_pcg`: 2 abnormal → `pathological` (0.79), 2 normal → `normal` (0.18, 0.02). Warm latency 19–40 ms. `explanation_status: unavailable` (no LLM configured, as designed).
- **Fix needed and made:** on the first start, `rag-engine` downloads its embedding model, and the image's 20 s health start period marked it unhealthy, which blocked the orchestrator and gateway. Compose now overrides it with `start_period: 300s`.
- **Known follow-up:** the first `/analyze` after a container start takes ~40 s (librosa/numba JIT compilation). Add a warm-up call in the audio engine's startup.

### 8.3 Retrained benchmark: official 3-fold protocol, 3,783 recordings
Protocol: per fold, grid search + OOF threshold (recall ≥ 0.80) inside `train_kfoldK` with patient-grouped 5-fold CV, then one scoring pass on `test_kfoldK`. Reproduce with `python -m src.train_benchmark --dataset ../../data/dset` (§M3). 13 runs are logged in MLflow experiment `audio-benchmark` (`mlruns/`).

**Deployed contract, 2 kHz (`mfcc_mean_std_26_2k_v2`), test folds, mean ± std:**

| Model | Recall (pathological) | Specificity | Precision | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Decision Tree | 0.772 ± 0.039 | 0.746 ± 0.045 | 0.475 ± 0.030 | 0.587 ± 0.013 | 0.838 ± 0.008 |
| **SVM-RBF (selected)** | **0.817 ± 0.019** | **0.840 ± 0.004** | 0.600 ± 0.009 | 0.692 ± 0.011 | **0.912 ± 0.002** |

**Control, old 44.1 kHz contract, identical folds and protocol:**

| Model | Recall | Specificity | Precision | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Decision Tree | 0.817 ± 0.023 | 0.735 ± 0.038 | 0.478 ± 0.031 | 0.602 ± 0.022 | 0.852 ± 0.020 |
| SVM-RBF | 0.800 ± 0.044 | 0.869 ± 0.009 | 0.642 ± 0.013 | 0.712 ± 0.022 | 0.922 ± 0.012 |

**SVM test recall per source (3 folds pooled):**

| Source | a | b | c | d | e | f | PASCAL |
|---|---|---|---|---|---|---|---|
| 2 kHz | 0.86 | **0.73** | 0.71 | 0.71 | 0.96 | 1.00 | 0.66 |
| 44.1 kHz | 0.90 | **0.44** | 0.71 | 1.00 | 0.90 | 0.97 | 0.69 |

**What this means:**
1. The current candidate's 0.37 recall was caused by the untuned threshold and the invalid protocol, **not by the sample rate** (§5.1, corrected).
2. With the valid protocol, the SVM reproduces the lost legacy model's performance (0.80 / 0.84 / 0.913), now with full provenance.
3. 2 kHz is more uniform across recording sources. Sets **e** and **f** at 0.96–1.00 recall under both contracts may indicate a device shortcut. Report it as a limitation and test it in the deep-model phase (for example, leave-one-source-out).
4. The deployed model was refit on all recordings, so live predictions on dataset files are not evidence of accuracy. The table above is.

### 8.4 Phase 1 leftovers
All closed: the M6 descriptors feed `detected_features` and the RAG query, and the audio engine warms up at start-up.

### 8.5 Phase 2 (2026-12-02)
| Step | State | Evidence |
|---|---|---|
| Deep audio models (CPU) | CNN 3/3 folds: test recall 0.853 / 0.790 / 0.731, AUC ≈ 0.90. ResNet18 and Transformer-CNN running | `models/deep_runs/*.json`, MLflow `audio-benchmark` (per-epoch loss curves) |
| 5-model selection | after training: `python tools/merge_benchmark.py` | `models/benchmark_report.json` → `tables_markdown.benchmark_5` |
| RAG corpus + evaluation | 3 ESC PDFs (2021 VHD, 2021 HF, 2023 endocarditis), 1,498 chunks after the boilerplate filter. Page hit@4 0.615 → 0.923, page MRR 0.474 → 0.718 | `models/rag_eval.json`, MLflow `cardio-rag-evaluation`, `services/rag-engine/eval/` |
| LLM dataset | 340 / 60 / 50 cases, production prompt, real passages, every target Auditor-approved | `services/llm-finetuning/dataset/manifest.json` |
| QLoRA Qwen2.5-7B on a Kaggle T4 → GGUF Q4_K_M | notebook ready; run pending | `notebooks/13_qlora_qwen7b_kaggle.ipynb` |
| Ollama serving + LLM evaluation | `models/llm/Modelfile`, `evaluate_llm.py`; waiting for the GGUF | `models/llm_eval.json` (after the run) |
| Technical report | in progress | `docs/REPORT.md` |
