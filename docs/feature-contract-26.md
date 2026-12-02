# Canonical MFCC contract

## Current status: DEPLOYED (`mfcc_mean_std_26_2k_v2`)

One feature contract is shared by training (`services/audio-engine/src/train_benchmark.py`) and serving (`services/audio-engine/src/inference.py`), both through `preprocessor.prepare_signal`. The deployed model `models/cardio_model_26.onnx` is an RBF-SVM selected on the official 3-fold protocol. See `models/benchmark_report.json` and [AUDIT_AND_PLAN.md §8](../AUDIT_AND_PLAN.md#8-runtime-verification).

The open questions recorded in the previous version of this page are settled by the project brief ([Context.MD](../Context.MD)):

| Question | Decision | Source |
|---|---|---|
| Sample rate | **2000 Hz** | Context.MD §5 milestone 1 |
| Selection metric | **Pathological recall** (near-ties → specificity) | Context.MD §5 milestone 2, §7 |
| Fold protocol | Train on `train_kfoldK`, score once on `test_kfoldK`, mean ± std over K = 1..3. **Never** score on test folds after training on the union of training folds (it contains ~96% of every test fold). | Verified from the dataset's fold membership; see `data/folds.csv` |
| Threshold | Best specificity at out-of-fold recall ≥ 0.80, computed inside the training fold | `src/selection.py` |

## Vector (26 float32 values)

Coefficient means 1–13 followed by population standard deviations 1–13 (`ddof=0`) of a `(13, frames)` MFCC matrix over the complete recording. Names: `mfcc_1_mean … mfcc_13_mean, mfcc_1_std … mfcc_13_std`. No ZCR, RMS or other handcrafted value enters the vector.

## Audio preprocessing

| Step | Setting |
|---|---|
| Decode | SoundFile float32; integer PCM scaled by the decoder; channel mean → mono |
| Resample | **2000 Hz** (recordings are natively 2 kHz PhysioNet / 4 kHz PASCAL) |
| Band-pass | 4th-order Butterworth **25–400 Hz**, zero-phase (`sosfiltfilt`) |
| Normalise | Peak to [-1, 1] |
| MFCC | 13 coefficients; mel bank 64 bands, **20–1000 Hz**; `n_fft=256` (128 ms), `hop=32` (16 ms) |
| Duration | Complete recording; no crop or padding |

The values are exported as `PREPROCESSING_CONTRACT` and written into every model's metadata and the audio engine's `/model` response.

## Enforcement

- The audio engine refuses any model whose `feature_contract_version`, `feature_names`, `n_features`, ONNX input (`mfcc_vector [None, 26]`, float32) or `onnx_sha256` does not match.
- CI (`ml-contract`) and `tests/test_ml_contract.py` assert the same for the committed `models/cardio_model_26.*`.
- `tests/test_protocol.py` asserts that test-fold recordings never reach fitting.

## History

- `mfcc_mean_std_26_v1` (44.1 kHz, mel bank to 22 kHz, no band-pass or normalisation) was derived from the `.data` sidecars. With the correct protocol it reaches a similar mean recall (SVM 0.800 vs 0.817), but recall on PhysioNet set b collapses to 0.44 (0.73 under v2). Artifacts from it (`models_variants/*`, `tools/export_*_variant.py`) are kept for provenance and rejected by the engine.
- `models/cardio_model.onnx` is the historical 29-feature model (`legacy_29`, provenance unrecoverable), kept byte-for-byte and never served. Its benchmark report is `models/benchmark_report_legacy_29.json`.

## Retraining

```bash
python tools/fetch_dataset.py --out data/dset          # WAVs + folds.csv (gitignored)
cd services/audio-engine
python -m src.train_benchmark --dataset ../../data/dset \
    --export-dir ../../models --report ../../models/benchmark_report.json
python -m src.train_benchmark --dataset ../../data/dset --contract v1   # optional control, never exported
```
