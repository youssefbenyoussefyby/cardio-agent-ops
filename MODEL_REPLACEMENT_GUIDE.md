# Model lifecycle and deployment

## Current status: DEPLOYED

`models/cardio_model_26.{onnx,json}` holds the selected 2 kHz SVM-RBF (contract `mfcc_mean_std_26_2k_v2`), produced by `services/audio-engine/src/train_benchmark.py`; `models/variants/` holds both benchmarked models. To replace it, retrain with that script (it writes ONNX + metadata + SHA-256 together) and commit both files. The audio engine refuses a model whose contract version, input shape or SHA-256 does not match. Never copy or rename the historical 29-feature model into this slot.

See [the canonical MFCC contract](docs/feature-contract-26.md) for preprocessing, training gates, and the remaining work.

## Artifacts

- `models/cardio_model_26.onnx` — reserved for the selected and refitted production pipeline, exactly `[None, 26]` float32 input named `mfcc_vector`.
- `models/cardio_model_26.json` — matching contract, feature names, preprocessing configuration, versions, training provenance, and ONNX SHA-256.
- `models/cardio_model.onnx` plus `models/cardio_model.json` — preserved historical artifact, 29-feature contract, unrecoverable training provenance, explicitly not canonical and not a fallback.
- Candidate training outputs — named `cardio_model_26_candidate.*`; candidate outputs must not be copied into the production slot before gates pass.

## Reproducible candidate training

From the repository root, once the confirmed dataset is available:

```powershell
python services/audio-engine/src/train_canonical.py `
  --dataset-root "C:\path\to\dset\train" `
  --train-folder train_kfold1 `
  --output-dir models/candidates/svm_rbf_26
```

Only `train_kfold1`, `train_kfold2`, or `train_kfold3` is accepted. The script uses exact `.wav`/`.data` base-name matches in `normal/` and `abnormal/`, loads `.data` with NumPy and `allow_pickle=False`, fits a `StandardScaler + RBF SVC`, and writes candidate ONNX, JSON metadata, and a file-hash manifest. It does not open any test fold, tune parameters, validate a model, or select a winner. Its ONNX parity check is a conversion check on training rows only.

## Production promotion requirements

Promotion is blocked until the project specification confirms the official fold protocol, train-only validation/OOF method, and model-selection metric. Once those gates are satisfied, selection and refitting must be recorded in a reproducibility manifest. Then export the complete fitted scaler/classifier pipeline as `cardio_model_26.onnx`, verify `[None, 26]` input and sklearn/ONNX parity, and create matching metadata with a calculated SHA-256. Do not use test-fold data for tuning or model/threshold selection.

The CI model-contract job checks the versioned artifact and metadata. The deployment workflow deliberately does not accept the legacy 29-feature artifact as a replacement.
