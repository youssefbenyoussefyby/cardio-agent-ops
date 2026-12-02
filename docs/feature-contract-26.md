# Canonical MFCC contract and migration status

## Current status: PARTIAL

The source code now defines one canonical feature contract for training and Audio Engine inference. The repository does **not** contain the confirmed PCG training data, the official fold protocol, an authoritative model-selection metric, or a train-only validation/OOF procedure. No real-data model was trained or selected here. The new production artifact `models/cardio_model_26.onnx` and metadata do not exist yet. The Audio Engine and Compose configuration require that artifact and do not fall back to the historical model, so a production prediction service is not ready until the gated training/export is completed.

## Canonical vector

Input is a finite MFCC matrix of shape `(13, frames)`. The model vector is `float32`, shape `(26,)`, ordered as coefficient means 1 through 13 followed by population standard deviations 1 through 13 (`ddof=0`). No ZCR, RMS, FFT statistic, padding, or extra handcrafted value enters the model vector.

## Audio preprocessing

| Setting | Contract |
|---|---|
| Sample rate | 44,100 Hz |
| MFCC count | 13 |
| FFT | 2,048 samples (Librosa default) |
| Hop | 512 samples (Librosa default) |
| Duration | Entire recording; no fixed crop or manual duration padding |
| PCM | SoundFile float32 decode; integer PCM scaled by decoder; no peak normalization |
| Channels | Convert to mono by arithmetic channel mean after PCM decode |
| MFCC | `librosa.feature.mfcc` with the values above; remaining options use Librosa defaults |
| Aggregation | coefficient-wise mean, then population standard deviation across frames |

**Sample-rate conflict to resolve:** the validated `.data` sidecars follow the 44.1-kHz Librosa path, while a supplied project-document excerpt specifies resampling to 2 kHz. The implementation follows the validated sidecar representation so training/inference stay numerically aligned. This is a reproducible sidecar-aligned candidate contract, but the assignment’s official sample-rate requirement has not been reconciled; do not call it project-final or promote a model until the authoritative rule is confirmed.

Training can consume the confirmed `.data` NumPy MFCC sidecars; it rejects anything other than a finite `(13, frames)` array and loads with `allow_pickle=False`. It never rewrites sidecars or WAV files. Inference uses the same `vectorize_mfcc_matrix` implementation after WAV decoding and MFCC extraction.

## Candidate fitting and gates

`services/audio-engine/src/train_canonical.py` accepts only one `train_kfold1..3` directory, forms exact WAV/DATA base-name matches, takes labels only from `normal/` and `abnormal/`, and fits `StandardScaler + SVC(RBF)` on those records. Its output is explicitly an unselected candidate. It does not inspect test folds, tune, choose a metric, or claim validation. The existing SVM configuration is a baseline candidate, not a verified optimum.

Keep these gates false until the project authority resolves them:

- `FOLD_PROTOCOL_CONFIRMED = False`
- `VALIDATION_IS_FROM_TRAIN_ONLY = False`
- `SELECTION_CRITERION_CONFIRMED = False`

The project notes conflict on recall versus mean ROC-AUC. Do not select or promote a final classifier until the official criterion and permitted fold/validation protocol are confirmed. Test-fold labels remain reserved for the final frozen evaluation.

## ONNX and legacy artifact

The intended new runtime contract is one `float32` input named `mfcc_vector`, shape `[None, 26]`, with the `StandardScaler` and classifier embedded in ONNX. Export code verifies ONNX Runtime/sklearn prediction and probability parity on training rows solely as a conversion check.

`models/cardio_model.onnx` remains byte-for-byte unchanged. It has a 29-feature input and embedded scaler/SVM, but its exact training script, dataset, feature extraction/order, and 29th feature semantics are not recoverable. `models/cardio_model.json` labels it `legacy_29` and `production_eligible: false`. It is not the canonical model and must not be used as a fallback.

## To finish the migration

1. Confirm the official fold mapping, training-only validation/OOF procedure, and official selection metric from the project specification.
2. Provide access to the confirmed training sidecars; none are present in this checkout.
3. Run permitted validation and compare identical candidate configurations without opening test folds.
4. Select and refit only after the gates are satisfied; export `models/cardio_model_26.onnx` and matching metadata.
5. Run the project tests and Compose/API smoke checks with the real artifact. Until then, CI’s model gate and the audio-engine health check should fail rather than serve the legacy 29-feature model.
