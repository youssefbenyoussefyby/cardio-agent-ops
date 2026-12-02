# Canonical ONNX lifecycle

**Deployed path:** `services/audio-engine/src/train_benchmark.py` exports `models/cardio_model_26.{onnx,json}` (the recall-selected model) and `models/variants/{svm_rbf,decision_tree}/`. Each ONNX embeds `StandardScaler` + classifier, takes float32 `mfcc_vector [None, 26]`, passes a sklearn↔ONNX parity check on 512 rows, and its metadata records the contract version, threshold, 3-fold metrics and SHA-256. See [model-selection.md](model-selection.md).

**Legacy path:** `services/audio-engine/src/train_canonical.py` fits an unselected `StandardScaler + SVC(RBF)` candidate on the 44.1 kHz `.data` sidecars of one training fold and exports `cardio_model_26_candidate.onnx`, stamped `mfcc_mean_std_26_v1`, which the engine refuses. Its current candidate parameters are `C=1.0`, `gamma="scale"`, `class_weight="balanced"`, and `probability=True`, matching the common configuration reported by the exploratory 07.5 comparison under ROC-AUC. This is still a candidate configuration, not an officially confirmed final selection. The ONNX embeds the scaler and classifier, requires float32 input `mfcc_vector` with shape `[None, 26]`, and verifies ONNX Runtime/sklearn parity on training examples as a conversion check. The metadata records feature names/configuration, versions, hashes, incomplete sidecar counts, and that no test fold was used.

Notebook 08 invokes this script; Notebook 12 checks candidate graph/metadata without promotion. The old Notebook 11 exporter has been archived because it wrote a 29-feature model to the legacy production path and used test examples for parity.

`models/cardio_model_26.onnx` is the selected 2 kHz SVM-RBF. The old `models/cardio_model.onnx` (29 features) is byte-preserved and must not be used as fallback.

## Exploratory SVM / Decision Tree comparison (legacy v1 variants)

The plain `docker compose up` stack loads every model under `models/variants/` (`svm_rbf`, `decision_tree`, and the deep models once exported) next to the default `models/cardio_model_26.*`. The upload screen's **Audio model** selector chooses which one handles each WAV; `/models` lists the variants and `/models/{variant}` reports one model's metadata. The Redis cache key includes the selected model hash, so predictions are not shared across variants.

The former `docker-compose.variant.yml` overlay served the v1 (44.1 kHz) artifacts in `models_variants/`, which the v2 audio engine refuses, so it was removed. Those artifacts are kept for the record only; `tools/export_decision_tree_variant.py` still rebuilds `models_variants/decision_tree_legacy/cardio_model_26.onnx` from its `.joblib`.

## CNN image artifacts

The volume loader also copies image-model artifacts under `/app/models/image_variants/` when their ONNX files are present: `custom_cnn_final.onnx`, `resnet18_scratch_final.onnx`, and `transformer_cnn_final.onnx`. The Custom CNN and Transformer expect Mel images shaped `1x64x64`; the ResNet metadata describes an MFCC-derived image input shaped `1x64x64`. The current WAV analysis route builds the 26-value MFCC vector used by SVM/Decision Tree, so these image models are stored in the shared volume but are not registered in the WAV model selector. Serving them requires preprocessing that exactly matches their training inputs. The Transformer export remains blocked by the supplied architecture's patch-count inconsistency (see its parity report).

The ResNet checkpoint is exported by `models_variants/resnet18/export_onnx.py`. Its reconstructed half-width ResNet18 loads the final state dict strictly and matches the metadata parameter count, but the original training source code is absent; stride/pooling reconstruction is therefore recorded as a limitation in its sidecar metadata.
