# Canonical ONNX lifecycle

**Deployed path:** `services/audio-engine/src/train_benchmark.py` exports `models/cardio_model_26.{onnx,json}` (the recall-selected model) and `models/variants/{svm_rbf,decision_tree}/`. Each ONNX embeds `StandardScaler` + classifier, takes float32 `mfcc_vector [None, 26]`, passes a sklearn↔ONNX parity check on 512 rows, and its metadata records the contract version, threshold, 3-fold metrics and SHA-256. See [model-selection.md](model-selection.md).

**Legacy path:** `services/audio-engine/src/train_canonical.py` fits an unselected `StandardScaler + SVC(RBF)` candidate on the 44.1 kHz `.data` sidecars of one training fold and exports `cardio_model_26_candidate.onnx`, stamped `mfcc_mean_std_26_v1`, which the engine refuses. Its current candidate parameters are `C=1.0`, `gamma="scale"`, `class_weight="balanced"`, and `probability=True`, matching the common configuration reported by the exploratory 07.5 comparison under ROC-AUC. This is still a candidate configuration, not an officially confirmed final selection. The ONNX embeds the scaler and classifier, requires float32 input `mfcc_vector` with shape `[None, 26]`, and verifies ONNX Runtime/sklearn parity on training examples as a conversion check. The metadata records feature names/configuration, versions, hashes, incomplete sidecar counts, and that no test fold was used.

Notebook 08 invokes this script; Notebook 12 checks candidate graph/metadata without promotion. The old Notebook 11 exporter has been archived because it wrote a 29-feature model to the legacy production path and used test examples for parity.

`models/cardio_model_26.onnx` is the selected 2 kHz SVM-RBF. The old `models/cardio_model.onnx` (29 features) is byte-preserved and must not be used as fallback.

## Exploratory SVM / Decision Tree comparison (legacy v1 variants)

> The plain `docker compose up` stack now loads `models/variants/{svm_rbf,decision_tree}` directly. The overlay below serves the older v1 artifacts and only works with a v1 audio engine.

The upload UI can compare two 26-feature candidates: `svm_rbf` and `decision_tree`. The Decision Tree source metadata confirms 13 MFCC means plus 13 standard deviations (`ddof=0`), but does not record all training-time audio preprocessing settings; its metadata preserves that limitation. Both variants remain exploratory and neither is promoted as the official model by this selector.

The Decision Tree ONNX is generated with `python tools/export_decision_tree_variant.py`. This writes `models_variants/Descion_tree/cardio_model_26.onnx` and its SHA-256-bound JSON metadata, while retaining the source `.joblib` and metadata.

For local Compose, set the SVM folder and start the stack with the variant overlay:

```powershell
$env:SVM_MODEL_VARIANT="cardioagent_notebook08_output"
docker compose -f docker-compose.yml -f docker-compose.variant.yml up --build -d
```

The one-shot loader copies both ONNX/JSON pairs into the named `cardio_model_artifacts` volume. Audio Engine mounts that volume read-only and loads both at startup. The upload screen's **Audio model** selector chooses which candidate handles each WAV. `/models` lists available variants and `/models/{variant}` reports the selected candidate metadata. The default remains `svm_rbf`; the Redis cache key includes the selected model hash, so predictions are not shared across variants.

## CNN image artifacts

The volume loader also copies image-model artifacts under `/app/models/image_variants/` when their ONNX files are present: `custom_cnn_final.onnx`, `resnet18_scratch_final.onnx`, and `transformer_cnn_final.onnx`. The Custom CNN and Transformer expect Mel images shaped `1x64x64`; the ResNet metadata describes an MFCC-derived image input shaped `1x64x64`. The current WAV analysis route builds the 26-value MFCC vector used by SVM/Decision Tree, so these image models are stored in the shared volume but are not registered in the WAV model selector. Serving them requires preprocessing that exactly matches their training inputs. The Transformer export remains blocked by the supplied architecture's patch-count inconsistency (see its parity report).

The ResNet checkpoint is exported by `models_variants/resnet18/export_onnx.py`. Its reconstructed half-width ResNet18 loads the final state dict strictly and matches the metadata parameter count, but the original training source code is absent; stride/pooling reconstruction is therefore recorded as a limitation in its sidecar metadata.
