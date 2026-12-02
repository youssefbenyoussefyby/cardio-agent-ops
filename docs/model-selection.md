# Model selection

Selection follows the project brief ([Context.MD](../Context.MD) §5, §7): **pathological recall**, measured on the official 3-fold protocol.

1. For each fold K, the candidate is tuned and thresholded **inside `train_kfoldK` only**: grid search and out-of-fold probabilities with `StratifiedGroupKFold(5)`, grouped by patient. The threshold is the best specificity at OOF recall ≥ 0.80 (`services/audio-engine/src/selection.py::pick_threshold`).
2. The refitted model is scored **once** on `test_kfoldK`.
3. Models are ranked by mean test recall over K = 1..3. Candidates within 0.02 of the best recall are tie-broken by mean specificity (`select_winner`).
4. The winner is retuned on all recordings (same grouped search and OOF threshold), refit, exported to ONNX with a parity check, and written to `models/cardio_model_26.{onnx,json}`.

Never train on the union of `train_kfold1..3` and then score on test folds: that union contains ~96% of every test fold. `tests/test_protocol.py` enforces that test-fold rows never reach fitting.

Current result (2 kHz contract): SVM-RBF recall 0.817 ± 0.019, specificity 0.840 ± 0.004 (selected); Decision Tree recall 0.772 ± 0.039, specificity 0.746 ± 0.045. See `models/benchmark_report.json`. Deep models (CNN, ResNet18 transfer learning, Transformer-CNN) are to be added on the same folds and rule.

Notebook 08 and `src/train_canonical.py` are a legacy path: they train on the 44.1 kHz `.data` sidecars, so their artifacts are stamped `mfcc_mean_std_26_v1` and the audio engine refuses them.
