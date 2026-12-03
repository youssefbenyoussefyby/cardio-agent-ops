# Notebooks

## Start here: the executed notebooks (committed with outputs and figures)

| Notebook | What it shows |
|---|---|
| `01_eda_data_wrangling.ipynb` | Merge PhysioNet a–f + PASCAL, 2 kHz harmonisation, fold/leakage checks, feature mining |
| `20_train_classical_models.ipynb` | Replays fold 1 of the real DT/SVM training (grouped grid search → out-of-fold threshold → refit → test once) and checks it reproduces `models/benchmark_report.json` |
| `21_train_deep_models.ipynb` | Mel-window input, the 3 architectures, the training loop run for 3 epochs, the full loss curves of every real run, the exported ONNX metadata |
| `22_benchmark_selection_serving.ipynb` | The benchmark across all candidates, the selection rule as code, the runs read back from MLflow, the served ONNX models run by the engine's own `AudioEngine` class |
| `13_qlora_qwen7b_kaggle.ipynb` | QLoRA fine-tuning of Qwen2.5-7B on a Kaggle T4 (run on Kaggle) |

Notebooks 20–22 import the real training code (`services/audio-engine/src/`), so they cannot drift from it.
They are read-only: nothing is written to `models/` or MLflow. Figures go to `docs/figures/training/`.

Open them in Jupyter with the training environment (Python 3.11 with `requirements-train.txt` plus `jupyterlab`):

```bash
jupyter lab notebooks/
# re-run one (classical ~5 min, deep ~5 min on CPU, benchmark ~1 min):
jupyter nbconvert --to notebook --execute --inplace notebooks/20_train_classical_models.ipynb
```

## Exploratory Colab notebooks (02–12, not executed)

These are the earlier exploration and are kept for history. The training they describe moved to the
versioned scripts above.

### Colab workflow

> **Deployable training is not in these notebooks.** The served model is trained from the WAV files with `services/audio-engine/src/train_benchmark.py` (2 kHz contract, official 3-fold protocol). The notebooks below read the 44.1 kHz `.data`/`.png` sidecars and are exploratory; models they export use the retired `mfcc_mean_std_26_v1` contract and are refused by the audio engine. Never score on test folds after training on the union of `train_kfold1..3`.


## Fast path to start training

The full validation/report notebook is optional when speed matters. Notebook 02 now mounts Drive directly and checks exact-base triplets while preparing features; it does not run the full WAV/PNG corruption scan or create the long report.

1. Open `02_preprocessing.ipynb` in Google Colab. In its configuration cell, select one `TRAIN_FOLDER` and one `TEST_FOLDER`; the notebook will process only those two folders to keep the quick run bounded. It reads `/content/drive/MyDrive/Colab Notebooks/dset/train` directly.
2. `.data` MFCC sidecars become mean/std coefficient vectors for Decision Tree/SVM. `.png` Mel-spectrograms become 64×64 grayscale tensors for the CNN models. The reader accepts NumPy `.npy` bytes or numeric text; if the actual `.data` encoding differs, it stops with an error rather than guessing or unpickling.
3. Download `cardio_feature_cache.zip` from the final cell.
4. Open `03_baseline_models.ipynb`, upload the ZIP to `/content/cardio_feature_cache.zip`, and enter the same `TRAIN_FOLDER` and `TEST_FOLDER` choices in its configuration cell. No pair is preselected.
5. Run the final cell for the Decision Tree, RBF SVM, Custom CNN, ResNet18, and Transformer-CNN baseline models. These results are marked exploratory until the PDF fold protocol is known.

**`01_eda_data_wrangling.ipynb`** is the brief's EDA deliverable, committed **executed** on the local `data/dset/` copy: merge of the PhysioNet sets a–f and PASCAL, cleaning and harmonisation to 2 kHz, the fold-protocol and leakage checks, feature mining (MFCC effect sizes, PCA by label and source) and the explanation descriptors. Figures go to `docs/figures/eda/`. Re-run with `jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda_data_wrangling.ipynb`.

`01_dataset_validation.ipynb` remains available for a later comprehensive check and machine-readable report. Run it when you need a full missing/corrupt/duplicate/overlap audit; it is not required for the quick training path.

The user-selected train/test pair is only for an initial exploratory baseline. It does not confirm official fold pairing, window size, validation protocol, or model-selection rules. Do not tune against the test data or present this run as the final evaluation.

`04_three_fold_experiments.ipynb` reads those actual per-experiment metrics, reports mean/std/min/max, and applies the requested pathological-recall-first ranking. It will stop until the PDF fold protocol is confirmed.

`05_hyperparameter_tuning.ipynb` has bounded Decision Tree/SVM grids and a PyTorch candidate trainer; it requires an explicitly supplied validation set drawn from training data. Search CSV/JSON outputs are written under `/content/hyperparameter_search`; set its `MLFLOW_TRACKING_URI` for persistent MLflow logging. Notebooks 06–08 also accept that URI to log ensemble comparisons, selection reports, ONNX parity, and final artifacts. `06_ensemble_experiments.ipynb` implements hard/soft voting and validation-only weight search; final test scores can only be calculated after weights are frozen. `07_model_comparison.ipynb` builds the requested single/ensemble selection report and requires confirmation that both comparisons use the same out-of-fold records. `08_final_training_and_onnx.ipynb` invokes the repository canonical training script for one training fold and exports a 26-feature, unselected SVM candidate with a training-only conversion-parity check. It does not evaluate test folds or promote a final model. `11_export_onnx.ipynb` is archived to prevent the previous 29-feature/test-sample exporter from overwriting the legacy artifact; `12_validate_onnx.ipynb` audits candidate shape/metadata without promotion.

Notebook 02 consumes precomputed sidecars, so it does not choose a WAV window size. Notebooks 04–08 still require the project PDF rules for formal three-fold aggregation, tuning, ensemble selection, and final test evaluation. A missing MLflow URI skips tracking but does not prevent local exploratory results; Colab storage is temporary, so download outputs after each run. No training results are asserted until you run the notebooks.

## Run order

Quick start: `02_preprocessing` → `03_baseline_models`. Full/formal path after protocol confirmation: `01_dataset_validation` (optional audit) → `02_preprocessing` → `03_baseline_models` → `04_three_fold_experiments` → `05_hyperparameter_tuning` → `06_ensemble_experiments` → `07_model_comparison` → `08_final_training_and_onnx`.

## Legacy notebooks

`09_ensemble.ipynb` and `10_model_selection.ipynb` remain historical/experimental and are not promotion authorities while protocol gates remain false. Notebook 11 is archived; notebook 12 performs only structural validation of an explicitly supplied 26-feature candidate. See [the migration status](../docs/feature-contract-26.md).
