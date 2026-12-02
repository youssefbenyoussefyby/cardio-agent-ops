# Kaggle notebook copies

These are Kaggle-specific copies of the canonical Colab notebooks 01–08. They live in this separate directory; the Colab notebooks in `../` are unchanged.

## Before starting

1. In Kaggle, create a **private Kaggle Dataset** containing the confirmed folder tree:
   `train_kfold1..3/normal|abnormal` and `test_kfold1..3/normal|abnormal`.
2. Open a Kaggle notebook and use **Add Input** to attach that dataset. The Kaggle copies locate the root under `/kaggle/input` automatically. Inputs are read-only.
3. Upload the desired `.ipynb` file from this directory using Kaggle's notebook import/upload flow. Use a GPU accelerator for the three deep-learning baselines.
4. Kaggle does not mount Google Drive. Outputs are written under `/kaggle/working`; use **Save Version** with notebook output enabled to preserve them.

Keep the dataset private. These are heart-sound recordings and may be sensitive.

## Fast exploratory training

1. Run `02_preprocessing.ipynb`. In its configuration cell, explicitly set `TRAIN_FOLDER` and `TEST_FOLDER`. It processes only that pair, associates `.wav`, `.data` and `.png` by exact base name, uses `.data` MFCC vectors for Decision Tree/SVM and `.png` Mel images for the deep models, and writes `/kaggle/working/cardio_feature_cache.zip`.
2. Save a Kaggle notebook version with output. Make the saved output available as an input to the Kaggle copy of notebook 03 (or download the ZIP and add it as a private Kaggle Dataset).
3. In `03_baseline_models.ipynb`, set the same folder names. The last cell finds the cache ZIP under `/kaggle/input`, runs Decision Tree, RBF SVM, Custom CNN, ResNet18 and Transformer-CNN, and writes metrics under `/kaggle/working`.
4. Save a version with output to retain the metrics CSV.

The selected pair is exploratory; the provided project excerpt does not specify an official train/test pairing. Notebook 02's `.data` reader supports safe NumPy array files and numeric text. If the actual `.data` encoding differs, it stops with a format error; do not unpickle unknown files. The provided `.png` files are read as grayscale and resized to 64×64 for the CNN input.

## Notebook 05: exploratory tuning

Notebook 05 now has an executable exploratory path. Attach the cache output from notebook 02, set TRAIN_FOLDER to the training fold in that cache, and run it. It creates a stratified fit/validation split from that training fold and reads only that fold's feature member; paired test-fold features are not loaded for tuning. It reports all candidate metrics without naming a winner because the project has not confirmed a selection metric. FOLD_PROTOCOL_CONFIRMED remains False.

The search is bounded by default (DEBUG_MODE=True). Enable a Kaggle GPU for deep models; ResNet pretrained weights may require Internet access. Results go to /kaggle/working/hyperparameter_search. Repeat with caches for other training folds if you want more exploratory results. These runs do not establish the official model-selection protocol or final ONNX model.

## Formal experiment sequence

The remaining notebooks 04–08 implement aggregation, training-only hyperparameter tuning, ensemble validation, model comparison, and final ONNX export. They require real outputs from earlier steps. Because each Kaggle notebook has its own runtime, preserve earlier outputs with **Save Version** and attach them through **Add Input**; update the input path variables where prompted. Do not use test results to tune hyperparameters or ensemble weights.

The excerpt confirms 2,000 Hz resampling for the audio pipeline but does not state the target duration or fold mapping. The quick sidecar training path does not resample WAV itself, so it does not claim that requirement was performed. Do not present exploratory results as the official evaluation until the missing protocol details are confirmed.

## Notebook list

- `01_dataset_validation.ipynb` — optional full integrity report; reads 11k+ WAVs and may take a long time.
- `02_preprocessing.ipynb` — fast selected-pair MFCC/Mel cache.
- `03_baseline_models.ipynb` — five baseline models.
- `04_three_fold_experiments.ipynb` — aggregate completed experiments.
- `05_hyperparameter_tuning.ipynb` — bounded searches on training-derived validation arrays.
- `06_ensemble_experiments.ipynb` — nested, training-only exploratory ensemble comparison. It retrains the bounded Decision Tree/SVM grids from Notebook 05, preserves real `record_ids`, selects candidates/weights on inner OOF predictions, and evaluates on an untouched outer holdout. It does not discover `.joblib` files by filename or read test-fold caches. It writes exploratory metrics only; it does not declare a final winner or export a deployable ensemble.
- `07_model_comparison.ipynb` — compare eligible single and ensemble models.
- `08_final_training_and_onnx.ipynb` — exports one unselected 26-feature candidate from a configured training fold; no test evaluation or promotion. The repository script must be available at the configured `REPO_ROOT`.

Kaggle's preinstalled packages may vary. If a `%pip` install fails, enable Internet in notebook settings where permitted, or add required wheels as a private Kaggle Dataset. ResNet18 ImageNet weights also require the weights to be available locally or Internet access; the default architecture currently requests pretrained weights.


**Canonical model migration:** candidate outputs are not production models. Fold protocol, train-only validation/OOF procedure, and official model-selection metric remain unconfirmed. Test folds must not be used to tune or select a model. See [`../../docs/feature-contract-26.md`](../../docs/feature-contract-26.md).

Notebook 06 retrains its fixed, bounded classical candidate grid from each training NPZ rather than reusing the earlier Notebook 05 fitted objects. It keeps the exact training `record_ids` in the outer-holdout predictions. Since filename overlap exists across the source folds, inspect each fold row separately; the notebook does not call their mean an independent cross-validation estimate.
