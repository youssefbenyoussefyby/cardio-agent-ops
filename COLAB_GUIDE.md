# Google Colab guide

Use [notebooks/README.md](notebooks/README.md) as the runbook. For a quick baseline, start with notebook 02; notebook 01 is the optional full validation report. Notebooks 09–12 are legacy and stop immediately because they contain unconfirmed settings.

## Confirmed dataset

Notebook 01 mounts Google Drive and reads only the confirmed dataset root:

```text
/content/drive/MyDrive/Colab Notebooks/dset/train
```

It checks the six `train_kfold1..3` / `test_kfold1..3` directories and their `normal` / `abnormal` folders. Labels come from the class directory. Sidecars are paired by exact base name. Do not derive patient or session fields from filenames. Validation outputs are written under `/content/validation_output`; the notebook offers downloads and does not create an unconfirmed project folder in Drive.

## Running the pipeline

1. In Colab, open `02_preprocessing.ipynb`, select one `TRAIN_FOLDER` and one `TEST_FOLDER` in its configuration cell, then run all cells. It mounts Drive, reads the confirmed dataset root, and processes only that pair. It skips the full validation report and pairs `.wav`, `.data`, and `.png` by exact base name.
2. It uses `.data` as MFCC inputs for Decision Tree/SVM and `.png` as Mel-spectrogram inputs for CNN/ResNet/Transformer. The `.data` reader supports NumPy `.npy` bytes and numeric text only; if your encoding differs, send the first-sample error so we can adapt the reader.
3. Download `cardio_feature_cache.zip`. In a new runtime, upload it to `/content/cardio_feature_cache.zip`.
4. In `03_baseline_models.ipynb`, upload the ZIP and enter the same training and test directory names, then run the baseline cell. Results are exploratory; no official fold pairing is inferred.
5. Use `01_dataset_validation.ipynb` later if you need the full missing/corrupt/duplicate/overlap report. Wait for the PDF protocol before formal tuning, fold aggregation, ensemble selection, and final evaluation in notebooks 04–08.

**Update:** the fold protocol and selection rule are now fixed (train on `train_kfoldK`, score once on `test_kfoldK`; select on pathological recall) and implemented in `services/audio-engine/src/train_benchmark.py`; see [docs/model-selection.md](docs/model-selection.md). The notebooks below remain exploratory and use the 44.1 kHz sidecars, whose models the engine cannot serve. Historical note: No fold pair is preselected: the exploratory notebook requires you to choose the exact directories. Since notebook 02 uses supplied MFCC and Mel sidecars, it does not impose a WAV window size. No training results are claimed until you run the Colab notebooks.

## MLflow and outputs

Set `MLFLOW_TRACKING_URI` in notebooks 03 and 05 only if a persistent server is reachable from Colab. Without it, training results still write to the notebook's local CSV/JSON outputs, but the Colab runtime is temporary. Store downloaded artifacts in a Drive location you choose; the repository does not invent that path.

For troubleshooting service deployment and model replacement, see [TESTING_GUIDE.md](TESTING_GUIDE.md) and [MODEL_REPLACEMENT_GUIDE.md](MODEL_REPLACEMENT_GUIDE.md).
