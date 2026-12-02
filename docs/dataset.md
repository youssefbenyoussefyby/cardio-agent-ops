# Dataset contract

Confirmed root: `/content/drive/MyDrive/Colab Notebooks/dset/train`. It contains `train_kfold1..3` and `test_kfold1..3`, each with `normal` and `abnormal`. Labels come only from those class directories. Associate `.wav`, `.data`, and `.png` only by exact same base name within a class folder. Do not infer patient/session information from names.

The user confirmed that `.data` contains MFCC features and `.png` contains Mel-spectrogram images. The quick training path in notebook 02 consumes those sidecars directly using exact base-name matching and skips the comprehensive decode/hash/report scan. Its safe reader supports NumPy `.npy` bytes or numeric text for `.data`; another encoding will stop with an explicit error. Notebook 01 remains available for the later full missing/corrupt/duplicate/unexpected-file report and file-level overlap audit.

**Deployable training path:** `python tools/fetch_dataset.py --out data/dset` downloads every unique WAV once into `data/dset/wav/{normal,abnormal}/` and writes the fold membership to `data/dset/folds.csv` (a copy is committed as `data/folds.csv`). `services/audio-engine/src/train_benchmark.py` trains from those WAVs; it does not use the sidecars. Two PASCAL names exist under both classes as different recordings, so recordings are keyed by `class/name`.
