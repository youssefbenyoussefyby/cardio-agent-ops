# Preprocessing contract

The shared implementation is [`services/audio-engine/src/preprocessor.py`](../services/audio-engine/src/preprocessor.py) (`prepare_signal`). It is used for both training (`src/train_benchmark.py`, from the WAV files) and inference, so the two cannot drift.

Contract `mfcc_mean_std_26_2k_v2`: decode → mono → resample to **2000 Hz** → Butterworth band-pass **25–400 Hz** → peak-normalise → 13 MFCCs (mel bank of 64 bands over 20–1000 Hz, `n_fft=256`, `hop=32`) → coefficient means then population standard deviations = 26 float32 values over the complete recording. Full table: [feature-contract-26.md](feature-contract-26.md).

The `.data` sidecars in the Drive dataset were generated with the retired 44.1 kHz pipeline (`mfcc_mean_std_26_v1`). They are used only by the legacy exploratory notebooks and `src/train_canonical.py`; models trained on them cannot be served.
