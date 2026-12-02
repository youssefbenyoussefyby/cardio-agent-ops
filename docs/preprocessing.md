# Canonical preprocessing contract

The shared implementation is [`services/audio-engine/src/preprocessor.py`](../services/audio-engine/src/preprocessor.py). Both Audio Engine inference and canonical candidate training call its `vectorize_mfcc_matrix` function. WAV inference decodes through SoundFile to float32, averages channels after PCM scaling, resamples with Librosa, extracts 13 MFCCs, then concatenates coefficient-wise frame means and population standard deviations (`ddof=0`). The model vector is exactly 26 float32 values; diagnostics such as RMS/ZCR are separate. There is no peak normalization or fixed-duration crop/pad.

The candidate follows validated sidecars generated at 44.1 kHz with Librosa defaults (`n_fft=2048`, `hop_length=512`). A supplied project-document excerpt also requires 2-kHz resampling. This conflict is unresolved; the implementation is sidecar-aligned, not yet confirmed as the official project preprocessing. Do not promote the candidate until the authoritative requirement is confirmed.

Training loads existing `.data` sidecars with `np.load(..., allow_pickle=False)` and requires a finite `(13, frames)` array. It does not regenerate or modify sidecars, WAVs, or PNGs. See [migration status and gates](feature-contract-26.md).
