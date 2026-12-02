"""Canonical 26-value MFCC contract shared by model training and inference.

Contract ``mfcc_mean_std_26_2k_v2`` (the project brief mandates 2000 Hz):

1. decode the WAV to mono float32 (SoundFile; integer PCM scaled by the decoder);
2. resample to **2000 Hz**. The PCG recordings are natively 2 kHz (PhysioNet)
   or 4 kHz (PASCAL), so nothing above 1 kHz is lost;
3. 4th-order Butterworth band-pass **25-400 Hz** (zero-phase), the band of
   S1/S2 and most murmurs, which also removes DC drift and hiss;
4. peak-normalise to [-1, 1] so recording gain does not shift the MFCCs;
5. 13 MFCCs from a 64-band mel filterbank limited to **20-1000 Hz**
   (``n_fft=256`` = 128 ms, ``hop=32`` = 16 ms);
6. coefficient-wise mean, then population standard deviation (ddof=0), over
   all frames of the complete recording: 26 float32 values.

The previous ``mfcc_mean_std_26_v1`` contract computed MFCCs at 44.1 kHz with a
mel bank up to 22 kHz. For 2-4 kHz source audio most of those bands are empty,
so the coefficients encoded each device's bandwidth rather than the heart
sounds. Models trained on v1 are rejected by the audio engine.
"""

from __future__ import annotations

import io
from typing import Any

import numpy as np

FEATURE_CONTRACT_VERSION = "mfcc_mean_std_26_2k_v2"
TARGET_SR = 2_000
WINDOW_SECONDS: None = None  # The complete recording is used; no crop or pad.
N_MFCC = 13
N_MELS = 64
N_FFT = 256
HOP_LENGTH = 32
FMIN_HZ = 20.0
FMAX_HZ = 1_000.0
BANDPASS_HZ = (25.0, 400.0)
BANDPASS_ORDER = 4
PEAK_NORMALIZATION = True
N_FEATURES = 2 * N_MFCC

# Written into model metadata and reported by the audio engine's /model route.
PREPROCESSING_CONTRACT: dict[str, Any] = {
    "feature_contract_version": FEATURE_CONTRACT_VERSION,
    "target_sample_rate_hz": TARGET_SR,
    "bandpass_hz": list(BANDPASS_HZ),
    "bandpass_order": BANDPASS_ORDER,
    "peak_normalization": PEAK_NORMALIZATION,
    "n_mfcc": N_MFCC,
    "n_mels": N_MELS,
    "n_fft": N_FFT,
    "hop_length": HOP_LENGTH,
    "fmin_hz": FMIN_HZ,
    "fmax_hz": FMAX_HZ,
    "window_policy": "complete recording; no fixed crop or padding",
    "aggregation": "coefficient-wise mean then population std (ddof=0) over frames",
}
FEATURE_NAMES = tuple(
    [f"mfcc_{index}_mean" for index in range(1, N_MFCC + 1)]
    + [f"mfcc_{index}_std" for index in range(1, N_MFCC + 1)]
)

# Contract for the deep models (CNN / ResNet / Transformer-CNN). Same signal
# conditioning (steps 1-4) and the same mel filterbank as the MFCC contract,
# then fixed 2 s windows of the log-mel spectrogram:
#   * power mel (n_fft 256, hop 32, 64 bands, 20-1000 Hz) -> dB (ref 1.0, floor -100 dB)
#   * 126-frame windows (2.0 s at hop 32) taken every 63 frames (50% overlap)
#     from the whole recording; a recording shorter than 2 s is zero-padded
#   * each window standardised to zero mean / unit std (gain and device offset invariant)
# The model scores every window; the recording probability is the mean of the
# window probabilities, compared to the model's tuned threshold.
MEL_CONTRACT_VERSION = "mel_64x126_2k_v2"
MEL_WINDOW_FRAMES = 126
MEL_WINDOW_STEP = 63
MEL_DB_FLOOR = -100.0
MEL_WINDOW_SHAPE = (1, N_MELS, MEL_WINDOW_FRAMES)
MEL_CONTRACT: dict[str, Any] = {
    "feature_contract_version": MEL_CONTRACT_VERSION,
    "target_sample_rate_hz": TARGET_SR,
    "bandpass_hz": list(BANDPASS_HZ),
    "bandpass_order": BANDPASS_ORDER,
    "peak_normalization": PEAK_NORMALIZATION,
    "n_mels": N_MELS,
    "n_fft": N_FFT,
    "hop_length": HOP_LENGTH,
    "fmin_hz": FMIN_HZ,
    "fmax_hz": FMAX_HZ,
    "db_reference": 1.0,
    "db_floor": MEL_DB_FLOOR,
    "window_frames": MEL_WINDOW_FRAMES,
    "window_step_frames": MEL_WINDOW_STEP,
    "window_normalization": "per-window zero mean, unit std",
    "aggregation": "mean of window pathological probabilities",
}

# Kept only for the legacy synthetic benchmark and spectrogram utilities. These
# are not used by prepare_signal() or by the canonical model vector.
LEGACY_SYNTHETIC_WINDOW_SECONDS = 2.0


class FeatureContractError(ValueError):
    """Raised when a signal or vector violates the canonical feature contract."""


def normalize_signal(signal: np.ndarray) -> np.ndarray:
    """Peak-normalise to [-1, 1] (step 4 of the contract); silence is returned unchanged."""
    values = np.asarray(signal, dtype=np.float32)
    peak = float(np.max(np.abs(values))) if values.size else 0.0
    return values if peak == 0.0 else values / peak


def pad_or_truncate(signal: np.ndarray, target_length: int) -> np.ndarray:
    """Legacy helper for spectrogram utilities; never used for model features."""
    values = np.asarray(signal)
    if target_length <= 0:
        raise ValueError("target_length must be positive")
    if len(values) > target_length:
        return values[:target_length]
    if len(values) < target_length:
        return np.concatenate(
            [values, np.zeros(target_length - len(values), dtype=values.dtype)]
        )
    return values


def extract_features(signal: np.ndarray, sr: int = TARGET_SR) -> dict[str, Any]:
    """Return diagnostic audio properties; these values are not model inputs."""
    values = np.asarray(signal, dtype=np.float32)
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError("Diagnostic features require a non-empty finite mono signal")
    zcr = float(np.mean(np.diff(np.sign(values)) != 0)) if len(values) > 1 else 0.0
    rms = float(np.sqrt(np.mean(values**2)))
    return {
        "sample_rate": int(sr),
        "length_samples": len(values),
        "duration_seconds": round(len(values) / int(sr), 3),
        "rms_energy": round(rms, 4),
        "zero_crossing_rate": round(zcr, 4),
    }


def load_wav_bytes(payload: bytes) -> tuple[np.ndarray, int]:
    """Decode WAV bytes to mono float32 without peak-normalizing the recording.

    SoundFile converts integer PCM to its normalized floating-point amplitude
    range before channels are averaged. Floating-point WAV samples retain their
    stored amplitudes. This ordering avoids averaging integer channel values
    into a floating type before applying PCM scaling.
    """
    if not isinstance(payload, (bytes, bytearray, memoryview)) or not payload:
        raise ValueError("WAV payload is empty or is not bytes")
    try:
        import soundfile as sf

        samples, sample_rate = sf.read(
            io.BytesIO(bytes(payload)), dtype="float32", always_2d=True
        )
    except Exception as exc:
        raise ValueError(f"Could not decode WAV payload: {exc}") from exc
    if samples.ndim != 2 or samples.shape[0] == 0 or samples.shape[1] == 0:
        raise ValueError("WAV contains no decoded samples or channels")
    if int(sample_rate) <= 0:
        raise ValueError(f"Invalid WAV sample rate: {sample_rate}")
    if not np.isfinite(samples).all():
        raise ValueError("WAV contains NaN or infinite samples")
    # SoundFile has already converted PCM integers to float32. Downmix only now.
    mono = np.mean(samples, axis=1, dtype=np.float32)
    if not np.isfinite(mono).all():
        raise ValueError("Mono conversion produced NaN or infinite samples")
    return mono.astype(np.float32, copy=False), int(sample_rate)


def resample_signal(
    signal: np.ndarray, orig_sr: int, target_sr: int = TARGET_SR
) -> np.ndarray:
    """Resample mono audio with Librosa, matching the sidecar-generation path."""
    values = np.asarray(signal, dtype=np.float32)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("Resampling requires a non-empty mono signal")
    if orig_sr <= 0 or target_sr <= 0:
        raise ValueError("Sample rates must be positive")
    if not np.isfinite(values).all():
        raise ValueError("Cannot resample NaN or infinite samples")
    if int(orig_sr) == int(target_sr):
        return values.copy()
    import librosa

    resampled = librosa.resample(
        y=values, orig_sr=int(orig_sr), target_sr=int(target_sr)
    ).astype(np.float32)
    if resampled.size == 0 or not np.isfinite(resampled).all():
        raise ValueError("Resampling produced an empty or non-finite signal")
    return resampled


def bandpass_filter(signal: np.ndarray, sr: int = TARGET_SR) -> np.ndarray:
    """Zero-phase Butterworth band-pass over ``BANDPASS_HZ``.

    Very short signals use a reduced filter padding so ``sosfiltfilt`` never
    fails; such clips carry almost no information either way.
    """
    from scipy.signal import butter, sosfiltfilt

    values = np.asarray(signal, dtype=np.float64)
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError("Band-pass filtering requires a non-empty finite mono signal")
    sos = butter(BANDPASS_ORDER, BANDPASS_HZ, btype="band", fs=int(sr), output="sos")
    default_padlen = 3 * (2 * len(sos) + 1)
    padlen = min(default_padlen, values.size - 1)
    if padlen < 1:
        return values.astype(np.float32)
    filtered = sosfiltfilt(sos, values, padlen=padlen)
    return filtered.astype(np.float32)


def validate_mfcc_matrix(mfcc: np.ndarray) -> np.ndarray:
    """Validate a sidecar/extractor result as exactly (13, frames)."""
    values = np.asarray(mfcc, dtype=np.float32)
    if values.ndim != 2 or values.shape[0] != N_MFCC or values.shape[1] == 0:
        raise FeatureContractError(
            f"MFCC matrix must have shape ({N_MFCC}, frames), got {values.shape}"
        )
    if not np.isfinite(values).all():
        raise FeatureContractError("MFCC matrix contains NaN or infinite values")
    return values


def vectorize_mfcc_matrix(mfcc: np.ndarray) -> np.ndarray:
    """Convert (13, frames) to 26 float32 values: means, then stds (ddof=0)."""
    values = validate_mfcc_matrix(mfcc)
    vector = np.concatenate(
        [values.mean(axis=1), values.std(axis=1, ddof=0)]
    ).astype(np.float32)
    if vector.shape != (N_FEATURES,) or not np.isfinite(vector).all():
        raise FeatureContractError(
            f"MFCC vector must have shape ({N_FEATURES},), got {vector.shape}"
        )
    return vector


def extract_mfcc_matrix(
    signal: np.ndarray, sr: int = TARGET_SR, n_mfcc: int = N_MFCC
) -> np.ndarray:
    """Extract the sidecar-compatible MFCC matrix with shape (13, frames)."""
    values = np.asarray(signal, dtype=np.float32)
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all():
        raise ValueError("MFCC extraction requires a non-empty finite mono signal")
    if int(n_mfcc) != N_MFCC:
        raise FeatureContractError(f"Canonical n_mfcc is fixed at {N_MFCC}")
    if int(sr) != TARGET_SR:
        raise FeatureContractError(
            f"MFCC input must be resampled to {TARGET_SR} Hz, got {sr} Hz"
        )
    import librosa

    mfcc = librosa.feature.mfcc(
        y=values,
        sr=int(sr),
        n_mfcc=N_MFCC,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        fmin=FMIN_HZ,
        fmax=FMAX_HZ,
    ).astype(np.float32)
    return validate_mfcc_matrix(mfcc)


def extract_mfcc_vector(
    signal: np.ndarray, sr: int = TARGET_SR, n_mfcc: int = N_MFCC
) -> np.ndarray:
    """Return only the canonical 26 MFCC mean/std values."""
    return vectorize_mfcc_matrix(extract_mfcc_matrix(signal, sr=sr, n_mfcc=n_mfcc))


def _stft_magnitude(
    signal: np.ndarray, n_fft: int = N_FFT, hop_length: int = HOP_LENGTH
) -> np.ndarray:
    """Legacy spectrogram utility; not part of canonical tabular inference."""
    if len(signal) < n_fft:
        signal = pad_or_truncate(signal, n_fft)
    window = np.hanning(n_fft).astype(np.float32)
    frames = 1 + max(0, (len(signal) - n_fft) // hop_length)
    spec = np.empty((n_fft // 2 + 1, frames), dtype=np.float32)
    for i in range(frames):
        start = i * hop_length
        frame = signal[start : start + n_fft] * window
        spec[:, i] = np.abs(np.fft.rfft(frame, n=n_fft)).astype(np.float32)
    return spec


def extract_mel_spectrogram(
    signal: np.ndarray, sr: int = TARGET_SR, n_mels: int = N_MELS
) -> np.ndarray:
    """Legacy image-model helper; never used to form the 26-value vector."""
    import librosa

    mel = librosa.feature.melspectrogram(
        y=np.asarray(signal, dtype=np.float32),
        sr=int(sr),
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=int(n_mels),
        fmax=int(sr) // 2,
    )
    return librosa.power_to_db(mel, ref=np.max).astype(np.float32)


def resize_spectrogram(
    spec: np.ndarray, height: int = 64, width: int = 64
) -> np.ndarray:
    """Legacy nearest-neighbor spectrogram resize for non-canonical callers."""
    ys = np.linspace(0, spec.shape[0] - 1, height)
    xs = np.linspace(0, spec.shape[1] - 1, width)
    yi = np.round(ys).astype(int)
    xi = np.round(xs).astype(int)
    return np.asarray(spec)[yi][:, xi].astype(np.float32)


def condition_signal(raw_mono: np.ndarray, orig_sr: int) -> np.ndarray:
    """Steps 2-4 of the contract: resample to 2 kHz, band-pass, peak-normalise."""
    signal = resample_signal(raw_mono, orig_sr, target_sr=TARGET_SR)
    signal = bandpass_filter(signal, sr=TARGET_SR)
    return normalize_signal(signal) if PEAK_NORMALIZATION else signal


def log_mel_spectrogram(signal: np.ndarray) -> np.ndarray:
    """(64, frames) dB mel power of a conditioned 2 kHz signal (mel contract)."""
    import librosa

    values = np.asarray(signal, dtype=np.float32)
    if values.size < MEL_WINDOW_FRAMES * HOP_LENGTH:
        # Shorter than one 2 s window: zero-pad so exactly one window exists.
        values = pad_or_truncate(values, (MEL_WINDOW_FRAMES - 1) * HOP_LENGTH)
    mel = librosa.feature.melspectrogram(
        y=values, sr=TARGET_SR, n_fft=N_FFT, hop_length=HOP_LENGTH,
        n_mels=N_MELS, fmin=FMIN_HZ, fmax=FMAX_HZ,
    )
    db = 10.0 * np.log10(np.maximum(mel, 10.0 ** (MEL_DB_FLOOR / 10.0)))
    return db.astype(np.float32)


def mel_windows(signal: np.ndarray) -> np.ndarray:
    """(n, 1, 64, 126) standardised log-mel windows of a conditioned 2 kHz signal."""
    db = log_mel_spectrogram(signal)
    frames = db.shape[1]
    if frames < MEL_WINDOW_FRAMES:
        db = np.pad(db, ((0, 0), (0, MEL_WINDOW_FRAMES - frames)), constant_values=MEL_DB_FLOOR)
        frames = MEL_WINDOW_FRAMES
    starts = range(0, frames - MEL_WINDOW_FRAMES + 1, MEL_WINDOW_STEP)
    windows = np.stack([db[:, s : s + MEL_WINDOW_FRAMES] for s in starts])
    mean = windows.mean(axis=(1, 2), keepdims=True)
    std = windows.std(axis=(1, 2), keepdims=True)
    windows = (windows - mean) / np.maximum(std, 1e-6)
    return windows[:, None, :, :].astype(np.float32)


HEART_RATE_RANGE_BPM = (40.0, 180.0)
HIGH_BAND_HZ = (150.0, 400.0)
# 90th percentile of the ratio over 200 random normal training recordings
# (abnormal median 0.021, normal median 0.017): "elevated" means higher than
# 9 in 10 normal recordings. A descriptive cue, not a classifier.
HIGH_BAND_ELEVATED = 0.13


def acoustic_descriptors(signal: np.ndarray, sr: int = TARGET_SR) -> dict[str, Any]:
    """Explanation-only descriptors of a conditioned signal; never model inputs.

    * ``heart_rate_bpm``: period of the strongest autocorrelation peak of the
      50 ms amplitude envelope within 40-180 bpm, or None when no clear
      rhythm (peak correlation < 0.2) is found;
    * ``high_band_energy_ratio``: share of 25-400 Hz energy above 150 Hz.
      Murmurs and noise raise it; clean S1/S2 sit mostly below 150 Hz;
    * ``duration_s`` and ``signal_quality`` (``ok`` / ``silent`` / ``very_short``).
    """
    values = np.asarray(signal, dtype=np.float64)
    duration = values.size / sr
    rms = float(np.sqrt(np.mean(values**2))) if values.size else 0.0
    quality = "silent" if rms < 1e-4 else "very_short" if duration < 3.0 else "ok"
    out: dict[str, Any] = {"duration_s": round(duration, 2), "heart_rate_bpm": None,
                           "high_band_energy_ratio": None, "signal_quality": quality}
    if quality == "silent":
        return out

    spectrum = np.abs(np.fft.rfft(values)) ** 2
    freqs = np.fft.rfftfreq(values.size, 1.0 / sr)
    band = (freqs >= BANDPASS_HZ[0]) & (freqs <= BANDPASS_HZ[1])
    high = (freqs >= HIGH_BAND_HZ[0]) & (freqs <= HIGH_BAND_HZ[1])
    total = spectrum[band].sum()
    if total > 0:
        out["high_band_energy_ratio"] = round(float(spectrum[high].sum() / total), 3)

    step = sr // 100  # envelope at 100 Hz
    kernel = np.ones(int(0.05 * sr)) / int(0.05 * sr)
    envelope = np.convolve(np.abs(values), kernel, mode="same")[::step]
    envelope = envelope - envelope.mean()
    if envelope.size > 2 and np.any(envelope):
        n = int(2 ** np.ceil(np.log2(2 * envelope.size)))
        spec = np.fft.rfft(envelope, n)
        acf = np.fft.irfft(spec * np.conj(spec), n)[: envelope.size]
        acf = acf / acf[0]
        lo = int(round(100 * 60.0 / HEART_RATE_RANGE_BPM[1]))
        hi = min(int(round(100 * 60.0 / HEART_RATE_RANGE_BPM[0])), envelope.size - 1)
        if hi > lo:
            lag = lo + int(np.argmax(acf[lo : hi + 1]))
            if acf[lag] >= 0.2:
                out["heart_rate_bpm"] = round(60.0 * 100 / lag, 1)
    return out


def describe_descriptors(descriptors: dict[str, Any]) -> list[str]:
    """Short phrases for the agent prompt and the RAG query."""
    phrases = []
    if descriptors.get("signal_quality") != "ok":
        phrases.append(f"signal quality: {str(descriptors.get('signal_quality')).replace('_', ' ')}")
    hr = descriptors.get("heart_rate_bpm")
    if hr is None:
        phrases.append("no regular heart rhythm detected")
    else:
        label = "bradycardic range" if hr < 60 else "tachycardic range" if hr > 100 else "normal range"
        phrases.append(f"estimated heart rate {hr:.0f} bpm ({label})")
    ratio = descriptors.get("high_band_energy_ratio")
    if ratio is not None:
        level = "elevated" if ratio >= HIGH_BAND_ELEVATED else "typical"
        # A ratio, not a percentage: the Auditor checks every "%" in an
        # explanation against the pathological probability.
        phrases.append(f"{level} high-frequency (150-400 Hz) energy, ratio {ratio:.2f} of band energy")
    phrases.append(f"recording length {descriptors.get('duration_s', 0):.1f} s")
    return phrases


def prepare_signal(payload: bytes) -> dict[str, Any]:
    """Decode a WAV and apply the shared preprocessing used for 26-feature ML."""
    raw_mono, orig_sr = load_wav_bytes(payload)
    signal = condition_signal(raw_mono, orig_sr)
    mfcc_matrix = extract_mfcc_matrix(signal, sr=TARGET_SR)
    mfcc_vector = vectorize_mfcc_matrix(mfcc_matrix)
    descriptors = acoustic_descriptors(signal, sr=TARGET_SR)
    return {
        "signal": signal,
        "orig_sr": orig_sr,
        "target_sr": TARGET_SR,
        "window_seconds": None,
        "summary": {**extract_features(signal, sr=TARGET_SR), "descriptors": descriptors},
        "mfcc_matrix": mfcc_matrix,
        "mfcc_vector": mfcc_vector,
        "detected_features": describe_descriptors(descriptors),
    }
