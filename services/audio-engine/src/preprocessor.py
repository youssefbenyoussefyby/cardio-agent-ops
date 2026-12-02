"""Canonical 26-value MFCC contract shared by model training and inference.

The input contract follows the validated ``.data`` sidecars: mono audio at
44.1 kHz, 13 Librosa MFCCs (2048 FFT / 512 hop defaults), then coefficient-wise
mean and population standard deviation over all frames.  No fixed-duration
window, peak normalization, or handcrafted features are part of this vector.
"""

from __future__ import annotations

import io
from typing import Any

import numpy as np

FEATURE_CONTRACT_VERSION = "mfcc_mean_std_26_v1"
TARGET_SR = 44_100
WINDOW_SECONDS: None = None  # The complete recording is used; no crop or pad.
N_MFCC = 13
N_MELS = 128  # Librosa MFCC default; retained for contract reporting.
N_FFT = 2_048
HOP_LENGTH = 512
N_FEATURES = 2 * N_MFCC
FEATURE_NAMES = tuple(
    [f"mfcc_{index}_mean" for index in range(1, N_MFCC + 1)]
    + [f"mfcc_{index}_std" for index in range(1, N_MFCC + 1)]
)

# Kept only for the legacy synthetic benchmark and spectrogram utilities. These
# are not used by prepare_signal() or by the canonical model vector.
LEGACY_SYNTHETIC_WINDOW_SECONDS = 2.0


class FeatureContractError(ValueError):
    """Raised when a signal or vector violates the canonical feature contract."""


def normalize_signal(signal: np.ndarray) -> np.ndarray:
    """Legacy peak-normalization helper; not used by the canonical pipeline."""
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


def prepare_signal(payload: bytes) -> dict[str, Any]:
    """Decode a WAV and apply the shared preprocessing used for 26-feature ML."""
    raw_mono, orig_sr = load_wav_bytes(payload)
    signal = resample_signal(raw_mono, orig_sr, target_sr=TARGET_SR)
    mfcc_matrix = extract_mfcc_matrix(signal, sr=TARGET_SR)
    mfcc_vector = vectorize_mfcc_matrix(mfcc_matrix)
    return {
        "signal": signal,
        "orig_sr": orig_sr,
        "target_sr": TARGET_SR,
        "window_seconds": None,
        "summary": extract_features(signal, sr=TARGET_SR),
        "mfcc_matrix": mfcc_matrix,
        "mfcc_vector": mfcc_vector,
        "detected_features": [],
    }
