import numpy as np
from typing import Tuple


def normalize_signal(signal: np.ndarray) -> np.ndarray:
    """Peak-normalizes a 1D audio array to [-1.0, 1.0]."""
    max_val = np.max(np.abs(signal))
    if max_val == 0:
        return signal
    return signal / max_val


def pad_or_truncate(signal: np.ndarray, target_length: int) -> np.ndarray:
    """Pads with zeros or truncates 1D audio signal to an exact target length."""
    if len(signal) > target_length:
        return signal[:target_length]
    elif len(signal) < target_length:
        padding = np.zeros(target_length - len(signal), dtype=signal.dtype)
        return np.concatenate([signal, padding])
    return signal


def extract_features(signal: np.ndarray, sr: int = 2000) -> dict:
    """Extracts summary acoustic features (mean, std, energy, zero crossing rate)."""
    zcr = np.mean(np.diff(np.sign(signal)) != 0)
    rms_energy = float(np.sqrt(np.mean(signal ** 2)))
    return {
        "sample_rate": sr,
        "length_samples": len(signal),
        "duration_seconds": round(len(signal) / sr, 3),
        "rms_energy": round(rms_energy, 4),
        "zero_crossing_rate": round(float(zcr), 4),
    }
