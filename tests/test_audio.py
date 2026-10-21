import numpy as np
from src.preprocessor import (
    normalize_signal,
    pad_or_truncate,
    extract_features
)


def test_normalize_signal():
    """Verifies that audio signal amplitude is peak-normalized to [-1.0, 1.0]."""
    raw_signal = np.array([-2000.0, 1000.0, 5000.0, -4000.0], dtype=np.float32)
    normalized = normalize_signal(raw_signal)

    assert np.isclose(np.max(normalized), 1.0)
    assert np.all(normalized >= -1.0)
    assert np.all(normalized <= 1.0)


def test_normalize_zero_signal():
    """Verifies that silence / all-zero signal does not cause divide by zero."""
    zero_signal = np.zeros(100, dtype=np.float32)
    normalized = normalize_signal(zero_signal)
    assert np.all(normalized == 0.0)


def test_pad_signal():
    """Verifies that a short signal is zero-padded to target length."""
    short_signal = np.ones(1000, dtype=np.float32)
    padded = pad_or_truncate(short_signal, target_length=2000)
    assert len(padded) == 2000
    assert np.all(padded[:1000] == 1.0)
    assert np.all(padded[1000:] == 0.0)


def test_truncate_signal():
    """Verifies that a long signal is truncated to target length."""
    long_signal = np.arange(5000, dtype=np.float32)
    truncated = pad_or_truncate(long_signal, target_length=2000)
    assert len(truncated) == 2000
    assert np.array_equal(truncated, np.arange(2000, dtype=np.float32))


def test_extract_features():
    """Verifies acoustic feature extraction summary dictionary."""
    t = np.linspace(0, 1, 2000, endpoint=False)
    # Synthetic sine wave simulating 50Hz heart sound tone
    synthetic_pcg = np.sin(2 * np.pi * 50 * t).astype(np.float32)
    features = extract_features(synthetic_pcg, sr=2000)

    assert features["sample_rate"] == 2000
    assert features["length_samples"] == 2000
    assert features["duration_seconds"] == 1.0
    assert "rms_energy" in features
    assert "zero_crossing_rate" in features
    assert features["rms_energy"] > 0


def test_window_signal_two_seconds():
    """Assignment constraint: analysis windows are 2 s (or 5 s) at 2000 Hz."""
    from src.preprocessor import window_signal

    short = np.ones(100, dtype=np.float32)
    windowed = window_signal(short, sr=2000, window_seconds=2)
    assert len(windowed) == 4000


def test_mfcc_vector_is_1d_tabular():
    """Decision Tree / SVM consume 1D MFCC summary features."""
    from src.preprocessor import extract_mfcc_vector

    t = np.linspace(0, 2, 4000, endpoint=False)
    signal = np.sin(2 * np.pi * 50 * t).astype(np.float32)
    vector = extract_mfcc_vector(signal, sr=2000)
    assert vector.ndim == 1
    assert vector.shape[0] >= 26
