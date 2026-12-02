"""Synthetic PCG generator used when PASCAL / PhysioNet files are not present."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.preprocessor import (
    TARGET_SR,
    LEGACY_SYNTHETIC_WINDOW_SECONDS,
    extract_mfcc_vector,
    extract_mel_spectrogram,
    resize_spectrogram,
)


CLASS_NAMES = ["normal", "pathological"]


def synthesize_pcg(
    label: int,
    sr: int = TARGET_SR,
    duration: float = LEGACY_SYNTHETIC_WINDOW_SECONDS,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Normal = periodic S1/S2 pulses. Pathological = extra murmur between beats."""
    rng = rng or np.random.default_rng()
    n = int(sr * duration)
    t = np.arange(n) / sr
    hr = rng.uniform(1.0, 1.4)
    signal = np.zeros(n, dtype=np.float32)
    beat_times = np.arange(0.15, duration - 0.15, 1.0 / hr)
    for bt in beat_times:
        s1 = np.exp(-((t - bt) ** 2) / (2 * 0.012 ** 2))
        s2 = 0.6 * np.exp(-((t - (bt + 0.12)) ** 2) / (2 * 0.010 ** 2))
        signal += (s1 + s2).astype(np.float32)
        if label == 1:
            murmur = rng.normal(0, 0.08, size=n).astype(np.float32)
            window = np.exp(-((t - (bt + 0.06)) ** 2) / (2 * 0.04 ** 2)).astype(np.float32)
            signal += murmur * window * 3.0
    signal += rng.normal(0, 0.01, size=n).astype(np.float32)
    peak = np.max(np.abs(signal))
    if peak > 0:
        signal = signal / peak
    return signal.astype(np.float32)


def load_or_synthesize(
    n_per_class: int = 40,
    seed: int = 42,
    data_dir: str | Path | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (mfcc_vectors, mel_images, labels). Uses synthetic PCG by default."""
    rng = np.random.default_rng(seed)
    vectors = []
    images = []
    labels = []
    for label in (0, 1):
        for _ in range(n_per_class):
            wav = synthesize_pcg(label=label, rng=rng)
            vectors.append(extract_mfcc_vector(wav))
            images.append(resize_spectrogram(extract_mel_spectrogram(wav)))
            labels.append(label)
    return (
        np.stack(vectors).astype(np.float32),
        np.stack(images).astype(np.float32),
        np.array(labels, dtype=np.int64),
    )
