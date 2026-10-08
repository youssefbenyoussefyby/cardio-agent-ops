"""PCG signal preprocessing: 2000 Hz resample, windowing, MFCC, spectrograms."""

from __future__ import annotations

import io
from typing import Any

import numpy as np

TARGET_SR = 2000
WINDOW_SECONDS = 2
N_MFCC = 13
N_MELS = 64
N_FFT = 256
HOP_LENGTH = 64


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
    if len(signal) < target_length:
        padding = np.zeros(target_length - len(signal), dtype=signal.dtype)
        return np.concatenate([signal, padding])
    return signal


def extract_features(signal: np.ndarray, sr: int = TARGET_SR) -> dict:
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


def load_wav_bytes(payload: bytes) -> tuple[np.ndarray, int]:
    """Decode a WAV payload into a mono float32 signal and its original sample rate."""
    from scipy.io import wavfile

    rate, data = wavfile.read(io.BytesIO(payload))
    if data.ndim > 1:
        data = np.mean(data, axis=1)
    signal = data.astype(np.float32)
    if np.issubdtype(data.dtype, np.integer):
        max_int = np.iinfo(data.dtype).max
        if max_int > 0:
            signal = signal / float(max_int)
    return signal, int(rate)


def resample_signal(signal: np.ndarray, orig_sr: int, target_sr: int = TARGET_SR) -> np.ndarray:
    """Resample to the project-mandated 2000 Hz rate."""
    if orig_sr == target_sr or len(signal) == 0:
        return signal.astype(np.float32)
    try:
        import librosa

        return librosa.resample(
            y=signal.astype(np.float32),
            orig_sr=orig_sr,
            target_sr=target_sr,
        ).astype(np.float32)
    except Exception:
        from math import gcd

        from scipy.signal import resample_poly

        g = gcd(orig_sr, target_sr)
        return resample_poly(signal, target_sr // g, orig_sr // g).astype(np.float32)


def window_signal(
    signal: np.ndarray,
    sr: int = TARGET_SR,
    window_seconds: float = WINDOW_SECONDS,
) -> np.ndarray:
    """Pad or truncate to a fixed analysis window (2 s by default, 5 s supported)."""
    target_length = int(sr * window_seconds)
    return pad_or_truncate(signal.astype(np.float32), target_length)


def _stft_magnitude(signal: np.ndarray, n_fft: int = N_FFT, hop_length: int = HOP_LENGTH) -> np.ndarray:
    if len(signal) < n_fft:
        signal = pad_or_truncate(signal, n_fft)
    window = np.hanning(n_fft).astype(np.float32)
    frames = 1 + max(0, (len(signal) - n_fft) // hop_length)
    spec = np.empty((n_fft // 2 + 1, frames), dtype=np.float32)
    for i in range(frames):
        start = i * hop_length
        frame = signal[start:start + n_fft] * window
        spectrum = np.fft.rfft(frame, n=n_fft)
        spec[:, i] = np.abs(spectrum).astype(np.float32)
    return spec


def extract_mel_spectrogram(
    signal: np.ndarray,
    sr: int = TARGET_SR,
    n_mels: int = N_MELS,
) -> np.ndarray:
    """Return a log-mel spectrogram with shape (n_mels, time)."""
    try:
        import librosa

        mel = librosa.feature.melspectrogram(
            y=signal.astype(np.float32),
            sr=sr,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH,
            n_mels=n_mels,
            fmax=sr // 2,
        )
        return librosa.power_to_db(mel, ref=np.max).astype(np.float32)
    except Exception:
        mag = _stft_magnitude(signal)
        freqs = np.linspace(0, sr / 2, mag.shape[0])
        mel_edges = np.linspace(0, sr / 2, n_mels + 2)
        mel = np.zeros((n_mels, mag.shape[1]), dtype=np.float32)
        for i in range(n_mels):
            lo, mid, hi = mel_edges[i], mel_edges[i + 1], mel_edges[i + 2]
            weights = np.zeros_like(freqs)
            left = np.logical_and(freqs >= lo, freqs <= mid)
            right = np.logical_and(freqs > mid, freqs <= hi)
            if mid > lo:
                weights[left] = (freqs[left] - lo) / (mid - lo)
            if hi > mid:
                weights[right] = (hi - freqs[right]) / (hi - mid)
            denom = weights.sum()
            if denom > 0:
                mel[i] = (weights @ mag) / denom
        log_mel = np.log1p(mel)
        peak = np.max(np.abs(log_mel))
        if peak > 0:
            log_mel = log_mel / peak
        return log_mel.astype(np.float32)


def extract_mfcc_matrix(
    signal: np.ndarray,
    sr: int = TARGET_SR,
    n_mfcc: int = N_MFCC,
) -> np.ndarray:
    """MFCC matrix with shape (n_mfcc, time)."""
    try:
        import librosa

        return librosa.feature.mfcc(
            y=signal.astype(np.float32),
            sr=sr,
            n_mfcc=n_mfcc,
            n_fft=N_FFT,
            hop_length=HOP_LENGTH,
        ).astype(np.float32)
    except Exception:
        log_mel = extract_mel_spectrogram(signal, sr=sr, n_mels=max(n_mfcc * 2, 26))
        n_mels, n_frames = log_mel.shape
        n = np.arange(n_mels)[:, None]
        k = np.arange(n_mfcc)[None, :]
        dct = np.cos(np.pi * (n + 0.5) * k / n_mels).astype(np.float32)
        return (dct.T @ log_mel).astype(np.float32)


def extract_mfcc_vector(signal: np.ndarray, sr: int = TARGET_SR, n_mfcc: int = N_MFCC) -> np.ndarray:
    """1D tabular features for Decision Tree / SVM: MFCC mean+std, ZCR, RMS."""
    mfcc = extract_mfcc_matrix(signal, sr=sr, n_mfcc=n_mfcc)
    zcr = float(np.mean(np.diff(np.sign(signal)) != 0)) if len(signal) > 1 else 0.0
    rms = float(np.sqrt(np.mean(signal ** 2))) if len(signal) else 0.0
    centroid = float(np.mean(np.abs(np.fft.rfft(signal)))) if len(signal) else 0.0
    return np.concatenate(
        [
            mfcc.mean(axis=1),
            mfcc.std(axis=1),
            np.array([zcr, rms, centroid], dtype=np.float32),
        ]
    ).astype(np.float32)


def resize_spectrogram(spec: np.ndarray, height: int = 64, width: int = 64) -> np.ndarray:
    """Nearest-neighbor resize of a 2D spectrogram to a fixed CNN input size."""
    ys = np.linspace(0, spec.shape[0] - 1, height)
    xs = np.linspace(0, spec.shape[1] - 1, width)
    yi = np.round(ys).astype(int)
    xi = np.round(xs).astype(int)
    return spec[yi][:, xi].astype(np.float32)


def prepare_signal(
    payload: bytes,
    target_sr: int = TARGET_SR,
    window_seconds: float = WINDOW_SECONDS,
) -> dict[str, Any]:
    """Full inference preprocessing chain required by the assignment."""
    raw, orig_sr = load_wav_bytes(payload)
    resampled = resample_signal(raw, orig_sr, target_sr=target_sr)
    normalized = normalize_signal(resampled)
    windowed = window_signal(normalized, sr=target_sr, window_seconds=window_seconds)
    summary = extract_features(windowed, sr=target_sr)
    mfcc_vector = extract_mfcc_vector(windowed, sr=target_sr)
    mel = extract_mel_spectrogram(windowed, sr=target_sr)
    mel_image = resize_spectrogram(mel)
    detected = []
    if summary["zero_crossing_rate"] > 0.12:
        detected.append("high_zcr")
    if summary["rms_energy"] > 0.2:
        detected.append("elevated_energy")
    if float(mfcc_vector[0]) < 0:
        detected.append("low_mfcc0")
    return {
        "signal": windowed,
        "orig_sr": orig_sr,
        "target_sr": target_sr,
        "window_seconds": window_seconds,
        "summary": summary,
        "mfcc_vector": mfcc_vector,
        "mel_spectrogram": mel,
        "mel_image": mel_image,
        "detected_features": detected or ["s1_s2_window"],
    }
