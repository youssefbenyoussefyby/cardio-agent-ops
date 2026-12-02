import io

import librosa
import numpy as np
import pytest
import soundfile as sf
from src.preprocessor import (
    FEATURE_CONTRACT_VERSION,
    FEATURE_NAMES,
    N_FEATURES,
    FMAX_HZ,
    FMIN_HZ,
    HOP_LENGTH,
    N_FFT,
    N_MELS,
    TARGET_SR,
    FeatureContractError,
    bandpass_filter,
    condition_signal,
    extract_features,
    extract_mfcc_matrix,
    extract_mfcc_vector,
    load_wav_bytes,
    prepare_signal,
    vectorize_mfcc_matrix,
)


def _wav_bytes(samples, sample_rate, subtype="PCM_16"):
    buffer = io.BytesIO()
    sf.write(buffer, samples, sample_rate, format="WAV", subtype=subtype)
    return buffer.getvalue()


def test_feature_contract_names_and_parameters():
    assert FEATURE_CONTRACT_VERSION == "mfcc_mean_std_26_2k_v2"
    assert len(FEATURE_NAMES) == N_FEATURES == 26
    assert FEATURE_NAMES[0] == "mfcc_1_mean"
    assert FEATURE_NAMES[12] == "mfcc_13_mean"
    assert FEATURE_NAMES[13] == "mfcc_1_std"
    assert FEATURE_NAMES[-1] == "mfcc_13_std"
    # The brief mandates 2000 Hz; the mel bank covers only the PCG band.
    assert TARGET_SR == 2_000
    assert (N_FFT, HOP_LENGTH, N_MELS) == (256, 32, 64)
    assert FMIN_HZ == 20.0 and FMAX_HZ == 1_000.0


def test_vectorization_order_population_std_and_shape():
    matrix = np.arange(13 * 7, dtype=np.float32).reshape(13, 7)
    result = vectorize_mfcc_matrix(matrix)
    expected = np.concatenate([matrix.mean(axis=1), matrix.std(axis=1, ddof=0)])
    assert result.dtype == np.float32
    assert result.shape == (26,)
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("bad", [np.zeros(13), np.zeros((12, 30)), np.zeros((13, 0))])
def test_invalid_mfcc_matrix_is_rejected(bad):
    with pytest.raises(FeatureContractError):
        vectorize_mfcc_matrix(bad)


def test_extract_mfcc_vector_has_exactly_26_values():
    t = np.arange(TARGET_SR, dtype=np.float32) / TARGET_SR
    signal = (0.2 * np.sin(2 * np.pi * 80 * t)).astype(np.float32)
    matrix = extract_mfcc_matrix(signal)
    vector = extract_mfcc_vector(signal)
    assert matrix.shape[0] == 13
    assert vector.shape == (26,)
    np.testing.assert_array_equal(vector[:13], matrix.mean(axis=1))
    np.testing.assert_array_equal(vector[13:], matrix.std(axis=1, ddof=0))


def test_integer_stereo_pcm_is_scaled_before_downmix():
    frames = np.array([[16384, -16384], [8192, 0], [-32768, 32767]], dtype=np.int16)
    wav = _wav_bytes(frames, 8_000, subtype="PCM_16")
    mono, sample_rate = load_wav_bytes(wav)
    expected = frames.astype(np.float32) / 32768.0
    assert sample_rate == 8_000
    np.testing.assert_allclose(mono, expected.mean(axis=1), atol=1e-7)


def test_float_wav_is_not_peak_normalized_and_is_mono_averaged():
    frames = np.array([[0.2, 0.4], [-0.6, 0.2]], dtype=np.float32)
    mono, _ = load_wav_bytes(_wav_bytes(frames, 44_100, subtype="FLOAT"))
    np.testing.assert_allclose(mono, [0.3, -0.2], atol=1e-6)


def test_prepare_signal_matches_independent_reference():
    """prepare_signal == resample(2 kHz) -> band-pass -> peak-normalise -> librosa MFCC."""
    from scipy.signal import butter, sosfiltfilt

    sample_rate = 4_000  # PASCAL recordings are 4 kHz
    t = np.arange(2 * sample_rate, dtype=np.float32) / sample_rate
    mono = (0.25 * np.sin(2 * np.pi * 120 * t)).astype(np.float32)
    payload = _wav_bytes(mono, sample_rate, subtype="FLOAT")
    actual = prepare_signal(payload)

    reference, sr = librosa.load(io.BytesIO(payload), sr=2_000, mono=True, dtype=np.float32)
    sos = butter(4, (25.0, 400.0), btype="band", fs=2_000, output="sos")
    reference = sosfiltfilt(sos, reference.astype(np.float64)).astype(np.float32)
    reference = reference / np.max(np.abs(reference))
    reference_matrix = librosa.feature.mfcc(
        y=reference, sr=2_000, n_mfcc=13, n_fft=256, hop_length=32,
        n_mels=64, fmin=20.0, fmax=1_000.0,
    ).astype(np.float32)
    expected = np.concatenate(
        [reference_matrix.mean(axis=1), reference_matrix.std(axis=1, ddof=0)]
    ).astype(np.float32)
    assert actual["target_sr"] == 2_000
    assert actual["window_seconds"] is None
    assert actual["mfcc_vector"].shape == (26,)
    np.testing.assert_allclose(actual["mfcc_vector"], expected, rtol=1e-4, atol=1e-3)


def _heartbeat_like(sample_rate: int, seconds: float = 4.0) -> np.ndarray:
    """Band-limited bursts (S1/S2-like) with a 60 Hz and 150 Hz component."""
    t = np.arange(int(sample_rate * seconds), dtype=np.float64) / sample_rate
    envelope = np.zeros_like(t)
    for beat in np.arange(0.2, seconds - 0.3, 0.8):
        envelope += np.exp(-((t - beat) ** 2) / (2 * 0.02**2))
        envelope += 0.6 * np.exp(-((t - beat - 0.3) ** 2) / (2 * 0.015**2))
    return (envelope * (np.sin(2 * np.pi * 60 * t) + 0.5 * np.sin(2 * np.pi * 150 * t))).astype(np.float32)


def test_2khz_and_4khz_recordings_of_the_same_sound_give_close_features():
    """PhysioNet (2 kHz) and PASCAL (4 kHz) audio of one sound must look alike.

    Under the old 44.1 kHz contract the empty high-frequency bands made the
    features depend on the source sample rate; v2 must not.
    """
    v_2k = prepare_signal(_wav_bytes(_heartbeat_like(2_000), 2_000, "FLOAT"))["mfcc_vector"]
    v_4k = prepare_signal(_wav_bytes(_heartbeat_like(4_000), 4_000, "FLOAT"))["mfcc_vector"]
    relative = np.linalg.norm(v_2k - v_4k) / np.linalg.norm(v_2k)
    assert relative < 0.05, relative


def test_bandpass_keeps_heart_band_and_attenuates_out_of_band():
    t = np.arange(4 * TARGET_SR, dtype=np.float64) / TARGET_SR

    def gain(freq):
        tone = np.sin(2 * np.pi * freq * t).astype(np.float32)
        out = bandpass_filter(tone)
        middle = slice(TARGET_SR, 3 * TARGET_SR)  # ignore filter edges
        return float(np.std(out[middle]) / np.std(tone[middle]))

    assert gain(100.0) > 0.9   # S1/S2 band passes
    assert gain(800.0) < 0.05  # hiss above the PCG band is removed
    assert gain(5.0) < 0.05    # baseline drift is removed


def test_peak_normalisation_makes_features_gain_invariant():
    quiet = _heartbeat_like(2_000) * 0.05
    loud = _heartbeat_like(2_000) * 0.9
    a = condition_signal(quiet, 2_000)
    b = condition_signal(loud, 2_000)
    assert np.isclose(np.max(np.abs(a)), 1.0) and np.isclose(np.max(np.abs(b)), 1.0)
    np.testing.assert_allclose(a, b, atol=1e-5)


def test_bad_wav_is_rejected():
    with pytest.raises(ValueError, match="Could not decode WAV"):
        load_wav_bytes(b"not a wav")


def test_diagnostic_features_are_not_the_model_vector():
    signal = np.ones(TARGET_SR, dtype=np.float32) * 0.1
    details = extract_features(signal, sr=TARGET_SR)
    vector = extract_mfcc_vector(signal, sr=TARGET_SR)
    assert "rms_energy" in details and "zero_crossing_rate" in details
    assert vector.shape == (26,)


# ---------------------------------------------------------------------------
# Explanation-only acoustic descriptors
# ---------------------------------------------------------------------------
def _heartbeat(bpm: float, seconds: float = 12.0, sr: int = 2_000, murmur: bool = False) -> np.ndarray:
    rng = np.random.default_rng(3)
    t = np.arange(int(sr * seconds)) / sr
    x = np.zeros_like(t)
    for beat in np.arange(0.1, seconds - 0.5, 60.0 / bpm):
        x += np.exp(-((t - beat) ** 2) / (2 * 0.02**2)) * np.sin(2 * np.pi * 50 * t)
        x += 0.6 * np.exp(-((t - beat - 0.3) ** 2) / (2 * 0.015**2)) * np.sin(2 * np.pi * 70 * t)
        if murmur:
            window = (t > beat + 0.05) & (t < beat + 0.27)
            x[window] += 0.5 * rng.normal(0, 1, window.sum())
    return x / np.max(np.abs(x))


@pytest.mark.parametrize("bpm", [55, 72, 110])
def test_heart_rate_descriptor_tracks_the_beat(bpm):
    from src.preprocessor import acoustic_descriptors, bandpass_filter

    d = acoustic_descriptors(bandpass_filter(_heartbeat(bpm)))
    assert d["heart_rate_bpm"] == pytest.approx(bpm, abs=5)
    assert d["signal_quality"] == "ok"


def test_murmur_raises_high_band_energy_and_is_described():
    from src.preprocessor import HIGH_BAND_ELEVATED, acoustic_descriptors, bandpass_filter, describe_descriptors

    clean = acoustic_descriptors(bandpass_filter(_heartbeat(72)))
    noisy = acoustic_descriptors(bandpass_filter(_heartbeat(72, murmur=True)))
    assert noisy["high_band_energy_ratio"] > clean["high_band_energy_ratio"]
    assert noisy["high_band_energy_ratio"] >= HIGH_BAND_ELEVATED
    phrases = describe_descriptors(noisy)
    assert any(p.startswith("elevated high-frequency") for p in phrases)
    assert any("72 bpm" in p or "71 bpm" in p or "73 bpm" in p for p in phrases)


def test_silent_signal_has_no_rhythm():
    from src.preprocessor import acoustic_descriptors, describe_descriptors

    d = acoustic_descriptors(np.zeros(8_000, dtype=np.float32))
    assert d["signal_quality"] == "silent" and d["heart_rate_bpm"] is None
    assert "no regular heart rhythm detected" in describe_descriptors(d)


def test_prepare_signal_returns_descriptor_phrases():
    import io

    import soundfile as sf
    from src.preprocessor import prepare_signal

    buffer = io.BytesIO()
    sf.write(buffer, (0.5 * _heartbeat(72)).astype(np.float32), 2_000, format="WAV", subtype="PCM_16")
    prepared = prepare_signal(buffer.getvalue())
    assert prepared["summary"]["descriptors"]["heart_rate_bpm"] == pytest.approx(72, abs=5)
    assert any("bpm" in phrase for phrase in prepared["detected_features"])


def test_warm_up_runs_every_loaded_model():
    """The audio engine pre-compiles librosa/numba at start-up instead of on the first request."""
    from pathlib import Path

    from src import inference_server
    from src.inference import AudioEngine

    root = Path(__file__).resolve().parents[1]
    engine = AudioEngine(root / "models" / "cardio_model_26.onnx", root / "models" / "cardio_model_26.json",
                         load_variants=False)
    calls = []
    original = engine.analyze_wav

    def spy(payload, model_variant=None):
        calls.append(model_variant)
        return original(payload, model_variant=model_variant)

    engine.analyze_wav = spy
    assert inference_server.warm_up(engine) > 0
    assert calls == ["svm_rbf"]
