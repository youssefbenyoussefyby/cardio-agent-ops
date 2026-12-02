import io

import librosa
import numpy as np
import pytest
import soundfile as sf
from src.preprocessor import (
    FEATURE_CONTRACT_VERSION,
    FEATURE_NAMES,
    N_FEATURES,
    TARGET_SR,
    FeatureContractError,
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
    assert FEATURE_CONTRACT_VERSION == "mfcc_mean_std_26_v1"
    assert len(FEATURE_NAMES) == N_FEATURES == 26
    assert FEATURE_NAMES[0] == "mfcc_1_mean"
    assert FEATURE_NAMES[12] == "mfcc_13_mean"
    assert FEATURE_NAMES[13] == "mfcc_1_std"
    assert FEATURE_NAMES[-1] == "mfcc_13_std"
    assert TARGET_SR == 44_100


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


def test_prepare_signal_matches_librosa_sidecar_reference():
    sample_rate = 16_000
    t = np.arange(sample_rate, dtype=np.float32) / sample_rate
    mono = (0.25 * np.sin(2 * np.pi * 120 * t)).astype(np.float32)
    payload = _wav_bytes(mono, sample_rate, subtype="FLOAT")
    actual = prepare_signal(payload)
    reference_signal, sr = librosa.load(
        io.BytesIO(payload), sr=TARGET_SR, mono=True, dtype=np.float32
    )
    reference_matrix = librosa.feature.mfcc(
        y=reference_signal, sr=sr, n_mfcc=13, n_fft=2048, hop_length=512
    ).astype(np.float32)
    expected = np.concatenate(
        [reference_matrix.mean(axis=1), reference_matrix.std(axis=1, ddof=0)]
    ).astype(np.float32)
    assert actual["window_seconds"] is None
    assert actual["mfcc_vector"].shape == (26,)
    np.testing.assert_allclose(actual["mfcc_vector"], expected, rtol=1e-6, atol=1e-5)


def test_bad_wav_is_rejected():
    with pytest.raises(ValueError, match="Could not decode WAV"):
        load_wav_bytes(b"not a wav")


def test_diagnostic_features_are_not_the_model_vector():
    signal = np.ones(TARGET_SR, dtype=np.float32) * 0.1
    details = extract_features(signal, sr=TARGET_SR)
    vector = extract_mfcc_vector(signal, sr=TARGET_SR)
    assert "rms_energy" in details and "zero_crossing_rate" in details
    assert vector.shape == (26,)
