"""Tests for MFCC feature extraction and RAVDESS 7-class mapping."""

import numpy as np

from modules.emotion_classifier import EMOTIONS
from modules.mfcc_extraction import DEFAULT_FEATURE_CONFIG, extract_features, get_feature_names
from train_model import parse_ravdess_filename


def test_extract_features_dimensions_and_summary():
    sr = DEFAULT_FEATURE_CONFIG.sample_rate
    t = np.linspace(0, 1.5, int(sr * 1.5), endpoint=False)
    y = (0.4 * np.sin(2 * np.pi * 220 * t) + 0.1 * np.sin(2 * np.pi * 880 * t)).astype(np.float32)

    vec, matrices, summary = extract_features(y, sr, DEFAULT_FEATURE_CONFIG)
    expected_names = get_feature_names(DEFAULT_FEATURE_CONFIG)

    assert vec.ndim == 1
    assert vec.shape[0] == len(expected_names) == 368
    assert np.all(np.isfinite(vec))
    assert "mfcc" in matrices
    assert "mel_spec_db" in matrices
    assert "chroma" in matrices
    assert "zcr" in matrices
    assert "spectral_centroid" in matrices
    assert "spectral_rolloff" in matrices
    assert "rms" in matrices
    assert summary["feature_vector_length"] == 368


def test_ravdess_filename_parser_excludes_calm():
    # Calm ('02') must be excluded
    emo_calm, actor_calm = parse_ravdess_filename("03-01-02-01-01-01-01.wav")
    assert emo_calm is None
    assert actor_calm is None

    # Valid 7 classes
    codes = {
        "01": "Neutral",
        "03": "Happy",
        "04": "Sad",
        "05": "Angry",
        "06": "Fearful",
        "07": "Disgust",
        "08": "Surprised",
    }
    for code, expected in codes.items():
        emo, actor = parse_ravdess_filename(f"03-01-{code}-01-01-01-12.wav")
        assert emo == expected
        assert actor == 12
        assert emo in EMOTIONS
