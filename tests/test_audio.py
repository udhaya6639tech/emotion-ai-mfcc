"""Tests for audio validation and preprocessing."""

import numpy as np
import pytest
import soundfile as sf

from modules.audio_preprocessing import (
    SAMPLE_RATE,
    AudioValidationError,
    preprocess_audio,
    validate_audio_file,
)


def _write_sine_wav(path: str, duration: float = 1.2, freq: float = 440.0, sr: int = SAMPLE_RATE) -> None:
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    signal = (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    sf.write(path, signal, sr, subtype="PCM_16")


def test_validate_audio_file_valid(tmp_path):
    wav_path = tmp_path / "sample.wav"
    _write_sine_wav(str(wav_path))
    info = validate_audio_file(str(wav_path))
    assert info["extension"] == "wav"
    assert info["file_size"] > 0


def test_validate_audio_file_invalid_extension(tmp_path):
    bad_path = tmp_path / "notes.txt"
    bad_path.write_text("not audio")
    with pytest.raises(AudioValidationError):
        validate_audio_file(str(bad_path))


def test_validate_audio_file_empty(tmp_path):
    empty_wav = tmp_path / "empty.wav"
    empty_wav.write_bytes(b"")
    with pytest.raises(AudioValidationError):
        validate_audio_file(str(empty_wav))


def test_preprocess_audio_normalizes_and_resamples(tmp_path):
    wav_path = tmp_path / "speech.wav"
    _write_sine_wav(str(wav_path), duration=1.5, sr=16000)
    y, sr, raw_dur, proc_dur = preprocess_audio(str(wav_path))
    assert sr == SAMPLE_RATE
    assert raw_dur == pytest.approx(1.5, abs=0.05)
    assert proc_dur > 0.2
    assert float(np.max(np.abs(y))) == pytest.approx(1.0, abs=1e-4)
