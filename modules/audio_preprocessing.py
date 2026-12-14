"""Audio validation, format conversion, and preprocessing for Speech Emotion Recognition."""

import os
import shutil
import subprocess
from typing import Tuple

import librosa
import numpy as np
import soundfile as sf

SAMPLE_RATE = 22050
MIN_DURATION_SEC = 0.25
MAX_DURATION_SEC = 60.0
MAX_FILE_SIZE_BYTES = 25 * 1024 * 1024  # 25 MB
ALLOWED_EXTENSIONS = {"wav", "mp3", "ogg", "flac", "m4a", "webm", "opus", "aac"}


class AudioValidationError(ValueError):
    """Raised when an uploaded or recorded audio file fails validation."""


def get_file_extension(filename: str) -> str:
    """Return lowercase file extension without leading dot."""
    if "." not in filename:
        return ""
    return filename.rsplit(".", 1)[1].strip().lower()


def validate_audio_file(file_path: str, original_filename: str | None = None) -> dict:
    """Validate audio file existence, extension, and size."""
    if not file_path or not os.path.isfile(file_path):
        raise AudioValidationError("Audio file does not exist.")

    file_size = os.path.getsize(file_path)
    if file_size == 0:
        raise AudioValidationError("Audio file is empty (0 bytes).")
    if file_size > MAX_FILE_SIZE_BYTES:
        raise AudioValidationError(
            f"Audio file exceeds maximum allowed size of {MAX_FILE_SIZE_BYTES // (1024 * 1024)} MB."
        )

    name_to_check = original_filename or os.path.basename(file_path)
    ext = get_file_extension(name_to_check)
    if ext not in ALLOWED_EXTENSIONS:
        raise AudioValidationError(
            f"Unsupported audio format '.{ext}'. Supported formats: {', '.join(sorted(ALLOWED_EXTENSIONS))}."
        )

    return {"file_size": file_size, "extension": ext}


def convert_to_wav_if_needed(input_path: str, output_wav_path: str) -> str:
    """Convert non-WAV audio (such as browser WebM/Opus or MP3) into standard PCM WAV."""
    ext = get_file_extension(input_path)
    if ext == "wav":
        try:
            data, sr = sf.read(input_path, dtype="float32")
            if data.size > 0:
                if input_path != output_wav_path:
                    sf.write(output_wav_path, data, sr, subtype="PCM_16")
                return output_wav_path
        except Exception:
            pass

    # Try librosa (uses soundfile or audioread)
    try:
        y, sr = librosa.load(input_path, sr=None, mono=True)
        if y.size > 0:
            sf.write(output_wav_path, y, sr, subtype="PCM_16")
            return output_wav_path
    except Exception:
        pass

    # Fallback to ffmpeg CLI if installed on the system
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        cmd = [
            ffmpeg_bin,
            "-y",
            "-i",
            input_path,
            "-ac",
            "1",
            "-ar",
            str(SAMPLE_RATE),
            "-sample_fmt",
            "s16",
            output_wav_path,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if result.returncode == 0 and os.path.isfile(output_wav_path) and os.path.getsize(output_wav_path) > 0:
            return output_wav_path

    raise AudioValidationError(
        "Unable to decode audio file. Please upload a valid WAV, MP3, OGG, FLAC, or WebM audio file "
        "(ensure ffmpeg is installed if using compressed browser formats)."
    )


def preprocess_audio(
    file_path: str,
    target_sr: int = SAMPLE_RATE,
    top_db: int = 25,
    pre_emphasis: float = 0.97,
) -> Tuple[np.ndarray, int, float, float]:
    """
    Load and preprocess an audio signal consistently for both training and inference.

    Steps:
    1. Load mono audio at target_sr
    2. Validate duration and non-empty signal
    3. Remove DC offset
    4. Trim leading/trailing silence (noise handling)
    5. Apply pre-emphasis filter
    6. Peak-normalize amplitude
    """
    try:
        y, sr = librosa.load(file_path, sr=target_sr, mono=True)
    except Exception as exc:
        raise AudioValidationError(f"Failed to load audio signal: {exc}") from exc

    if y is None or y.size == 0:
        raise AudioValidationError("Audio signal contains no samples.")

    if not np.all(np.isfinite(y)):
        y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)

    raw_duration = float(len(y) / sr)
    if raw_duration < MIN_DURATION_SEC:
        raise AudioValidationError(
            f"Audio is too short ({raw_duration:.2f}s). Minimum duration is {MIN_DURATION_SEC:.2f}s."
        )
    if raw_duration > MAX_DURATION_SEC:
        y = y[: int(MAX_DURATION_SEC * sr)]
        raw_duration = float(len(y) / sr)

    # Remove DC offset
    y = y - float(np.mean(y))

    # Check if audio is completely silent
    if float(np.max(np.abs(y))) < 1e-6:
        raise AudioValidationError("Audio signal is silent or too quiet to analyze.")

    # Trim leading/trailing silence
    y_trimmed, _ = librosa.effects.trim(y, top_db=top_db)
    if len(y_trimmed) >= int(0.15 * sr):
        y = y_trimmed

    # Pre-emphasis filter to amplify higher-frequency speech formants
    if pre_emphasis > 0.0 and len(y) > 1:
        y = np.append(y[0], y[1:] - pre_emphasis * y[:-1]).astype(np.float32)

    # Peak normalization
    peak = float(np.max(np.abs(y)))
    if peak > 1e-8:
        y = (y / peak).astype(np.float32)

    processed_duration = float(len(y) / sr)
    return y, sr, raw_duration, processed_duration
