"""MFCC and acoustic feature extraction using Librosa."""

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Tuple

import librosa
import numpy as np


@dataclass(frozen=True)
class FeatureConfig:
    """Configuration shared between model training and real-time inference."""

    sample_rate: int = 22050
    n_mfcc: int = 40
    n_fft: int = 2048
    hop_length: int = 512
    win_length: int = 2048
    window: str = "hann"
    n_mels: int = 128
    fmin: int = 20
    fmax: int = 8000

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


DEFAULT_FEATURE_CONFIG = FeatureConfig()


def get_feature_names(config: FeatureConfig = DEFAULT_FEATURE_CONFIG) -> List[str]:
    """Return ordered feature names matching the aggregated fixed-length vector."""
    names: List[str] = []
    for i in range(1, config.n_mfcc + 1):
        names.append(f"mfcc_{i}_mean")
    for i in range(1, config.n_mfcc + 1):
        names.append(f"mfcc_{i}_std")
    for i in range(1, config.n_mels + 1):
        names.append(f"mel_{i}_mean")
    for i in range(1, config.n_mels + 1):
        names.append(f"mel_{i}_std")
    for i in range(1, 13):
        names.append(f"chroma_{i}_mean")
    for i in range(1, 13):
        names.append(f"chroma_{i}_std")
    names.extend(
        [
            "zcr_mean",
            "zcr_std",
            "spectral_centroid_mean",
            "spectral_centroid_std",
            "spectral_rolloff_mean",
            "spectral_rolloff_std",
            "rms_mean",
            "rms_std",
        ]
    )
    return names


def extract_features(
    y: np.ndarray,
    sr: int,
    config: FeatureConfig = DEFAULT_FEATURE_CONFIG,
) -> Tuple[np.ndarray, Dict[str, np.ndarray], Dict[str, Any]]:
    """
    Extract MFCC and spectral/energy features following the SER pipeline:
    Framing & Windowing -> FFT -> Mel Filter Bank -> Log Transform -> DCT (MFCC) -> Aggregation.

    Returns:
        feature_vector: 1D numpy float32 array of shape (368,)
        matrices: dict of 2D/1D frame-level arrays for visualization
        summary: human-readable feature summary dictionary
    """
    # 1. STFT (Framing + Hann Windowing + FFT)
    stft_complex = librosa.stft(
        y,
        n_fft=config.n_fft,
        hop_length=config.hop_length,
        win_length=config.win_length,
        window=config.window,
    )
    power_spec = np.abs(stft_complex) ** 2

    # 2. Mel Filter Bank + Logarithmic Transformation
    mel_spec = librosa.feature.melspectrogram(
        S=power_spec,
        sr=sr,
        n_mels=config.n_mels,
        fmin=config.fmin,
        fmax=config.fmax,
    )
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)

    # 3. Discrete Cosine Transform (DCT) -> MFCC coefficients
    mfcc = librosa.feature.mfcc(S=mel_spec_db, n_mfcc=config.n_mfcc)

    # 4. Zero Crossing Rate
    zcr = librosa.feature.zero_crossing_rate(
        y, frame_length=config.win_length, hop_length=config.hop_length
    )

    # 5. Spectral Centroid
    spectral_centroid = librosa.feature.spectral_centroid(
        S=np.abs(stft_complex), sr=sr
    )

    # 6. Spectral Rolloff
    spectral_rolloff = librosa.feature.spectral_rolloff(
        S=np.abs(stft_complex), sr=sr
    )

    # 7. Chroma STFT
    chroma = librosa.feature.chroma_stft(S=power_spec, sr=sr)

    # 8. RMS Energy
    rms = librosa.feature.rms(
        y=y, frame_length=config.win_length, hop_length=config.hop_length
    )

    # Statistical aggregation (mean and std) for fixed-length vector
    mfcc_mean = np.mean(mfcc, axis=1)
    mfcc_std = np.std(mfcc, axis=1)
    mel_mean = np.mean(mel_spec_db, axis=1)
    mel_std = np.std(mel_spec_db, axis=1)
    chroma_mean = np.mean(chroma, axis=1)
    chroma_std = np.std(chroma, axis=1)
    zcr_mean = np.array([float(np.mean(zcr))])
    zcr_std = np.array([float(np.std(zcr))])
    centroid_mean = np.array([float(np.mean(spectral_centroid))])
    centroid_std = np.array([float(np.std(spectral_centroid))])
    rolloff_mean = np.array([float(np.mean(spectral_rolloff))])
    rolloff_std = np.array([float(np.std(spectral_rolloff))])
    rms_mean = np.array([float(np.mean(rms))])
    rms_std = np.array([float(np.std(rms))])

    feature_vector = np.concatenate(
        [
            mfcc_mean,
            mfcc_std,
            mel_mean,
            mel_std,
            chroma_mean,
            chroma_std,
            zcr_mean,
            zcr_std,
            centroid_mean,
            centroid_std,
            rolloff_mean,
            rolloff_std,
            rms_mean,
            rms_std,
        ]
    ).astype(np.float32)

    feature_vector = np.nan_to_num(feature_vector, nan=0.0, posinf=0.0, neginf=0.0)

    matrices = {
        "mfcc": mfcc,
        "mel_spec_db": mel_spec_db,
        "zcr": zcr[0],
        "spectral_centroid": spectral_centroid[0],
        "spectral_rolloff": spectral_rolloff[0],
        "chroma": chroma,
        "rms": rms[0],
    }

    summary = {
        "feature_vector_length": int(feature_vector.shape[0]),
        "n_mfcc": config.n_mfcc,
        "n_mels": config.n_mels,
        "sample_rate": sr,
        "frames": int(mfcc.shape[1]),
        "mfcc_1_mean": round(float(mfcc_mean[0]), 4),
        "mfcc_2_mean": round(float(mfcc_mean[1]), 4),
        "mfcc_3_mean": round(float(mfcc_mean[2]), 4),
        "zcr_mean": round(float(zcr_mean[0]), 5),
        "zcr_std": round(float(zcr_std[0]), 5),
        "spectral_centroid_mean_hz": round(float(centroid_mean[0]), 2),
        "spectral_rolloff_mean_hz": round(float(rolloff_mean[0]), 2),
        "rms_energy_mean": round(float(rms_mean[0]), 5),
        "mel_spec_mean_db": round(float(np.mean(mel_spec_db)), 2),
        "chroma_mean": round(float(np.mean(chroma)), 4),
    }

    return feature_vector, matrices, summary
