"""Matplotlib visualization generator for audio, MFCC, and model evaluation plots."""

import os
from typing import Any, Dict, List

import librosa
import librosa.display
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DARK_BG = "#0B1120"
PANEL_BG = "#111827"
TEXT_COLOR = "#E2E8F0"
GRID_COLOR = "#1E293B"
ACCENT_BLUE = "#38BDF8"
ACCENT_PURPLE = "#A855F7"
ACCENT_PINK = "#EC4899"
ACCENT_EMERALD = "#34D399"


def _apply_dark_style(fig: plt.Figure, ax: plt.Axes) -> None:
    fig.patch.set_facecolor(DARK_BG)
    ax.set_facecolor(PANEL_BG)
    ax.tick_params(colors=TEXT_COLOR, labelsize=9)
    ax.xaxis.label.set_color(TEXT_COLOR)
    ax.yaxis.label.set_color(TEXT_COLOR)
    ax.title.set_color("#F8FAFC")
    for spine in ax.spines.values():
        spine.set_color(GRID_COLOR)
    ax.grid(color=GRID_COLOR, linestyle="--", linewidth=0.6, alpha=0.7)


def generate_audio_visualizations(
    y: np.ndarray,
    sr: int,
    matrices: Dict[str, np.ndarray],
    output_dir: str,
    url_prefix: str,
    hop_length: int = 512,
) -> Dict[str, str]:
    """
    Generate all 7 required acoustic visualizations from real audio features:
    1. Audio waveform
    2. MFCC heatmap
    3. Mel spectrogram
    4. Spectral centroid
    5. Zero crossing rate
    6. RMS energy
    7. Chroma STFT
    """
    os.makedirs(output_dir, exist_ok=True)
    plots: Dict[str, str] = {}

    # 1. Audio Waveform
    fig, ax = plt.subplots(figsize=(8, 3.2), dpi=130)
    _apply_dark_style(fig, ax)
    times = np.linspace(0, len(y) / sr, num=len(y))
    ax.plot(times, y, color=ACCENT_BLUE, linewidth=0.8)
    ax.fill_between(times, y, alpha=0.18, color=ACCENT_BLUE)
    ax.set_title("Audio Waveform (Preprocessed Speech Signal)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Normalized Amplitude")
    plt.tight_layout()
    waveform_path = os.path.join(output_dir, "waveform.png")
    fig.savefig(waveform_path, facecolor=DARK_BG)
    plt.close(fig)
    plots["waveform"] = f"{url_prefix}/waveform.png"

    # 2. MFCC Heatmap
    mfcc = matrices["mfcc"]
    fig, ax = plt.subplots(figsize=(8, 3.4), dpi=130)
    _apply_dark_style(fig, ax)
    img = librosa.display.specshow(
        mfcc, x_axis="time", sr=sr, hop_length=hop_length, ax=ax, cmap="magma"
    )
    cbar = fig.colorbar(img, ax=ax, format="%+2.0f")
    cbar.ax.yaxis.set_tick_params(color=TEXT_COLOR)
    plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color=TEXT_COLOR)
    ax.set_title("MFCC Heatmap (40 Mel-Frequency Cepstral Coefficients)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("MFCC Coefficient Index")
    plt.tight_layout()
    mfcc_path = os.path.join(output_dir, "mfcc_heatmap.png")
    fig.savefig(mfcc_path, facecolor=DARK_BG)
    plt.close(fig)
    plots["mfcc_heatmap"] = f"{url_prefix}/mfcc_heatmap.png"

    # 3. Mel Spectrogram
    mel_db = matrices["mel_spec_db"]
    fig, ax = plt.subplots(figsize=(8, 3.4), dpi=130)
    _apply_dark_style(fig, ax)
    img = librosa.display.specshow(
        mel_db,
        x_axis="time",
        y_axis="mel",
        sr=sr,
        hop_length=hop_length,
        ax=ax,
        cmap="viridis",
    )
    cbar = fig.colorbar(img, ax=ax, format="%+2.0f dB")
    cbar.ax.yaxis.set_tick_params(color=TEXT_COLOR)
    plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color=TEXT_COLOR)
    ax.set_title("Mel Spectrogram (Log-Power dB)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Frequency (Hz)")
    plt.tight_layout()
    mel_path = os.path.join(output_dir, "mel_spectrogram.png")
    fig.savefig(mel_path, facecolor=DARK_BG)
    plt.close(fig)
    plots["mel_spectrogram"] = f"{url_prefix}/mel_spectrogram.png"

    # Frame time axis for 1D frame-level features
    frames = np.arange(len(matrices["zcr"]))
    frame_times = librosa.frames_to_time(frames, sr=sr, hop_length=hop_length)

    # 4. Spectral Centroid
    fig, ax = plt.subplots(figsize=(8, 3.0), dpi=130)
    _apply_dark_style(fig, ax)
    ax.plot(frame_times, matrices["spectral_centroid"], color=ACCENT_PURPLE, linewidth=1.6)
    ax.fill_between(frame_times, matrices["spectral_centroid"], alpha=0.2, color=ACCENT_PURPLE)
    ax.set_title("Spectral Centroid (Center of Mass of Spectrum)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Frequency (Hz)")
    plt.tight_layout()
    centroid_path = os.path.join(output_dir, "spectral_centroid.png")
    fig.savefig(centroid_path, facecolor=DARK_BG)
    plt.close(fig)
    plots["spectral_centroid"] = f"{url_prefix}/spectral_centroid.png"

    # 5. Zero Crossing Rate
    fig, ax = plt.subplots(figsize=(8, 3.0), dpi=130)
    _apply_dark_style(fig, ax)
    ax.plot(frame_times, matrices["zcr"], color=ACCENT_PINK, linewidth=1.5)
    ax.fill_between(frame_times, matrices["zcr"], alpha=0.2, color=ACCENT_PINK)
    ax.set_title("Zero Crossing Rate (ZCR)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Crossing Rate")
    plt.tight_layout()
    zcr_path = os.path.join(output_dir, "zero_crossing_rate.png")
    fig.savefig(zcr_path, facecolor=DARK_BG)
    plt.close(fig)
    plots["zero_crossing_rate"] = f"{url_prefix}/zero_crossing_rate.png"

    # 6. RMS Energy
    fig, ax = plt.subplots(figsize=(8, 3.0), dpi=130)
    _apply_dark_style(fig, ax)
    ax.plot(frame_times, matrices["rms"], color=ACCENT_EMERALD, linewidth=1.6)
    ax.fill_between(frame_times, matrices["rms"], alpha=0.2, color=ACCENT_EMERALD)
    ax.set_title("RMS Energy Envelope", fontsize=11, fontweight="bold")
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("RMS Amplitude")
    plt.tight_layout()
    rms_path = os.path.join(output_dir, "rms_energy.png")
    fig.savefig(rms_path, facecolor=DARK_BG)
    plt.close(fig)
    plots["rms_energy"] = f"{url_prefix}/rms_energy.png"

    # 7. Chroma STFT
    fig, ax = plt.subplots(figsize=(8, 3.4), dpi=130)
    _apply_dark_style(fig, ax)
    img = librosa.display.specshow(
        matrices["chroma"],
        y_axis="chroma",
        x_axis="time",
        sr=sr,
        hop_length=hop_length,
        ax=ax,
        cmap="coolwarm",
    )
    cbar = fig.colorbar(img, ax=ax)
    cbar.ax.yaxis.set_tick_params(color=TEXT_COLOR)
    plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color=TEXT_COLOR)
    ax.set_title("Chroma STFT Feature Visualization (12 Pitch Classes)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Pitch Class")
    plt.tight_layout()
    chroma_path = os.path.join(output_dir, "chroma.png")
    fig.savefig(chroma_path, facecolor=DARK_BG)
    plt.close(fig)
    plots["chroma"] = f"{url_prefix}/chroma.png"

    return plots


def generate_confusion_matrix_plot(
    cm: List[List[int]],
    labels: List[str],
    output_path: str,
) -> str:
    """Render a Matplotlib confusion matrix image from actual test evaluation."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cm_arr = np.array(cm)

    fig, ax = plt.subplots(figsize=(7.5, 6), dpi=130)
    _apply_dark_style(fig, ax)
    ax.grid(False)

    im = ax.imshow(cm_arr, interpolation="nearest", cmap="Purples")
    cbar = fig.colorbar(im, ax=ax)
    cbar.ax.yaxis.set_tick_params(color=TEXT_COLOR)
    plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color=TEXT_COLOR)

    ax.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        title="Confusion Matrix (Held-Out Actor-Independent Test Set)",
        ylabel="Actual Emotion",
        xlabel="Predicted Emotion",
    )
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")

    thresh = cm_arr.max() / 2.0 if cm_arr.size else 0
    for i in range(cm_arr.shape[0]):
        for j in range(cm_arr.shape[1]):
            ax.text(
                j,
                i,
                format(cm_arr[i, j], "d"),
                ha="center",
                va="center",
                color="#0F172A" if cm_arr[i, j] > thresh else "#F8FAFC",
                fontweight="bold",
                fontsize=9,
            )

    plt.tight_layout()
    fig.savefig(output_path, facecolor=DARK_BG)
    plt.close(fig)
    return output_path
