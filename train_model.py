"""
RAVDESS Speech Emotion Recognition Training Pipeline.

Dataset:
    RAVDESS (Ryerson Audio-Visual Database of Emotional Speech and Song)
    https://zenodo.org/records/1188976

Note on Calm class:
    RAVDESS includes an 8th emotion class ('02' = Calm).
    Per project specification, Calm samples are excluded so the classifier is trained
    strictly on the 7 target emotions:
    Happy, Sad, Angry, Neutral, Fearful, Disgust, Surprised.
"""

import json
import os
import sys
from datetime import datetime, timezone
from typing import Dict, List, Tuple

import joblib
import numpy as np

from modules.audio_preprocessing import preprocess_audio
from modules.emotion_classifier import (
    EMOTIONS,
    RAVDESS_EMOTION_MAP,
    build_candidate_models,
    evaluate_classifier,
    split_actor_independent,
)
from modules.mfcc_extraction import DEFAULT_FEATURE_CONFIG, extract_features
from modules.visualization import generate_confusion_matrix_plot

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
MODEL_PATH = os.path.join(BASE_DIR, "models", "emotion_model.pkl")
METRICS_JSON_PATH = os.path.join(BASE_DIR, "models", "model_metrics.json")
CM_PLOT_PATH = os.path.join(BASE_DIR, "static", "plots", "confusion_matrix.png")


def print_dataset_instructions() -> None:
    """Explain clearly where to download and extract the RAVDESS dataset."""
    print("\n" + "=" * 72)
    print("RAVDESS DATASET NOT FOUND")
    print("=" * 72)
    print("To train the EMOTION AI speech emotion recognition model:")
    print("1. Download the RAVDESS Audio_Speech_Actors_01-24.zip dataset from:")
    print("   https://zenodo.org/records/1188976")
    print(f"2. Extract the Actor_01 ... Actor_24 folders into:\n   {DATASET_DIR}")
    print("   Expected structure:")
    print("   emotion-ai/dataset/Actor_01/03-01-01-01-01-01-01.wav")
    print("   emotion-ai/dataset/Actor_02/...")
    print("3. Run: python train_model.py")
    print("=" * 72 + "\n")


def parse_ravdess_filename(filename: str) -> Tuple[str | None, int | None]:
    """
    Parse RAVDESS filename convention:
    Modality-VocalChannel-Emotion-Intensity-Statement-Repetition-Actor.wav
    Returns (emotion_label, actor_id) or (None, None) if excluded/invalid.
    """
    stem = os.path.splitext(filename)[0]
    parts = stem.split("-")
    if len(parts) != 7:
        return None, None

    emotion_code = parts[2]
    actor_str = parts[6]

    # Exclude Calm ('02') and any non-target codes
    emotion_label = RAVDESS_EMOTION_MAP.get(emotion_code)
    if not emotion_label:
        return None, None

    try:
        actor_id = int(actor_str)
    except ValueError:
        actor_id = 0

    return emotion_label, actor_id


def load_ravdess_dataset(
    dataset_dir: str = DATASET_DIR,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, int]]:
    """Walk dataset_dir, validate audio, extract MFCC+spectral features, and return X, y, actors."""
    if not os.path.isdir(dataset_dir):
        return np.array([]), np.array([]), np.array([]), {}

    wav_files: List[str] = []
    for root, _, files in os.walk(dataset_dir):
        for fname in sorted(files):
            if fname.lower().endswith(".wav"):
                wav_files.append(os.path.join(root, fname))

    if not wav_files:
        return np.array([]), np.array([]), np.array([]), {}

    features_list: List[np.ndarray] = []
    labels_list: List[str] = []
    actors_list: List[int] = []
    skipped_calm = 0
    skipped_invalid = 0

    print(f"[INFO] Found {len(wav_files)} WAV files in {dataset_dir}. Extracting features...")

    for idx, fpath in enumerate(wav_files, start=1):
        fname = os.path.basename(fpath)
        parts = os.path.splitext(fname)[0].split("-")
        if len(parts) == 7 and parts[2] == "02":
            skipped_calm += 1
            continue

        emotion, actor_id = parse_ravdess_filename(fname)
        if emotion is None or actor_id is None:
            skipped_invalid += 1
            continue

        try:
            y_sig, sr, _, _ = preprocess_audio(
                fpath, target_sr=DEFAULT_FEATURE_CONFIG.sample_rate
            )
            vec, _, _ = extract_features(y_sig, sr, config=DEFAULT_FEATURE_CONFIG)
            features_list.append(vec)
            labels_list.append(emotion)
            actors_list.append(actor_id)
        except Exception as exc:
            skipped_invalid += 1
            print(f"[WARN] Skipping {fname}: {exc}")

        if idx % 150 == 0:
            print(f"[INFO] Processed {idx}/{len(wav_files)} files...")

    stats = {
        "total_wav_found": len(wav_files),
        "usable_samples": len(features_list),
        "excluded_calm_samples": skipped_calm,
        "skipped_invalid_samples": skipped_invalid,
    }

    if not features_list:
        return np.array([]), np.array([]), np.array([]), stats

    return (
        np.vstack(features_list),
        np.array(labels_list),
        np.array(actors_list),
        stats,
    )


def train_and_save(dataset_dir: str = DATASET_DIR, model_path: str = MODEL_PATH) -> int:
    """Execute end-to-end training, evaluation, and Joblib model persistence."""
    X, y, actors, dataset_stats = load_ravdess_dataset(dataset_dir)
    if X.size == 0:
        print_dataset_instructions()
        return 1

    print(
        f"[INFO] Loaded {dataset_stats['usable_samples']} usable samples "
        f"(excluded {dataset_stats['excluded_calm_samples']} Calm samples)."
    )

    X_train, X_test, y_train, y_test, actors_train, actors_test = split_actor_independent(
        X, y, actors, test_size=0.2, random_state=42
    )
    print(
        f"[INFO] Actor-independent split: {len(X_train)} train samples "
        f"({len(np.unique(actors_train))} actors) | "
        f"{len(X_test)} test samples ({len(np.unique(actors_test))} actors)"
    )

    candidates = build_candidate_models(random_state=42)
    best_name = None
    best_model = None
    best_metrics = None
    best_f1 = -1.0
    comparison = {}

    for name, pipeline in candidates.items():
        print(f"[INFO] Training {name}...")
        pipeline.fit(X_train, y_train)
        metrics = evaluate_classifier(pipeline, X_test, y_test, labels=EMOTIONS)
        comparison[name] = {
            "accuracy": metrics["accuracy"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1_score": metrics["f1_score"],
        }
        print(
            f"[RESULT] {name} -> Accuracy: {metrics['accuracy']}% | "
            f"Macro F1: {metrics['f1_score']}%"
        )
        if metrics["f1_score"] > best_f1:
            best_f1 = metrics["f1_score"]
            best_name = name
            best_model = pipeline
            best_metrics = metrics

    assert best_model is not None and best_metrics is not None and best_name is not None

    trained_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    training_info = {
        "dataset": "RAVDESS (7-Class; Calm Excluded)",
        "split_strategy": "Actor-Independent GroupShuffleSplit (80/20)",
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "train_actors": [int(a) for a in sorted(np.unique(actors_train))],
        "test_actors": [int(a) for a in sorted(np.unique(actors_test))],
        "feature_vector_length": int(X.shape[1]),
        "candidate_comparison": comparison,
        **dataset_stats,
    }

    bundle = {
        "model": best_model,
        "model_name": best_name,
        "model_version": "1.0.0",
        "emotions": EMOTIONS,
        "feature_config": DEFAULT_FEATURE_CONFIG.to_dict(),
        "metrics": best_metrics,
        "training_info": training_info,
        "trained_at": trained_at,
    }

    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(bundle, model_path)
    print(f"[INFO] Saved trained model bundle to: {model_path}")

    with open(METRICS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(
            {
                "model_name": best_name,
                "trained_at": trained_at,
                "training_info": training_info,
                "metrics": best_metrics,
            },
            f,
            indent=2,
        )

    generate_confusion_matrix_plot(
        best_metrics["confusion_matrix"], best_metrics["labels"], CM_PLOT_PATH
    )
    print(f"[INFO] Saved confusion matrix plot to: {CM_PLOT_PATH}")
    print(f"[DONE] Best model: {best_name} (Accuracy: {best_metrics['accuracy']}%)")
    return 0


if __name__ == "__main__":
    sys.exit(train_and_save())
