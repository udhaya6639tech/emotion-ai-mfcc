"""Trained model loading and real-time speech emotion prediction."""

import os
from typing import Any, Dict, Optional

import joblib
import numpy as np

from modules.audio_preprocessing import preprocess_audio
from modules.emotion_classifier import EMOTION_METADATA, EMOTIONS
from modules.mfcc_extraction import DEFAULT_FEATURE_CONFIG, FeatureConfig, extract_features

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODEL_PATH = os.path.join(BASE_DIR, "models", "emotion_model.pkl")

_MODEL_CACHE: Optional[Dict[str, Any]] = None


class ModelNotTrainedError(RuntimeError):
    """Raised when prediction is requested before the ML model is trained."""


def load_model_bundle(model_path: Optional[str] = None, force_reload: bool = False) -> Dict[str, Any]:
    """Load the Joblib-serialized model bundle from disk."""
    global _MODEL_CACHE
    resolved_path = model_path or DEFAULT_MODEL_PATH
    if _MODEL_CACHE is not None and not force_reload and resolved_path == DEFAULT_MODEL_PATH:
        return _MODEL_CACHE

    if not os.path.isfile(resolved_path):
        raise ModelNotTrainedError(
            "Model training required – Please configure the RAVDESS dataset and run train_model.py."
        )

    bundle = joblib.load(resolved_path)
    if not isinstance(bundle, dict) or "model" not in bundle:
        raise ModelNotTrainedError("Invalid model artifact format. Please retrain using train_model.py.")

    if resolved_path == DEFAULT_MODEL_PATH:
        _MODEL_CACHE = bundle
    return bundle


def is_model_available(model_path: Optional[str] = None) -> bool:
    """Return True if a trained model file exists and loads cleanly."""
    try:
        load_model_bundle(model_path)
        return True
    except Exception:
        return False


def get_model_status(model_path: Optional[str] = None) -> Dict[str, Any]:
    """Return model status and metadata without fabricating metrics."""
    resolved_path = model_path or DEFAULT_MODEL_PATH
    if not os.path.isfile(resolved_path):
        return {
            "trained": False,
            "status": "Setup Required",
            "message": "Model training required – Please configure the RAVDESS dataset.",
            "model_name": None,
            "model_version": None,
            "emotions": EMOTIONS,
            "dataset": "RAVDESS (7 emotions; Calm excluded)",
            "trained_at": None,
        }

    bundle = load_model_bundle(resolved_path)
    return {
        "trained": True,
        "status": "Ready",
        "message": "Trained speech emotion classifier loaded and ready.",
        "model_name": bundle.get("model_name", "Trained ML Classifier"),
        "model_version": bundle.get("model_version", "1.0.0"),
        "emotions": bundle.get("emotions", EMOTIONS),
        "dataset": bundle.get("dataset", "RAVDESS (7 emotions; Calm excluded)"),
        "trained_at": bundle.get("trained_at"),
        "feature_config": bundle.get("feature_config", DEFAULT_FEATURE_CONFIG.to_dict()),
        "training_info": bundle.get("training_info", {}),
    }


def get_model_performance(model_path: Optional[str] = None) -> Dict[str, Any]:
    """Return actual evaluation metrics saved during model training."""
    resolved_path = model_path or DEFAULT_MODEL_PATH
    if not os.path.isfile(resolved_path):
        return {
            "trained": False,
            "message": "Model training required – Please configure the RAVDESS dataset.",
        }

    bundle = load_model_bundle(resolved_path)
    metrics = bundle.get("metrics")
    if not metrics:
        return {
            "trained": False,
            "message": "Model metrics unavailable. Please retrain the model using train_model.py.",
        }

    return {
        "trained": True,
        "model_name": bundle.get("model_name"),
        "model_version": bundle.get("model_version", "1.0.0"),
        "trained_at": bundle.get("trained_at"),
        "training_info": bundle.get("training_info", {}),
        "metrics": metrics,
    }


def predict_emotion(
    audio_path: str,
    model_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Run full preprocessing, MFCC feature extraction, and trained ML classification.
    Never returns random or hardcoded predictions.
    """
    bundle = load_model_bundle(model_path)
    model = bundle["model"]
    fc_dict = bundle.get("feature_config", {})
    config = FeatureConfig(**fc_dict) if fc_dict else DEFAULT_FEATURE_CONFIG

    y, sr, raw_duration, processed_duration = preprocess_audio(
        audio_path, target_sr=config.sample_rate
    )
    feature_vector, matrices, feature_summary = extract_features(y, sr, config=config)

    X = feature_vector.reshape(1, -1)
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)[0]
        classes = list(model.classes_)
    else:
        pred = model.predict(X)[0]
        classes = list(getattr(model, "classes_", EMOTIONS))
        proba = np.array([1.0 if c == pred else 0.0 for c in classes], dtype=float)

    prob_map: Dict[str, float] = {}
    for emotion in EMOTIONS:
        if emotion in classes:
            idx = classes.index(emotion)
            prob_map[emotion] = round(float(proba[idx]) * 100.0, 2)
        else:
            prob_map[emotion] = 0.0

    # Determine top emotion from actual probabilities
    predicted_emotion = max(prob_map, key=lambda k: prob_map[k])
    confidence = prob_map[predicted_emotion]
    meta = EMOTION_METADATA.get(predicted_emotion, {})

    return {
        "predicted_emotion": predicted_emotion,
        "confidence": confidence,
        "color": meta.get("color", "#38BDF8"),
        "icon": meta.get("icon", "fa-wave-square"),
        "description": meta.get("description", ""),
        "probabilities": prob_map,
        "audio_duration": round(raw_duration, 2),
        "processed_duration": round(processed_duration, 2),
        "model_name": bundle.get("model_name", "Trained ML Classifier"),
        "model_version": bundle.get("model_version", "1.0.0"),
        "feature_extraction_status": "Completed (MFCC + Spectral + Energy)",
        "feature_summary": feature_summary,
        "signal_data": {"y": y, "sr": sr, "matrices": matrices},
        "caveat": (
            "Model confidence reflects acoustic pattern similarity in the trained classifier, "
            "not certainty about a speaker's actual internal feelings."
        ),
    }
