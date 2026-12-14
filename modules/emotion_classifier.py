"""Emotion taxonomy, RAVDESS mapping, and Scikit-learn classifier training utilities."""

from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# Exact 7 required emotions (Calm from RAVDESS is intentionally excluded)
EMOTIONS: List[str] = [
    "Happy",
    "Sad",
    "Angry",
    "Neutral",
    "Fearful",
    "Disgust",
    "Surprised",
]

# RAVDESS filename 3rd field emotion code -> Label
# Code '02' is 'Calm' and is excluded from the 7-class SER task.
RAVDESS_EMOTION_MAP: Dict[str, str] = {
    "01": "Neutral",
    "03": "Happy",
    "04": "Sad",
    "05": "Angry",
    "06": "Fearful",
    "07": "Disgust",
    "08": "Surprised",
}

EMOTION_METADATA: Dict[str, Dict[str, str]] = {
    "Happy": {
        "color": "#FACC15",
        "color_name": "Yellow",
        "icon": "fa-face-smile-beam",
        "description": "Elevated vocal pitch, brighter spectral centroid, and energetic prosody.",
    },
    "Sad": {
        "color": "#3B82F6",
        "color_name": "Blue",
        "icon": "fa-face-sad-tear",
        "description": "Lowered vocal energy, slower speech cadence, and subdued high-frequency harmonics.",
    },
    "Angry": {
        "color": "#EF4444",
        "color_name": "Red",
        "icon": "fa-face-angry",
        "description": "High RMS energy, sharper spectral rolloff, and strong high-frequency emphasis.",
    },
    "Neutral": {
        "color": "#94A3B8",
        "color_name": "Grey",
        "icon": "fa-face-meh",
        "description": "Balanced pitch contour, steady energy envelope, and moderate spectral spread.",
    },
    "Fearful": {
        "color": "#A855F7",
        "color_name": "Purple",
        "icon": "fa-face-flushed",
        "description": "Elevated pitch variability, tense vocal tract formants, and rapid energy shifts.",
    },
    "Disgust": {
        "color": "#22C55E",
        "color_name": "Green",
        "icon": "fa-face-grimace",
        "description": "Distinctive mid-frequency formant damping and irregular spectral envelope.",
    },
    "Surprised": {
        "color": "#F97316",
        "color_name": "Orange",
        "icon": "fa-face-surprise",
        "description": "Sudden energy onset, sharp pitch rise, and wide spectral bandwidth.",
    },
}


def build_candidate_models(random_state: int = 42) -> Dict[str, Pipeline]:
    """Build candidate Scikit-learn classification pipelines."""
    svm_pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "classifier",
                SVC(
                    kernel="rbf",
                    C=10.0,
                    gamma="scale",
                    probability=True,
                    class_weight="balanced",
                    random_state=random_state,
                ),
            ),
        ]
    )

    rf_pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=None,
                    min_samples_split=3,
                    class_weight="balanced",
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    return {
        "Support Vector Machine (RBF Kernel)": svm_pipeline,
        "Random Forest Classifier": rf_pipeline,
    }


def split_actor_independent(
    X: np.ndarray,
    y: np.ndarray,
    actors: np.ndarray,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Perform actor-independent (group-aware) train/test split to prevent speaker leakage.
    Falls back to stratified split only if fewer than 2 unique actors are present.
    """
    unique_actors = np.unique(actors)
    if len(unique_actors) >= 2:
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
        train_idx, test_idx = next(splitter.split(X, y, groups=actors))
        return (
            X[train_idx],
            X[test_idx],
            y[train_idx],
            y[test_idx],
            actors[train_idx],
            actors[test_idx],
        )

    from sklearn.model_selection import train_test_split

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    return X_train, X_test, y_train, y_test, actors[: len(X_train)], actors[: len(X_test)]


def evaluate_classifier(
    model: Pipeline,
    X_test: np.ndarray,
    y_test: np.ndarray,
    labels: List[str] = EMOTIONS,
) -> Dict[str, Any]:
    """Compute real evaluation metrics on the held-out test set."""
    y_pred = model.predict(X_test)

    acc = float(accuracy_score(y_test, y_pred))
    precision_macro = float(precision_score(y_test, y_pred, labels=labels, average="macro", zero_division=0))
    recall_macro = float(recall_score(y_test, y_pred, labels=labels, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_test, y_pred, labels=labels, average="macro", zero_division=0))

    cm = confusion_matrix(y_test, y_pred, labels=labels).tolist()
    report_dict = classification_report(
        y_test, y_pred, labels=labels, output_dict=True, zero_division=0
    )

    per_class = []
    for emotion in labels:
        stats = report_dict.get(emotion, {})
        per_class.append(
            {
                "emotion": emotion,
                "precision": round(float(stats.get("precision", 0.0)) * 100, 2),
                "recall": round(float(stats.get("recall", 0.0)) * 100, 2),
                "f1_score": round(float(stats.get("f1-score", 0.0)) * 100, 2),
                "support": int(stats.get("support", 0)),
            }
        )

    return {
        "accuracy": round(acc * 100, 2),
        "precision": round(precision_macro * 100, 2),
        "recall": round(recall_macro * 100, 2),
        "f1_score": round(f1_macro * 100, 2),
        "labels": labels,
        "confusion_matrix": cm,
        "per_class_metrics": per_class,
        "classification_report": report_dict,
    }
