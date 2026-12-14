"""Tests for Flask API endpoints, SQLite persistence, and PDF report generation."""

import io
import os

import joblib
import numpy as np
import soundfile as sf
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import app as flask_app
from modules.emotion_classifier import EMOTIONS
from modules.mfcc_extraction import DEFAULT_FEATURE_CONFIG
from modules.prediction import load_model_bundle


def _make_wav_bytes(duration: float = 1.0, freq: float = 330.0) -> bytes:
    sr = DEFAULT_FEATURE_CONFIG.sample_rate
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    y = (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, y, sr, format="WAV", subtype="PCM_16")
    buf.seek(0)
    return buf.read()


def test_health_and_pages():
    client = flask_app.app.test_client()
    assert client.get("/").status_code == 200
    health = client.get("/health")
    assert health.status_code == 200
    assert health.get_json()["status"] == "ok"
    assert client.get("/overview").status_code == 200
    assert client.get("/model-info").status_code == 200
    assert client.get("/model-performance").status_code == 200


def test_upload_and_end_to_end_pipeline(tmp_path, monkeypatch):
    # Isolate DB and model path for clean test
    test_db = str(tmp_path / "test_history.db")
    monkeypatch.setattr("modules.database.DEFAULT_DB_PATH", test_db)

    # Create a tiny trained scikit-learn SVC bundle on synthetic 368-dim vectors
    rng = np.random.default_rng(42)
    X_syn = rng.normal(size=(28, 368)).astype(np.float32)
    y_syn = np.array(EMOTIONS * 4)
    pipe = Pipeline([("scaler", StandardScaler()), ("classifier", SVC(probability=True, random_state=42))])
    pipe.fit(X_syn, y_syn)

    model_path = str(tmp_path / "emotion_model.pkl")
    joblib.dump(
        {
            "model": pipe,
            "model_name": "Support Vector Machine (RBF Kernel)",
            "model_version": "1.0.0-test",
            "emotions": EMOTIONS,
            "feature_config": DEFAULT_FEATURE_CONFIG.to_dict(),
            "metrics": {"accuracy": 85.0, "precision": 85.0, "recall": 85.0, "f1_score": 85.0, "per_class_metrics": []},
            "trained_at": "2026-12-14 00:00:00 UTC",
        },
        model_path,
    )
    monkeypatch.setattr("modules.prediction.DEFAULT_MODEL_PATH", model_path)
    load_model_bundle(model_path, force_reload=True)

    client = flask_app.app.test_client()
    wav_bytes = _make_wav_bytes()

    # 1. Upload
    up_res = client.post(
        "/upload",
        data={"audio": (io.BytesIO(wav_bytes), "test_speech.wav")},
        content_type="multipart/form-data",
    )
    assert up_res.status_code == 200
    up_json = up_res.get_json()
    assert up_json["audio_filename"] == "test_speech.wav"

    # 2. Analyze
    an_res = client.post(
        "/analyze",
        json={
            "stored_filename": up_json["stored_filename"],
            "audio_filename": up_json["audio_filename"],
            "source_type": "upload",
        },
    )
    assert an_res.status_code == 200
    an_json = an_res.get_json()
    assert an_json["predicted_emotion"] in EMOTIONS
    assert len(an_json["probabilities"]) == 7
    assert len(an_json["plots"]) == 7

    # 3. History & PDF Report
    hist_res = client.get("/history")
    assert hist_res.status_code == 200
    assert hist_res.get_json()["count"] >= 1

    pdf_res = client.get(f"/report/{an_json['id']}")
    assert pdf_res.status_code == 200
    assert pdf_res.data[:4] == b"%PDF"

    # 4. Clear history
    del_res = client.delete("/history")
    assert del_res.status_code == 200
