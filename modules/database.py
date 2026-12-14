"""SQLite database persistence for speech emotion analysis history."""

import json
import os
import sqlite3
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DB_PATH = os.path.join(BASE_DIR, "database", "history.db")


def _get_connection(db_path: Optional[str] = None) -> sqlite3.Connection:
    resolved_path = db_path or DEFAULT_DB_PATH
    os.makedirs(os.path.dirname(resolved_path), exist_ok=True)
    conn = sqlite3.connect(resolved_path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Optional[str] = None) -> None:
    """Create the analyses table if it does not already exist."""
    with _get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS analyses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                analysis_uid TEXT UNIQUE NOT NULL,
                audio_filename TEXT NOT NULL,
                stored_filename TEXT,
                source_type TEXT NOT NULL,
                predicted_emotion TEXT NOT NULL,
                confidence REAL NOT NULL,
                probabilities_json TEXT NOT NULL,
                features_json TEXT NOT NULL,
                audio_duration REAL NOT NULL,
                model_name TEXT NOT NULL,
                model_version TEXT NOT NULL,
                plots_json TEXT,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()


def insert_analysis(
    analysis_uid: str,
    audio_filename: str,
    stored_filename: str,
    source_type: str,
    predicted_emotion: str,
    confidence: float,
    probabilities: Dict[str, float],
    features: Dict[str, Any],
    audio_duration: float,
    model_name: str,
    model_version: str,
    plots: Dict[str, str],
    db_path: Optional[str] = None,
) -> int:
    """Insert a completed speech emotion analysis record and return its integer ID."""
    init_db(db_path)
    created_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    with _get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO analyses (
                analysis_uid, audio_filename, stored_filename, source_type,
                predicted_emotion, confidence, probabilities_json, features_json,
                audio_duration, model_name, model_version, plots_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                analysis_uid,
                audio_filename,
                stored_filename,
                source_type,
                predicted_emotion,
                float(confidence),
                json.dumps(probabilities),
                json.dumps(features),
                float(audio_duration),
                model_name,
                model_version,
                json.dumps(plots),
                created_at,
            ),
        )
        conn.commit()
        return int(cursor.lastrowid)


def _row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
    return {
        "id": row["id"],
        "analysis_uid": row["analysis_uid"],
        "audio_filename": row["audio_filename"],
        "stored_filename": row["stored_filename"],
        "source_type": row["source_type"],
        "predicted_emotion": row["predicted_emotion"],
        "confidence": row["confidence"],
        "probabilities": json.loads(row["probabilities_json"] or "{}"),
        "features": json.loads(row["features_json"] or "{}"),
        "audio_duration": row["audio_duration"],
        "model_name": row["model_name"],
        "model_version": row["model_version"],
        "plots": json.loads(row["plots_json"] or "{}"),
        "created_at": row["created_at"],
    }


def get_all_analyses(
    search: Optional[str] = None,
    emotion: Optional[str] = None,
    db_path: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Query saved analyses ordered newest-first, with optional search and emotion filters."""
    init_db(db_path)
    query = "SELECT * FROM analyses WHERE 1=1"
    params: List[Any] = []

    if search:
        query += " AND (audio_filename LIKE ? OR analysis_uid LIKE ? OR predicted_emotion LIKE ?)"
        like_term = f"%{search.strip()}%"
        params.extend([like_term, like_term, like_term])

    if emotion and emotion.lower() != "all":
        query += " AND LOWER(predicted_emotion) = LOWER(?)"
        params.append(emotion.strip())

    query += " ORDER BY id DESC"

    with _get_connection(db_path) as conn:
        rows = conn.execute(query, params).fetchall()
    return [_row_to_dict(r) for r in rows]


def get_analysis_by_id(analysis_id: int, db_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Fetch a single analysis record by integer ID."""
    init_db(db_path)
    with _get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM analyses WHERE id = ?", (analysis_id,)).fetchone()
    return _row_to_dict(row) if row else None


def get_latest_analysis(db_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Fetch the most recent analysis record."""
    init_db(db_path)
    with _get_connection(db_path) as conn:
        row = conn.execute("SELECT * FROM analyses ORDER BY id DESC LIMIT 1").fetchone()
    return _row_to_dict(row) if row else None


def delete_all_analyses(db_path: Optional[str] = None) -> int:
    """Clear all analysis records from SQLite and return count deleted."""
    init_db(db_path)
    with _get_connection(db_path) as conn:
        cursor = conn.execute("DELETE FROM analyses")
        conn.commit()
        return int(cursor.rowcount)


def get_overview_stats(emotions_list: List[str], db_path: Optional[str] = None) -> Dict[str, Any]:
    """Compute real overview statistics directly from SQLite records."""
    init_db(db_path)
    with _get_connection(db_path) as conn:
        total = conn.execute("SELECT COUNT(*) AS cnt FROM analyses").fetchone()["cnt"]
        rows = conn.execute(
            "SELECT predicted_emotion, COUNT(*) AS cnt FROM analyses GROUP BY predicted_emotion"
        ).fetchall()
        latest_row = conn.execute("SELECT * FROM analyses ORDER BY id DESC LIMIT 1").fetchone()
        recent_rows = conn.execute("SELECT * FROM analyses ORDER BY id DESC LIMIT 5").fetchall()

    distribution = {emotion: 0 for emotion in emotions_list}
    for r in rows:
        emo = r["predicted_emotion"]
        if emo in distribution:
            distribution[emo] = int(r["cnt"])

    most_detected = None
    if total > 0 and rows:
        top_row = max(rows, key=lambda r: r["cnt"])
        most_detected = top_row["predicted_emotion"]

    return {
        "total_analyses": int(total),
        "most_detected_emotion": most_detected,
        "latest_analysis": _row_to_dict(latest_row) if latest_row else None,
        "emotion_distribution": distribution,
        "recent_analyses": [_row_to_dict(r) for r in recent_rows],
    }
