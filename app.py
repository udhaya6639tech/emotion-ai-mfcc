"""EMOTION AI – Flask Backend Application and REST API."""

import os
import shutil
import uuid
from typing import Any, Dict, Tuple

from flask import Flask, jsonify, render_template, request, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename

from modules.audio_preprocessing import (
    AudioValidationError,
    convert_to_wav_if_needed,
    preprocess_audio,
    validate_audio_file,
)
from modules.database import (
    delete_all_analyses,
    get_all_analyses,
    get_analysis_by_id,
    get_latest_analysis,
    get_overview_stats,
    init_db,
    insert_analysis,
)
from modules.emotion_classifier import EMOTION_METADATA, EMOTIONS
from modules.prediction import (
    ModelNotTrainedError,
    get_model_performance,
    get_model_status,
    predict_emotion,
)
from modules.report_generator import generate_pdf_report
from modules.visualization import generate_audio_visualizations

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
PLOTS_DIR = os.path.join(BASE_DIR, "static", "plots")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")

for folder in (UPLOAD_DIR, PLOTS_DIR, REPORTS_DIR):
    os.makedirs(folder, exist_ok=True)

app = Flask(__name__, template_folder="templates", static_folder="static")
app.config["MAX_CONTENT_LENGTH"] = 26 * 1024 * 1024  # 26 MB guard
CORS(app, resources={r"/*": {"origins": os.environ.get("CORS_ORIGINS", "*")}})

init_db()


def _save_uploaded_audio(file_storage, prefix: str = "upload") -> Tuple[str, str, str]:
    """Save incoming audio file safely, validate it, and normalize to WAV for analysis."""
    original_name = secure_filename(file_storage.filename or f"{prefix}.webm")
    if not original_name:
        original_name = f"{prefix}.webm"

    uid = uuid.uuid4().hex[:10]
    raw_filename = f"{uid}_{original_name}"
    raw_path = os.path.join(UPLOAD_DIR, raw_filename)
    file_storage.save(raw_path)

    validate_audio_file(raw_path, original_name)

    wav_filename = f"{uid}_{os.path.splitext(original_name)[0]}.wav"
    wav_path = os.path.join(UPLOAD_DIR, wav_filename)
    convert_to_wav_if_needed(raw_path, wav_path)

    if raw_path != wav_path and os.path.isfile(raw_path):
        os.remove(raw_path)

    return original_name, wav_filename, wav_path


def _run_full_analysis(
    wav_path: str,
    original_name: str,
    stored_filename: str,
    source_type: str,
) -> Dict[str, Any]:
    """Execute prediction, generate 7 visualizations, and persist to SQLite."""
    result = predict_emotion(wav_path)
    analysis_uid = f"EA-{uuid.uuid4().hex[:8].upper()}"

    plot_subdir = os.path.join(PLOTS_DIR, analysis_uid)
    url_prefix = f"/static/plots/{analysis_uid}"
    signal_data = result.pop("signal_data")

    plots = generate_audio_visualizations(
        y=signal_data["y"],
        sr=signal_data["sr"],
        matrices=signal_data["matrices"],
        output_dir=plot_subdir,
        url_prefix=url_prefix,
    )

    row_id = insert_analysis(
        analysis_uid=analysis_uid,
        audio_filename=original_name,
        stored_filename=stored_filename,
        source_type=source_type,
        predicted_emotion=result["predicted_emotion"],
        confidence=result["confidence"],
        probabilities=result["probabilities"],
        features=result["feature_summary"],
        audio_duration=result["audio_duration"],
        model_name=result["model_name"],
        model_version=result["model_version"],
        plots=plots,
    )

    saved = get_analysis_by_id(row_id)
    return {
        "id": row_id,
        "analysis_uid": analysis_uid,
        "audio_filename": original_name,
        "audio_url": f"/uploads/{stored_filename}",
        "source_type": source_type,
        "predicted_emotion": result["predicted_emotion"],
        "confidence": result["confidence"],
        "color": result["color"],
        "icon": result["icon"],
        "description": result["description"],
        "probabilities": result["probabilities"],
        "audio_duration": result["audio_duration"],
        "processed_duration": result["processed_duration"],
        "model_name": result["model_name"],
        "model_version": result["model_version"],
        "feature_extraction_status": result["feature_extraction_status"],
        "features": result["feature_summary"],
        "plots": plots,
        "caveat": result["caveat"],
        "created_at": saved["created_at"] if saved else "",
    }


@app.route("/")
def index():
    """Render the main EMOTION AI dashboard."""
    return render_template("index.html")


@app.route("/health", methods=["GET"])
def health():
    """Backend health check endpoint."""
    model_status = get_model_status()
    return jsonify(
        {
            "status": "ok",
            "service": "EMOTION AI Backend",
            "model_trained": model_status["trained"],
            "model_status": model_status["status"],
        }
    )


@app.route("/overview", methods=["GET"])
def overview():
    """Return real overview statistics from SQLite and model metadata."""
    model_status = get_model_status()
    stats = get_overview_stats(EMOTIONS)
    perf = get_model_performance()
    return jsonify(
        {
            "model_status": model_status,
            "stats": stats,
            "performance_summary": perf.get("metrics") if perf.get("trained") else None,
            "emotion_metadata": EMOTION_METADATA,
        }
    )


@app.route("/upload", methods=["POST"])
def upload_audio():
    """Upload, validate, and convert audio for preview and analysis."""
    if "audio" not in request.files:
        return jsonify({"error": "No audio file provided in request."}), 400

    file_storage = request.files["audio"]
    if not file_storage or not file_storage.filename:
        return jsonify({"error": "Please select a valid audio file."}), 400

    try:
        original_name, wav_filename, wav_path = _save_uploaded_audio(file_storage, prefix="upload")
        _, _, raw_duration, _ = preprocess_audio(wav_path)
        return jsonify(
            {
                "message": "Audio uploaded and validated successfully.",
                "audio_filename": original_name,
                "stored_filename": wav_filename,
                "audio_url": f"/uploads/{wav_filename}",
                "audio_duration": round(raw_duration, 2),
            }
        )
    except AudioValidationError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Upload failed: {exc}"}), 500


@app.route("/analyze", methods=["POST"])
def analyze_audio():
    """Extract MFCC features and predict emotion using the trained ML model."""
    try:
        if "audio" in request.files and request.files["audio"].filename:
            original_name, wav_filename, wav_path = _save_uploaded_audio(
                request.files["audio"], prefix="upload"
            )
            source_type = "upload"
        else:
            payload = request.get_json(silent=True) or {}
            stored_filename = payload.get("stored_filename", "")
            original_name = payload.get("audio_filename", stored_filename)
            source_type = payload.get("source_type", "upload")
            if not stored_filename:
                return jsonify({"error": "No audio file or stored_filename supplied."}), 400
            safe_name = os.path.basename(stored_filename)
            wav_filename = safe_name
            wav_path = os.path.join(UPLOAD_DIR, safe_name)
            if not os.path.isfile(wav_path):
                return jsonify({"error": "Uploaded audio file not found on server."}), 404

        analysis_result = _run_full_analysis(wav_path, original_name, wav_filename, source_type)
        return jsonify(analysis_result)
    except ModelNotTrainedError as exc:
        return jsonify({"error": str(exc), "model_required": True}), 503
    except AudioValidationError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Analysis failed: {exc}"}), 500


@app.route("/record", methods=["POST"])
def record_audio():
    """Process live microphone recording from MediaRecorder and run emotion recognition."""
    if "audio" not in request.files:
        return jsonify({"error": "No recorded audio blob received."}), 400

    file_storage = request.files["audio"]
    try:
        original_name, wav_filename, wav_path = _save_uploaded_audio(
            file_storage, prefix="mic_recording"
        )
        analysis_result = _run_full_analysis(
            wav_path, original_name, wav_filename, source_type="microphone"
        )
        return jsonify(analysis_result)
    except ModelNotTrainedError as exc:
        return jsonify({"error": str(exc), "model_required": True}), 503
    except AudioValidationError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Microphone recording analysis failed: {exc}"}), 500


@app.route("/history", methods=["GET"])
def history_list():
    """Return analysis history from SQLite with optional search and emotion filter."""
    search = request.args.get("search")
    emotion = request.args.get("emotion")
    records = get_all_analyses(search=search, emotion=emotion)
    return jsonify({"records": records, "count": len(records)})


@app.route("/history/<int:analysis_id>", methods=["GET"])
def history_detail(analysis_id: int):
    """Return a single analysis record by ID."""
    record = get_analysis_by_id(analysis_id)
    if not record:
        return jsonify({"error": "Analysis record not found."}), 404
    meta = EMOTION_METADATA.get(record["predicted_emotion"], {})
    record["color"] = meta.get("color", "#38BDF8")
    record["icon"] = meta.get("icon", "fa-wave-square")
    record["description"] = meta.get("description", "")
    if record.get("stored_filename"):
        record["audio_url"] = f"/uploads/{record['stored_filename']}"
    return jsonify(record)


@app.route("/history", methods=["DELETE"])
def history_clear():
    """Clear all analysis history records and generated plot folders."""
    deleted = delete_all_analyses()
    if os.path.isdir(PLOTS_DIR):
        for entry in os.listdir(PLOTS_DIR):
            full_path = os.path.join(PLOTS_DIR, entry)
            if os.path.isdir(full_path):
                shutil.rmtree(full_path, ignore_errors=True)
    return jsonify({"message": f"Cleared {deleted} analysis record(s).", "deleted": deleted})


@app.route("/features", methods=["GET"])
def get_features_endpoint():
    """Return extracted audio features for a specific analysis_id or the latest analysis."""
    analysis_id = request.args.get("analysis_id", type=int)
    record = get_analysis_by_id(analysis_id) if analysis_id else get_latest_analysis()
    if not record:
        return jsonify({"available": False, "message": "No analyzed audio found yet."})
    return jsonify(
        {
            "available": True,
            "analysis_id": record["id"],
            "analysis_uid": record["analysis_uid"],
            "audio_filename": record["audio_filename"],
            "features": record["features"],
        }
    )


@app.route("/visualizations", methods=["GET"])
def get_visualizations_endpoint():
    """Return generated Matplotlib visualization URLs for a specific or latest analysis."""
    analysis_id = request.args.get("analysis_id", type=int)
    record = get_analysis_by_id(analysis_id) if analysis_id else get_latest_analysis()
    if not record or not record.get("plots"):
        return jsonify({"available": False, "message": "No visualizations generated yet."})
    return jsonify(
        {
            "available": True,
            "analysis_id": record["id"],
            "analysis_uid": record["analysis_uid"],
            "audio_filename": record["audio_filename"],
            "predicted_emotion": record["predicted_emotion"],
            "plots": record["plots"],
        }
    )


@app.route("/model-info", methods=["GET"])
def model_info():
    """Return trained model metadata and status."""
    return jsonify(get_model_status())


@app.route("/model-performance", methods=["GET"])
def model_performance():
    """Return actual model evaluation metrics from training."""
    perf = get_model_performance()
    if perf.get("trained"):
        cm_path = os.path.join(PLOTS_DIR, "confusion_matrix.png")
        perf["confusion_matrix_plot"] = "/static/plots/confusion_matrix.png" if os.path.isfile(cm_path) else None
    return jsonify(perf)


@app.route("/report/<int:analysis_id>", methods=["GET"])
def download_report(analysis_id: int):
    """Generate and download a PDF report for a specific analysis."""
    record = get_analysis_by_id(analysis_id)
    if not record:
        return jsonify({"error": "Analysis record not found."}), 404

    pdf_filename = f"emotion_ai_report_{record['analysis_uid']}.pdf"
    pdf_path = os.path.join(REPORTS_DIR, pdf_filename)
    generate_pdf_report(record, pdf_path)
    return send_from_directory(REPORTS_DIR, pdf_filename, as_attachment=True)


@app.route("/uploads/<path:filename>", methods=["GET"])
def serve_upload(filename: str):
    """Serve uploaded or recorded WAV audio for playback."""
    return send_from_directory(UPLOAD_DIR, filename)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
