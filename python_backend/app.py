"""
Main Python Flask Web Application for Sentiment Analysis (1D CNN).

All routes, APIs, validation, text preprocessing, tokenization, 1D CNN
inference, live model training, Interactive Training Lab workflows, SQLite
operations, analytics, and CSV batch processing run strictly in Python.
"""
from __future__ import annotations

import io
import os
import uuid
from pathlib import Path
from typing import Any, Dict

import pandas as pd
from flask import (
    Flask,
    Response,
    jsonify,
    render_template,
    request,
    send_file,
)

from config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_LEARNING_RATE,
    DEMO_EXAMPLES,
    HOST,
    MAX_CSV_SIZE_BYTES,
    PORT,
    SECRET_KEY,
    SENTIMENT_CLASSES,
    UPLOAD_DIR,
    ensure_directories,
)
from src.analytics import get_dashboard_overview
from src.database import SentimentDatabase
from src.dataset_service import DatasetLabService
from src.sentiment_predictor import ModelNotReadyError, SentimentPredictor
from src.training_service import BackgroundTrainingService
from training.model_registry import list_versions

ensure_directories()

app = Flask(__name__, template_folder="templates", static_folder="static")
app.config["SECRET_KEY"] = SECRET_KEY
app.config["MAX_CONTENT_LENGTH"] = MAX_CSV_SIZE_BYTES

# Core Python backend services (loaded once at startup)
db = SentimentDatabase()
predictor = SentimentPredictor()
lab_service = DatasetLabService(db)
training_service = BackgroundTrainingService(predictor)

# Temporary in-memory map for downloadable batch CSV results (token -> Path)
_BATCH_EXPORTS: Dict[str, Path] = {}


@app.context_processor
def inject_global_context() -> Dict[str, Any]:
    return {
        "model_ready": predictor.is_ready,
        "model_status": predictor.status_message,
        "active_model": predictor.active_metadata,
        "sentiment_classes": SENTIMENT_CLASSES,
    }


# ---------------------------------------------------------------------------
# HTML Page Routes
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    overview = get_dashboard_overview(db)
    recent = db.get_predictions(limit=5)
    return render_template("index.html", overview=overview, recent_predictions=recent)


@app.route("/analyze", methods=["GET", "POST"])
def analyze():
    result = None
    error = None
    comment_text = ""

    if request.method == "POST":
        comment_text = request.form.get("comment", "")
        try:
            result = predictor.predict_single(comment_text)
            db.insert_prediction(
                comment=result["original_comment"],
                cleaned_text=result["cleaned_text"],
                predicted_sentiment=result["predicted_sentiment"],
                prob_positive=result["prob_positive"],
                prob_negative=result["prob_negative"],
                prob_neutral=result["prob_neutral"],
                confidence=result["confidence"],
                model_version=result["model_version"],
                source="single",
            )
        except (ValueError, ModelNotReadyError) as exc:
            error = str(exc)
        except Exception:
            error = "An unexpected error occurred while analyzing the comment."

    # Run the 3 required demonstration examples through the actual saved model
    demo_outputs = []
    if predictor.is_ready:
        for ex in DEMO_EXAMPLES:
            try:
                pred = predictor.predict_single(ex["text"])
                demo_outputs.append({"expected": ex["expected"], **pred})
            except Exception:
                pass

    return render_template(
        "analyze.html",
        comment_text=comment_text,
        result=result,
        error=error,
        demo_examples=DEMO_EXAMPLES,
        demo_outputs=demo_outputs,
    )


@app.route("/batch", methods=["GET", "POST"])
def batch_analysis():
    error = None
    summary = None
    results = []
    download_token = None
    detected_columns = []
    selected_column = request.form.get("comment_column", "").strip()

    if request.method == "POST":
        uploaded = request.files.get("csv_file")
        if not uploaded or not uploaded.filename:
            error = "Please choose a valid .csv file to upload."
        elif not uploaded.filename.lower().endswith(".csv"):
            error = "Only .csv files are supported for batch sentiment analysis."
        else:
            try:
                raw_bytes = uploaded.read()
                if len(raw_bytes) == 0:
                    raise ValueError("Uploaded CSV file is empty.")
                if len(raw_bytes) > MAX_CSV_SIZE_BYTES:
                    raise ValueError("CSV file exceeds the 5 MB safety limit.")

                df = pd.read_csv(io.BytesIO(raw_bytes))
                detected_columns = [str(c) for c in df.columns.tolist()]
                if not detected_columns:
                    raise ValueError("CSV contains no columns.")

                # Auto-detect comment column if not specified
                col = selected_column if selected_column in detected_columns else None
                if col is None:
                    for candidate in ("comment", "text", "review", "message", "sentence"):
                        for dc in detected_columns:
                            if dc.strip().lower() == candidate:
                                col = dc
                                break
                        if col:
                            break
                if col is None:
                    col = detected_columns[0]
                selected_column = col

                out_df, summary = predictor.predict_batch_dataframe(df, col)
                results = out_df.head(100).to_dict(orient="records")

                # Persist up to 100 batch predictions to SQLite history
                for row in results[:50]:
                    db.insert_prediction(
                        comment=row["comment"],
                        cleaned_text=row["cleaned_text"],
                        predicted_sentiment=row["predicted_sentiment"],
                        prob_positive=row["prob_positive"],
                        prob_negative=row["prob_negative"],
                        prob_neutral=row["prob_neutral"],
                        confidence=row["confidence"],
                        model_version=row["model_version"],
                        source="batch",
                    )

                # Save downloadable CSV
                token = uuid.uuid4().hex[:12]
                out_path = UPLOAD_DIR / f"batch_results_{token}.csv"
                out_df.to_csv(out_path, index=False)
                _BATCH_EXPORTS[token] = out_path
                download_token = token
            except (ValueError, ModelNotReadyError) as exc:
                error = str(exc)
            except Exception:
                error = "Could not parse the uploaded CSV file. Please verify its encoding and columns."

    return render_template(
        "batch_analysis.html",
        error=error,
        summary=summary,
        results=results,
        download_token=download_token,
        detected_columns=detected_columns,
        selected_column=selected_column,
    )


@app.route("/batch/download/<token>")
def download_batch_results(token: str):
    path = _BATCH_EXPORTS.get(token)
    if not path or not path.exists():
        return jsonify({"error": "Requested batch export file was not found."}), 404
    return send_file(path, as_attachment=True, download_name="sentiment_batch_results.csv")


@app.route("/history")
def history():
    search = request.args.get("search", "").strip()
    sentiment = request.args.get("sentiment", "").strip()
    model_version = request.args.get("version", "").strip()
    records = db.get_predictions(search=search, sentiment=sentiment, model_version=model_version, limit=250)
    versions = [v["version_id"] for v in list_versions()]
    return render_template(
        "history.html",
        records=records,
        search=search,
        sentiment=sentiment,
        model_version=model_version,
        versions=versions,
    )


@app.route("/analytics")
def analytics():
    overview = get_dashboard_overview(db)
    return render_template("analytics.html", overview=overview)


@app.route("/model-info")
def model_info():
    overview = get_dashboard_overview(db)
    return render_template("model_info.html", overview=overview)


@app.route("/training-monitor")
def training_monitor():
    status = training_service.get_status()
    versions = list_versions()
    return render_template(
        "training_monitor.html",
        status=status,
        versions=versions,
        default_epochs=DEFAULT_EPOCHS,
        default_batch_size=DEFAULT_BATCH_SIZE,
        default_lr=DEFAULT_LEARNING_RATE,
    )


@app.route("/training-lab")
def training_lab():
    lab = lab_service.get_lab_summary()
    versions = list_versions()
    status = training_service.get_status()
    return render_template(
        "training_lab.html",
        lab=lab,
        versions=versions,
        training_status=status,
    )


@app.route("/about")
def about():
    overview = get_dashboard_overview(db)
    return render_template("about.html", overview=overview)


# ---------------------------------------------------------------------------
# JSON API Routes (strictly Python backend -> frontend display)
# ---------------------------------------------------------------------------
@app.route("/api/predict", methods=["POST"])
def api_predict():
    payload = request.get_json(silent=True) or {}
    comment = payload.get("comment", "")
    try:
        res = predictor.predict_single(comment)
        rec_id = db.insert_prediction(
            comment=res["original_comment"],
            cleaned_text=res["cleaned_text"],
            predicted_sentiment=res["predicted_sentiment"],
            prob_positive=res["prob_positive"],
            prob_negative=res["prob_negative"],
            prob_neutral=res["prob_neutral"],
            confidence=res["confidence"],
            model_version=res["model_version"],
            source="api",
        )
        res["record_id"] = rec_id
        return jsonify({"ok": True, "result": res}), 200
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    except ModelNotReadyError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 503


@app.route("/api/analytics", methods=["GET"])
def api_analytics():
    return jsonify(get_dashboard_overview(db)), 200


@app.route("/api/training/status", methods=["GET"])
def api_training_status():
    return jsonify(
        {
            "status": training_service.get_status(),
            "versions": list_versions(),
            "active_model": predictor.active_metadata,
        }
    ), 200


@app.route("/api/training/start", methods=["POST"])
def api_training_start():
    payload = request.get_json(silent=True) or {}
    epochs = payload.get("epochs", DEFAULT_EPOCHS)
    batch_size = payload.get("batch_size", DEFAULT_BATCH_SIZE)
    learning_rate = payload.get("learning_rate", DEFAULT_LEARNING_RATE)
    include_supplemental = bool(payload.get("include_supplemental", False))

    if include_supplemental:
        lab = lab_service.get_lab_summary()
        if not lab["can_retrain"]:
            return jsonify(
                {
                    "ok": False,
                    "error": f"Need at least {lab['min_approved_required']} approved examples in Training Lab before retraining.",
                }
            ), 400

    ok, msg = training_service.start_training(
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        include_supplemental=include_supplemental,
    )
    code = 202 if ok else 409 if "already in progress" in msg.lower() else 400
    return jsonify({"ok": ok, "message": msg, "status": training_service.get_status()}), code


@app.route("/api/training/cancel", methods=["POST"])
def api_training_cancel():
    ok, msg = training_service.cancel_training()
    return jsonify({"ok": ok, "message": msg}), (200 if ok else 400)


@app.route("/api/lab/examples", methods=["GET", "POST"])
def api_lab_examples():
    if request.method == "GET":
        return jsonify(lab_service.get_lab_summary()), 200

    payload = request.get_json(silent=True) or {}
    text = payload.get("text", "")
    sentiment = payload.get("sentiment", "")
    try:
        item = lab_service.add_pending_example(text, sentiment)
        return jsonify({"ok": True, "item": item, "lab": lab_service.get_lab_summary()}), 201
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400


@app.route("/api/lab/examples/<int:example_id>", methods=["PUT", "DELETE"])
def api_lab_example_item(example_id: int):
    if request.method == "DELETE":
        deleted = lab_service.delete_pending_example(example_id)
        if not deleted:
            return jsonify({"ok": False, "error": "Pending example not found."}), 404
        return jsonify({"ok": True, "lab": lab_service.get_lab_summary()}), 200

    payload = request.get_json(silent=True) or {}
    try:
        updated = lab_service.edit_pending_example(
            example_id, payload.get("text", ""), payload.get("sentiment", "")
        )
        if not updated:
            return jsonify({"ok": False, "error": "Pending example not found."}), 404
        return jsonify({"ok": True, "lab": lab_service.get_lab_summary()}), 200
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400


@app.route("/api/lab/approve", methods=["POST"])
def api_lab_approve():
    payload = request.get_json(silent=True) or {}
    ids = payload.get("ids")
    count = lab_service.approve_pending(ids)
    return jsonify(
        {
            "ok": True,
            "approved_count": count,
            "message": f"Approved {count} example(s) into supplemental training dataset.",
            "lab": lab_service.get_lab_summary(),
        }
    ), 200


@app.errorhandler(413)
def file_too_large(_err):
    return jsonify({"ok": False, "error": "Uploaded file exceeds the 5 MB safety limit."}), 413


if __name__ == "__main__":
    app.run(host=HOST, port=PORT, debug=False, threaded=True)
