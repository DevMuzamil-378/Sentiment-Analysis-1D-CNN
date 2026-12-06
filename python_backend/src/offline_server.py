"""
Offline stdlib + Jinja2 HTTP runner for environments where Flask is not installed.

Serves the exact same templates, static assets, SQLite database, 1D CNN
predictor, Live Training service, and Interactive Training Lab routes so the
application can be verified and screenshotted in offline sandboxes.
On any machine with `pip install -r requirements.txt`, run `python app.py` (Flask).
"""
from __future__ import annotations

import json
import mimetypes
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict

from jinja2 import Environment, FileSystemLoader, select_autoescape

from config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_LEARNING_RATE,
    DEMO_EXAMPLES,
    SENTIMENT_CLASSES,
    STATIC_DIR,
    TEMPLATES_DIR,
    ensure_directories,
)
from src.analytics import get_dashboard_overview
from src.database import SentimentDatabase
from src.dataset_service import DatasetLabService
from src.sentiment_predictor import ModelNotReadyError, SentimentPredictor
from src.training_service import BackgroundTrainingService
from training.model_registry import list_versions

ensure_directories()

_jinja_env = Environment(
    loader=FileSystemLoader(str(TEMPLATES_DIR)),
    autoescape=select_autoescape(["html", "xml"]),
)


def _url_for(endpoint: str, **values) -> str:
    if endpoint == "static":
        return f"/static/{values.get('filename', '')}"
    mapping = {
        "index": "/",
        "analyze": "/analyze",
        "batch_analysis": "/batch",
        "history": "/history",
        "analytics": "/analytics",
        "model_info": "/model-info",
        "training_monitor": "/training-monitor",
        "training_lab": "/training-lab",
        "about": "/about",
        "download_batch_results": f"/batch/download/{values.get('token', '')}",
    }
    return mapping.get(endpoint, "/")


_jinja_env.globals["url_for"] = _url_for


class OfflineAppContext:
    def __init__(self):
        self.db = SentimentDatabase()
        self.predictor = SentimentPredictor()
        self.lab_service = DatasetLabService(self.db)
        self.training_service = BackgroundTrainingService(self.predictor)


def make_handler(ctx: OfflineAppContext):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def _base_ctx(self, path: str) -> Dict[str, Any]:
            return {
                "model_ready": ctx.predictor.is_ready,
                "model_status": ctx.predictor.status_message,
                "active_model": ctx.predictor.active_metadata,
                "sentiment_classes": SENTIMENT_CLASSES,
                "request": type("Req", (), {"path": path})(),
            }

        def _send_html(self, template_name: str, context: Dict[str, Any], status: int = 200):
            tpl = _jinja_env.get_template(template_name)
            full_ctx = self._base_ctx(urllib.parse.urlparse(self.path).path)
            full_ctx.update(context)
            body = tpl.render(**full_ctx).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, data: Any, status: int = 200):
            body = json.dumps(data).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> Dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                return json.loads(raw.decode("utf-8"))
            except Exception:
                return {}

        def do_GET(self):
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)

            if path.startswith("/static/"):
                rel = path[len("/static/"):]
                fpath = (STATIC_DIR / rel).resolve()
                if not str(fpath).startswith(str(STATIC_DIR.resolve())) or not fpath.exists():
                    self.send_error(404)
                    return
                ctype, _ = mimetypes.guess_type(str(fpath))
                data = fpath.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", ctype or "application/octet-stream")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

            if path == "/":
                self._send_html("index.html", {
                    "overview": get_dashboard_overview(ctx.db),
                    "recent_predictions": ctx.db.get_predictions(limit=5),
                })
            elif path == "/analyze":
                demo_outputs = []
                if ctx.predictor.is_ready:
                    for ex in DEMO_EXAMPLES:
                        demo_outputs.append({"expected": ex["expected"], **ctx.predictor.predict_single(ex["text"])})
                self._send_html("analyze.html", {
                    "comment_text": "",
                    "result": None,
                    "error": None,
                    "demo_examples": DEMO_EXAMPLES,
                    "demo_outputs": demo_outputs,
                })
            elif path == "/batch":
                self._send_html("batch_analysis.html", {
                    "error": None, "summary": None, "results": [],
                    "download_token": None, "detected_columns": [], "selected_column": "",
                })
            elif path == "/history":
                search = qs.get("search", [""])[0]
                sentiment = qs.get("sentiment", [""])[0]
                version = qs.get("version", [""])[0]
                self._send_html("history.html", {
                    "records": ctx.db.get_predictions(search=search, sentiment=sentiment, model_version=version),
                    "search": search, "sentiment": sentiment, "model_version": version,
                    "versions": [v["version_id"] for v in list_versions()],
                })
            elif path == "/analytics":
                self._send_html("analytics.html", {"overview": get_dashboard_overview(ctx.db)})
            elif path == "/model-info":
                self._send_html("model_info.html", {"overview": get_dashboard_overview(ctx.db)})
            elif path == "/training-monitor":
                self._send_html("training_monitor.html", {
                    "status": ctx.training_service.get_status(),
                    "versions": list_versions(),
                    "default_epochs": DEFAULT_EPOCHS,
                    "default_batch_size": DEFAULT_BATCH_SIZE,
                    "default_lr": DEFAULT_LEARNING_RATE,
                })
            elif path == "/training-lab":
                self._send_html("training_lab.html", {
                    "lab": ctx.lab_service.get_lab_summary(),
                    "versions": list_versions(),
                    "training_status": ctx.training_service.get_status(),
                })
            elif path == "/about":
                self._send_html("about.html", {"overview": get_dashboard_overview(ctx.db)})
            elif path == "/api/analytics":
                self._send_json(get_dashboard_overview(ctx.db))
            elif path == "/api/training/status":
                self._send_json({
                    "status": ctx.training_service.get_status(),
                    "versions": list_versions(),
                    "active_model": ctx.predictor.active_metadata,
                })
            elif path == "/api/lab/examples":
                self._send_json(ctx.lab_service.get_lab_summary())
            else:
                self.send_error(404)

        def do_POST(self):
            path = urllib.parse.urlparse(self.path).path
            if path == "/api/predict":
                payload = self._read_json()
                try:
                    res = ctx.predictor.predict_single(payload.get("comment", ""))
                    rec_id = ctx.db.insert_prediction(
                        comment=res["original_comment"], cleaned_text=res["cleaned_text"],
                        predicted_sentiment=res["predicted_sentiment"],
                        prob_positive=res["prob_positive"], prob_negative=res["prob_negative"],
                        prob_neutral=res["prob_neutral"], confidence=res["confidence"],
                        model_version=res["model_version"], source="api",
                    )
                    res["record_id"] = rec_id
                    self._send_json({"ok": True, "result": res}, 200)
                except ValueError as exc:
                    self._send_json({"ok": False, "error": str(exc)}, 400)
                except ModelNotReadyError as exc:
                    self._send_json({"ok": False, "error": str(exc)}, 503)
            elif path == "/api/training/start":
                payload = self._read_json()
                ok, msg = ctx.training_service.start_training(
                    epochs=payload.get("epochs", DEFAULT_EPOCHS),
                    batch_size=payload.get("batch_size", DEFAULT_BATCH_SIZE),
                    learning_rate=payload.get("learning_rate", DEFAULT_LEARNING_RATE),
                    include_supplemental=bool(payload.get("include_supplemental", False)),
                )
                self._send_json({"ok": ok, "message": msg, "status": ctx.training_service.get_status()}, 202 if ok else 400)
            elif path == "/api/training/cancel":
                ok, msg = ctx.training_service.cancel_training()
                self._send_json({"ok": ok, "message": msg}, 200 if ok else 400)
            elif path == "/api/lab/examples":
                payload = self._read_json()
                try:
                    item = ctx.lab_service.add_pending_example(payload.get("text", ""), payload.get("sentiment", ""))
                    self._send_json({"ok": True, "item": item, "lab": ctx.lab_service.get_lab_summary()}, 201)
                except ValueError as exc:
                    self._send_json({"ok": False, "error": str(exc)}, 400)
            elif path == "/api/lab/approve":
                payload = self._read_json()
                cnt = ctx.lab_service.approve_pending(payload.get("ids"))
                self._send_json({"ok": True, "approved_count": cnt, "lab": ctx.lab_service.get_lab_summary()}, 200)
            else:
                self.send_error(404)

    return Handler


def start_offline_server(host: str = "127.0.0.1", port: int = 5055):
    ctx = OfflineAppContext()
    server = ThreadingHTTPServer((host, port), make_handler(ctx))
    return server, ctx
