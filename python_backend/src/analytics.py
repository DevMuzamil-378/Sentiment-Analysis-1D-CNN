"""
Analytics aggregation service combining SQLite prediction records with
saved dataset, training, evaluation, and baseline artifacts.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

from config import (
    BASELINE_REPORT_PATH,
    CLASSIFICATION_REPORT_PATH,
    DATASET_REPORT_PATH,
    TRAINING_HISTORY_PATH,
)
from src.database import SentimentDatabase
from training.model_registry import get_active_model_metadata, list_versions


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def get_dashboard_overview(db: SentimentDatabase) -> Dict[str, Any]:
    """Return real statistics for the Home Dashboard and Analytics page."""
    pred_summary = db.get_prediction_summary()
    active_meta = get_active_model_metadata()
    eval_report = _read_json(CLASSIFICATION_REPORT_PATH)
    dataset_report = _read_json(DATASET_REPORT_PATH)
    training_history = _read_json(TRAINING_HISTORY_PATH)
    baseline_report = _read_json(BASELINE_REPORT_PATH)
    versions = list_versions()

    return {
        "predictions": pred_summary,
        "active_model": active_meta,
        "evaluation": eval_report,
        "dataset": dataset_report,
        "training_history": training_history,
        "baseline": baseline_report,
        "versions": versions,
    }
