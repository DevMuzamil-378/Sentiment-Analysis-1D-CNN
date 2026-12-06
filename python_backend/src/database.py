"""
SQLite database operations implemented strictly in Python (sqlite3).

Stores prediction history and Interactive Training Lab custom labeled examples.
"""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from config import DATABASE_PATH, SENTIMENT_CLASSES


class SentimentDatabase:
    """Thread-safe SQLite persistence layer for predictions and training lab data."""

    def __init__(self, db_path: Path = DATABASE_PATH):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    comment TEXT NOT NULL,
                    cleaned_text TEXT NOT NULL,
                    predicted_sentiment TEXT NOT NULL,
                    prob_positive REAL NOT NULL,
                    prob_negative REAL NOT NULL,
                    prob_neutral REAL NOT NULL,
                    confidence REAL NOT NULL,
                    model_version TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT 'single',
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS training_lab_examples (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    text TEXT NOT NULL,
                    cleaned_text TEXT NOT NULL UNIQUE,
                    sentiment TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    created_at TEXT NOT NULL,
                    approved_at TEXT
                )
                """
            )

    # ------------------------------------------------------------------
    # Prediction History
    # ------------------------------------------------------------------
    def insert_prediction(
        self,
        comment: str,
        cleaned_text: str,
        predicted_sentiment: str,
        prob_positive: float,
        prob_negative: float,
        prob_neutral: float,
        confidence: float,
        model_version: str,
        source: str = "single",
    ) -> int:
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO predictions (
                    comment, cleaned_text, predicted_sentiment,
                    prob_positive, prob_negative, prob_neutral,
                    confidence, model_version, source, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    comment,
                    cleaned_text,
                    predicted_sentiment,
                    float(prob_positive),
                    float(prob_negative),
                    float(prob_neutral),
                    float(confidence),
                    model_version,
                    source,
                    now_iso,
                ),
            )
            return int(cur.lastrowid)

    def get_predictions(
        self,
        search: str = "",
        sentiment: str = "",
        model_version: str = "",
        limit: int = 200,
    ) -> List[Dict[str, Any]]:
        query = "SELECT * FROM predictions WHERE 1=1"
        params: List[Any] = []
        if search:
            query += " AND LOWER(comment) LIKE ?"
            params.append(f"%{search.strip().lower()}%")
        if sentiment and sentiment in SENTIMENT_CLASSES:
            query += " AND predicted_sentiment = ?"
            params.append(sentiment)
        if model_version:
            query += " AND model_version = ?"
            params.append(model_version.strip())
        query += " ORDER BY id DESC LIMIT ?"
        params.append(int(limit))

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [dict(r) for r in rows]

    def get_prediction_summary(self) -> Dict[str, Any]:
        with self._connect() as conn:
            total = int(conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0])
            rows = conn.execute(
                "SELECT predicted_sentiment, COUNT(*) AS cnt FROM predictions GROUP BY predicted_sentiment"
            ).fetchall()
            trend_rows = conn.execute(
                """
                SELECT substr(created_at, 1, 10) AS day,
                       predicted_sentiment,
                       COUNT(*) AS cnt
                FROM predictions
                GROUP BY day, predicted_sentiment
                ORDER BY day ASC
                """
            ).fetchall()
            avg_conf_row = conn.execute("SELECT AVG(confidence) FROM predictions").fetchone()

        counts = {cls: 0 for cls in SENTIMENT_CLASSES}
        for r in rows:
            if r["predicted_sentiment"] in counts:
                counts[r["predicted_sentiment"]] = int(r["cnt"])

        percentages = {
            cls: round((counts[cls] / total) * 100.0, 2) if total > 0 else 0.0
            for cls in SENTIMENT_CLASSES
        }

        trends: Dict[str, Dict[str, int]] = {}
        for r in trend_rows:
            day = r["day"]
            if day not in trends:
                trends[day] = {cls: 0 for cls in SENTIMENT_CLASSES}
            if r["predicted_sentiment"] in trends[day]:
                trends[day][r["predicted_sentiment"]] = int(r["cnt"])

        return {
            "total_predictions": total,
            "counts": counts,
            "percentages": percentages,
            "avg_confidence_pct": round(float(avg_conf_row[0]), 2) if avg_conf_row and avg_conf_row[0] is not None else 0.0,
            "daily_trends": [
                {"date": day, **vals} for day, vals in sorted(trends.items())
            ],
        }

    # ------------------------------------------------------------------
    # Interactive Training Lab Examples
    # ------------------------------------------------------------------
    def add_lab_example(self, text: str, cleaned_text: str, sentiment: str) -> int:
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO training_lab_examples (text, cleaned_text, sentiment, status, created_at)
                VALUES (?, ?, ?, 'pending', ?)
                """,
                (text, cleaned_text, sentiment, now_iso),
            )
            return int(cur.lastrowid)

    def get_lab_examples(self, status: Optional[str] = None) -> List[Dict[str, Any]]:
        query = "SELECT * FROM training_lab_examples"
        params: List[Any] = []
        if status in {"pending", "approved"}:
            query += " WHERE status = ?"
            params.append(status)
        query += " ORDER BY id DESC"
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [dict(r) for r in rows]

    def update_lab_example(self, example_id: int, text: str, cleaned_text: str, sentiment: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE training_lab_examples
                SET text = ?, cleaned_text = ?, sentiment = ?
                WHERE id = ? AND status = 'pending'
                """,
                (text, cleaned_text, sentiment, int(example_id)),
            )
            return cur.rowcount > 0

    def delete_lab_example(self, example_id: int) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM training_lab_examples WHERE id = ? AND status = 'pending'",
                (int(example_id),),
            )
            return cur.rowcount > 0

    def approve_pending_examples(self, example_ids: Optional[List[int]] = None) -> int:
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            if example_ids:
                placeholders = ",".join("?" for _ in example_ids)
                cur = conn.execute(
                    f"""
                    UPDATE training_lab_examples
                    SET status = 'approved', approved_at = ?
                    WHERE status = 'pending' AND id IN ({placeholders})
                    """,
                    [now_iso] + [int(i) for i in example_ids],
                )
            else:
                cur = conn.execute(
                    """
                    UPDATE training_lab_examples
                    SET status = 'approved', approved_at = ?
                    WHERE status = 'pending'
                    """,
                    (now_iso,),
                )
            return int(cur.rowcount)

    def lab_example_exists(self, cleaned_text: str, exclude_id: Optional[int] = None) -> bool:
        with self._connect() as conn:
            if exclude_id is not None:
                row = conn.execute(
                    "SELECT 1 FROM training_lab_examples WHERE cleaned_text = ? AND id != ?",
                    (cleaned_text, int(exclude_id)),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT 1 FROM training_lab_examples WHERE cleaned_text = ?",
                    (cleaned_text,),
                ).fetchone()
        return row is not None
