"""
Interactive Sentiment Training Lab dataset management service.

Enforces data integrity and safety:
- Explicit human-selected labels only (never auto-labels from model predictions)
- Input validation and deduplication against supplemental & original datasets
- Keeps user-submitted examples strictly separate from the original dataset
- Never adds user-submitted examples to the held-out test set
- Checks minimum approved example threshold and class balance before retraining
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from config import (
    MIN_APPROVED_EXAMPLES_FOR_RETRAIN,
    PROCESSED_DATASET_PATH,
    SENTIMENT_CLASSES,
    SUPPLEMENTAL_EXAMPLES_PATH,
)
from src.database import SentimentDatabase
from src.preprocessing import clean_text, validate_comment_text


class DatasetLabService:
    """Manages pending and approved human-labeled examples for retraining."""

    def __init__(self, db: SentimentDatabase):
        self.db = db

    def _original_cleaned_set(self) -> set:
        if not PROCESSED_DATASET_PATH.exists():
            return set()
        try:
            df = pd.read_csv(PROCESSED_DATASET_PATH, usecols=["cleaned_text"])
            return set(df["cleaned_text"].dropna().astype(str).tolist())
        except Exception:
            return set()

    def sync_supplemental_csv(self) -> None:
        """Persist approved examples to data/supplemental_user_examples.csv."""
        approved = self.db.get_lab_examples(status="approved")
        cols = ["id", "text", "cleaned_text", "sentiment", "status", "created_at", "approved_at"]
        df = pd.DataFrame(approved, columns=cols) if approved else pd.DataFrame(columns=cols)
        SUPPLEMENTAL_EXAMPLES_PATH.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(SUPPLEMENTAL_EXAMPLES_PATH, index=False)

    def add_pending_example(self, text: str, sentiment: str) -> Dict[str, Any]:
        ok, err = validate_comment_text(text)
        if not ok:
            raise ValueError(err)

        label = str(sentiment).strip().capitalize()
        if label not in SENTIMENT_CLASSES:
            raise ValueError(f"Sentiment label must be one of: {', '.join(SENTIMENT_CLASSES)}.")

        cleaned = clean_text(text)
        if not cleaned:
            raise ValueError("Comment contains no valid tokens after cleaning.")

        if self.db.lab_example_exists(cleaned):
            raise ValueError("Duplicate example: this comment is already in the Training Lab collection.")
        if cleaned in self._original_cleaned_set():
            raise ValueError("Duplicate example: this comment already exists in the base training dataset.")

        new_id = self.db.add_lab_example(text.strip(), cleaned, label)
        return {
            "id": new_id,
            "text": text.strip(),
            "cleaned_text": cleaned,
            "sentiment": label,
            "status": "pending",
        }

    def edit_pending_example(self, example_id: int, text: str, sentiment: str) -> bool:
        ok, err = validate_comment_text(text)
        if not ok:
            raise ValueError(err)
        label = str(sentiment).strip().capitalize()
        if label not in SENTIMENT_CLASSES:
            raise ValueError(f"Sentiment label must be one of: {', '.join(SENTIMENT_CLASSES)}.")
        cleaned = clean_text(text)
        if self.db.lab_example_exists(cleaned, exclude_id=example_id):
            raise ValueError("Another Training Lab example already has this exact cleaned text.")
        return self.db.update_lab_example(example_id, text.strip(), cleaned, label)

    def delete_pending_example(self, example_id: int) -> bool:
        return self.db.delete_lab_example(example_id)

    def approve_pending(self, example_ids: Optional[List[int]] = None) -> int:
        count = self.db.approve_pending_examples(example_ids)
        self.sync_supplemental_csv()
        return count

    def get_lab_summary(self) -> Dict[str, Any]:
        pending = self.db.get_lab_examples(status="pending")
        approved = self.db.get_lab_examples(status="approved")

        pending_counts = {c: 0 for c in SENTIMENT_CLASSES}
        for r in pending:
            if r["sentiment"] in pending_counts:
                pending_counts[r["sentiment"]] += 1

        approved_counts = {c: 0 for c in SENTIMENT_CLASSES}
        for r in approved:
            if r["sentiment"] in approved_counts:
                approved_counts[r["sentiment"]] += 1

        total_approved = len(approved)
        warnings: List[str] = []
        can_retrain = total_approved >= MIN_APPROVED_EXAMPLES_FOR_RETRAIN

        if not can_retrain:
            warnings.append(
                f"At least {MIN_APPROVED_EXAMPLES_FOR_RETRAIN} approved supplemental examples are required "
                f"before retraining (currently {total_approved})."
            )
        else:
            non_zero_classes = [c for c, v in approved_counts.items() if v > 0]
            if len(non_zero_classes) < 3:
                warnings.append(
                    "Supplemental dataset is missing one or more sentiment classes — consider adding "
                    "balanced Positive, Negative, and Neutral examples to avoid class bias."
                )
            elif max(approved_counts.values()) > 3 * max(1, min(approved_counts.values())):
                warnings.append(
                    "Approved supplemental examples are class-imbalanced; retraining is permitted "
                    "but validation metrics should be reviewed carefully."
                )
            if total_approved < 15:
                warnings.append(
                    "Small supplemental dataset (< 15 examples): adding a few examples does not "
                    "guarantee higher accuracy and user labels may be subjective."
                )

        return {
            "pending_examples": pending,
            "approved_examples": approved,
            "pending_count": len(pending),
            "approved_count": total_approved,
            "pending_class_counts": pending_counts,
            "approved_class_counts": approved_counts,
            "min_approved_required": MIN_APPROVED_EXAMPLES_FOR_RETRAIN,
            "can_retrain": can_retrain,
            "warnings": warnings,
            "test_set_protected": True,
        }
