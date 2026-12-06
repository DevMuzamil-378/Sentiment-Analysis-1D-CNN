"""
Inference service for loading the active saved 1D CNN model and predicting
sentiment probabilities for single comments and batch CSV files.

Never fabricates predictions when model artifacts are missing.
"""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config import (
    LABEL_ENCODER_PATH,
    MAX_BATCH_ROWS,
    MODELS_DIR,
    SENTIMENT_CLASSES,
    TOKENIZER_PATH,
)
from src.preprocessing import (
    SentimentLabelEncoder,
    WordTokenizer,
    clean_text,
    tokenize_text,
    validate_comment_text,
)
from training.cnn_engine import load_saved_cnn, predict_probabilities
from training.model_registry import get_active_model_metadata


class ModelNotReadyError(RuntimeError):
    """Raised when inference is requested before a trained model is available."""


class SentimentPredictor:
    """Thread-safe 1D CNN predictor loaded once at startup and reloadable on promotion."""

    def __init__(self):
        self._lock = threading.RLock()
        self._model = None
        self._tokenizer: Optional[WordTokenizer] = None
        self._encoder: Optional[SentimentLabelEncoder] = None
        self._metadata: Optional[Dict[str, Any]] = None
        self._load_error: Optional[str] = None
        self.reload()

    def reload(self) -> bool:
        """Load or reload the active model artifacts safely."""
        with self._lock:
            self._model = None
            self._tokenizer = None
            self._encoder = None
            self._metadata = None
            self._load_error = None

            meta = get_active_model_metadata()
            if not meta:
                self._load_error = "No trained model found. Please train the 1D CNN model first."
                return False

            model_path = MODELS_DIR / meta["model_path"]
            if not model_path.exists() or not TOKENIZER_PATH.exists() or not LABEL_ENCODER_PATH.exists():
                self._load_error = "Active model artifact files are missing. Please retrain the model."
                return False

            try:
                self._model = load_saved_cnn(model_path)
                self._tokenizer = WordTokenizer.load(TOKENIZER_PATH)
                self._encoder = SentimentLabelEncoder.load(LABEL_ENCODER_PATH)
                self._metadata = meta
                return True
            except Exception as exc:
                self._load_error = f"Failed to load saved 1D CNN model: {exc}"
                return False

    @property
    def is_ready(self) -> bool:
        with self._lock:
            return self._model is not None and self._tokenizer is not None and self._encoder is not None

    @property
    def status_message(self) -> str:
        with self._lock:
            if self.is_ready and self._metadata:
                return f"Ready — Active Model {self._metadata['version_id']} ({self._metadata['engine']})"
            return self._load_error or "Model not ready."

    @property
    def active_metadata(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            return dict(self._metadata) if self._metadata else None

    def predict_single(self, comment: str) -> Dict[str, Any]:
        """Validate, preprocess, encode, and run the saved 1D CNN on one comment."""
        is_valid, err = validate_comment_text(comment)
        if not is_valid:
            raise ValueError(err)

        with self._lock:
            if not self.is_ready:
                raise ModelNotReadyError(self.status_message)

            cleaned = clean_text(comment)
            tokens = tokenize_text(comment)
            seq = self._tokenizer.texts_to_padded_sequences([comment])
            probs = predict_probabilities(self._model, seq)[0]

            pred_idx = int(np.argmax(probs))
            pred_label = self._encoder.id_to_label[pred_idx]
            prob_map = {
                self._encoder.id_to_label[i]: round(float(probs[i]) * 100.0, 2)
                for i in range(len(SENTIMENT_CLASSES))
            }
            confidence = round(float(probs[pred_idx]) * 100.0, 2)
            version_id = self._metadata["version_id"]

            non_zero_ids = [int(x) for x in seq[0] if x != 0]

            return {
                "original_comment": comment.strip(),
                "cleaned_text": cleaned,
                "tokens": tokens,
                "token_ids_preview": non_zero_ids[:15],
                "padded_length": int(seq.shape[1]),
                "predicted_sentiment": pred_label,
                "probabilities": prob_map,
                "prob_positive": prob_map["Positive"],
                "prob_negative": prob_map["Negative"],
                "prob_neutral": prob_map["Neutral"],
                "confidence": confidence,
                "model_version": version_id,
                "engine": self._metadata["engine"],
                "workflow_steps": [
                    f"1. Cleaned text (contractions expanded, negations preserved): \"{cleaned}\"",
                    f"2. Tokenized into {len(tokens)} word(s) and mapped to integer IDs (padded to length {seq.shape[1]}).",
                    f"3. Passed sequence through trained 1D CNN ({version_id}) embedding, convolution, pooling, and dense layers.",
                    f"4. Softmax output produced class probabilities: Positive {prob_map['Positive']}%, Negative {prob_map['Negative']}%, Neutral {prob_map['Neutral']}%.",
                    f"5. Highest softmax score selected '{pred_label}' (model probability {confidence}%, reflecting learned statistical patterns in text).",
                ],
            }

    def predict_batch_dataframe(
        self, df: pd.DataFrame, comment_column: str
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Run the saved 1D CNN over a validated DataFrame column and return enriched results."""
        if comment_column not in df.columns:
            raise ValueError(f"Selected column '{comment_column}' was not found in the CSV.")
        if len(df) == 0:
            raise ValueError("Uploaded CSV contains zero rows.")
        if len(df) > MAX_BATCH_ROWS:
            raise ValueError(f"CSV exceeds maximum allowed {MAX_BATCH_ROWS} rows per batch.")

        with self._lock:
            if not self.is_ready:
                raise ModelNotReadyError(self.status_message)

            valid_rows = []
            skipped_rows = 0
            for idx, raw_val in enumerate(df[comment_column].tolist()):
                text = "" if pd.isna(raw_val) else str(raw_val).strip()
                ok, _ = validate_comment_text(text)
                if ok:
                    valid_rows.append((idx, text))
                else:
                    skipped_rows += 1

            if not valid_rows:
                raise ValueError("No valid non-empty comments were found in the selected column.")

            texts = [t for _, t in valid_rows]
            seqs = self._tokenizer.texts_to_padded_sequences(texts)
            probs = predict_probabilities(self._model, seqs)

            results_records: List[Dict[str, Any]] = []
            counts = {cls: 0 for cls in SENTIMENT_CLASSES}
            version_id = self._metadata["version_id"]

            for (orig_idx, text), p_vec in zip(valid_rows, probs):
                pred_idx = int(np.argmax(p_vec))
                pred_label = self._encoder.id_to_label[pred_idx]
                counts[pred_label] += 1
                prob_map = {
                    self._encoder.id_to_label[i]: round(float(p_vec[i]) * 100.0, 2)
                    for i in range(len(SENTIMENT_CLASSES))
                }
                results_records.append(
                    {
                        "row_number": orig_idx + 1,
                        "comment": text,
                        "cleaned_text": clean_text(text),
                        "predicted_sentiment": pred_label,
                        "prob_positive": prob_map["Positive"],
                        "prob_negative": prob_map["Negative"],
                        "prob_neutral": prob_map["Neutral"],
                        "confidence": round(float(p_vec[pred_idx]) * 100.0, 2),
                        "model_version": version_id,
                    }
                )

            out_df = pd.DataFrame(results_records)
            summary = {
                "total_rows_uploaded": int(len(df)),
                "processed_rows": int(len(results_records)),
                "skipped_invalid_rows": int(skipped_rows),
                "counts": counts,
                "model_version": version_id,
            }
            return out_df, summary
