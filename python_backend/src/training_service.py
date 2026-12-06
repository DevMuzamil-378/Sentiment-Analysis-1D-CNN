"""
Background 1D CNN training service for Live Model Training Dashboard and
Interactive Sentiment Training Lab retraining.

Safeguards:
- Prevents simultaneous training runs
- Runs TensorFlow/Keras (or NumPy fallback) training in a background thread
  so normal Flask requests remain responsive
- Validates hyperparameters against CPU-friendly limits
- Automatically evaluates and reloads the active predictor only after promotion
"""
from __future__ import annotations

import threading
from typing import Any, Dict, Optional, Tuple

from config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_LEARNING_RATE,
    MAX_ALLOWED_EPOCHS,
)
from src.sentiment_predictor import SentimentPredictor
from training.evaluate_model import evaluate_active_model
from training.train_model import run_training_pipeline
from training.training_callbacks import LiveTrainingTracker


class BackgroundTrainingService:
    """Coordinates safe asynchronous 1D CNN training runs and live metric reporting."""

    def __init__(self, predictor: SentimentPredictor, tracker: Optional[LiveTrainingTracker] = None):
        self.predictor = predictor
        self.tracker = tracker or LiveTrainingTracker()
        self._lock = threading.Lock()
        self._worker: Optional[threading.Thread] = None

    def get_status(self) -> Dict[str, Any]:
        return self.tracker.get_status()

    def is_running(self) -> bool:
        with self._lock:
            return (self._worker is not None and self._worker.is_alive()) or self.tracker.is_running()

    def cancel_training(self) -> Tuple[bool, str]:
        if not self.is_running():
            return False, "No training run is currently active."
        ok = self.tracker.request_cancel()
        return ok, "Cancellation signal sent to background training worker." if ok else "Unable to cancel."

    def start_training(
        self,
        epochs: int = DEFAULT_EPOCHS,
        batch_size: int = DEFAULT_BATCH_SIZE,
        learning_rate: float = DEFAULT_LEARNING_RATE,
        include_supplemental: bool = False,
    ) -> Tuple[bool, str]:
        # Validate hyperparameters
        try:
            epochs = int(epochs)
            batch_size = int(batch_size)
            learning_rate = float(learning_rate)
        except (TypeError, ValueError):
            return False, "Invalid training hyperparameters provided."

        if not (2 <= epochs <= MAX_ALLOWED_EPOCHS):
            return False, f"Epochs must be between 2 and {MAX_ALLOWED_EPOCHS} for CPU-safe training."
        if batch_size not in {16, 32, 64}:
            return False, "Batch size must be 16, 32, or 64."
        if not (0.0001 <= learning_rate <= 0.05):
            return False, "Learning rate must be between 0.0001 and 0.05."

        with self._lock:
            if (self._worker is not None and self._worker.is_alive()) or self.tracker.is_running():
                return False, "A training run is already in progress. Wait for it to finish or cancel it first."

            def _worker_target():
                try:
                    res = run_training_pipeline(
                        epochs=epochs,
                        batch_size=batch_size,
                        learning_rate=learning_rate,
                        include_supplemental=include_supplemental,
                        tracker=self.tracker,
                    )
                    if res.get("status") == "completed" and res.get("metadata", {}).get("promoted_to_active"):
                        try:
                            evaluate_active_model()
                        except Exception:
                            pass
                        self.predictor.reload()
                except Exception as exc:
                    if self.tracker.is_running():
                        self.tracker.fail_run(f"Background training error: {exc}")

            self._worker = threading.Thread(target=_worker_target, name="cnn_training_worker", daemon=True)
            self._worker.start()

        return True, f"Started real 1D CNN training run ({epochs} epochs, batch size {batch_size})."
