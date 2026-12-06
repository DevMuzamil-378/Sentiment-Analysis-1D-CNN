"""
Genuine live training callback & thread-safe status tracker.

Captures real epoch and batch metrics emitted during 1D CNN training
(both TensorFlow/Keras tf.keras.callbacks.Callback and the NumPy 1D CNN
fallback engine) and persists status for the Flask Live Model Training Dashboard.
"""
from __future__ import annotations

import json
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from config import TRAINING_STATUS_PATH


class LiveTrainingTracker:
    """Thread-safe container for real-time training progress and epoch metrics."""

    def __init__(self, status_path: Path = TRAINING_STATUS_PATH):
        self.status_path = Path(status_path)
        self._lock = threading.Lock()
        self._cancel_event = threading.Event()
        self._state: Dict[str, Any] = self._default_state()
        self._load_existing()

    @staticmethod
    def _default_state() -> Dict[str, Any]:
        return {
            "run_id": None,
            "status": "idle",  # idle | queued | running | completed | failed | cancelled
            "engine": None,
            "version_id": None,
            "include_supplemental": False,
            "supplemental_count": 0,
            "train_samples": 0,
            "val_samples": 0,
            "current_epoch": 0,
            "total_epochs": 0,
            "current_batch": 0,
            "total_batches": 0,
            "progress_pct": 0.0,
            "train_accuracy": None,
            "val_accuracy": None,
            "train_loss": None,
            "val_loss": None,
            "best_val_accuracy": None,
            "best_val_loss": None,
            "best_epoch": None,
            "checkpoint_saved": False,
            "promoted_to_active": False,
            "start_time": None,
            "end_time": None,
            "elapsed_seconds": 0.0,
            "epochs_history": [],
            "message": "Ready to start a real 1D CNN training run.",
            "error": None,
        }

    def _load_existing(self) -> None:
        if self.status_path.exists():
            try:
                with open(self.status_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict):
                    # If server restarted while status was running, mark interrupted
                    if data.get("status") in {"queued", "running"}:
                        data["status"] = "failed"
                        data["error"] = "Previous training run was interrupted before completion."
                        data["message"] = "Previous run interrupted."
                    self._state.update(data)
            except Exception:
                pass

    def _persist_locked(self) -> None:
        self.status_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.status_path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self._state, f, indent=2)
        tmp.replace(self.status_path)

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            snap = dict(self._state)
            snap["epochs_history"] = list(self._state.get("epochs_history", []))
            if snap["status"] == "running" and snap.get("_start_ts"):
                snap["elapsed_seconds"] = round(time.time() - snap["_start_ts"], 2)
            snap.pop("_start_ts", None)
            return snap

    def is_running(self) -> bool:
        with self._lock:
            return self._state["status"] in {"queued", "running"}

    def request_cancel(self) -> bool:
        with self._lock:
            if self._state["status"] not in {"queued", "running"}:
                return False
            self._cancel_event.set()
            self._state["message"] = "Cancellation requested; stopping safely after current step..."
            self._persist_locked()
            return True

    def is_cancelled(self) -> bool:
        return self._cancel_event.is_set()

    def start_run(
        self,
        run_id: str,
        total_epochs: int,
        engine: str,
        include_supplemental: bool = False,
        supplemental_count: int = 0,
        train_samples: int = 0,
        val_samples: int = 0,
    ) -> None:
        with self._lock:
            self._cancel_event.clear()
            now_iso = datetime.now(timezone.utc).isoformat()
            self._state = self._default_state()
            self._state.update(
                {
                    "run_id": run_id,
                    "status": "running",
                    "engine": engine,
                    "include_supplemental": include_supplemental,
                    "supplemental_count": supplemental_count,
                    "train_samples": train_samples,
                    "val_samples": val_samples,
                    "total_epochs": int(total_epochs),
                    "start_time": now_iso,
                    "_start_ts": time.time(),
                    "message": f"Training 1D CNN ({engine}) — Epoch 1/{total_epochs}...",
                }
            )
            self._persist_locked()

    def on_batch_end(self, epoch: int, batch: int, total_batches: int) -> None:
        with self._lock:
            if self._state["status"] != "running":
                return
            total_epochs = max(1, int(self._state["total_epochs"]))
            total_batches = max(1, int(total_batches))
            self._state["current_epoch"] = int(epoch)
            self._state["current_batch"] = int(batch)
            self._state["total_batches"] = int(total_batches)
            frac = ((epoch - 1) + (batch / total_batches)) / total_epochs
            self._state["progress_pct"] = round(min(99.5, max(0.0, frac * 100.0)), 1)
            if self._state.get("_start_ts"):
                self._state["elapsed_seconds"] = round(time.time() - self._state["_start_ts"], 2)
            self._persist_locked()

    def on_epoch_end(
        self,
        epoch: int,
        train_loss: float,
        train_acc: float,
        val_loss: float,
        val_acc: float,
        checkpoint_saved: bool = False,
    ) -> None:
        with self._lock:
            if self._state["status"] != "running":
                return
            total_epochs = max(1, int(self._state["total_epochs"]))
            elapsed = round(time.time() - self._state.get("_start_ts", time.time()), 2)
            record = {
                "epoch": int(epoch),
                "train_loss": round(float(train_loss), 4),
                "train_accuracy": round(float(train_acc), 4),
                "val_loss": round(float(val_loss), 4),
                "val_accuracy": round(float(val_acc), 4),
                "elapsed_seconds": elapsed,
            }
            self._state["epochs_history"].append(record)
            self._state["current_epoch"] = int(epoch)
            self._state["train_loss"] = record["train_loss"]
            self._state["train_accuracy"] = record["train_accuracy"]
            self._state["val_loss"] = record["val_loss"]
            self._state["val_accuracy"] = record["val_accuracy"]
            self._state["elapsed_seconds"] = elapsed
            self._state["progress_pct"] = round(min(100.0, (epoch / total_epochs) * 100.0), 1)

            best_acc = self._state.get("best_val_accuracy")
            best_loss = self._state.get("best_val_loss")
            if best_loss is None or record["val_loss"] < best_loss:
                self._state["best_val_loss"] = record["val_loss"]
                self._state["best_epoch"] = int(epoch)
            if best_acc is None or record["val_accuracy"] > best_acc:
                self._state["best_val_accuracy"] = record["val_accuracy"]
            if checkpoint_saved:
                self._state["checkpoint_saved"] = True

            self._state["message"] = (
                f"Completed epoch {epoch}/{total_epochs} — "
                f"Train Acc: {record['train_accuracy']*100:.1f}%, "
                f"Val Acc: {record['val_accuracy']*100:.1f}%"
            )
            self._persist_locked()

    def complete_run(
        self,
        version_id: str,
        promoted: bool,
        message: Optional[str] = None,
    ) -> None:
        with self._lock:
            now_iso = datetime.now(timezone.utc).isoformat()
            elapsed = round(time.time() - self._state.get("_start_ts", time.time()), 2)
            self._state["status"] = "completed"
            self._state["version_id"] = version_id
            self._state["promoted_to_active"] = bool(promoted)
            self._state["checkpoint_saved"] = True
            self._state["progress_pct"] = 100.0
            self._state["end_time"] = now_iso
            self._state["elapsed_seconds"] = elapsed
            self._state["message"] = message or (
                f"Training completed! Saved model version {version_id} "
                f"({'active' if promoted else 'archived for review'})."
            )
            self._persist_locked()

    def fail_run(self, error_message: str, cancelled: bool = False) -> None:
        with self._lock:
            now_iso = datetime.now(timezone.utc).isoformat()
            elapsed = round(time.time() - self._state.get("_start_ts", time.time()), 2)
            self._state["status"] = "cancelled" if cancelled else "failed"
            self._state["end_time"] = now_iso
            self._state["elapsed_seconds"] = elapsed
            self._state["error"] = error_message
            self._state["message"] = error_message
            self._persist_locked()


def build_keras_live_callback(tracker: LiveTrainingTracker, total_batches: int):
    """Return a genuine tf.keras.callbacks.Callback wired to LiveTrainingTracker."""
    import tensorflow as tf  # Imported only when TF backend is active

    class KerasLiveTrainingCallback(tf.keras.callbacks.Callback):
        def __init__(self, trk: LiveTrainingTracker, n_batches: int):
            super().__init__()
            self.tracker = trk
            self.total_batches = max(1, int(n_batches))
            self.best_val_loss = float("inf")
            self.current_epoch = 1

        def on_epoch_begin(self, epoch, logs=None):
            self.current_epoch = int(epoch) + 1

        def on_train_batch_end(self, batch, logs=None):
            if self.tracker.is_cancelled():
                self.model.stop_training = True
                return
            if (batch + 1) % max(1, self.total_batches // 5) == 0 or (batch + 1) == self.total_batches:
                self.tracker.on_batch_end(self.current_epoch, int(batch) + 1, self.total_batches)

        def on_epoch_end(self, epoch, logs=None):
            logs = logs or {}
            t_loss = float(logs.get("loss", 0.0))
            t_acc = float(logs.get("accuracy", 0.0))
            v_loss = float(logs.get("val_loss", 0.0))
            v_acc = float(logs.get("val_accuracy", 0.0))
            improved = v_loss < self.best_val_loss
            if improved:
                self.best_val_loss = v_loss
            self.tracker.on_epoch_end(
                epoch=int(epoch) + 1,
                train_loss=t_loss,
                train_acc=t_acc,
                val_loss=v_loss,
                val_acc=v_acc,
                checkpoint_saved=improved,
            )
            if self.tracker.is_cancelled():
                self.model.stop_training = True

    return KerasLiveTrainingCallback(tracker, total_batches)
