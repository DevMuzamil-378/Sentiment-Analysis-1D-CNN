"""
End-to-end 1D CNN training pipeline with versioned artifacts, live callbacks,
safe supplemental data integration, and evaluation plot generation.
"""
from __future__ import annotations

import json
import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import (
    CHARTS_DIR,
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_LEARNING_RATE,
    MAX_SEQ_LEN,
    MAX_VOCAB_SIZE,
    RANDOM_SEED,
    REPORTS_DIR,
    SENTIMENT_CLASSES,
    SUPPLEMENTAL_EXAMPLES_PATH,
    TRAIN_SPLIT_PATH,
    TRAINING_HISTORY_PATH,
    VAL_SPLIT_PATH,
    ensure_directories,
)
from src.preprocessing import SentimentLabelEncoder, WordTokenizer
from training.cnn_engine import get_active_backend_name, train_1d_cnn
from training.model_registry import (
    get_version_dir,
    next_version_id,
    promote_version,
    save_version_metadata,
    should_promote_version,
)
from training.prepare_dataset import prepare_dataset
from training.training_callbacks import LiveTrainingTracker


def plot_training_curves(history: Dict[str, list], out_dir: Path = REPORTS_DIR) -> None:
    """Generate and save real training/validation accuracy and loss charts."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    epochs = list(range(1, len(history["accuracy"]) + 1))

    # 1. Accuracy curve
    fig, ax = plt.subplots(figsize=(6.8, 4.0), dpi=200)
    ax.plot(epochs, [a * 100 for a in history["accuracy"]], marker="o", linewidth=2.2, color="#1d4ed8", label="Training Accuracy")
    ax.plot(epochs, [a * 100 for a in history["val_accuracy"]], marker="s", linewidth=2.2, color="#059669", label="Validation Accuracy")
    ax.set_title("1D CNN Training vs. Validation Accuracy", fontsize=12.5, fontweight="bold", pad=10)
    ax.set_xlabel("Epoch", fontsize=10.5)
    ax.set_ylabel("Accuracy (%)", fontsize=10.5)
    ax.set_xticks(epochs)
    ax.set_ylim(0, 105)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    acc_path = out_dir / "training_accuracy.png"
    fig.savefig(acc_path, dpi=200)
    plt.close(fig)
    shutil.copy2(acc_path, CHARTS_DIR / "training_accuracy.png")

    # 2. Loss curve
    fig, ax = plt.subplots(figsize=(6.8, 4.0), dpi=200)
    ax.plot(epochs, history["loss"], marker="o", linewidth=2.2, color="#dc2626", label="Training Loss")
    ax.plot(epochs, history["val_loss"], marker="s", linewidth=2.2, color="#d97706", label="Validation Loss")
    ax.set_title("1D CNN Training vs. Validation Loss (Categorical Cross-Entropy)", fontsize=12.0, fontweight="bold", pad=10)
    ax.set_xlabel("Epoch", fontsize=10.5)
    ax.set_ylabel("Loss", fontsize=10.5)
    ax.set_xticks(epochs)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    loss_path = out_dir / "training_loss.png"
    fig.savefig(loss_path, dpi=200)
    plt.close(fig)
    shutil.copy2(loss_path, CHARTS_DIR / "training_loss.png")


def run_training_pipeline(
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    include_supplemental: bool = False,
    tracker: Optional[LiveTrainingTracker] = None,
    force_promote: bool = False,
) -> Dict[str, Any]:
    """
    Execute a genuine 1D CNN training run, save versioned artifacts,
    validate before promotion, and generate training curves.
    """
    ensure_directories()

    if not TRAIN_SPLIT_PATH.exists() or not VAL_SPLIT_PATH.exists():
        prepare_dataset()

    train_df = pd.read_csv(TRAIN_SPLIT_PATH)
    val_df = pd.read_csv(VAL_SPLIT_PATH)

    # Optionally merge approved supplemental user examples into TRAINING split only
    # (the held-out test set is NEVER touched or contaminated).
    supplemental_used = 0
    if include_supplemental and SUPPLEMENTAL_EXAMPLES_PATH.exists():
        sup_df = pd.read_csv(SUPPLEMENTAL_EXAMPLES_PATH)
        if not sup_df.empty and "status" in sup_df.columns:
            approved = sup_df[sup_df["status"] == "approved"][["text", "sentiment", "cleaned_text"]].copy()
            if not approved.empty:
                supplemental_used = int(len(approved))
                train_df = pd.concat([train_df, approved], ignore_index=True)
                train_df = train_df.drop_duplicates(subset=["cleaned_text"], keep="first").reset_index(drop=True)

    run_id = f"run_{uuid.uuid4().hex[:8]}"
    engine_name = get_active_backend_name()

    if tracker is not None:
        tracker.start_run(
            run_id=run_id,
            total_epochs=epochs,
            engine=engine_name,
            include_supplemental=include_supplemental,
            supplemental_count=supplemental_used,
            train_samples=int(len(train_df)),
            val_samples=int(len(val_df)),
        )

    try:
        # Fit tokenizer strictly on training texts to prevent data leakage
        tokenizer = WordTokenizer(max_vocab_size=MAX_VOCAB_SIZE, max_seq_len=MAX_SEQ_LEN)
        tokenizer.fit_on_texts(train_df["text"].tolist())
        encoder = SentimentLabelEncoder(SENTIMENT_CLASSES)

        X_train = tokenizer.texts_to_padded_sequences(train_df["text"].tolist())
        y_train = encoder.encode(train_df["sentiment"].tolist())
        X_val = tokenizer.texts_to_padded_sequences(val_df["text"].tolist())
        y_val = encoder.encode(val_df["sentiment"].tolist())

        version_id = next_version_id()
        vdir = get_version_dir(version_id)
        vdir.mkdir(parents=True, exist_ok=True)

        result = train_1d_cnn(
            X_train=X_train,
            y_train_ids=y_train,
            X_val=X_val,
            y_val_ids=y_val,
            vocab_size=tokenizer.vocab_size,
            save_dir=vdir,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            tracker=tracker,
        )

        if tracker is not None and tracker.is_cancelled():
            shutil.rmtree(vdir, ignore_errors=True)
            tracker.fail_run("Training run was cancelled by user.", cancelled=True)
            return {"status": "cancelled", "run_id": run_id}

        # Save tokenizer, label encoder, and history inside the version folder
        tokenizer.save(vdir / "tokenizer.pkl")
        encoder.save(vdir / "label_encoder.pkl")

        history = result["history"]
        with open(vdir / "training_history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        trained_at = datetime.now(timezone.utc).isoformat()
        metadata = {
            "version_id": version_id,
            "run_id": run_id,
            "trained_at": trained_at,
            "engine": result["engine"],
            "model_filename": result["model_filename"],
            "architecture_layers": result["architecture_layers"],
            "parameter_count": result["parameter_count"],
            "vocab_size": tokenizer.vocab_size,
            "max_seq_len": MAX_SEQ_LEN,
            "classes": SENTIMENT_CLASSES,
            "train_samples": int(len(train_df)),
            "val_samples": int(len(val_df)),
            "include_supplemental": bool(include_supplemental),
            "supplemental_examples_used": supplemental_used,
            "epochs_requested": int(epochs),
            "epochs_completed": len(history["loss"]),
            "batch_size": int(batch_size),
            "learning_rate": float(learning_rate),
            "random_seed": RANDOM_SEED,
            "final_train_accuracy": history["accuracy"][-1] if history["accuracy"] else 0.0,
            "final_train_loss": history["loss"][-1] if history["loss"] else 0.0,
            "best_val_accuracy": result["best_val_accuracy"],
            "best_val_loss": result["best_val_loss"],
        }
        save_version_metadata(version_id, metadata)

        # Validate before promoting to active model
        should_promote, promo_reason = should_promote_version(
            candidate_val_acc=result["best_val_accuracy"],
            candidate_val_loss=result["best_val_loss"],
            force_if_no_active=True,
        )
        if force_promote:
            should_promote = True
            promo_reason = "Promoted as initial active model."

        if should_promote:
            promote_version(version_id)
            with open(TRAINING_HISTORY_PATH, "w", encoding="utf-8") as f:
                json.dump(history, f, indent=2)
            plot_training_curves(history, REPORTS_DIR)

        metadata["promoted_to_active"] = should_promote
        metadata["promotion_reason"] = promo_reason
        save_version_metadata(version_id, metadata)

        if tracker is not None:
            tracker.complete_run(
                version_id=version_id,
                promoted=should_promote,
                message=f"Completed {version_id} — Val Acc: {result['best_val_accuracy']*100:.2f}%. {promo_reason}",
            )

        return {
            "status": "completed",
            "version_id": version_id,
            "metadata": metadata,
            "history": history,
        }

    except Exception as exc:
        if tracker is not None:
            tracker.fail_run(f"Training failed: {exc}", cancelled=False)
        raise


if __name__ == "__main__":
    tracker = LiveTrainingTracker()
    out = run_training_pipeline(tracker=tracker, force_promote=True)
    meta = out["metadata"]
    print(f"Trained {meta['version_id']} using {meta['engine']}")
    print(f"Epochs completed: {meta['epochs_completed']}/{meta['epochs_requested']}")
    print(f"Final Train Acc: {meta['final_train_accuracy']*100:.2f}% | Best Val Acc: {meta['best_val_accuracy']*100:.2f}% | Best Val Loss: {meta['best_val_loss']:.4f}")
    print(f"Parameters: {meta['parameter_count']:,} | Vocab: {meta['vocab_size']}")
