"""
Model evaluation on the untouched held-out test dataset.

Calculates real Accuracy, Precision, Recall, F1-score (per-class, macro, weighted),
confusion matrix, generates confusion_matrix.png, and runs the 3 demonstration
examples through the actual saved 1D CNN model.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from config import (
    CHARTS_DIR,
    CLASSIFICATION_REPORT_PATH,
    DEMO_EXAMPLES,
    LABEL_ENCODER_PATH,
    MODELS_DIR,
    REPORTS_DIR,
    SENTIMENT_CLASSES,
    TEST_SPLIT_PATH,
    TOKENIZER_PATH,
    ensure_directories,
)
from src.preprocessing import SentimentLabelEncoder, WordTokenizer
from training.cnn_engine import load_saved_cnn, predict_probabilities
from training.model_registry import get_active_model_metadata


def compute_classification_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, classes: List[str]
) -> Dict[str, Any]:
    """Compute confusion matrix and exact per-class/macro/weighted metrics."""
    n_classes = len(classes)
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1

    total = int(len(y_true))
    correct = int(np.trace(cm))
    accuracy = round(correct / total, 4) if total else 0.0

    per_class: Dict[str, Dict[str, Any]] = {}
    precisions, recalls, f1s, supports = [], [], [], []
    for idx, cls_name in enumerate(classes):
        tp = int(cm[idx, idx])
        fp = int(cm[:, idx].sum() - tp)
        fn = int(cm[idx, :].sum() - tp)
        support = int(cm[idx, :].sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[cls_name] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1_score": round(f1, 4),
            "support": support,
        }
        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)
        supports.append(support)

    weights = np.array(supports, dtype=float) / max(1, sum(supports))
    macro_avg = {
        "precision": round(float(np.mean(precisions)), 4),
        "recall": round(float(np.mean(recalls)), 4),
        "f1_score": round(float(np.mean(f1s)), 4),
        "support": total,
    }
    weighted_avg = {
        "precision": round(float(np.sum(np.array(precisions) * weights)), 4),
        "recall": round(float(np.sum(np.array(recalls) * weights)), 4),
        "f1_score": round(float(np.sum(np.array(f1s) * weights)), 4),
        "support": total,
    }

    return {
        "accuracy": accuracy,
        "total_samples": total,
        "correct_predictions": correct,
        "per_class": per_class,
        "macro_avg": macro_avg,
        "weighted_avg": weighted_avg,
        "confusion_matrix": cm.tolist(),
        "classes": classes,
    }


def plot_confusion_matrix(cm: np.ndarray, classes: List[str], out_path: Path) -> None:
    """Plot and save confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(5.8, 4.8), dpi=200)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=classes,
        yticklabels=classes,
        cbar=True,
        linewidths=0.8,
        linecolor="#e2e8f0",
        annot_kws={"size": 12, "weight": "bold"},
        ax=ax,
    )
    ax.set_title("1D CNN Confusion Matrix (Held-Out Test Set)", fontsize=12.0, fontweight="bold", pad=10)
    ax.set_xlabel("Predicted Sentiment", fontsize=10.5)
    ax.set_ylabel("Actual Sentiment", fontsize=10.5)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copy2(out_path, CHARTS_DIR / "confusion_matrix.png")


def evaluate_active_model() -> Dict[str, Any]:
    """Evaluate the active saved 1D CNN model on the untouched test split."""
    ensure_directories()
    active_meta = get_active_model_metadata()
    if not active_meta:
        raise RuntimeError("No active trained model found. Run training/train_model.py first.")
    if not TEST_SPLIT_PATH.exists():
        raise FileNotFoundError("Held-out test split not found. Run training/prepare_dataset.py first.")

    model_path = MODELS_DIR / active_meta["model_path"]
    model = load_saved_cnn(model_path)
    tokenizer = WordTokenizer.load(TOKENIZER_PATH)
    encoder = SentimentLabelEncoder.load(LABEL_ENCODER_PATH)

    test_df = pd.read_csv(TEST_SPLIT_PATH)
    X_test = tokenizer.texts_to_padded_sequences(test_df["text"].tolist())
    y_true = encoder.encode(test_df["sentiment"].tolist())

    probs = predict_probabilities(model, X_test)
    y_pred = np.argmax(probs, axis=1)

    metrics = compute_classification_metrics(y_true, y_pred, SENTIMENT_CLASSES)
    cm_arr = np.array(metrics["confusion_matrix"], dtype=int)
    plot_confusion_matrix(cm_arr, SENTIMENT_CLASSES, REPORTS_DIR / "confusion_matrix.png")

    # Run the 3 required demonstration examples through the actual model
    demo_results = []
    X_demo = tokenizer.texts_to_padded_sequences([ex["text"] for ex in DEMO_EXAMPLES])
    demo_probs = predict_probabilities(model, X_demo)
    for ex, p_vec in zip(DEMO_EXAMPLES, demo_probs):
        pred_idx = int(np.argmax(p_vec))
        pred_label = encoder.id_to_label[pred_idx]
        prob_map = {encoder.id_to_label[i]: round(float(p_vec[i]) * 100.0, 2) for i in range(len(SENTIMENT_CLASSES))}
        demo_results.append(
            {
                "text": ex["text"],
                "expected": ex["expected"],
                "predicted": pred_label,
                "correct": pred_label == ex["expected"],
                "confidence_pct": round(float(p_vec[pred_idx]) * 100.0, 2),
                "probabilities_pct": prob_map,
            }
        )

    report = {
        "version_id": active_meta["version_id"],
        "engine": active_meta["engine"],
        "test_metrics": metrics,
        "demo_predictions": demo_results,
    }
    with open(CLASSIFICATION_REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report


if __name__ == "__main__":
    rep = evaluate_active_model()
    tm = rep["test_metrics"]
    print(f"Evaluated {rep['version_id']} on {tm['total_samples']} untouched test samples:")
    print(f"  Test Accuracy : {tm['accuracy']*100:.2f}% ({tm['correct_predictions']}/{tm['total_samples']})")
    print(f"  Macro F1      : {tm['macro_avg']['f1_score']*100:.2f}%")
    print("  Per-class     :", tm["per_class"])
    print("  Confusion Mat :", tm["confusion_matrix"])
    print("  Demo Examples :")
    for d in rep["demo_predictions"]:
        print(f"    [{d['expected']} -> {d['predicted']} ({d['confidence_pct']}%)] {d['text']}")
