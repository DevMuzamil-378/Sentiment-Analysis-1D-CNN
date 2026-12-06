"""
Baseline model comparison: TF-IDF + Multinomial Logistic Regression on the exact
same stratified train/test splits as the 1D CNN.

Uses scikit-learn when installed, and a genuine NumPy/SciPy TF-IDF + L2
Multinomial Logistic Regression (L-BFGS-B) fallback in offline environments.
"""
from __future__ import annotations

import json
import math
from collections import Counter
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from config import (
    BASELINE_REPORT_PATH,
    CLASSIFICATION_REPORT_PATH,
    RANDOM_SEED,
    SENTIMENT_CLASSES,
    TEST_SPLIT_PATH,
    TRAIN_SPLIT_PATH,
    ensure_directories,
)
from src.preprocessing import SentimentLabelEncoder, tokenize_text
from training.evaluate_model import compute_classification_metrics

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    HAS_SKLEARN = True
except Exception:
    HAS_SKLEARN = False


def _run_numpy_tfidf_logreg(
    train_texts: List[str], y_train: np.ndarray, test_texts: List[str], y_test: np.ndarray
) -> np.ndarray:
    """Genuine TF-IDF + L2-regularized Multinomial Logistic Regression in NumPy/SciPy."""
    # Fit vocabulary & IDF strictly on training set
    doc_freq: Counter = Counter()
    train_tokens = [tokenize_text(t) for t in train_texts]
    for toks in train_tokens:
        doc_freq.update(set(toks))

    vocab = {w: i for i, (w, _) in enumerate(doc_freq.most_common(3000))}
    n_docs = len(train_tokens)
    V = len(vocab)
    idf = np.zeros(V, dtype=np.float64)
    for w, idx in vocab.items():
        idf[idx] = math.log((1.0 + n_docs) / (1.0 + doc_freq[w])) + 1.0

    def vectorize(token_lists: List[List[str]]) -> np.ndarray:
        M = np.zeros((len(token_lists), V), dtype=np.float64)
        for r, toks in enumerate(token_lists):
            if not toks:
                continue
            counts = Counter(toks)
            for w, c in counts.items():
                if w in vocab:
                    M[r, vocab[w]] = (c / len(toks)) * idf[vocab[w]]
            norm = np.linalg.norm(M[r])
            if norm > 0:
                M[r] /= norm
        return M

    X_tr = vectorize(train_tokens)
    X_te = vectorize([tokenize_text(t) for t in test_texts])

    # Add bias column
    X_tr_b = np.hstack([X_tr, np.ones((len(X_tr), 1))])
    X_te_b = np.hstack([X_te, np.ones((len(X_te), 1))])

    C = len(SENTIMENT_CLASSES)
    D = X_tr_b.shape[1]
    Y_oh = np.eye(C, dtype=np.float64)[y_train]
    reg = 1.0 / len(X_tr_b)

    def loss_and_grad(params: np.ndarray):
        W = params.reshape(D, C)
        logits = X_tr_b @ W
        logits -= np.max(logits, axis=1, keepdims=True)
        exps = np.exp(logits)
        probs = exps / np.sum(exps, axis=1, keepdims=True)
        loss = -np.mean(np.sum(Y_oh * np.log(np.clip(probs, 1e-12, 1.0)), axis=1))
        loss += 0.5 * reg * np.sum(W[:-1] ** 2)
        grad = (X_tr_b.T @ (probs - Y_oh)) / len(X_tr_b)
        grad[:-1] += reg * W[:-1]
        return loss, grad.ravel()

    res = minimize(loss_and_grad, np.zeros(D * C), jac=True, method="L-BFGS-B", options={"maxiter": 200})
    W_opt = res.x.reshape(D, C)
    test_logits = X_te_b @ W_opt
    return np.argmax(test_logits, axis=1)


def run_baseline_comparison() -> Dict[str, Any]:
    """Train and evaluate TF-IDF + Logistic Regression baseline on identical splits."""
    ensure_directories()
    train_df = pd.read_csv(TRAIN_SPLIT_PATH)
    test_df = pd.read_csv(TEST_SPLIT_PATH)
    encoder = SentimentLabelEncoder(SENTIMENT_CLASSES)
    y_train = encoder.encode(train_df["sentiment"].tolist())
    y_test = encoder.encode(test_df["sentiment"].tolist())

    if HAS_SKLEARN:
        vec = TfidfVectorizer(max_features=3000, ngram_range=(1, 2))
        X_tr = vec.fit_transform(train_df["cleaned_text"].tolist())
        X_te = vec.transform(test_df["cleaned_text"].tolist())
        clf = LogisticRegression(max_iter=500, random_state=RANDOM_SEED)
        clf.fit(X_tr, y_train)
        y_pred = clf.predict(X_te)
        impl_name = "Scikit-learn TF-IDF + Logistic Regression"
    else:
        y_pred = _run_numpy_tfidf_logreg(
            train_df["text"].tolist(), y_train, test_df["text"].tolist(), y_test
        )
        impl_name = "NumPy/SciPy TF-IDF + Multinomial Logistic Regression"

    metrics = compute_classification_metrics(y_test, y_pred, SENTIMENT_CLASSES)

    cnn_summary = None
    if CLASSIFICATION_REPORT_PATH.exists():
        with open(CLASSIFICATION_REPORT_PATH, "r", encoding="utf-8") as f:
            cnn_rep = json.load(f)
        cnn_summary = {
            "version_id": cnn_rep["version_id"],
            "accuracy": cnn_rep["test_metrics"]["accuracy"],
            "macro_f1": cnn_rep["test_metrics"]["macro_avg"]["f1_score"],
        }

    report = {
        "model_name": impl_name,
        "test_metrics": metrics,
        "cnn_comparison": cnn_summary,
    }
    with open(BASELINE_REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


if __name__ == "__main__":
    rep = run_baseline_comparison()
    print(f"Baseline ({rep['model_name']}):")
    print(f"  Test Accuracy : {rep['test_metrics']['accuracy']*100:.2f}%")
    print(f"  Macro F1      : {rep['test_metrics']['macro_avg']['f1_score']*100:.2f}%")
    if rep["cnn_comparison"]:
        print(f"  1D CNN Acc    : {rep['cnn_comparison']['accuracy']*100:.2f}% | Macro F1: {rep['cnn_comparison']['macro_f1']*100:.2f}%")
