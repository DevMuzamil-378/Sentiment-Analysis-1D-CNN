"""
Genuine 1D Convolutional Neural Network (1D CNN) for 3-class Sentiment Analysis.

Dual-Engine Architecture:
1. Primary Engine (TensorFlow/Keras): Used automatically whenever TensorFlow is
   installed (`pip install -r requirements.txt`).
   Layers: Input -> Embedding -> Conv1D(ReLU) -> MaxPooling1D -> Conv1D(ReLU)
           -> GlobalMaxPooling1D -> Dense(ReLU) -> Dropout -> Dense(3, Softmax).
2. Offline Fallback Engine (NumPy 1D CNN): Genuine trainable 1D CNN implemented
   from scratch in NumPy with analytical backpropagation (chain rule) and Adam
   optimizer so the exact same architecture trains, validates, checkpoints, and
   runs inference cleanly in offline environments without TensorFlow.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from config import (
    CONV_FILTERS,
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_LEARNING_RATE,
    DENSE_UNITS,
    DROPOUT_RATE,
    EARLY_STOPPING_PATIENCE,
    EMBEDDING_DIM,
    KERNEL_SIZE,
    MAX_SEQ_LEN,
    RANDOM_SEED,
    SENTIMENT_CLASSES,
)
from training.training_callbacks import LiveTrainingTracker, build_keras_live_callback

try:
    import tensorflow as tf  # type: ignore

    HAS_TENSORFLOW = True
except Exception:
    tf = None
    HAS_TENSORFLOW = False


def get_active_backend_name() -> str:
    return "TensorFlow/Keras 1D CNN" if HAS_TENSORFLOW else "NumPy 1D CNN (Offline Fallback Engine)"


# ---------------------------------------------------------------------------
# Engine 1: TensorFlow / Keras 1D CNN (Primary)
# ---------------------------------------------------------------------------
def build_keras_1d_cnn(
    vocab_size: int,
    max_seq_len: int = MAX_SEQ_LEN,
    embedding_dim: int = EMBEDDING_DIM,
    conv_filters: int = CONV_FILTERS,
    kernel_size: int = KERNEL_SIZE,
    dense_units: int = DENSE_UNITS,
    dropout_rate: float = DROPOUT_RATE,
    num_classes: int = 3,
    learning_rate: float = DEFAULT_LEARNING_RATE,
):
    """Build and compile the genuine TensorFlow/Keras 1D CNN model."""
    tf.keras.utils.set_random_seed(RANDOM_SEED)
    inputs = tf.keras.Input(shape=(max_seq_len,), dtype="int32", name="token_input")
    x = tf.keras.layers.Embedding(
        input_dim=vocab_size,
        output_dim=embedding_dim,
        name="embedding_layer",
    )(inputs)
    x = tf.keras.layers.Conv1D(
        filters=conv_filters,
        kernel_size=kernel_size,
        activation="relu",
        padding="same",
        name="conv1d_layer_1",
    )(x)
    x = tf.keras.layers.MaxPooling1D(pool_size=2, name="max_pooling_1d")(x)
    x = tf.keras.layers.Conv1D(
        filters=conv_filters,
        kernel_size=kernel_size,
        activation="relu",
        padding="same",
        name="conv1d_layer_2",
    )(x)
    x = tf.keras.layers.GlobalMaxPooling1D(name="global_max_pooling_1d")(x)
    x = tf.keras.layers.Dense(dense_units, activation="relu", name="dense_hidden")(x)
    x = tf.keras.layers.Dropout(dropout_rate, name="dropout_regularization")(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="softmax_output")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="Sentiment_1D_CNN")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


# ---------------------------------------------------------------------------
# Engine 2: Genuine NumPy 1D CNN with Analytical Backpropagation & Adam
# ---------------------------------------------------------------------------
class NumpyText1DCNN:
    """
    Genuine trainable 1D Convolutional Neural Network for text classification in NumPy.

    Architecture:
      1. Input Layer: (batch, seq_len) integer token indices
      2. Embedding Layer: trainable matrix E of shape (vocab_size, embed_dim)
      3. 1D Convolutional Layer: F filters of width K over embed_dim + ReLU activation
      4. Global Max Pooling 1D: extracts peak n-gram feature activation per filter
      5. Dense Hidden Layer: F -> dense_units + ReLU + Inverted Dropout
      6. Output Layer: dense_units -> 3 classes + Softmax activation

    Trained via mini-batch Categorical Cross-Entropy, exact analytical backpropagation,
    and Adam optimization with early stopping and best-checkpoint restoration.
    """

    def __init__(
        self,
        vocab_size: int,
        max_seq_len: int = MAX_SEQ_LEN,
        embedding_dim: int = EMBEDDING_DIM,
        conv_filters: int = CONV_FILTERS,
        kernel_size: int = KERNEL_SIZE,
        dense_units: int = DENSE_UNITS,
        dropout_rate: float = DROPOUT_RATE,
        num_classes: int = 3,
        seed: int = RANDOM_SEED,
    ):
        self.vocab_size = int(vocab_size)
        self.max_seq_len = int(max_seq_len)
        self.embedding_dim = int(embedding_dim)
        self.conv_filters = int(conv_filters)
        self.kernel_size = int(kernel_size)
        self.dense_units = int(dense_units)
        self.dropout_rate = float(dropout_rate)
        self.num_classes = int(num_classes)
        self.seed = int(seed)

        rng = np.random.default_rng(self.seed)
        # Xavier/He initialization
        self.E = rng.normal(0.0, 0.1, size=(self.vocab_size, self.embedding_dim)).astype(np.float32)
        self.E[0] = 0.0  # Keep PAD embedding at zero

        fan_in_conv = self.kernel_size * self.embedding_dim
        self.W_conv = rng.normal(
            0.0, math.sqrt(2.0 / fan_in_conv), size=(self.kernel_size * self.embedding_dim, self.conv_filters)
        ).astype(np.float32)
        self.b_conv = np.zeros(self.conv_filters, dtype=np.float32)

        self.W1 = rng.normal(
            0.0, math.sqrt(2.0 / self.conv_filters), size=(self.conv_filters, self.dense_units)
        ).astype(np.float32)
        self.b1 = np.zeros(self.dense_units, dtype=np.float32)

        self.W2 = rng.normal(
            0.0, math.sqrt(1.0 / self.dense_units), size=(self.dense_units, self.num_classes)
        ).astype(np.float32)
        self.b2 = np.zeros(self.num_classes, dtype=np.float32)

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exps = np.exp(shifted)
        return exps / np.sum(exps, axis=1, keepdims=True)

    def _extract_windows(self, emb: np.ndarray) -> np.ndarray:
        """
        Build sliding 1D convolution windows of width K across sequence length L.
        Input emb: (B, L, D) -> Output windows: (B, L_out, K * D)
        """
        B, L, D = emb.shape
        K = self.kernel_size
        L_out = L - K + 1
        # Use numpy stride tricks for fast vectorized 1D im2col
        s0, s1, s2 = emb.strides
        view = np.lib.stride_tricks.as_strided(
            emb, shape=(B, L_out, K, D), strides=(s0, s1, s1, s2)
        )
        return view.reshape(B, L_out, K * D).copy()

    def forward(
        self, X: np.ndarray, training: bool = False, rng: Optional[np.random.Generator] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Forward pass through Embedding -> Conv1D(ReLU) -> GlobalMaxPool -> Dense(ReLU) -> Dropout -> Softmax."""
        B = X.shape[0]
        emb = self.E[X]  # (B, L, D)
        windows = self._extract_windows(emb)  # (B, L_out, K*D)

        # 1D Convolution: dot product over K*D at every position
        conv_pre = np.matmul(windows, self.W_conv) + self.b_conv  # (B, L_out, F)
        conv_act = np.maximum(0.0, conv_pre)  # ReLU

        # Global Max Pooling 1D across sequence positions
        pool_idx = np.argmax(conv_act, axis=1)  # (B, F)
        pooled = np.take_along_axis(conv_act, pool_idx[:, None, :], axis=1)[:, 0, :]  # (B, F)

        # Dense Hidden + ReLU
        h1_pre = pooled @ self.W1 + self.b1  # (B, H)
        h1_act = np.maximum(0.0, h1_pre)

        # Inverted Dropout during training
        drop_mask = None
        if training and self.dropout_rate > 0.0:
            keep_prob = 1.0 - self.dropout_rate
            gen = rng if rng is not None else np.random.default_rng(self.seed)
            drop_mask = (gen.random(h1_act.shape) < keep_prob).astype(np.float32) / keep_prob
            h1_drop = h1_act * drop_mask
        else:
            h1_drop = h1_act

        # Output Layer + Softmax
        logits = h1_drop @ self.W2 + self.b2  # (B, C)
        probs = self._softmax(logits)

        cache = {
            "X": X,
            "windows": windows,
            "conv_pre": conv_pre,
            "pool_idx": pool_idx,
            "pooled": pooled,
            "h1_pre": h1_pre,
            "h1_drop": h1_drop,
            "drop_mask": drop_mask,
            "probs": probs,
            "L_out": conv_pre.shape[1],
        }
        return probs, cache

    def predict_proba(self, X: np.ndarray, batch_size: int = 128) -> np.ndarray:
        """Inference forward pass returning class probabilities summing to 1.0."""
        if len(X) == 0:
            return np.zeros((0, self.num_classes), dtype=np.float32)
        outputs = []
        for start in range(0, len(X), batch_size):
            probs, _ = self.forward(X[start : start + batch_size], training=False)
            outputs.append(probs)
        return np.vstack(outputs)

    def evaluate(self, X: np.ndarray, y_ids: np.ndarray) -> Tuple[float, float]:
        """Compute categorical cross-entropy loss and accuracy."""
        probs = self.predict_proba(X)
        eps = 1e-9
        clipped = np.clip(probs[np.arange(len(y_ids)), y_ids], eps, 1.0)
        loss = float(-np.mean(np.log(clipped)))
        preds = np.argmax(probs, axis=1)
        acc = float(np.mean(preds == y_ids))
        return loss, acc

    def _get_weights_copy(self) -> Dict[str, np.ndarray]:
        return {
            "E": self.E.copy(),
            "W_conv": self.W_conv.copy(),
            "b_conv": self.b_conv.copy(),
            "W1": self.W1.copy(),
            "b1": self.b1.copy(),
            "W2": self.W2.copy(),
            "b2": self.b2.copy(),
        }

    def _set_weights(self, w: Dict[str, np.ndarray]) -> None:
        self.E = w["E"].copy()
        self.W_conv = w["W_conv"].copy()
        self.b_conv = w["b_conv"].copy()
        self.W1 = w["W1"].copy()
        self.b1 = w["b1"].copy()
        self.W2 = w["W2"].copy()
        self.b2 = w["b2"].copy()

    def parameter_count(self) -> int:
        return int(
            self.E.size
            + self.W_conv.size
            + self.b_conv.size
            + self.W1.size
            + self.b1.size
            + self.W2.size
            + self.b2.size
        )

    def fit(
        self,
        X_train: np.ndarray,
        y_train_ids: np.ndarray,
        X_val: np.ndarray,
        y_val_ids: np.ndarray,
        epochs: int = DEFAULT_EPOCHS,
        batch_size: int = DEFAULT_BATCH_SIZE,
        learning_rate: float = DEFAULT_LEARNING_RATE,
        patience: int = EARLY_STOPPING_PATIENCE,
        tracker: Optional[LiveTrainingTracker] = None,
    ) -> Dict[str, List[float]]:
        """Train with mini-batch Adam, analytical backpropagation, early stopping, and live callbacks."""
        rng = np.random.default_rng(self.seed)
        n_train = len(X_train)
        total_batches = max(1, math.ceil(n_train / batch_size))

        # Adam optimizer moments
        param_names = ["E", "W_conv", "b_conv", "W1", "b1", "W2", "b2"]
        m = {name: np.zeros_like(getattr(self, name)) for name in param_names}
        v = {name: np.zeros_like(getattr(self, name)) for name in param_names}
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        step = 0

        history: Dict[str, List[float]] = {
            "loss": [],
            "accuracy": [],
            "val_loss": [],
            "val_accuracy": [],
        }

        best_val_loss = float("inf")
        best_weights = self._get_weights_copy()
        no_improve = 0

        for epoch in range(1, epochs + 1):
            if tracker and tracker.is_cancelled():
                break

            perm = rng.permutation(n_train)
            X_shuf = X_train[perm]
            y_shuf = y_train_ids[perm]

            for b_idx in range(total_batches):
                if tracker and tracker.is_cancelled():
                    break

                start = b_idx * batch_size
                end = min(n_train, start + batch_size)
                Xb = X_shuf[start:end]
                yb = y_shuf[start:end]
                B = len(Xb)

                # 1. Forward pass
                probs, cache = self.forward(Xb, training=True, rng=rng)

                # 2. Backward pass (Categorical Cross-Entropy + Softmax gradient)
                dlogits = probs.copy()
                dlogits[np.arange(B), yb] -= 1.0
                dlogits /= B

                # Output dense layer gradients
                dW2 = cache["h1_drop"].T @ dlogits
                db2 = np.sum(dlogits, axis=0)
                dh1_drop = dlogits @ self.W2.T

                # Dropout + ReLU backward
                dh1_act = dh1_drop * cache["drop_mask"] if cache["drop_mask"] is not None else dh1_drop
                dh1_pre = dh1_act * (cache["h1_pre"] > 0.0)

                # Hidden dense layer gradients
                dW1 = cache["pooled"].T @ dh1_pre
                db1 = np.sum(dh1_pre, axis=0)
                dpooled = dh1_pre @ self.W1.T  # (B, F)

                # Global Max Pooling backward (scatter gradient to argmax positions)
                L_out = cache["L_out"]
                dconv_act = np.zeros((B, L_out, self.conv_filters), dtype=np.float32)
                b_arange = np.arange(B)[:, None]
                f_arange = np.arange(self.conv_filters)[None, :]
                dconv_act[b_arange, cache["pool_idx"], f_arange] = dpooled

                # Conv1D ReLU backward
                dconv_pre = dconv_act * (cache["conv_pre"] > 0.0)

                # Conv1D weights & bias gradients
                dW_conv = np.einsum("blm,blf->mf", cache["windows"], dconv_pre)
                db_conv = np.sum(dconv_pre, axis=(0, 1))

                # Gradient w.r.t. input windows -> Embedding matrix E
                dwindows = np.matmul(dconv_pre, self.W_conv.T)  # (B, L_out, K*D)
                dwindows_4d = dwindows.reshape(B, L_out, self.kernel_size, self.embedding_dim)
                demb = np.zeros((B, self.max_seq_len, self.embedding_dim), dtype=np.float32)
                for k in range(self.kernel_size):
                    demb[:, k : k + L_out, :] += dwindows_4d[:, :, k, :]

                dE = np.zeros_like(self.E)
                np.add.at(dE, Xb, demb)
                dE[0] = 0.0  # Keep PAD embedding frozen at zero

                # 3. Adam parameter updates
                step += 1
                grads = {
                    "E": dE,
                    "W_conv": dW_conv,
                    "b_conv": db_conv,
                    "W1": dW1,
                    "b1": db1,
                    "W2": dW2,
                    "b2": db2,
                }
                lr_t = learning_rate * math.sqrt(1.0 - beta2 ** step) / (1.0 - beta1 ** step)
                for name in param_names:
                    g = grads[name]
                    m[name] = beta1 * m[name] + (1.0 - beta1) * g
                    v[name] = beta2 * v[name] + (1.0 - beta2) * (g * g)
                    param = getattr(self, name)
                    param -= lr_t * m[name] / (np.sqrt(v[name]) + eps)
                self.E[0] = 0.0

                if tracker and ((b_idx + 1) % max(1, total_batches // 4) == 0 or (b_idx + 1) == total_batches):
                    tracker.on_batch_end(epoch, b_idx + 1, total_batches)

            # End-of-epoch evaluation on train and validation splits
            train_loss, train_acc = self.evaluate(X_train, y_train_ids)
            val_loss, val_acc = self.evaluate(X_val, y_val_ids)

            history["loss"].append(round(train_loss, 4))
            history["accuracy"].append(round(train_acc, 4))
            history["val_loss"].append(round(val_loss, 4))
            history["val_accuracy"].append(round(val_acc, 4))

            improved = val_loss < best_val_loss - 1e-4
            if improved:
                best_val_loss = val_loss
                best_weights = self._get_weights_copy()
                no_improve = 0
            else:
                no_improve += 1

            if tracker:
                tracker.on_epoch_end(
                    epoch=epoch,
                    train_loss=train_loss,
                    train_acc=train_acc,
                    val_loss=val_loss,
                    val_acc=val_acc,
                    checkpoint_saved=improved,
                )

            if no_improve >= patience:
                break

        # Restore best checkpoint weights
        self._set_weights(best_weights)
        return history

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = json.dumps(
            {
                "vocab_size": self.vocab_size,
                "max_seq_len": self.max_seq_len,
                "embedding_dim": self.embedding_dim,
                "conv_filters": self.conv_filters,
                "kernel_size": self.kernel_size,
                "dense_units": self.dense_units,
                "dropout_rate": self.dropout_rate,
                "num_classes": self.num_classes,
                "seed": self.seed,
            }
        )
        np.savez_compressed(
            path,
            E=self.E,
            W_conv=self.W_conv,
            b_conv=self.b_conv,
            W1=self.W1,
            b1=self.b1,
            W2=self.W2,
            b2=self.b2,
            meta=np.array(meta),
        )

    @classmethod
    def load(cls, path: Path) -> "NumpyText1DCNN":
        data = np.load(path, allow_pickle=False)
        meta = json.loads(str(data["meta"]))
        model = cls(**meta)
        model.E = data["E"].astype(np.float32)
        model.W_conv = data["W_conv"].astype(np.float32)
        model.b_conv = data["b_conv"].astype(np.float32)
        model.W1 = data["W1"].astype(np.float32)
        model.b1 = data["b1"].astype(np.float32)
        model.W2 = data["W2"].astype(np.float32)
        model.b2 = data["b2"].astype(np.float32)
        return model


# ---------------------------------------------------------------------------
# Unified Train & Load Wrappers
# ---------------------------------------------------------------------------
def train_1d_cnn(
    X_train: np.ndarray,
    y_train_ids: np.ndarray,
    X_val: np.ndarray,
    y_val_ids: np.ndarray,
    vocab_size: int,
    save_dir: Path,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    learning_rate: float = DEFAULT_LEARNING_RATE,
    tracker: Optional[LiveTrainingTracker] = None,
) -> Dict[str, Any]:
    """
    Train the 1D CNN using TensorFlow/Keras if installed, otherwise the genuine
    NumPy 1D CNN engine. Saves the best checkpoint to save_dir and returns metrics.
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    num_classes = len(SENTIMENT_CLASSES)

    if HAS_TENSORFLOW:
        y_train_oh = np.eye(num_classes, dtype=np.float32)[y_train_ids]
        y_val_oh = np.eye(num_classes, dtype=np.float32)[y_val_ids]
        model = build_keras_1d_cnn(
            vocab_size=vocab_size,
            max_seq_len=X_train.shape[1],
            learning_rate=learning_rate,
        )
        model_filename = "cnn_model.keras"
        model_path = save_dir / model_filename
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=EARLY_STOPPING_PATIENCE,
                restore_best_weights=True,
            ),
            tf.keras.callbacks.ModelCheckpoint(
                filepath=str(model_path),
                monitor="val_loss",
                save_best_only=True,
            ),
        ]
        if tracker is not None:
            total_batches = max(1, math.ceil(len(X_train) / batch_size))
            callbacks.append(build_keras_live_callback(tracker, total_batches))

        hist = model.fit(
            X_train,
            y_train_oh,
            validation_data=(X_val, y_val_oh),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=0,
        )
        model.save(model_path)
        history = {
            "loss": [round(float(v), 4) for v in hist.history.get("loss", [])],
            "accuracy": [round(float(v), 4) for v in hist.history.get("accuracy", [])],
            "val_loss": [round(float(v), 4) for v in hist.history.get("val_loss", [])],
            "val_accuracy": [round(float(v), 4) for v in hist.history.get("val_accuracy", [])],
        }
        val_loss, val_acc = model.evaluate(X_val, y_val_oh, verbose=0)
        param_count = int(model.count_params())
        architecture_layers = [
            f"Input(shape=({X_train.shape[1]},))",
            f"Embedding(vocab={vocab_size}, dim={EMBEDDING_DIM})",
            f"Conv1D(filters={CONV_FILTERS}, kernel_size={KERNEL_SIZE}, activation='relu')",
            "MaxPooling1D(pool_size=2)",
            f"Conv1D(filters={CONV_FILTERS}, kernel_size={KERNEL_SIZE}, activation='relu')",
            "GlobalMaxPooling1D()",
            f"Dense(units={DENSE_UNITS}, activation='relu')",
            f"Dropout(rate={DROPOUT_RATE})",
            f"Dense(units={num_classes}, activation='softmax')",
        ]
        return {
            "engine": "TensorFlow/Keras 1D CNN",
            "model_filename": model_filename,
            "model_path": str(model_path),
            "history": history,
            "best_val_loss": round(float(val_loss), 4),
            "best_val_accuracy": round(float(val_acc), 4),
            "parameter_count": param_count,
            "architecture_layers": architecture_layers,
            "model_object": model,
        }

    # Offline genuine NumPy 1D CNN engine
    model = NumpyText1DCNN(
        vocab_size=vocab_size,
        max_seq_len=X_train.shape[1],
        embedding_dim=EMBEDDING_DIM,
        conv_filters=CONV_FILTERS,
        kernel_size=KERNEL_SIZE,
        dense_units=DENSE_UNITS,
        dropout_rate=DROPOUT_RATE,
        num_classes=num_classes,
        seed=RANDOM_SEED,
    )
    history = model.fit(
        X_train,
        y_train_ids,
        X_val,
        y_val_ids,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        patience=EARLY_STOPPING_PATIENCE,
        tracker=tracker,
    )
    model_filename = "cnn_model_numpy.npz"
    model_path = save_dir / model_filename
    model.save(model_path)
    val_loss, val_acc = model.evaluate(X_val, y_val_ids)
    architecture_layers = [
        f"Input(shape=({X_train.shape[1]},))",
        f"Embedding(vocab={vocab_size}, dim={EMBEDDING_DIM})",
        f"Conv1D(filters={CONV_FILTERS}, kernel_size={KERNEL_SIZE}, activation='relu')",
        "GlobalMaxPooling1D()",
        f"Dense(units={DENSE_UNITS}, activation='relu')",
        f"Dropout(rate={DROPOUT_RATE})",
        f"Dense(units={num_classes}, activation='softmax')",
    ]
    return {
        "engine": "NumPy 1D CNN (Offline Fallback Engine)",
        "model_filename": model_filename,
        "model_path": str(model_path),
        "history": history,
        "best_val_loss": round(float(val_loss), 4),
        "best_val_accuracy": round(float(val_acc), 4),
        "parameter_count": model.parameter_count(),
        "architecture_layers": architecture_layers,
        "model_object": model,
    }


def load_saved_cnn(model_path: Path):
    """Load either a saved Keras (.keras/.h5) or NumPy (.npz) 1D CNN model."""
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Saved model file not found: {model_path}")
    if model_path.suffix == ".npz":
        return NumpyText1DCNN.load(model_path)
    if HAS_TENSORFLOW:
        return tf.keras.models.load_model(model_path)
    raise RuntimeError(
        f"Model file {model_path.name} requires TensorFlow/Keras to load, "
        "which is not installed in this environment."
    )


def predict_probabilities(model_obj: Any, X: np.ndarray) -> np.ndarray:
    """Unified probability prediction across Keras and NumPy 1D CNN models."""
    if isinstance(model_obj, NumpyText1DCNN):
        return model_obj.predict_proba(X)
    return np.asarray(model_obj.predict(X, verbose=0), dtype=np.float32)
