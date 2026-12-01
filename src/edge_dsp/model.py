"""Pure-NumPy Edge ML models, anomaly detection, and evaluation metrics.

Provides lightweight, deterministic models designed for direct C99 export
to resource-constrained microcontrollers (e.g., ARM Cortex-M4F):
- StandardScaler: Z-score feature standardization with zero-variance guard.
- EdgeMLPClassifier: 2-layer ReLU/Softmax MLP trained with Adam + L2 + val checkpointing.
- MahalanobisAnomalyDetector: Regularized Mahalanobis distance OOD detector.
- Evaluation metrics: confusion matrix, accuracy, AUROC, binary F1, and summary report.
"""

from __future__ import annotations

import numpy as np


class StandardScaler:
    """Z-score feature scaler storing per-feature mean and standard deviation."""

    def __init__(self, eps: float = 1e-8) -> None:
        self.eps = float(eps)
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "StandardScaler":
        """Compute per-feature mean and std on training data."""
        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim != 2:
            raise ValueError(f"Expected 2D array for X, got shape {X_arr.shape}.")
        self.mean_ = np.mean(X_arr, axis=0)
        std = np.std(X_arr, axis=0)
        self.std_ = np.where(std < self.eps, self.eps, std)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Standardize features using fitted mean and std."""
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("StandardScaler must be fitted before calling transform().")
        X_arr = np.asarray(X, dtype=np.float64)
        return (X_arr - self.mean_) / self.std_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """Fit to data, then transform it."""
        return self.fit(X).transform(X)


class EdgeMLPClassifier:
    """Pure-NumPy 2-layer MLP classifier for embedded deployment.

    Architecture:
        Dense(input_dim -> hidden_dim, ReLU) -> Dense(hidden_dim -> num_classes, Softmax)

    Trained with Adam optimizer, L2 weight decay, and best validation-loss checkpointing.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 16,
        num_classes: int = 5,
        lr: float = 0.01,
        l2: float = 1e-3,
        epochs: int = 400,
        seed: int = 42,
    ) -> None:
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_classes = int(num_classes)
        self.lr = float(lr)
        self.l2 = float(l2)
        self.epochs = int(epochs)
        self.seed = int(seed)

        rng = np.random.default_rng(self.seed)
        self.W1 = rng.normal(
            0.0, np.sqrt(2.0 / self.input_dim), size=(self.input_dim, self.hidden_dim)
        )
        self.b1 = np.zeros(self.hidden_dim, dtype=np.float64)
        self.W2 = rng.normal(
            0.0, np.sqrt(1.0 / self.hidden_dim), size=(self.hidden_dim, self.num_classes)
        )
        self.b2 = np.zeros(self.num_classes, dtype=np.float64)

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exp_z = np.exp(shifted)
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)

    def _forward(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        z1 = X @ self.W1 + self.b1
        a1 = np.maximum(0.0, z1)
        z2 = a1 @ self.W2 + self.b2
        probs = self._softmax(z2)
        return z1, a1, probs

    def _cross_entropy_loss(self, probs: np.ndarray, y: np.ndarray) -> float:
        n = y.shape[0]
        clipped = np.clip(probs[np.arange(n), y], 1e-12, 1.0)
        return float(-np.mean(np.log(clipped)))

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> dict[str, list[float] | int]:
        """Train the MLP with Adam optimizer and best-loss checkpointing."""
        X_tr = np.asarray(X_train, dtype=np.float64)
        y_tr = np.asarray(y_train, dtype=np.int64)
        if X_tr.ndim != 2 or X_tr.shape[1] != self.input_dim:
            raise ValueError(
                f"Expected X_train shape (N, {self.input_dim}), got {X_tr.shape}."
            )

        has_val = X_val is not None and y_val is not None
        if has_val:
            X_v = np.asarray(X_val, dtype=np.float64)
            y_v = np.asarray(y_val, dtype=np.int64)
        else:
            X_v = None
            y_v = None

        n_samples = X_tr.shape[0]
        y_onehot = np.zeros((n_samples, self.num_classes), dtype=np.float64)
        y_onehot[np.arange(n_samples), y_tr] = 1.0

        # Adam state buffers for W1, b1, W2, b2
        beta1 = 0.9
        beta2 = 0.999
        eps = 1e-8
        params = ["W1", "b1", "W2", "b2"]
        m = {name: np.zeros_like(getattr(self, name)) for name in params}
        v = {name: np.zeros_like(getattr(self, name)) for name in params}

        history: dict[str, list[float] | int] = {
            "train_loss": [],
            "train_acc": [],
            "val_loss": [],
            "val_acc": [],
            "best_epoch": 0,
        }

        best_loss = float("inf")
        best_weights = (
            self.W1.copy(),
            self.b1.copy(),
            self.W2.copy(),
            self.b2.copy(),
        )

        for epoch in range(1, self.epochs + 1):
            z1, a1, probs = self._forward(X_tr)

            ce_loss = self._cross_entropy_loss(probs, y_tr)
            l2_loss = 0.5 * self.l2 * (
                float(np.sum(self.W1 * self.W1)) + float(np.sum(self.W2 * self.W2))
            )
            train_loss = ce_loss + l2_loss
            train_acc = float(np.mean(np.argmax(probs, axis=1) == y_tr))

            # Backpropagation
            dz2 = (probs - y_onehot) / n_samples
            dW2 = a1.T @ dz2 + self.l2 * self.W2
            db2 = np.sum(dz2, axis=0)

            da1 = dz2 @ self.W2.T
            dz1 = da1 * (z1 > 0.0)
            dW1 = X_tr.T @ dz1 + self.l2 * self.W1
            db1 = np.sum(dz1, axis=0)

            grads = {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}

            # Adam parameter update
            b1_corr = 1.0 - beta1**epoch
            b2_corr = 1.0 - beta2**epoch
            for name in params:
                g = grads[name]
                m[name] = beta1 * m[name] + (1.0 - beta1) * g
                v[name] = beta2 * v[name] + (1.0 - beta2) * (g * g)
                m_hat = m[name] / b1_corr
                v_hat = v[name] / b2_corr
                updated = getattr(self, name) - self.lr * m_hat / (np.sqrt(v_hat) + eps)
                setattr(self, name, updated)

            history["train_loss"].append(train_loss)  # type: ignore[union-attr]
            history["train_acc"].append(train_acc)  # type: ignore[union-attr]

            if has_val and X_v is not None and y_v is not None:
                _, _, val_probs = self._forward(X_v)
                val_loss = self._cross_entropy_loss(val_probs, y_v)
                val_acc = float(np.mean(np.argmax(val_probs, axis=1) == y_v))
                history["val_loss"].append(val_loss)  # type: ignore[union-attr]
                history["val_acc"].append(val_acc)  # type: ignore[union-attr]
                monitored = val_loss
            else:
                monitored = train_loss

            if monitored < best_loss:
                best_loss = monitored
                history["best_epoch"] = epoch
                best_weights = (
                    self.W1.copy(),
                    self.b1.copy(),
                    self.W2.copy(),
                    self.b2.copy(),
                )

        # Restore best checkpoint
        self.W1, self.b1, self.W2, self.b2 = best_weights
        return history

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities for input samples."""
        X_arr = np.asarray(X, dtype=np.float64)
        single = X_arr.ndim == 1
        if single:
            X_arr = X_arr[np.newaxis, :]
        _, _, probs = self._forward(X_arr)
        return probs[0] if single else probs

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict integer class labels for input samples."""
        probs = self.predict_proba(X)
        if probs.ndim == 1:
            return np.asarray(int(np.argmax(probs)), dtype=np.int64)
        return np.argmax(probs, axis=1).astype(np.int64)


class MahalanobisAnomalyDetector:
    """Out-of-distribution anomaly detector using regularized Mahalanobis distance."""

    def __init__(self, reg: float = 1e-4) -> None:
        self.reg = float(reg)
        self.mean_: np.ndarray | None = None
        self.inv_cov_: np.ndarray | None = None
        self.threshold_: float | None = None

    def fit(
        self, X_normal: np.ndarray, percentile: float = 99.0
    ) -> "MahalanobisAnomalyDetector":
        """Fit mean, regularized precision matrix, and percentile threshold on normal data."""
        X_arr = np.asarray(X_normal, dtype=np.float64)
        if X_arr.ndim != 2:
            raise ValueError(f"Expected 2D array for X_normal, got shape {X_arr.shape}.")
        n_features = X_arr.shape[1]

        self.mean_ = np.mean(X_arr, axis=0)
        cov = np.cov(X_arr, rowvar=False)
        cov = np.atleast_2d(cov).astype(np.float64)
        cov_reg = cov + self.reg * np.eye(n_features, dtype=np.float64)

        inv_cov = np.linalg.inv(cov_reg)
        self.inv_cov_ = 0.5 * (inv_cov + inv_cov.T)

        train_scores = self.score(X_arr)
        self.threshold_ = float(np.percentile(train_scores, percentile))
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        """Compute Mahalanobis distance for each sample."""
        if self.mean_ is None or self.inv_cov_ is None:
            raise RuntimeError(
                "MahalanobisAnomalyDetector must be fitted before calling score()."
            )
        X_arr = np.asarray(X, dtype=np.float64)
        single = X_arr.ndim == 1
        if single:
            X_arr = X_arr[np.newaxis, :]
        diff = X_arr - self.mean_
        quad = np.einsum("ij,jk,ik->i", diff, self.inv_cov_, diff)
        dists = np.sqrt(np.maximum(quad, 0.0))
        return float(dists[0]) if single else dists  # type: ignore[return-value]

    def is_anomaly(self, X: np.ndarray) -> np.ndarray:
        """Return boolean mask indicating samples exceeding the anomaly threshold."""
        if self.threshold_ is None:
            raise RuntimeError(
                "MahalanobisAnomalyDetector must be fitted before calling is_anomaly()."
            )
        return np.asarray(self.score(X) > self.threshold_, dtype=bool)


def compute_confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 5
) -> np.ndarray:
    """Compute a (num_classes, num_classes) confusion matrix (rows=true, cols=pred)."""
    y_t = np.asarray(y_true, dtype=np.int64).ravel()
    y_p = np.asarray(y_pred, dtype=np.int64).ravel()
    if y_t.shape != y_p.shape:
        raise ValueError(f"Shape mismatch: y_true {y_t.shape} vs y_pred {y_p.shape}.")
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_t, y_p):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            cm[t, p] += 1
    return cm


def compute_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute classification accuracy."""
    y_t = np.asarray(y_true).ravel()
    y_p = np.asarray(y_pred).ravel()
    if y_t.size == 0:
        return 0.0
    return float(np.mean(y_t == y_p))


def compute_auroc(y_binary: np.ndarray, scores: np.ndarray) -> float:
    """Compute exact ROC-AUC in pure NumPy with proper tie handling."""
    y_b = (np.asarray(y_binary).ravel() > 0).astype(np.int64)
    s = np.asarray(scores, dtype=np.float64).ravel()
    if y_b.shape != s.shape:
        raise ValueError(f"Shape mismatch: y_binary {y_b.shape} vs scores {s.shape}.")

    total_pos = int(np.sum(y_b == 1))
    total_neg = int(np.sum(y_b == 0))
    if total_pos == 0 or total_neg == 0:
        return 0.0

    order = np.argsort(-s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y_b[order]

    # Collapse ties to distinct threshold endpoints
    distinct_idx = np.where(np.diff(s_sorted) != 0.0)[0]
    threshold_idx = np.concatenate([distinct_idx, np.array([y_sorted.size - 1])])

    tps = np.cumsum(y_sorted)[threshold_idx]
    fps = (1 + threshold_idx) - tps

    tps = np.concatenate([np.array([0.0]), tps.astype(np.float64)])
    fps = np.concatenate([np.array([0.0]), fps.astype(np.float64)])

    tpr = tps / total_pos
    fpr = fps / total_neg

    return float(np.sum((fpr[1:] - fpr[:-1]) * (tpr[1:] + tpr[:-1]) * 0.5))


def compute_f1(y_binary: np.ndarray, y_pred_binary: np.ndarray) -> float:
    """Compute binary F1 score."""
    y_b = (np.asarray(y_binary).ravel() > 0).astype(np.int64)
    y_p = (np.asarray(y_pred_binary).ravel() > 0).astype(np.int64)
    tp = int(np.sum((y_b == 1) & (y_p == 1)))
    fp = int(np.sum((y_b == 0) & (y_p == 1)))
    fn = int(np.sum((y_b == 1) & (y_p == 0)))
    denom = 2 * tp + fp + fn
    return float(2 * tp / denom) if denom > 0 else 0.0


def classification_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 5
) -> dict[str, object]:
    """Compute multi-class accuracy, macro F1, per-class F1, and confusion matrix."""
    cm = compute_confusion_matrix(y_true, y_pred, num_classes=num_classes)
    acc = compute_accuracy(y_true, y_pred)
    per_class_f1 = []
    for c in range(num_classes):
        tp = int(cm[c, c])
        fp = int(np.sum(cm[:, c]) - tp)
        fn = int(np.sum(cm[c, :]) - tp)
        denom = 2 * tp + fp + fn
        per_class_f1.append(float(2 * tp / denom) if denom > 0 else 0.0)
    return {
        "accuracy": acc,
        "macro_f1": float(np.mean(per_class_f1)) if per_class_f1 else 0.0,
        "per_class_f1": per_class_f1,
        "confusion_matrix": cm,
    }


# Aliases matching package __init__.py exports
EdgeMLP = EdgeMLPClassifier
confusion_matrix = compute_confusion_matrix
roc_auc_score = compute_auroc
binary_f1_score = compute_f1
