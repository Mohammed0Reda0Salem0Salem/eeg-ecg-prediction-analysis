"""Scores, train-only scaling, and the logistic baseline."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler


def scale_windows(
    train: np.ndarray, *others: np.ndarray
) -> tuple[np.ndarray, ...]:
    """Per-channel mean and standard deviation from the training windows only."""
    mean = train.mean(axis=(0, 1), keepdims=True)
    std = train.std(axis=(0, 1), keepdims=True)
    std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
    mean = mean.astype(np.float32)
    return tuple((array - mean) / std for array in (train, *others))


def window_stats(X: np.ndarray) -> np.ndarray:
    mean = X.mean(axis=1)
    std = X.std(axis=1)
    return np.concatenate([mean, std], axis=1).astype(np.float32)


def class_weight(y: np.ndarray) -> dict[int, float]:
    counts = np.bincount(y, minlength=6).astype(np.float64)
    present = counts > 0
    weights = np.zeros(6, dtype=np.float64)
    weights[present] = counts[present].sum() / (present.sum() * counts[present])
    return {int(label): float(weights[label]) for label in range(6)}


def score(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, y_pred)
        ),
        "macro_f1": float(
            f1_score(y_true, y_pred, average="macro", labels=list(range(6)), zero_division=0)
        ),
    }


def majority_prediction(y_train: np.ndarray, n_test: int) -> np.ndarray:
    counts = np.bincount(y_train, minlength=6)
    label = int(np.argmax(counts))
    return np.full(n_test, label, dtype=np.int32)


def fit_logistic(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Multinomial logistic regression on the per-window mean and standard deviation."""
    scaler = StandardScaler()
    train = scaler.fit_transform(window_stats(X_train))
    test = scaler.transform(window_stats(X_test))
    model = LogisticRegression(
        max_iter=400,
        class_weight="balanced",
        solver="lbfgs",
        random_state=seed,
    )
    model.fit(train, y_train)
    pred = model.predict(test).astype(np.int32)
    proba = model.predict_proba(test).astype(np.float32)
    full = np.zeros((len(test), 6), np.float32)
    full[:, model.classes_.astype(int)] = proba
    return pred, full
