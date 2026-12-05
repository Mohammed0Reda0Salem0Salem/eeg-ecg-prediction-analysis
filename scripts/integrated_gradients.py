"""Integrated-gradients shares for the 128-step fusion model.

Retrains the within-block fusion network for recordings 002 and 012 only.
The saved leave-one-subject-out weights are not kept by the main training script.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ["TF_XLA_FLAGS"] = "--tf_xla_auto_jit=0"
os.environ["XLA_FLAGS"] = "--xla_gpu_autotune_level=0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf

from config import BATCH, EPOCHS, LABELS, PATIENCE, SEED
from data import read_cached
from metrics import class_weight, scale_windows
from model import build_temporal_cnn, enable_gpu_memory_growth, fit_temporal
from plots import DPI
from windows import blocked_split, make_windows, window_spec

GROUPS = (("ET", slice(0, 26)), ("EEG", slice(26, 45)), ("ECG", slice(45, 46)))


def integrated_gradients(model, sample: np.ndarray, target: int, steps: int = 32) -> np.ndarray:
    """Return attribution with shape (128, channels) for one window."""
    baseline = np.zeros_like(sample, dtype=np.float32)
    alphas = np.linspace(0.0, 1.0, steps + 1, dtype=np.float32)
    grads = []
    for alpha in alphas:
        point = baseline + alpha * (sample - baseline)
        tensor = tf.convert_to_tensor(point)
        with tf.GradientTape() as tape:
            tape.watch(tensor)
            score = model(tensor, training=False)[:, target]
        grads.append(tape.gradient(score, tensor).numpy()[0])
    stacked = np.stack(grads)
    average = (stacked[:-1] + stacked[1:]).mean(axis=0) / 2.0
    return (sample[0] - baseline[0]) * average


def shares_for_subject(subject: str, steps: int, n_explain: int, seed: int) -> list[dict]:
    X, y, _ = read_cached(ROOT, subject)
    windows, labels, runs = make_windows(X, y, "fused", window_spec(y))
    train_idx, val_idx, test_idx = blocked_split(runs)
    X_train, X_val, X_test = scale_windows(windows[train_idx], windows[val_idx], windows[test_idx])
    y_train, y_test = labels[train_idx], labels[test_idx]
    model = build_temporal_cnn(windows.shape[-1], seed=seed)
    fit_temporal(
        model,
        X_train,
        y_train,
        X_val,
        labels[val_idx],
        class_weight(y_train),
        epochs=EPOCHS,
        batch_size=BATCH,
        patience=PATIENCE,
    )
    rng = np.random.default_rng(42)
    take = min(n_explain, len(X_test))
    chosen = rng.choice(len(X_test), size=take, replace=False)
    buckets: dict[int, list[np.ndarray]] = {label: [] for label in range(6)}
    for index in chosen:
        sample = X_test[index : index + 1]
        target = int(np.argmax(model(sample, training=False).numpy()[0]))
        attr = np.abs(integrated_gradients(model, sample, target, steps=steps)).sum(axis=0)
        buckets[target].append(attr)
    rows = []
    for label, parts in buckets.items():
        if not parts:
            continue
        mean_attr = np.mean(np.stack(parts), axis=0)
        total = float(mean_attr.sum()) + 1e-12
        row = {
            "subject": subject,
            "predicted_class": f"C{label} {LABELS[label]}",
            "n_windows": int(len(parts)),
        }
        for name, span in GROUPS:
            row[f"share_{name}"] = float(mean_attr[span].sum() / total)
        rows.append(row)
    del model
    return rows


def plot_shares(frame: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.2), sharey=True)
    for ax, subject in zip(axes, ["002", "012"]):
        part = frame[frame["subject"] == subject]
        x = np.arange(len(part))
        bottom = np.zeros(len(part))
        for name, color in (("ET", "#4C78A8"), ("EEG", "#F58518"), ("ECG", "#54A24B")):
            height = part[f"share_{name}"].to_numpy()
            ax.bar(x, height, bottom=bottom, label=name, color=color)
            bottom += height
        ax.set_xticks(x)
        ax.set_xticklabels(part["predicted_class"], rotation=30, ha="right")
        ax.set_ylim(0, 1)
        ax.set_title(f"Recording {subject}")
        ax.set_ylabel("Share of |integrated gradients|")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    enable_gpu_memory_growth()
    rows = []
    for subject in ("002", "012"):
        print(f"integrated gradients {subject} seed {args.seed}", flush=True)
        rows.extend(shares_for_subject(subject, steps=32, n_explain=48, seed=args.seed))
    args.out.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.insert(0, "seed", args.seed)
    frame.to_csv(args.out / "integrated_gradients.csv", index=False)
    if args.out == ROOT / "results":
        plot_shares(frame, args.out / "plots" / "ig_modality_shares.png")
    print(frame.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
