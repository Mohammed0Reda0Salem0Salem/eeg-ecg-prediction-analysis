"""Plots written from the metric tables. No training happens here."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc
from sklearn.preprocessing import label_binarize

from config import LABELS

DPI = 300


def _style() -> None:
    sns.set_theme(style="whitegrid", context="paper")


def _class_tick(label: int, support: int | None = None) -> str:
    name = f"C{label} {LABELS[label]}"
    if support is None:
        return name
    return f"{name} (n={support})"


def loso_bars(scores: pd.DataFrame, path: Path, metric: str = "accuracy") -> None:
    _style()
    frame = scores[scores["protocol"] == "loso"].copy()
    if frame.empty:
        return
    order = [m for m in frame["modality"].drop_duplicates()]
    summary = (
        frame.groupby(["modality", "model"], sort=False)[metric]
        .agg(["mean", "std"])
        .reset_index()
    )
    models = ["temporal_cnn", "logistic", "majority"]
    fig, ax = plt.subplots(figsize=(9.2, 4.4))
    x = np.arange(len(order))
    width = 0.24
    for i, model in enumerate(models):
        part = summary[summary["model"] == model].set_index("modality").reindex(order)
        ax.bar(
            x + (i - 1) * width,
            part["mean"],
            width,
            yerr=part["std"].fillna(0),
            label=model.replace("_", " "),
            capsize=3,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(order, rotation=20, ha="right")
    ax.set_ylabel("Leave-one-subject-out " + metric.replace("_", " "))
    ax.set_ylim(0, 1)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def within_subject(
    scores: pd.DataFrame,
    path: Path,
    modality: str = "EEG+ECG",
    metric: str = "accuracy",
) -> None:
    _style()
    frame = scores[
        (scores["protocol"] == "within_block")
        & (scores["modality"] == modality)
        & (scores["model"].isin(["temporal_cnn", "logistic"]))
    ].copy()
    if frame.empty:
        return
    subjects = sorted(frame["subject"].unique())
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    x = np.arange(len(subjects))
    width = 0.36
    for i, model in enumerate(["temporal_cnn", "logistic"]):
        part = frame[frame["model"] == model].set_index("subject").reindex(subjects)
        ax.bar(x + (i - 0.5) * width, part[metric], width, label=model.replace("_", " "))
    ax.set_xticks(x)
    ax.set_xticklabels(subjects)
    ax.set_ylabel("Within-block " + metric.replace("_", " "))
    ax.set_ylim(0, 1)
    ax.set_title(modality)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def robustness(frame: pd.DataFrame, path: Path) -> None:
    _style()
    part = frame[(frame["modality"] == "EEG+ECG") & frame["condition"].str.startswith("gaussian")].copy()
    clean = frame[(frame["modality"] == "EEG+ECG") & (frame["condition"] == "clean")]
    if part.empty:
        return
    order = ["gaussian_0.25", "gaussian_0.5", "gaussian_1.0", "gaussian_2.0"]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    means, sds = [], []
    if not clean.empty:
        means.append(clean["accuracy"].mean())
        sds.append(clean["accuracy"].std(ddof=1) if len(clean) > 1 else 0)
        labels = ["clean"]
    else:
        labels = []
    for condition in order:
        rows = part[part["condition"] == condition]
        means.append(rows["accuracy"].mean())
        sds.append(rows["accuracy"].std(ddof=1) if len(rows) > 1 else 0)
        labels.append(condition.replace("gaussian_", "σ="))
    ax.bar(np.arange(len(labels)), means, yerr=sds, capsize=3, color="#4C78A8")
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Leave-one-subject-out accuracy")
    ax.set_title("EEG+ECG, noise in training standard units")
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def confusion(y_true: np.ndarray, y_pred: np.ndarray, path: Path, title: str) -> None:
    _style()
    labels = list(range(6))
    counts = confusion_matrix(y_true, y_pred, labels=labels)
    support = counts.sum(axis=1)
    row_sum = np.maximum(support, 1)[:, None]
    recall = counts / row_sum
    annot = np.array(
        [[f"{recall[i, j]:.2f}\n(n={counts[i, j]})" for j in labels] for i in labels]
    )
    fig, ax = plt.subplots(figsize=(7.4, 6.2))
    sns.heatmap(
        recall,
        annot=annot,
        fmt="",
        cmap="Blues",
        vmin=0,
        vmax=1,
        xticklabels=[_class_tick(k) for k in labels],
        yticklabels=[_class_tick(k, int(support[k])) for k in labels],
        ax=ax,
        cbar=False,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def roc(y_true: np.ndarray, proba: np.ndarray, path: Path, title: str) -> None:
    _style()
    y_bin = label_binarize(y_true, classes=list(range(6)))
    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    for label, name in LABELS.items():
        if y_bin[:, label].sum() == 0 or y_bin[:, label].sum() == len(y_bin):
            continue
        fpr, tpr, _ = roc_curve(y_bin[:, label], proba[:, label])
        ax.plot(fpr, tpr, label=f"C{label} {name} (AUC {auc(fpr, tpr):.2f})")
    ax.plot([0, 1], [0, 1], color="0.6", lw=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(title)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
