"""Train the temporal model and the logistic baseline, then write the tables."""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from pathlib import Path

os.environ["TF_XLA_FLAGS"] = "--tf_xla_auto_jit=0"
os.environ["XLA_FLAGS"] = "--xla_gpu_autotune_level=0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from sklearn.model_selection import train_test_split

from config import BATCH, DATA, EPOCHS, LABELS, MODALITY_ORDER, PATIENCE, SEED

ACTIVE_SEED = SEED
from data import ensure_cache, read_cached
from metrics import class_weight, fit_logistic, majority_prediction, scale_windows, score
from model import build_temporal_cnn, enable_gpu_memory_growth, fit_temporal, predict
from plots import confusion, loso_bars, robustness, roc, within_subject
from windows import blocked_split, make_windows, six_classes, train_val_split, window_spec

SCORE_COLUMNS = [
    "protocol",
    "modality",
    "subject",
    "model",
    "n_train",
    "n_val",
    "n_test",
    "accuracy",
    "balanced_accuracy",
    "macro_f1",
    "window_raw",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="EEG and ECG time-window analysis")
    parser.add_argument("--stage", choices=["smoke", "all", "report"], default="all")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    return parser.parse_args()


def load_scores(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=SCORE_COLUMNS)
    frame = pd.read_csv(path, dtype={"subject": str})
    frame["subject"] = frame["subject"].str.zfill(3)
    return frame.drop_duplicates(
        ["protocol", "modality", "subject", "model"], keep="last"
    )


def append_score(path: Path, row: dict) -> None:
    frame = load_scores(path)
    addition = pd.DataFrame([row])
    frame = addition if frame.empty else pd.concat([frame, addition], ignore_index=True)
    frame = frame.drop_duplicates(
        ["protocol", "modality", "subject", "model"], keep="last"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def done_keys(path: Path) -> set[tuple]:
    frame = load_scores(path)
    return set(zip(frame["protocol"], frame["modality"], frame["subject"], frame["model"]))


def prepare_subjects(out: Path) -> list[str]:
    infos = ensure_cache(ROOT)
    pd.DataFrame(infos).to_csv(out / "coverage_files.csv", index=False)
    return [info["subject"] for info in infos]


def build_pack(subject: str, modality: str):
    X, y, layout = read_cached(ROOT, subject)
    spec = window_spec(y)
    windows, labels, runs = make_windows(X, y, modality, spec)
    return windows, labels, runs, spec, layout


def fit_three(protocol, modality, subject, X, y, train_idx, val_idx, test_idx, epochs, window_raw, score_path, keys, save_pred: Path | None):
    if (protocol, modality, subject, "temporal_cnn") in keys:
        print(f"skip {protocol} {modality} {subject}", flush=True)
        return
    X_train, X_val, X_test = scale_windows(X[train_idx], X[val_idx], X[test_idx])
    y_train, y_val, y_test = y[train_idx], y[val_idx], y[test_idx]
    model = build_temporal_cnn(X.shape[-1], seed=ACTIVE_SEED)
    fit_temporal(
        model,
        X_train,
        y_train,
        X_val,
        y_val,
        class_weight(y_train),
        epochs=epochs,
        batch_size=BATCH,
        patience=PATIENCE,
    )
    pred, proba = predict(model, X_test)
    rows = []
    for name, guess in (
        ("temporal_cnn", pred),
        ("logistic", fit_logistic(X[train_idx], y_train, X[test_idx], seed=ACTIVE_SEED)[0]),
        ("majority", majority_prediction(y_train, len(y_test))),
    ):
        metrics = score(y_test, guess)
        rows.append(
            {
                "protocol": protocol,
                "modality": modality,
                "subject": subject,
                "model": name,
                "n_train": int(len(train_idx)),
                "n_val": int(len(val_idx)),
                "n_test": int(len(y_test)),
                "window_raw": int(window_raw),
                **metrics,
            }
        )
        print(
            f"{protocol:12} {modality:8} {subject} {name:12} "
            f"acc={metrics['accuracy']:.3f} bal={metrics['balanced_accuracy']:.3f} "
            f"f1={metrics['macro_f1']:.3f}",
            flush=True,
        )
    if save_pred is not None:
        save_pred.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(save_pred, y_true=y_test, y_pred=pred, proba=proba)
    for row in rows:
        append_score(score_path, row)
    if protocol == "loso" and modality in ("EEG+ECG", "fused"):
        _write_robustness(score_path.parent / "robustness.csv", model, X_test, y_test, modality, subject)
    del model
    gc.collect()


def _write_robustness(path, model, X_test, y_test, modality, subject) -> None:
    """Noise and channel-dropout on the already trained leave-one-subject-out model.

    Inputs are in training-set standard units, so a Gaussian sigma is a
    multiple of the training standard deviation. A zeroed channel is the
    training mean.
    """
    rng = np.random.default_rng(ACTIVE_SEED)
    conditions = [("clean", X_test)]
    for sigma in (0.25, 0.5, 1.0, 2.0):
        noise = rng.normal(0.0, sigma, size=X_test.shape).astype(np.float32)
        conditions.append((f"gaussian_{sigma}", X_test + noise))
    if modality == "EEG+ECG":
        drop_ecg = X_test.copy()
        drop_ecg[:, :, -1] = 0
        drop_eeg = X_test.copy()
        drop_eeg[:, :, :-1] = 0
        conditions.extend([("zero_ECG", drop_ecg), ("zero_EEG", drop_eeg)])
    if modality == "fused":
        groups = {"zero_ET": slice(0, 26), "zero_EEG": slice(26, 45), "zero_ECG": slice(45, 46)}
        for name, span in groups.items():
            dropped = X_test.copy()
            dropped[:, :, span] = 0
            conditions.append((name, dropped))
    rows = []
    for name, features in conditions:
        guess, _ = predict(model, features)
        rows.append(
            {
                "protocol": "loso",
                "modality": modality,
                "subject": subject,
                "condition": name,
                **score(y_test, guess),
            }
        )
    frame = pd.DataFrame(rows)
    if path.exists():
        frame = pd.concat([pd.read_csv(path, dtype={"subject": str}), frame], ignore_index=True)
        frame["subject"] = frame["subject"].str.zfill(3)
        frame = frame.drop_duplicates(["modality", "subject", "condition"], keep="last")
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


def row_shuffle_diagnostic(out: Path) -> None:
    """Show why a shuffled-row split is not the protocol.

    On one recording, most held-out rows sit next to a training row, and that
    neighbor carries the same task label. The training script does not use this split.
    """
    path = DATA / "002" / "combined_processed.csv"
    if not path.exists():
        return
    labels = pd.read_csv(path, usecols=["event_id"])["event_id"].to_numpy()
    labels = labels[(labels >= 0) & (labels <= 5)]
    index = np.arange(len(labels))
    train, test = train_test_split(index, test_size=0.3, random_state=42, stratify=labels)
    train_set = set(train.tolist())
    adjacent = 0
    agree = 0
    for i in test:
        neighbors = [j for j in (int(i) - 1, int(i) + 1) if j in train_set]
        if not neighbors:
            continue
        adjacent += 1
        nearest = min(neighbors, key=lambda j: abs(j - int(i)))
        agree += int(labels[nearest] == labels[int(i)])
    payload = {
        "subject": "002",
        "rows": int(len(labels)),
        "test_rows": int(len(test)),
        "fraction_with_adjacent_training_row": adjacent / len(test),
        "adjacent_training_label_match": agree / adjacent if adjacent else None,
    }
    (out / "row_shuffle_diagnostic.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(
        "row-shuffle diagnostic "
        f"adjacent={payload['fraction_with_adjacent_training_row']:.3f} "
        f"label_match={payload['adjacent_training_label_match']:.3f}",
        flush=True,
    )


def run_grid(subjects: list[str], out: Path, epochs: int) -> None:
    row_shuffle_diagnostic(out)
    score_path = out / "scores.csv"
    keys = done_keys(score_path)
    counts = []
    skipped = []
    pred_dir = out / "predictions"
    for modality in MODALITY_ORDER:
        packs = {}
        for subject in subjects:
            windows, labels, runs, spec, layout = build_pack(subject, modality)
            raw, _, _ = spec
            counts.append(
                {
                    "subject": subject,
                    "modality": modality,
                    "layout": layout,
                    "window_raw": raw,
                    "n_windows": int(len(labels)),
                    **{LABELS[k]: int((labels == k).sum()) for k in LABELS},
                }
            )
            if not six_classes(labels):
                skipped.append(
                    {"subject": subject, "modality": modality, "n_windows": int(len(labels))}
                )
                print(f"skip {subject} {modality}: not all six tasks", flush=True)
                continue
            packs[subject] = (windows, labels, runs, raw)
        eligible = sorted(packs)
        print(f"\n{modality}: {len(eligible)} subjects", flush=True)
        for subject in eligible:
            windows, labels, runs, raw = packs[subject]
            train_idx, val_idx, test_idx = blocked_split(runs)
            if min(len(train_idx), len(val_idx), len(test_idx)) == 0:
                continue
            fit_three(
                "within_block",
                modality,
                subject,
                windows,
                labels,
                train_idx,
                val_idx,
                test_idx,
                epochs,
                raw,
                score_path,
                keys,
                None,
            )
            keys = done_keys(score_path)
        if len(eligible) < 2:
            continue
        for subject in eligible:
            others = [s for s in eligible if s != subject]
            train_windows = [packs[s][0] for s in others]
            train_labels = [packs[s][1] for s in others]
            train_runs = []
            offset = 0
            for s in others:
                runs = packs[s][2] + offset
                train_runs.append(runs)
                offset = int(runs.max()) + 1
            X = np.concatenate(train_windows + [packs[subject][0]])
            y = np.concatenate(train_labels + [packs[subject][1]])
            run_ids = np.concatenate(train_runs + [np.full(len(packs[subject][1]), -1)])
            train_idx, val_idx = train_val_split(np.concatenate(train_runs))
            test_idx = np.flatnonzero(run_ids == -1)
            # train_val_split indexes only the concatenated training runs, which
            # sit at the front of X. test_idx indexes the held-out subject.
            fit_three(
                "loso",
                modality,
                subject,
                X,
                y,
                train_idx,
                val_idx,
                test_idx,
                epochs,
                packs[subject][3],
                score_path,
                keys,
                pred_dir / f"loso_{modality.replace('+', '')}_{subject}.npz"
                if modality in ("EEG+ECG", "fused")
                else None,
            )
            keys = done_keys(score_path)
            del X, y
            gc.collect()
        del packs
        gc.collect()
    pd.DataFrame(counts).to_csv(out / "class_counts.csv", index=False)
    pd.DataFrame(skipped).to_csv(out / "skipped.csv", index=False)


def smoke(subjects: list[str], epochs: int) -> None:
    subject = "002" if "002" in subjects else subjects[0]
    windows, labels, runs, spec, _ = build_pack(subject, "EEG")
    train_idx, val_idx, test_idx = blocked_split(runs)
    X_train, X_val, X_test = scale_windows(
        windows[train_idx], windows[val_idx], windows[test_idx]
    )
    enable_gpu_memory_growth()
    model = build_temporal_cnn(windows.shape[-1], seed=ACTIVE_SEED)
    fit_temporal(
        model,
        X_train,
        labels[train_idx],
        X_val,
        labels[val_idx],
        class_weight(labels[train_idx]),
        epochs=epochs,
        batch_size=BATCH,
        patience=2,
    )
    pred, _ = predict(model, X_test)
    metrics = score(labels[test_idx], pred)
    print(
        f"smoke {subject} EEG windows={len(labels)} spec={spec} "
        f"acc={metrics['accuracy']:.3f} bal={metrics['balanced_accuracy']:.3f}",
        flush=True,
    )


def _mean_row(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "n=0"
    parts = [f"n={len(frame)}"]
    for name, column in (
        ("accuracy", "accuracy"),
        ("balanced", "balanced_accuracy"),
        ("macro-F1", "macro_f1"),
    ):
        values = frame[column]
        sd = values.std(ddof=1) if len(frame) > 1 else 0.0
        parts.append(f"{name} {values.mean():.3f} ± {sd:.3f}")
    return "  ".join(parts)


def _markdown_table(frame: pd.DataFrame) -> str:
    columns = list(frame.columns)
    header = "| " + " | ".join(columns) + " |"
    rule = "| " + " | ".join("---" for _ in columns) + " |"
    body = []
    for _, row in frame.iterrows():
        cells = []
        for column in columns:
            value = row[column]
            cells.append(f"{value:.4g}" if isinstance(value, float) else str(value))
        body.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, rule, *body])


def _robust_summary(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (modality, condition), part in frame.groupby(["modality", "condition"], sort=False):
        rows.append(
            {
                "modality": modality,
                "condition": condition,
                "n": int(len(part)),
                "accuracy": float(part["accuracy"].mean()),
                "balanced_accuracy": float(part["balanced_accuracy"].mean()),
                "macro_f1": float(part["macro_f1"].mean()),
            }
        )
    return pd.DataFrame(rows)


def write_report(out: Path) -> None:
    scores = load_scores(out / "scores.csv")
    lines = [
        "# Time-window results",
        "",
        "Unit of analysis: one non-overlapping 128-step window from inside a task block.",
        "Validation is the tail of the training blocks. The test block region is never used to stop training.",
        "Channel scaling is fit on the training windows only.",
        "The same temporal network is used for every modality. The logistic model sees only the mean and standard deviation of each window.",
        "When results/seed_spread.csv is present, each recording was first averaged across seeds 42, 43 and 44.",
        "",
    ]
    for protocol in ("within_block", "loso"):
        lines.append(f"## {protocol}")
        lines.append("")
        part = scores[scores["protocol"] == protocol]
        for modality in MODALITY_ORDER:
            lines.append(f"### {modality}")
            lines.append("")
            for model in ("temporal_cnn", "logistic", "majority"):
                rows = part[(part["modality"] == modality) & (part["model"] == model)]
                lines.append(f"- {model}: {_mean_row(rows)}")
            lines.append("")
    tests = pd.concat(
        [
            wilcoxon_table(scores, "accuracy"),
            wilcoxon_table(scores, "balanced_accuracy"),
        ],
        ignore_index=True,
    )
    lines.append("## Paired tests")
    lines.append("")
    lines.append(
        "Wilcoxon signed-rank across subjects. Accuracy is pulled toward the rest class, "
        "so the same contrasts are also reported on balanced accuracy. "
        "A row is written when at least six subjects are paired."
    )
    lines.append("")
    if tests.empty:
        lines.append("No comparison reached six paired subjects.")
    else:
        lines.append(_markdown_table(tests))
    lines.append("")
    lines.append(
        "Seven contrasts are listed for each metric. "
        "A family-wise threshold of 0.05/7 = 0.0071 is the Bonferroni reference inside that metric. "
        "The ± values are the standard deviation across recordings."
    )
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")
    tests.to_csv(out / "wilcoxon.csv", index=False)

    plot_dir = out / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)
    loso_bars(scores, plot_dir / "loso_modality.png", "accuracy")
    loso_bars(scores, plot_dir / "loso_modality_balanced.png", "balanced_accuracy")
    within_subject(scores, plot_dir / "within_eeg_ecg.png", "EEG+ECG", "accuracy")
    within_subject(scores, plot_dir / "within_eeg_ecg_balanced.png", "EEG+ECG", "balanced_accuracy")
    within_subject(scores, plot_dir / "within_fused.png", "fused", "balanced_accuracy")
    robust_path = out / "robustness.csv"
    if robust_path.exists():
        robust = pd.read_csv(robust_path, dtype={"subject": str})
        robustness(robust, plot_dir / "noise_eeg_ecg.png")
        lines_path = out / "REPORT.md"
        spread_robust = out / "robustness_spread.csv"
        robust_table = (
            _markdown_table(pd.read_csv(spread_robust))
            if spread_robust.exists()
            else _markdown_table(_robust_summary(robust))
        )
        extra = [
            "",
            "## Robustness",
            "",
            "Gaussian noise is added to the scaled test windows. A zeroed channel is replaced by the training mean.",
            "A second session per subject is not in the released folders, so a cross-session split is not available.",
            "When a three-seed file is present, recording_sd is the spread across recordings and seed_sd is the spread of the three seed-level means.",
            "",
            robust_table,
            "",
        ]
        lines_path.write_text(lines_path.read_text() + "\n".join(extra))
    spread_path = out / "seed_spread.csv"
    if spread_path.exists():
        spread = pd.read_csv(spread_path)
        cnn = spread[spread["model"] == "temporal_cnn"]
        extra = [
            "",
            "## Seeds 42, 43 and 44",
            "",
            "Each recording was averaged across seeds 42, 43 and 44 before the recording-level mean and standard deviation above were computed.",
            "seed_sd is the standard deviation of the three seed-level means. recording_sd is the standard deviation across recordings.",
            "The logistic solver is L-BFGS, so its scores do not move with the seed. The temporal network does.",
            "Per-seed tables remain in results/seeds/. Recording 002 and 012 seed means are in results/recording_seeds.csv.",
            "",
            _markdown_table(cnn),
            "",
        ]
        named = out / "recording_seeds.csv"
        if named.exists():
            detail = pd.read_csv(named, dtype={"subject": str})
            detail = detail[
                detail["modality"].isin(["fused", "EEG+ECG"])
                & detail["model"].isin(["temporal_cnn", "logistic"])
            ]
            extra.extend(
                [
                    "### Recordings 002 and 012",
                    "",
                    _markdown_table(detail),
                    "",
                ]
            )
        ig_path = out / "integrated_gradients.csv"
        if ig_path.exists():
            ig = pd.read_csv(ig_path, dtype={"subject": str})
            if {"share_ET", "sd_ET"}.issubset(ig.columns):
                extra.extend(
                    [
                        "## Integrated gradients",
                        "",
                        "Within-block fusion, 48 test windows per recording, same windows for every seed.",
                        "Each share is the mean of the three seed-level shares. Those seed-level shares are the window-weighted sum of absolute integrated gradients.",
                        "sd_* is the standard deviation across the three seeds.",
                        "",
                        _markdown_table(ig),
                        "",
                    ]
                )
        (out / "REPORT.md").write_text((out / "REPORT.md").read_text() + "\n".join(extra))
    _pooled_plots(out, plot_dir)
    print(f"wrote {out / 'REPORT.md'}", flush=True)


def wilcoxon_table(scores: pd.DataFrame, metric: str = "accuracy") -> pd.DataFrame:
    pairs = [
        ("within_block", "EEG+ECG", "temporal_cnn", "logistic"),
        ("within_block", "EEG+ECG", "temporal_cnn", "majority"),
        ("loso", "EEG+ECG", "temporal_cnn", "logistic"),
        ("loso", "EEG+ECG", "temporal_cnn", "majority"),
        ("loso", "EEG", "temporal_cnn", "majority"),
        ("loso", "ECG", "temporal_cnn", "majority"),
    ]
    # EEG versus EEG+ECG is a seventh look across modalities; keep it in the table
    # and count it in the family.
    rows = []
    named = pairs + [("loso", "EEG", "temporal_cnn", "EEG+ECG")]
    for protocol, modality, left, right in named:
        if right == "EEG+ECG":
            a = _subject_metric(scores, protocol, "EEG", "temporal_cnn", metric)
            b = _subject_metric(scores, protocol, "EEG+ECG", "temporal_cnn", metric)
            label = "EEG temporal_cnn − EEG+ECG temporal_cnn"
        else:
            a = _subject_metric(scores, protocol, modality, left, metric)
            b = _subject_metric(scores, protocol, modality, right, metric)
            label = f"{left} − {right}"
        common = a.index.intersection(b.index)
        if len(common) < 6:
            continue
        diff = (a.loc[common] - b.loc[common]).to_numpy()
        if np.allclose(diff, 0):
            stat, p = np.nan, 1.0
        else:
            stat, p = wilcoxon(a.loc[common], b.loc[common], zero_method="wilcox")
        rows.append(
            {
                "metric": metric,
                "protocol": protocol,
                "modality": modality if right != "EEG+ECG" else "EEG vs EEG+ECG",
                "contrast": label,
                "n": int(len(common)),
                "mean_diff": float(diff.mean()),
                "statistic": float(stat) if stat == stat else np.nan,
                "p": float(p),
            }
        )
    return pd.DataFrame(rows)


def _subject_metric(scores, protocol, modality, model, metric: str = "accuracy") -> pd.Series:
    part = scores[
        (scores["protocol"] == protocol)
        & (scores["modality"] == modality)
        & (scores["model"] == model)
    ]
    return part.set_index("subject")[metric]


def _pooled_plots(out: Path, plot_dir: Path) -> None:
    for modality, stem in (("EEG+ECG", "loso_eeg_ecg"), ("fused", "loso_fused")):
        files = sorted((out / "predictions").glob(f"loso_{modality.replace('+', '')}_*.npz"))
        if not files:
            continue
        y_true, y_pred, proba = [], [], []
        for path in files:
            with np.load(path) as blob:
                y_true.append(blob["y_true"])
                y_pred.append(blob["y_pred"])
                proba.append(blob["proba"])
        truth = np.concatenate(y_true)
        guess = np.concatenate(y_pred)
        confusion(truth, guess, plot_dir / f"{stem}_confusion.png", f"LOSO {modality}")
        roc(truth, np.concatenate(proba), plot_dir / f"{stem}_roc.png", f"LOSO {modality}")


def main() -> None:
    global ACTIVE_SEED
    args = parse_args()
    ACTIVE_SEED = args.seed
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "report":
        write_report(args.out)
        return
    enable_gpu_memory_growth()
    subjects = prepare_subjects(args.out)
    if args.stage == "smoke":
        smoke(subjects, epochs=min(2, args.epochs))
        return
    run_grid(subjects, args.out, args.epochs)
    write_report(args.out)
    summary = {"seed": ACTIVE_SEED, "epochs": args.epochs, "batch": BATCH, "subjects": subjects}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
