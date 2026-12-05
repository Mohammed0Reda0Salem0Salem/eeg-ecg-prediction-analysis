"""Average seeds 42, 43 and 44 into the submission tables.

Seed 42 is the original run. Seeds 43 and 44 are results/seeds/43 and results/seeds/44.
The recording-level table is the mean of the three seeds. Seed spread is saved beside it.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (42, 43, 44)
METRICS = ("accuracy", "balanced_accuracy", "macro_f1")


def _scores(seed: int) -> pd.DataFrame:
    path = ROOT / "results" / "seeds" / str(seed) / "scores.csv"
    frame = pd.read_csv(path, dtype={"subject": str})
    frame["subject"] = frame["subject"].str.zfill(3)
    frame["seed"] = seed
    return frame


def _robust(seed: int) -> pd.DataFrame:
    path = ROOT / "results" / "seeds" / str(seed) / "robustness.csv"
    frame = pd.read_csv(path, dtype={"subject": str})
    frame["subject"] = frame["subject"].str.zfill(3)
    frame["seed"] = seed
    return frame


def average_scores(frames: list[pd.DataFrame]) -> pd.DataFrame:
    all_rows = pd.concat(frames, ignore_index=True)
    keys = ["protocol", "modality", "subject", "model"]
    means = all_rows.groupby(keys, as_index=False)[list(METRICS)].mean()
    base = frames[0].drop(columns=["seed"])
    keep = [c for c in base.columns if c not in METRICS]
    return means.merge(base[keep], on=keys, how="left")


def _spread_row(part: pd.DataFrame) -> dict:
    row = {
        "n_recordings": int(part["subject"].nunique()),
        "n_seeds": int(part["seed"].nunique()),
    }
    for metric, short in (
        ("accuracy", "acc"),
        ("balanced_accuracy", "bal"),
        ("macro_f1", "f1"),
    ):
        by_subject = part.groupby("subject")[metric].mean()
        by_seed = part.groupby("seed")[metric].mean()
        row[f"{short}_mean"] = float(by_subject.mean())
        row[f"{short}_recording_sd"] = float(by_subject.std(ddof=1)) if len(by_subject) > 1 else 0.0
        row[f"{short}_seed_sd"] = float(by_seed.std(ddof=1)) if len(by_seed) > 1 else 0.0
    return row


def seed_spread(frames: list[pd.DataFrame]) -> pd.DataFrame:
    all_rows = pd.concat(frames, ignore_index=True)
    rows = []
    grouped = all_rows.groupby(["protocol", "modality", "model"], sort=False)
    for (protocol, modality, model), part in grouped:
        rows.append({"protocol": protocol, "modality": modality, "model": model, **_spread_row(part)})
    return pd.DataFrame(rows)


def recording_seed_table(frames: list[pd.DataFrame], subjects: tuple[str, ...]) -> pd.DataFrame:
    """Mean and seed SD for the named recordings. Splits do not change with the seed."""
    all_rows = pd.concat(frames, ignore_index=True)
    part = all_rows[all_rows["subject"].isin(subjects)]
    rows = []
    grouped = part.groupby(["subject", "protocol", "modality", "model"], sort=False)
    for (subject, protocol, modality, model), group in grouped:
        row = {"subject": subject, "protocol": protocol, "modality": modality, "model": model}
        for metric, short in (
            ("accuracy", "acc"),
            ("balanced_accuracy", "bal"),
            ("macro_f1", "f1"),
        ):
            values = group[metric].to_numpy()
            row[f"{short}_mean"] = float(values.mean())
            row[f"{short}_seed_sd"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def robustness_spread(frames: list[pd.DataFrame]) -> pd.DataFrame:
    all_rows = pd.concat(frames, ignore_index=True)
    rows = []
    grouped = all_rows.groupby(["protocol", "modality", "condition"], sort=False)
    for (protocol, modality, condition), part in grouped:
        rows.append(
            {
                "protocol": protocol,
                "modality": modality,
                "condition": condition,
                **_spread_row(part),
            }
        )
    return pd.DataFrame(rows)


def average_robustness(frames: list[pd.DataFrame]) -> pd.DataFrame:
    all_rows = pd.concat(frames, ignore_index=True)
    keys = ["protocol", "modality", "subject", "condition"]
    return all_rows.groupby(keys, as_index=False)[list(METRICS)].mean()


def average_integrated_gradients() -> None:
    """Mean of the window-weighted modality shares. The explained windows are the same for every seed."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sys.path.insert(0, str(ROOT / "src"))
    from plots import DPI

    frames = []
    for seed in SEEDS:
        path = ROOT / "results" / "seeds" / str(seed) / "integrated_gradients.csv"
        if not path.exists():
            print(f"integrated gradients missing for seed {seed}", flush=True)
            return
        frame = pd.read_csv(path, dtype={"subject": str})
        frame["subject"] = frame["subject"].str.zfill(3)
        if "seed" not in frame.columns:
            frame.insert(0, "seed", seed)
        frames.append(frame)
    long = pd.concat(frames, ignore_index=True)
    out = ROOT / "results"
    long.to_csv(out / "integrated_gradients_by_seed.csv", index=False)
    weighted_rows = []
    for (seed, subject), part in long.groupby(["seed", "subject"], sort=False):
        weights = part["n_windows"].to_numpy()
        row = {"seed": int(seed), "subject": subject, "n_windows": int(weights.sum())}
        for name in ("ET", "EEG", "ECG"):
            row[f"share_{name}"] = float(np.average(part[f"share_{name}"], weights=weights))
        weighted_rows.append(row)
    weighted = pd.DataFrame(weighted_rows)
    weighted.to_csv(out / "ig_by_seed.csv", index=False)
    summary_rows = []
    for subject, part in weighted.groupby("subject", sort=False):
        row = {
            "subject": subject,
            "n_seeds": int(part["seed"].nunique()),
            "n_windows_per_seed": int(part["n_windows"].mean()),
        }
        for name in ("ET", "EEG", "ECG"):
            values = part[f"share_{name}"]
            row[f"share_{name}"] = float(values.mean())
            row[f"sd_{name}"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out / "integrated_gradients.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.0), sharey=True)
    names = ["ET", "EEG", "ECG"]
    colors = ["#4C78A8", "#F58518", "#54A24B"]
    for ax, subject in zip(axes, ["002", "012"]):
        part = summary[summary["subject"] == subject].iloc[0]
        means = [part[f"share_{name}"] for name in names]
        sds = [part[f"sd_{name}"] for name in names]
        ax.bar(names, means, yerr=sds, capsize=4, color=colors)
        ax.set_ylim(0, 1)
        ax.set_title(f"Recording {subject}")
        ax.set_ylabel("Share of |integrated gradients|")
    fig.tight_layout()
    fig.savefig(out / "plots" / "ig_modality_shares.png", dpi=DPI)
    plt.close(fig)


def average_predictions() -> None:
    dest = ROOT / "results" / "predictions"
    dest.mkdir(parents=True, exist_ok=True)
    names = sorted((ROOT / "results" / "seeds" / "42" / "predictions").glob("*.npz"))
    for name in names:
        probas = []
        truth = None
        for seed in SEEDS:
            path = ROOT / "results" / "seeds" / str(seed) / "predictions" / name.name
            with np.load(path) as blob:
                if truth is None:
                    truth = blob["y_true"]
                elif not np.array_equal(truth, blob["y_true"]):
                    raise SystemExit(f"test labels differ across seeds for {name.name}")
                probas.append(blob["proba"])
        mean = np.mean(np.stack(probas), axis=0).astype(np.float32)
        pred = mean.argmax(axis=1).astype(np.int32)
        np.savez_compressed(dest / name.name, y_true=truth, y_pred=pred, proba=mean)


def main() -> None:
    score_frames = [_scores(seed) for seed in SEEDS]
    robust_frames = [_robust(seed) for seed in SEEDS]
    out = ROOT / "results"
    average_scores(score_frames).to_csv(out / "scores.csv", index=False)
    seed_spread(score_frames).to_csv(out / "seed_spread.csv", index=False)
    recording_seed_table(score_frames, ("002", "012")).to_csv(out / "recording_seeds.csv", index=False)
    average_robustness(robust_frames).to_csv(out / "robustness.csv", index=False)
    robustness_spread(robust_frames).to_csv(out / "robustness_spread.csv", index=False)
    pd.concat(score_frames, ignore_index=True).to_csv(out / "scores_by_seed.csv", index=False)
    pd.concat(robust_frames, ignore_index=True).to_csv(out / "robustness_by_seed.csv", index=False)
    average_predictions()
    average_integrated_gradients()
    print("averaged seeds", SEEDS, flush=True)


if __name__ == "__main__":
    main()
