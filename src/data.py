"""Canonical subject matrices. Recordings stay outside the repository."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from config import DATA


def modality_frame(columns: list[str]) -> dict:
    """Return canonical column groups for either published stream order."""
    cols = set(columns)
    eye_then_phys = (
        "stream1_channel_26" in cols
        and "stream2_channel_20" in cols
        and "stream2_channel_26" not in cols
    )
    phys_then_eye = (
        "stream2_channel_26" in cols
        and "stream1_channel_20" in cols
        and "stream1_channel_26" not in cols
    )
    if eye_then_phys:
        return {
            "layout": "eye_then_phys",
            "ET": [f"stream1_channel_{i}" for i in range(1, 27)],
            "EEG": [f"stream2_channel_{i}" for i in range(1, 20)],
            "ECG": ["stream2_channel_20"],
        }
    if phys_then_eye:
        return {
            "layout": "phys_then_eye",
            "ET": [f"stream2_channel_{i}" for i in range(1, 27)],
            "EEG": [f"stream1_channel_{i}" for i in range(1, 20)],
            "ECG": ["stream1_channel_20"],
        }
    raise ValueError("Unrecognised column layout")


def subject_dirs(data_dir: Path = DATA) -> list[Path]:
    found = []
    if not data_dir.is_dir():
        raise FileNotFoundError(
            f"Dataset directory not found: {data_dir}. Set EEG_ECG_DATA."
        )
    for path in sorted(data_dir.iterdir()):
        if path.is_dir() and (path / "combined_processed.csv").exists():
            found.append(path)
    return found


def load_subject(path: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    """Load one recording as columns [ET 26 | EEG 19 | ECG 1] plus event_id.

    NaN rows are kept. The eye-tracking stream is shorter than the EEG stream,
    and the published table aligns them by row index.
    """
    csv_path = path / "combined_processed.csv"
    header = list(pd.read_csv(csv_path, nrows=0).columns)
    spec = modality_frame(header)
    usecols = spec["ET"] + spec["EEG"] + spec["ECG"] + ["event_id"]
    frame = pd.read_csv(csv_path, usecols=usecols)
    y = frame["event_id"].to_numpy(np.int32)
    keep = (y >= 0) & (y <= 5)
    parts = [
        frame[spec[name]].to_numpy(np.float32)[keep]
        for name in ("ET", "EEG", "ECG")
    ]
    info = {
        "subject": path.name.zfill(3),
        "layout": spec["layout"],
        "n_rows": int(keep.sum()),
    }
    return np.concatenate(parts, axis=1), y[keep], info


def cache_path(root: Path, subject: str) -> Path:
    return root / "cache" / f"{subject}.npz"


def ensure_cache(root: Path, data_dir: Path = DATA) -> list[dict]:
    """Write one npz per subject. Later runs reuse it."""
    infos = []
    cache_dir = root / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    for folder in subject_dirs(data_dir):
        subject = folder.name.zfill(3)
        dest = cache_path(root, subject)
        if dest.exists():
            with np.load(dest) as blob:
                infos.append(
                    {
                        "subject": subject,
                        "layout": str(blob["layout"]),
                        "n_rows": int(blob["y"].shape[0]),
                        "cached": True,
                    }
                )
            print(f"cache {subject} rows={infos[-1]['n_rows']}", flush=True)
            continue
        X, y, info = load_subject(folder)
        np.savez_compressed(dest, X=X, y=y, layout=info["layout"])
        info["cached"] = False
        infos.append(info)
        print(f"cached {subject} layout={info['layout']} rows={info['n_rows']}", flush=True)
    return infos


def read_cached(root: Path, subject: str) -> tuple[np.ndarray, np.ndarray, str]:
    with np.load(cache_path(root, subject)) as blob:
        return blob["X"], blob["y"], str(blob["layout"])
