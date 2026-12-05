"""Non-overlapping time windows and blocked splits.

A window is a short contiguous stretch of one task block. The network sees
time along that stretch. Train, validation, and test windows come from
different parts of each block, with one unused window at the cut.
"""

from __future__ import annotations

import numpy as np

from config import MODALITIES


def run_bounds(y: np.ndarray) -> list[tuple[int, int, int]]:
    changes = np.flatnonzero(y[1:] != y[:-1]) + 1
    bounds = np.r_[0, changes, len(y)]
    return [(int(y[start]), int(start), int(end)) for start, end in zip(bounds[:-1], bounds[1:])]


def window_spec(y: np.ndarray) -> tuple[int, int, int]:
    """Return (raw_length, hop, decimate) so every recording yields length-128 windows.

    Task blocks are stored at one of two sample densities, in a 1:2 ratio.
    The denser files use a 256-sample window and then keep every second sample.
    """
    task_lengths = [end - start for label, start, end in run_bounds(y) if label != 5]
    task_len = max(task_lengths) if task_lengths else 0
    if task_len > 60_000:
        return 256, 256, 2
    return 128, 128, 1


def column_index(modality: str) -> np.ndarray:
    chosen = []
    for span in MODALITIES[modality]:
        chosen.extend(range(span.start, span.stop))
    return np.asarray(chosen, dtype=np.int64)


def make_windows(
    X: np.ndarray,
    y: np.ndarray,
    modality: str,
    spec: tuple[int, int, int] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return X (N, 128, C), y (N,), run_id (N,).

    A window is kept only when every selected channel is finite across it.
    """
    raw, hop, step = spec or window_spec(y)
    cols = column_index(modality)
    windows, labels, runs = [], [], []
    run_id = 0
    for label, start, end in run_bounds(y):
        block = X[start:end][:, cols]
        kept_x, kept_y = [], []
        for offset in range(0, block.shape[0] - raw + 1, hop):
            piece = block[offset : offset + raw : step]
            if piece.shape[0] != raw // step:
                continue
            if not np.isfinite(piece).all():
                continue
            kept_x.append(piece)
            kept_y.append(label)
        if not kept_x:
            continue
        windows.append(np.stack(kept_x).astype(np.float32, copy=False))
        labels.append(np.asarray(kept_y, dtype=np.int32))
        runs.append(np.full(len(kept_x), run_id, dtype=np.int32))
        run_id += 1
    if not windows:
        empty = np.empty((0, raw // step, len(cols)), np.float32)
        return empty, np.empty(0, np.int32), np.empty(0, np.int32)
    return np.concatenate(windows), np.concatenate(labels), np.concatenate(runs)


def six_classes(y: np.ndarray, minimum: int = 20) -> bool:
    return all(int((y == label).sum()) >= minimum for label in range(6))


def blocked_split(
    run_ids: np.ndarray,
    train_fraction: float = 0.70,
    gap: int = 1,
    val_fraction_of_train: float = 0.20,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split each run into an early train part, a late validation tail, and a later test part."""
    train, val, test = [], [], []
    for run in np.unique(run_ids):
        index = np.flatnonzero(run_ids == run)
        n = len(index)
        n_test = max(1, int(round(n * (1.0 - train_fraction))))
        n_trainval = n - n_test - gap
        if n_trainval < 4 or n_test < 1:
            continue
        trainval = index[:n_trainval]
        held = index[n_trainval + gap :]
        n_val = max(1, int(round(len(trainval) * val_fraction_of_train)))
        if len(trainval) - n_val < 1 or len(held) < 1:
            continue
        train.append(trainval[:-n_val])
        val.append(trainval[-n_val:])
        test.append(held)
    return _concat(train), _concat(val), _concat(test)


def train_val_split(
    run_ids: np.ndarray,
    val_fraction: float = 0.20,
) -> tuple[np.ndarray, np.ndarray]:
    """Use the tail of every training run as validation. The test subject is not in here."""
    train, val = [], []
    for run in np.unique(run_ids):
        index = np.flatnonzero(run_ids == run)
        if len(index) < 5:
            train.append(index)
            continue
        n_val = max(1, int(round(len(index) * val_fraction)))
        train.append(index[:-n_val])
        val.append(index[-n_val:])
    return _concat(train), _concat(val)


def _concat(parts: list[np.ndarray]) -> np.ndarray:
    if not parts:
        return np.empty(0, dtype=np.int64)
    return np.concatenate(parts).astype(np.int64, copy=False)
