"""Window and split checks. These do not load recordings or TensorFlow."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from windows import blocked_split, make_windows, train_val_split, window_spec


def test_dense_recording_uses_the_longer_window():
    y = np.array([5] * 1000 + [0] * 93000, dtype=np.int32)
    assert window_spec(y) == (256, 256, 2)


def test_short_recording_uses_128():
    y = np.array([5] * 1000 + [0] * 46500, dtype=np.int32)
    assert window_spec(y) == (128, 128, 1)


def test_windows_are_length_128_and_drop_nan_blocks():
    y = np.array([0] * 400 + [1] * 400, dtype=np.int32)
    X = np.ones((800, 46), np.float32)
    X[400:, 0] = np.nan
    windows, labels, runs = make_windows(X, y, "ET", spec=(128, 128, 1))
    assert windows.shape[1:] == (128, 26)
    assert set(labels.tolist()) == {0}
    assert len(np.unique(runs)) == 1


def test_blocked_split_keeps_a_gap_and_time_order():
    runs = np.repeat(np.arange(2), 100)
    train, val, test = blocked_split(runs, train_fraction=0.70, gap=1)
    for run in (0, 1):
        index = np.flatnonzero(runs == run)
        train_i = train[np.isin(train, index)]
        val_i = val[np.isin(val, index)]
        test_i = test[np.isin(test, index)]
        assert train_i.max() < val_i.min()
        assert val_i.max() < test_i.min()
        assert set(train_i).isdisjoint(val_i)
        assert set(val_i).isdisjoint(test_i)
        gap = set(index) - set(train_i) - set(val_i) - set(test_i)
        assert len(gap) == 1


def test_train_val_split_uses_the_tail():
    runs = np.zeros(20, dtype=np.int32)
    train, val = train_val_split(runs, val_fraction=0.20)
    assert val.min() > train.max()
