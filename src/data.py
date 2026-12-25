"""METR-LA data pipeline, following the standard DCRNN / Graph WaveNet protocol.

- 12 input steps (60 min) -> 12 output steps (60 min), 5-minute resolution.
- Input channels: speed (z-scored) and time-of-day in [0, 1).
- Samples are built over the full series and split chronologically 70/10/20
  (same rounding as DCRNN's `generate_training_data.py`).
- The z-score uses a single mean/std fitted on the TRAINING inputs only.
- Targets stay in mph; zeros (= missing readings) are masked in loss and metrics.
- No imputation: missing readings stay 0 in the inputs, as in the reference
  implementations, so numbers are comparable to the literature.

`asym_adj` and `double_transition` follow util.py of nnzhan/Graph-WaveNet (MIT, see THIRD_PARTY_NOTICES.md).
"""
from __future__ import annotations

import hashlib
import json
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
SEQ_LEN = 12
HORIZON = 12


@dataclass
class Scaler:
    mean: float
    std: float

    def transform(self, x):
        return (x - self.mean) / self.std

    def inverse_transform(self, x):
        return x * self.std + self.mean


@dataclass
class MetrLA:
    speed: np.ndarray          # (T, N) raw mph, 0 = missing
    time_in_day: np.ndarray    # (T,)
    index: pd.DatetimeIndex
    sensor_ids: list
    adj: np.ndarray            # (N, N)
    t_train: np.ndarray        # anchor indices t (last input step) per split
    t_val: np.ndarray
    t_test: np.ndarray
    scaler: Scaler


def verify_checksums(data_dir: Path = DATA_DIR) -> None:
    """Raise if a data file is missing or differs from the SHA-256 listed in data/checksums.json."""
    expected = json.loads((DATA_DIR / "checksums.json").read_text(encoding="utf-8"))
    for name, sha in expected.items():
        path = Path(data_dir) / name
        if not path.is_file():
            raise FileNotFoundError(f"Data file not found: {path}")
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != sha:
            raise ValueError(f"{path} is not the expected METR-LA file.\n"
                             f"  expected SHA-256 {sha}\n  found    SHA-256 {actual}\n"
                             "Restore it from git (git checkout -- data) and see data/README.md.")


def fit_scaler(speed: np.ndarray, t_train: np.ndarray) -> Scaler:
    """Mean/std of the speed channel over all training INPUT windows, zeros included.

    Identical to x_train[..., 0].mean()/std() in the reference code, without building the windows:
    each row is weighted by the number of training windows that contain it.
    """
    win = t_train[:, None] + np.arange(-SEQ_LEN + 1, 1)[None, :]
    counts = np.bincount(win.ravel(), minlength=len(speed)).astype(np.float64)
    row_sum = speed.astype(np.float64).sum(1)
    row_sq = (speed.astype(np.float64) ** 2).sum(1)
    tot = counts.sum() * speed.shape[1]
    mean = float((counts * row_sum).sum() / tot)
    std = float(np.sqrt((counts * row_sq).sum() / tot - mean ** 2))
    return Scaler(mean, std)


def load_metr_la(data_dir: Path = DATA_DIR) -> MetrLA:
    verify_checksums(data_dir)     # before unpickling anything
    df = pd.read_hdf(data_dir / "METR-LA.h5")
    with open(data_dir / "adj_METR-LA.pkl", "rb") as f:
        sensor_ids, _, adj = pickle.load(f, encoding="latin1")
    if [str(c) for c in df.columns] != [str(s) for s in sensor_ids]:
        raise ValueError("Sensor order in METR-LA.h5 and adj_METR-LA.pkl differ")

    speed = df.values.astype(np.float32)
    # Same timestamps, without the unreadable Python 2 `freq` attribute stored in the file.
    idx = pd.DatetimeIndex(df.index.values)
    tod = ((idx.values - idx.values.astype("datetime64[D]")) / np.timedelta64(1, "D")).astype(np.float32)

    # DCRNN split: anchors t in [11, T-12), samples counted then rounded.
    T = len(df)
    anchors = np.arange(SEQ_LEN - 1, T - HORIZON)
    n = len(anchors)
    n_test = round(n * 0.2)
    n_train = round(n * 0.7)
    n_val = n - n_test - n_train
    t_train = anchors[:n_train]
    t_val = anchors[n_train:n_train + n_val]
    t_test = anchors[-n_test:]

    return MetrLA(speed, tod, idx, list(sensor_ids), adj.astype(np.float32),
                  t_train, t_val, t_test, fit_scaler(speed, t_train))


def purged_anchors(anchors: np.ndarray, previous: np.ndarray) -> np.ndarray:
    """Anchors whose input and target rows are all later than every row used by the previous split.

    An anchor t uses rows t-11 .. t+12. `purged_anchors(d.t_test, d.t_val)` drops the first 23 test
    anchors. The standard protocol keeps them; the purged score is only a check beside it.
    """
    last_used_row = previous[-1] + HORIZON
    return anchors[anchors - (SEQ_LEN - 1) > last_used_row]


def asym_adj(adj: np.ndarray) -> np.ndarray:
    rowsum = adj.sum(1)
    d_inv = np.where(rowsum > 0, 1.0 / np.where(rowsum > 0, rowsum, 1), 0.0)
    return (d_inv[:, None] * adj).astype(np.float32)


def double_transition(adj: np.ndarray):
    """Forward and backward random-walk transition matrices (Graph WaveNet 'doubletransition')."""
    return [asym_adj(adj), asym_adj(adj.T)]
