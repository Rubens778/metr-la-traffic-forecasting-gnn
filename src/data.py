"""METR-LA data pipeline, following the standard DCRNN / Graph WaveNet protocol.

- 12 input steps (60 min) -> 12 output steps (60 min), 5-minute resolution.
- Input channels: speed (z-scored) and time-of-day in [0, 1).
- Samples are built over the full series and split chronologically 70/10/20
  (same rounding as DCRNN's `generate_training_data.py`).
- The z-score uses a single mean/std fitted on the TRAINING inputs only.
- Targets stay in mph; zeros (= missing readings) are masked in loss and metrics.
- No imputation: missing readings stay 0 in the inputs, as in the reference
  implementations, so numbers are comparable to the literature.
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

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


def load_metr_la(data_dir: Path = DATA_DIR) -> MetrLA:
    df = pd.read_hdf(data_dir / "METR-LA.h5")
    with open(data_dir / "adj_METR-LA.pkl", "rb") as f:
        sensor_ids, _, adj = pickle.load(f, encoding="latin1")
    if [str(c) for c in df.columns] != [str(s) for s in sensor_ids]:
        raise ValueError("Sensor order in METR-LA.h5 and adj_METR-LA.pkl differ")

    speed = df.values.astype(np.float32)
    idx = df.index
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

    # Scaler: mean/std of the speed channel over all training INPUT windows
    # (identical to x_train[..., 0].mean()/std() in the reference code, zeros included).
    win = t_train[:, None] + np.arange(-SEQ_LEN + 1, 1)[None, :]
    counts = np.bincount(win.ravel(), minlength=T).astype(np.float64)
    row_sum = speed.astype(np.float64).sum(1)
    row_sq = (speed.astype(np.float64) ** 2).sum(1)
    tot = counts.sum() * speed.shape[1]
    mean = float((counts * row_sum).sum() / tot)
    std = float(np.sqrt((counts * row_sq).sum() / tot - mean ** 2))

    return MetrLA(speed, tod, idx, list(sensor_ids), adj.astype(np.float32),
                  t_train, t_val, t_test, Scaler(mean, std))


class WindowDataset(Dataset):
    """Returns x: (C=2, N, T_in) scaled input, y: (N, H) raw mph target."""

    def __init__(self, d: MetrLA, anchors: np.ndarray):
        feats = np.stack([d.scaler.transform(d.speed),
                          np.repeat(d.time_in_day[:, None], d.speed.shape[1], 1)], 0)
        self.x_all = torch.from_numpy(feats.astype(np.float32))      # (2, T, N)
        self.y_all = torch.from_numpy(d.speed)                        # (T, N)
        self.anchors = anchors

    def __len__(self):
        return len(self.anchors)

    def __getitem__(self, i):
        t = int(self.anchors[i])
        x = self.x_all[:, t - SEQ_LEN + 1:t + 1, :].permute(0, 2, 1)  # (2, N, 12)
        y = self.y_all[t + 1:t + 1 + HORIZON, :].T                     # (N, 12)
        return x, y


def asym_adj(adj: np.ndarray) -> np.ndarray:
    rowsum = adj.sum(1)
    d_inv = np.where(rowsum > 0, 1.0 / np.where(rowsum > 0, rowsum, 1), 0.0)
    return (d_inv[:, None] * adj).astype(np.float32)


def double_transition(adj: np.ndarray):
    """Forward and backward random-walk transition matrices (Graph WaveNet 'doubletransition')."""
    return [asym_adj(adj), asym_adj(adj.T)]
