"""Simple baselines on the identical test set and masked metrics as Graph WaveNet.

- Last observed value: repeat the most recent non-zero reading in the 12-step input window
  (sensor's training mean if the whole window is missing).
- Historical average (HA): weekly profile, i.e. for each sensor the mean non-zero speed at the same
  day-of-week and 5-minute slot, estimated on the TRAINING period only.

    python baselines.py
"""
import json
from pathlib import Path

import numpy as np

from src.data import HORIZON, SEQ_LEN, load_metr_la
from src.metrics import horizon_table

ROOT = Path(__file__).resolve().parent


def main():
    d = load_metr_la()
    speed = d.speed
    T, N = speed.shape
    t_test = d.t_test
    out_idx = t_test[:, None] + np.arange(1, HORIZON + 1)[None, :]       # (S, 12)
    y = speed[out_idx].transpose(0, 2, 1)                                # (S, N, 12)

    train_end = d.t_train[-1] + 1          # rows strictly inside the training period
    train = speed[:train_end]
    obs = train != 0
    sensor_mean = np.where(obs.any(0), (train * obs).sum(0) / np.maximum(obs.sum(0), 1), 0)

    # Last observed value: forward-fill non-zero readings, but only within the input window.
    in_idx = t_test[:, None] + np.arange(-SEQ_LEN + 1, 1)[None, :]       # (S, 12)
    xin = speed[in_idx]                                                  # (S, 12, N)
    last = np.full((len(t_test), N), np.nan, dtype=np.float32)
    for k in range(SEQ_LEN):
        v = xin[:, k, :]
        last = np.where(v != 0, v, last)
    last = np.where(np.isnan(last), sensor_mean[None, :], last)
    pred_last = np.repeat(last[:, :, None], HORIZON, axis=2)

    # Weekly historical average from the training period.
    slot = (d.index.dayofweek.values * 288 + d.index.hour.values * 12 + d.index.minute.values // 5)
    s_train = slot[:train_end]
    sums = np.zeros((7 * 288, N))
    cnts = np.zeros((7 * 288, N))
    np.add.at(sums, s_train, train * obs)
    np.add.at(cnts, s_train, obs)
    profile = np.where(cnts > 0, sums / np.maximum(cnts, 1), sensor_mean[None, :])
    pred_ha = profile[slot[out_idx]].transpose(0, 2, 1)                   # (S, N, 12)

    res = {"Last observed value": horizon_table(pred_last, y),
           "Historical average (weekly, train only)": horizon_table(pred_ha, y)}
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / "baselines.json").write_text(json.dumps(res, indent=2))
    for name, r in res.items():
        print(name)
        for k, v in r.items():
            print(f"  {k:9s} MAE {v['MAE']:.3f}  RMSE {v['RMSE']:.3f}  MAPE {v['MAPE']:.2f}%")


if __name__ == "__main__":
    main()
