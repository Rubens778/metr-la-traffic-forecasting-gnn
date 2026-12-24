"""Simple baselines on the identical test set and masked metrics as the models.

- Last observed value: repeat the most recent non-zero reading in the 12-step input window
  (sensor's training mean if the whole window is missing).
- Historical average: weekly profile, i.e. for each sensor the mean non-zero speed at the same day of week and
  5-minute slot, estimated on the TRAINING period only. This is the plain mean, as in DCRNN's HA; the model input in
  src/features.py is a smoothed version with other values, so it is not used here.

    python baselines.py            # writes results/baselines.json
    python baselines.py --check    # recomputes and fails if the saved file differs

With the pinned versions on Windows the file is reproduced bit for bit. Another NumPy version or processor may add
float32 numbers in another order and change digits after the ninth; --check accepts that and says so.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from src.data import HORIZON, SEQ_LEN, load_metr_la
from src.metrics import horizon_table

OUT = Path(__file__).resolve().parent / "results" / "baselines.json"


def last_observed(d, anchors, sensor_mean):
    """(S, N, 12) forecast: the last non-zero reading of the input window, repeated."""
    window = d.speed[anchors[:, None] + np.arange(-SEQ_LEN + 1, 1)]      # (S, 12, N)
    last = np.full((len(anchors), d.speed.shape[1]), np.nan, dtype=np.float32)
    for step in range(SEQ_LEN):
        last = np.where(window[:, step] != 0, window[:, step], last)
    last = np.where(np.isnan(last), sensor_mean, last)
    return np.repeat(last[:, :, None], HORIZON, axis=2)


def weekly_average(d, target_rows, sensor_mean, train_end):
    """(S, N, 12) forecast: mean training speed of the sensor in the same 5-minute slot of the week."""
    slot = d.index.dayofweek.values * 288 + d.index.hour.values * 12 + d.index.minute.values // 5
    total = np.zeros((7 * 288, d.speed.shape[1]))
    count = np.zeros_like(total)
    np.add.at(total, slot[:train_end], d.speed[:train_end])
    np.add.at(count, slot[:train_end], d.speed[:train_end] != 0)
    profile = np.where(count > 0, total / np.maximum(count, 1), sensor_mean)
    return profile[slot[target_rows]].transpose(0, 2, 1)


def compute():
    d = load_metr_la()
    target_rows = d.t_test[:, None] + np.arange(1, HORIZON + 1)          # (S, 12)
    y = d.speed[target_rows].transpose(0, 2, 1)                          # (S, N, 12)
    train_end = d.t_train[-1] + 1                                        # rows strictly inside the training period
    train = d.speed[:train_end]
    seen = train != 0
    sensor_mean = np.where(seen.any(0), train.sum(0) / np.maximum(seen.sum(0), 1), 0)
    return {"Last observed value": horizon_table(last_observed(d, d.t_test, sensor_mean), y),
            "Historical average (weekly, train only)":
                horizon_table(weekly_average(d, target_rows, sensor_mean, train_end), y)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--check", action="store_true", help="compare with the saved file instead of writing it")
    args = p.parse_args()
    res = compute()
    for name, table in res.items():
        print(name)
        for k, v in table.items():
            print(f"  {k:9s} MAE {v['MAE']:.3f}  RMSE {v['RMSE']:.3f}  MAPE {v['MAPE']:.2f}%")
    if args.check:
        saved = json.loads(OUT.read_text(encoding="utf-8"))
        gap = max(abs(v[m] / saved[name][h][m] - 1) for name, t in res.items() for h, v in t.items() for m in v)
        if res.keys() != saved.keys() or gap > 1e-8:
            sys.exit(f"The recomputed baselines differ from {OUT}")
        print("Identical to" if res == saved else f"Same up to rounding (relative difference {gap:.0e}) as", OUT.name)
    else:
        OUT.parent.mkdir(exist_ok=True)
        OUT.write_text(json.dumps(res, indent=2), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
