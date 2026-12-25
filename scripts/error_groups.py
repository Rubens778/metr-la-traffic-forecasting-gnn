"""Where the test errors are: split the SAVED test forecasts into groups. No model is run and nothing is scored again.

    python scripts/error_groups.py           # needs predictions/ (outside git), CPU, under a minute

Reads predictions/<run>.npy of every tested configuration, after checking them against the SHA-256 in
results/test_metrics.json. Every error is the mean over the seeds of the absolute error in mph; missing targets are
left out. The groups were chosen after the test, so they describe the result and do not test a claim.

Writes to results/:
- error_groups.csv: MAE by group. share_of_gain_over_X is the part of the total error reduction of the selected model
  against X that comes from this group. Groups of one split add up to 100% unless the split is "special cases".
- error_sensors.csv: MAE of each sensor, with its share of missing readings and its 95th percentile speed in both periods.
- forecast_day.csv: one sensor and one day for the figure, chosen by a fixed rule (`example_day`), not by eye.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from freeze import ROOT, read_json, sha256  # noqa: E402
from src.data import load_metr_la  # noqa: E402

PAST, FUTURE = np.arange(-11, 1), np.arange(1, 13)


def windows(d, anchors):
    """Past and future speeds in mph, (samples, sensors, 12), 0 = missing."""
    return tuple(d.speed[anchors[:, None] + rows].transpose(0, 2, 1) for rows in (PAST, FUTURE))


def groups(d, anchors):
    """[(split, group, boolean mask that broadcasts to (samples, sensors, 12))]"""
    past, y = windows(d, anchors)
    rows = anchors[:, None] + FUTURE
    hour, weekday = d.index.hour.values[rows][:, None, :], (d.index.dayofweek.values[rows] < 5)[:, None, :]
    night = (hour >= 22) | (hour < 6)
    rush = weekday & (((hour >= 6) & (hour < 10)) | ((hour >= 15) & (hour < 19)))
    n_missing = (past == 0).sum(2)[:, :, None]                                     # in the sensor's own 12 inputs
    outage = (past == 0).all(1).any(1)[:, None, None]                              # a step where every sensor is missing
    last = past[:, :, -1:]
    everything = np.ones((1, 1, 1), dtype=bool)
    out = [("all", "All targets", everything),
           ("true speed", "Below 40 mph", y < 40), ("true speed", "40 mph or more", y >= 40),
           ("target time", "Night, 22:00 to 05:59", night), ("target time", "Weekday rush, 06:00-09:59 and 15:00-18:59", rush),
           ("target time", "All other times", ~night & ~rush),
           ("own input readings", "All 12 present", n_missing == 0),
           ("own input readings", "1 to 11 missing", (n_missing > 0) & (n_missing < 12)),
           ("own input readings", "All 12 missing", n_missing == 12),
           ("network outage in the input", "No step with all sensors missing", ~outage),
           ("network outage in the input", "At least one such step", outage),
           ("special cases", "Sudden drop: last reading 50 mph or more, target below 40", (last >= 50) & (y < 40)),
           ("special cases", "Recovery: last reading below 40 mph, target 50 or more", (last > 0) & (last < 40) & (y >= 50))]
    steps = np.arange(12)
    return out + [("horizon", f"{5 * (h + 1)} min", (steps == h)[None, None, :]) for h in steps]


def group_table(errors, y, split_groups, selected):
    """errors: {config: (samples, sensors, 12) absolute errors}. One dictionary per group."""
    seen = y != 0
    total = {c: e[seen].sum(dtype=np.float64) for c, e in errors.items()}
    rows = []
    for split, name, mask in split_groups:
        m = seen & mask
        n, part = int(m.sum()), {c: e[m].sum(dtype=np.float64) for c, e in errors.items()}
        row = {"split": split, "group": name, "targets": n, "share_of_targets": n / int(seen.sum())}
        row |= {f"mae_{c}": part[c] / n if n else None for c in errors}
        row |= {f"share_of_gain_over_{c}": (part[c] - part[selected]) / (total[c] - total[selected])
                for c in errors if c != selected}
        rows.append(row)
    return rows


def sensor_table(d, errors, y, anchors):
    seen, n_fit = y != 0, d.t_train[-1] + 1
    test_rows = d.speed[anchors[0] + 1:]
    rows = []
    for i, sensor in enumerate(d.sensor_ids):
        fit, late = d.speed[:n_fit, i], test_rows[:, i]
        rows.append({"sensor": sensor, "targets": int(seen[:, i].sum()), "missing_share_test": float((late == 0).mean()),
                     "p95_speed_train": float(np.percentile(fit[fit > 0], 95)),
                     "p95_speed_test": float(np.percentile(late[late > 0], 95)),
                     **{f"mae_{c}": float(e[:, i][seen[:, i]].mean(dtype=np.float64)) for c, e in errors.items()}})
    return rows


def example_day(d, error, y, anchors):
    """The typical case: the sensor with the median MAE, then its weekday with the median MAE (the lower one of two).

    Days run from 00:00 to 23:55 target time. Only complete days with at least 95% of the sensor's readings count.
    """
    seen = y != 0
    mae = np.array([error[:, i][seen[:, i]].mean(dtype=np.float64) for i in range(y.shape[1])])
    sensor = int(np.argsort(mae, kind="stable")[(len(mae) - 1) // 2])
    day_of_target = d.index.values[anchors[:, None] + FUTURE].astype("datetime64[D]")
    days = []
    for day in np.unique(day_of_target):
        m = day_of_target == day
        full = m.sum(0).min() == 288 and seen[:, sensor][m].mean() >= 0.95
        if full and np.is_busday(day):
            days.append((float(error[:, sensor][m & seen[:, sensor]].mean(dtype=np.float64)), day))
    return sensor, sorted(days)[(len(days) - 1) // 2][1], len(days)


def write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows({k: f"{v:.6g}" if isinstance(v, float) else v for k, v in r.items()} for r in rows)
    print(f"Wrote {path}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=ROOT / "results")
    p.add_argument("--predictions", type=Path, default=ROOT / "predictions")
    args = p.parse_args(argv)
    frozen, test = (read_json(args.results / n) for n in ("frozen_runs.json", "test_metrics.json"))
    selected = frozen["selected"]
    d = load_metr_la()
    anchors, y = d.t_test, windows(d, d.t_test)[1]

    errors, first_seed = {}, {}
    for c in dict.fromkeys([*frozen["reference"], selected]):
        parts = []
        for s in frozen["seeds"]:
            path, saved = args.predictions / f"{c}_seed{s}.npy", test["runs"][f"{c}_seed{s}"]
            if sha256(path) != saved["predictions"]["sha256"]:
                sys.exit(f"{path} is not the file that was scored")
            pred = np.load(path).astype(np.float32)
            first_seed.setdefault(c, pred)
            parts.append(np.where(y != 0, np.abs(pred - y), 0))
            if abs(parts[-1][y != 0].mean(dtype=np.float64) - saved["test"]["avg_1_12"]["MAE"]) > 1e-5:
                sys.exit(f"{path} does not give the MAE in test_metrics.json")
        errors[c] = sum(parts) / len(parts)

    write_csv(args.results / "error_groups.csv", group_table(errors, y, groups(d, anchors), selected))
    write_csv(args.results / "error_sensors.csv", sensor_table(d, errors, y, anchors))
    sensor, day, n_days = example_day(d, errors[selected], y, anchors)
    print(f"Example: sensor {d.sensor_ids[sensor]}, {day}, chosen from {n_days} weekdays")
    rows = []
    for t in np.flatnonzero(d.index.values.astype("datetime64[D]") == day):
        speed = float(d.speed[t, sensor])
        row = {"sensor": d.sensor_ids[sensor], "time": str(d.index[t]), "observed": speed if speed else ""}
        for c, pred in first_seed.items():                                  # the forecast made 60 minutes before t
            row[f"{c}_seed{frozen['seeds'][0]}_60min"] = float(pred[t - 12 - anchors[0], sensor, 11])
        rows.append(row)
    write_csv(args.results / "forecast_day.csv", rows)


if __name__ == "__main__":
    main()
