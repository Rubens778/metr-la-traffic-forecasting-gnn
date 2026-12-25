"""Score the frozen runs on the TEST set, once.

    python evaluate.py --check      # hashes and validation scores only; does not touch the test set
    python evaluate.py              # the one test evaluation

Reads results/frozen_runs.json and nothing else to decide what to score. Before the test it checks the SHA-256 of
every checkpoint and that each model still gives its recorded validation MAE. Every attempt is written to
results/test_log.jsonl before scoring starts. A second attempt is refused unless --repeat "reason" is given.

Writes
- results/test_metrics.json: masked MAE, RMSE, MAPE at 15/30/60 min and the 12-step mean, for each run, on the standard
  test set and on the purged one (no window shares a row with validation); ensembles named in the frozen file; and the
  robustness test, where a random 10/30/50% of the input sensors is hidden in each window (the seed is the run's seed,
  so models with the same seed lose the same sensors).
- results/test_daily_errors.csv: error sums per day, used by aggregate.py for the bootstrap.
- predictions/<run>.npy: float16 mph forecasts (samples, sensors, 12), outside git. The scores are computed from these
  rounded values, so the file reproduces them exactly.

The same checkpoint does not give bit-identical forecasts on a CPU and a GPU, because the GPU runs the transformer in
16-bit precision. The scores agree within VAL_TOLERANCE, but single forecasts can differ by some mph.
"""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

from freeze import ROOT, now, read_json, sha256, write_json
from src.data import purged_anchors
from src.metrics import horizon_table, masked_metrics
from src.models import load_batches
from train import environment, load_run, predict, targets

VAL_TOLERANCE = 0.01      # mph; another GPU or the CPU gives slightly different rounding
STEPS = {"h3": 2, "h6": 5, "h12": 11, "avg_1_12": slice(None)}


def load_models(frozen, runs_dir, data):
    """The frozen models, after checking each checkpoint's hash and validation score."""
    changed = []
    for r in frozen["runs"]:
        path = runs_dir / r["run"] / "best.pt"
        if not path.is_file():
            changed.append(f"{path} is missing")
        elif sha256(path) != r["checkpoint_sha256"]:
            changed.append(f"{path} is not the frozen checkpoint")
    if changed:
        sys.exit("Stopped before the test:\n  " + "\n  ".join(changed))
    models, truth = {}, targets(data, "val")
    for r in frozen["runs"]:
        model = load_run(runs_dir / r["run"], data.device, data)
        mae = masked_metrics(predict(model, data, "val"), truth)["MAE"]
        print(f"{r['run']}: validation MAE {mae:.4f} (recorded {r['val_mae']:.4f})", flush=True)
        if abs(mae - r["val_mae"]) > VAL_TOLERANCE:
            sys.exit(f"Stopped before the test: {r['run']} does not reproduce its validation MAE. Did the code change?")
        models[r["run"]] = model
    return models


def hide_sensors(samples, sensors, share, seed):
    """(samples, sensors) boolean: in every row exactly round(share * sensors) random entries are True."""
    rng = np.random.default_rng([seed, round(100 * share)])
    return rng.permuted(np.tile(np.arange(sensors), (samples, 1)), axis=1) < round(share * sensors)


def daily_errors(name, pred, truth, days):
    """Rows (run, horizon, day, n, sums of absolute, squared and percentage errors) over the observed targets."""
    unique, which = np.unique(days, return_inverse=True)
    rows = []
    for horizon, step in STEPS.items():
        y = truth[..., step].astype(np.float64).reshape(len(truth), -1)
        error = np.where(y != 0, pred[..., step].astype(np.float64).reshape(len(truth), -1) - y, 0)
        parts = [y != 0, np.abs(error), error ** 2, 100 * np.abs(error) / np.where(y != 0, y, 1)]
        sums = [np.bincount(which, part.sum(1)) for part in parts]
        rows += [[name, horizon, str(day), int(sums[0][i]), *(float(s[i]) for s in sums[1:])] for i, day in enumerate(unique)]
    return rows


def score_test(frozen, models, data, pred_dir):
    truth = targets(data, "test")
    anchors = data.anchors["test"]
    purged = np.isin(anchors, purged_anchors(anchors, data.anchors["val"]))
    days = data.d.index.values[anchors].astype("datetime64[D]")          # the day on which the forecast is made
    pred_dir.mkdir(parents=True, exist_ok=True)
    daily = []

    def score(name, pred):
        pred = pred.astype(np.float16)
        table = {"test": horizon_table(pred, truth), "test_purged": horizon_table(pred[purged], truth[purged])}
        path = pred_dir / f"{name}.npy"
        np.save(path, pred)
        daily.extend(daily_errors(name, pred, truth, days))
        m = table["test"]
        print(f"{name}: test MAE " + " / ".join(f"{m[h]['MAE']:.3f}" for h in STEPS), flush=True)
        return {**table, "predictions": {"file": path.name, "sha256": sha256(path), "shape": list(pred.shape)}}

    runs, robustness = {}, []
    for r in frozen["runs"]:
        model = models[r["run"]]
        runs[r["run"]] = {"config": r["config"], "seed": r["seed"], **score(r["run"], predict(model, data, "test"))}
        if r["config"] in frozen["robustness"]["configs"]:
            for share in frozen["robustness"]["hidden_shares"]:
                hidden = hide_sensors(*truth.shape[:2], share, r["seed"])
                pred = predict(model, data, "test", hidden)
                robustness.append({"run": r["run"], "config": r["config"], "seed": r["seed"], "hidden_share": share,
                                   "all_sensors": horizon_table(pred, truth),
                                   "hidden_sensors": horizon_table(pred, truth * hidden[:, :, None])})   # others masked
    ensembles = {}
    for e in frozen["ensembles"]:
        members = [np.load(pred_dir / f"{m}.npy").astype(np.float32) for m in e["members"]]
        ensembles[e["name"]] = {"members": e["members"], **score(e["name"], sum(members) / len(members))}
    result = {"test_windows": len(anchors), "purged_windows": int(purged.sum()),
              "runs": runs, "ensembles": ensembles, "robustness": robustness}
    return result, daily


def write_log(path, **entry):
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps({"time": now(), **entry}) + "\n")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--check", action="store_true", help="hashes and validation scores only")
    p.add_argument("--repeat", metavar="REASON", help="score the test set again; the reason is logged")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--runs", type=Path, default=ROOT / "runs")
    p.add_argument("--results", type=Path, default=ROOT / "results")
    p.add_argument("--predictions", type=Path, default=ROOT / "predictions")
    args = p.parse_args(argv)
    torch.set_flush_denormal(True)       # CPU only: about 10 times faster, because weight decay left many denormal weights
    if (ROOT / "GIT_COMMIT").is_file():                                  # written by scripts/pack.py
        os.environ.setdefault("GIT_COMMIT", (ROOT / "GIT_COMMIT").read_text(encoding="utf-8").strip())

    frozen_path, out, log = (args.results / f for f in ("frozen_runs.json", "test_metrics.json", "test_log.jsonl"))
    if not frozen_path.is_file():
        sys.exit(f"{frozen_path} not found: run freeze.py first")
    if (out.is_file() or log.is_file()) and not (args.check or args.repeat):
        sys.exit(f"The test set has already been scored (see {log}). Use --repeat \"reason\" only for a technical fault, "
                 "or --results other_folder for models that you trained yourself (see results/README.md).")
    frozen, frozen_sha = read_json(frozen_path), sha256(frozen_path)

    data = load_batches(torch.device(args.device), include_test=not args.check)
    models = load_models(frozen, args.runs, data)
    if args.check:
        print("Check passed. The test set was not used.")
        return
    write_log(log, event="started", frozen_sha256=frozen_sha, repeat_reason=args.repeat)
    result, daily = score_test(frozen, models, data, args.predictions)
    write_json(out, {"created": now(), "frozen_sha256": frozen_sha, "repeat_reason": args.repeat,
                     "environment": environment(torch.device(args.device)), **result})
    with open(args.results / "test_daily_errors.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["run", "horizon", "day", "n", "abs_error", "squared_error", "percent_error"])
        writer.writerows(daily)
    scores = {**result["runs"], **result["ensembles"]}
    write_log(log, event="finished", frozen_sha256=frozen_sha, test_metrics_sha256=sha256(out),
              test_mae_avg_1_12={name: s["test"]["avg_1_12"]["MAE"] for name, s in scores.items()})
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
