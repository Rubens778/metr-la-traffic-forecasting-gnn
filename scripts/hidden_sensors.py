"""Fair comparison with hidden input sensors, on VALIDATION: every model gets the same simple fill. No retraining.

    python scripts/hidden_sensors.py              # one model after the other
    python scripts/hidden_sensors.py --workers 3  # CPU: several models at the same time, about 1.5 GB of memory each

Only the missing-aware models were trained with hidden sensors. In the robustness test of evaluate.py the other models
read a hidden sensor as 0 mph, the way a real gap looks in the data. Here they are scored twice: with 0 mph, and with
every hidden or missing input replaced by the sensor's weekly profile (training rows only), the value that the
missing-aware models use themselves. The weekly profile alone is scored too, as the floor a model should beat.

- Runs: the frozen runs of results/frozen_runs.json (SHA-256 checked), all seeds. The test set is not loaded.
- Windows: every 5th validation window (--every), fixed in advance to keep the time short on a CPU. Neighbouring windows
  share 11 of their 12 target steps, so little is lost.
- Hidden sensors: 0, 10, 30 and 50%, drawn per window by evaluate.hide_sensors from the seed of the run. All models with
  the same seed lose the same sensors in the same windows.

Writes results/validation_hidden_sensors.json. aggregate.py adds it to the tables. Each finished run is also saved in
logs/hidden_sensors/ (outside git), so an interrupted job continues where it stopped. A saved run is used again only if
the checkpoint, the windows and the code (this script, evaluate.py, train.py and src/) are the same.
"""
import argparse
import hashlib
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from evaluate import hide_sensors  # noqa: E402
from freeze import ROOT, now, read_json, sha256, write_json  # noqa: E402
from src.metrics import horizon_table  # noqa: E402
from src.models import load_batches  # noqa: E402
from train import environment, load_run, predict, targets  # noqa: E402

SHARES = [0.0, 0.1, 0.3, 0.5]


class ProfileFill(torch.nn.Module):
    """A trained model that reads the weekly profile wherever an input is hidden or missing."""

    def __init__(self, model):
        super().__init__()
        self.model, self.amp = model, model.amp

    def forward(self, inputs):
        speed = torch.where(inputs["observed"] > 0, inputs["speed"], inputs["profile_in"])
        return self.model({**inputs, "speed": speed})


def score(pred, truth, hidden):
    """Metrics over all sensors, and over the hidden ones only (the others are masked with 0 = missing)."""
    out = {"all_sensors": horizon_table(pred, truth)}
    if hidden.any():
        out["hidden_sensors"] = horizon_table(pred, truth * hidden[:, :, None])
    return out


def load_data(device, every):
    """Training and validation rows only, with every n-th validation window. Also returns the full number of windows."""
    data = load_batches(torch.device(device))
    n_all = len(data.anchors["val"])
    data.anchors["val"] = data.anchors["val"][::every]
    return data, n_all


def code_hash():
    files = [Path(__file__), ROOT / "evaluate.py", ROOT / "train.py", *sorted((ROOT / "src").rglob("*.py"))]
    return hashlib.sha256("".join(sha256(f) for f in files).encode()).hexdigest()


def score_run(r, runs_dir, every, device, threads=None):
    """All shares and fills of one frozen run."""
    if threads:
        torch.set_num_threads(threads)
    torch.set_flush_denormal(True)           # as in evaluate.py: same forecasts, much faster on a CPU
    data, _ = load_data(device, every)
    truth = targets(data, "val")
    model = load_run(runs_dir / r["run"], data.device, data)
    ways = {"own": model} if model.missing_aware else {"zero": model, "profile": ProfileFill(model)}
    entries = []
    for share in SHARES:
        hide = hide_sensors(*truth.shape[:2], share, r["seed"])
        for fill, m in ways.items():
            scores = score(predict(m, data, "val", hide), truth, hide)
            entries.append({"run": r["run"], "config": r["config"], "seed": r["seed"], "hidden_share": share,
                            "fill": fill, **scores})
            print(f"{r['run']}, {share:.0%} hidden, fill {fill}: MAE "
                  + " / ".join(f"{t['avg_1_12']['MAE']:.3f}" for t in scores.values()), flush=True)
    return entries


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--every", type=int, default=5, help="use every n-th validation window")
    p.add_argument("--workers", type=int, default=1, help="number of runs scored at the same time (CPU)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--runs", type=Path, default=ROOT / "runs")
    p.add_argument("--results", type=Path, default=ROOT / "results")
    p.add_argument("--parts", type=Path, default=ROOT / "logs" / "hidden_sensors")
    args = p.parse_args(argv)
    frozen = read_json(args.results / "frozen_runs.json")
    runs = [r for r in frozen["runs"] if r["config"] in frozen["robustness"]["configs"]]
    for r in runs:
        if sha256(args.runs / r["run"] / "best.pt") != r["checkpoint_sha256"]:
            sys.exit(f"{args.runs / r['run'] / 'best.pt'} is not the frozen checkpoint")

    code, done = code_hash(), {}

    def key(r):
        return {"checkpoint_sha256": r["checkpoint_sha256"], "every": args.every, "code_sha256": code, "device": args.device}

    def keep(r, entries):
        done[r["run"]] = entries
        args.parts.mkdir(parents=True, exist_ok=True)
        write_json(args.parts / f"{r['run']}.json", {"key": key(r), "entries": entries})

    for r in runs:
        part = args.parts / f"{r['run']}.json"
        if part.is_file() and read_json(part)["key"] == key(r):
            done[r["run"]] = read_json(part)["entries"]
            print(f"{r['run']}: already scored", flush=True)
    todo = [r for r in runs if r["run"] not in done]
    if args.workers == 1:
        for r in todo:
            keep(r, score_run(r, args.runs, args.every, args.device))
    else:
        threads = max(1, (os.cpu_count() or 1) // args.workers)
        with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
            jobs = {pool.submit(score_run, r, args.runs, args.every, args.device, threads): r for r in todo}
            for job in as_completed(jobs):
                keep(jobs[job], job.result())
    entries = [e for r in runs for e in done[r["run"]]]

    data, n_all = load_data(args.device, args.every)
    anchors, truth = data.anchors["val"], targets(data, "val")
    hidden = {(s, share): hide_sensors(*truth.shape[:2], share, s) for s in frozen["seeds"] for share in SHARES}
    rows = anchors[:, None] + np.arange(1, 13)
    profile = data.profile["val"].cpu().numpy()[rows].transpose(0, 2, 1)
    alone = [{"seed": s, "hidden_share": share, **score(profile, truth, h)} for (s, share), h in hidden.items()]

    times = data.d.index
    write_json(args.results / "validation_hidden_sensors.json", {
        "created": now(), "split": "validation", "frozen_sha256": sha256(args.results / "frozen_runs.json"),
        "windows": {"used": len(anchors), "of": n_all, "every": args.every, "first_forecast_time": str(times[anchors[0]]),
                    "last_forecast_time": str(times[anchors[-1]])},
        "fills": {"zero": "hidden and missing inputs are 0 mph, as in evaluate.py",
                  "profile": "hidden and missing inputs are the weekly profile of the training rows",
                  "own": "the model's own fill (same profile) and missing flag; trained with hidden sensors"},
        "environment": environment(data.device), "entries": entries, "weekly_profile_alone": alone})
    print(f"Wrote {args.results / 'validation_hidden_sensors.json'}")


if __name__ == "__main__":
    main()
