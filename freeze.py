"""Choose the final model on VALIDATION metrics and freeze the list of runs that evaluate.py may score on test.

    python freeze.py --reference gwn stt --candidates stt stt_profile stt_missing stt_both --seeds 1 2 3 --ensemble

- The selected model is the candidate with the lowest validation MAE (mean over the 12 steps and over --select-seeds,
  by default all --seeds). Candidates that are not selected are listed with their validation scores, never tested.
- Tested on every seed in --seeds: the reference configurations and the selected one. aggregate.py compares every test
  score with the FIRST reference (Graph WaveNet) and every validation score with the LAST one (the plain backbone).
- --ensemble adds the mean forecast of the selected model's seeds, reported separately.
- Any missing, unfinished, shortened or inconsistent run is an error. Nothing can be frozen again after the test.

Writes results/frozen_runs.json with the SHA-256 of every checkpoint.
"""
import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from train import load_config, without_time_limit

ROOT = Path(__file__).resolve().parent
HORIZONS = ["h3", "h6", "h12", "avg_1_12"]
HIDDEN_SHARES = [0.1, 0.3, 0.5]          # robustness test: share of input sensors hidden


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8", newline="\n")


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def problems_of(run_dir, config, seed):
    """Reasons why this run cannot be used; an empty list means it is a complete run of `config` with `seed`."""
    missing = [f for f in ("metrics.json", "config.json", "best.pt") if not (run_dir / f).is_file()]
    if missing:
        return [f"{run_dir.name}: missing {', '.join(missing)}"]
    metrics, cfg = read_json(run_dir / "metrics.json"), read_json(run_dir / "config.json")
    out = []
    if (metrics["config"], metrics["seed"], cfg["name"], cfg["seed"]) != (config, seed, config, seed):
        out.append(f"{run_dir.name}: holds {metrics['config']} seed {metrics['seed']}")
    if metrics["max_batches"] or cfg["max_batches"]:
        out.append(f"{run_dir.name}: shortened run (max_batches)")
    expected = without_time_limit(load_config(config))
    if any(without_time_limit(cfg)[part] != expected[part] for part in ("model", "train", "hiding")):
        out.append(f"{run_dir.name}: its settings differ from configs/{config}.toml")
    return out


def val_mae(runs_dir, config, seed, horizon="avg_1_12"):
    return read_json(runs_dir / f"{config}_seed{seed}" / "metrics.json")["val"][horizon]["MAE"]


def freeze(runs_dir, reference, candidates, seeds, select_seeds, ensemble):
    def check(pairs):
        found = [p for config, seed in pairs for p in problems_of(runs_dir / f"{config}_seed{seed}", config, seed)]
        if found:
            sys.exit("Cannot freeze:\n  " + "\n  ".join(found))

    check([(c, s) for c in candidates for s in select_seeds] + [(c, s) for c in reference for s in seeds])
    score = {c: float(np.mean([val_mae(runs_dir, c, s) for s in select_seeds])) for c in candidates}
    selected = min(score, key=score.get)
    check([(selected, s) for s in seeds])

    tested = list(dict.fromkeys([*reference, selected]))
    runs = []
    for config in tested:
        for seed in seeds:
            run_dir = runs_dir / f"{config}_seed{seed}"
            m = read_json(run_dir / "metrics.json")
            runs.append({"run": run_dir.name, "config": config, "seed": seed, "val_mae": m["val"]["avg_1_12"]["MAE"],
                         "best_epoch": m["best_epoch"], "stop_reason": m["stop_reason"],
                         "git_commit": m["environment"]["git_commit"], "code_sha256": m["environment"]["code_sha256"],
                         "checkpoint_sha256": sha256(run_dir / "best.pt")})
    validation = {}
    for config in dict.fromkeys([*reference, *candidates]):
        used = seeds if config in tested else select_seeds
        validation[config] = {"seeds": used, **{h: [val_mae(runs_dir, config, s, h) for s in used] for h in HORIZONS}}
    return {
        "created": now(),
        "rule": f"Lowest validation MAE (mean over the 12 steps and over seeds {select_seeds}) among: {', '.join(candidates)}",
        "selected": selected, "selection_val_mae": score, "reference": reference, "seeds": seeds,
        "validation_mae": validation, "runs": runs,
        "ensembles": [{"name": f"{selected}_ensemble", "members": [f"{selected}_seed{s}" for s in seeds]}] if ensemble else [],
        "robustness": {"configs": tested, "hidden_shares": HIDDEN_SHARES},
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--reference", nargs="+", required=True, help="configurations tested whatever their validation score")
    p.add_argument("--candidates", nargs="+", required=True, help="configurations the selection rule chooses from")
    p.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    p.add_argument("--select-seeds", nargs="+", type=int, help="seeds used for the selection (default: --seeds)")
    p.add_argument("--ensemble", action="store_true")
    p.add_argument("--runs", type=Path, default=ROOT / "runs")
    p.add_argument("--results", type=Path, default=ROOT / "results")
    p.add_argument("--replace", action="store_true", help="replace an earlier frozen list (only before the test)")
    args = p.parse_args(argv)
    out = args.results / "frozen_runs.json"
    if (args.results / "test_log.jsonl").is_file() or (args.results / "test_metrics.json").is_file():
        sys.exit("The test set has already been scored: the frozen list can no longer change. For models that you trained "
                 "yourself, use --results other_folder (see results/README.md).")
    if out.is_file() and not args.replace:
        sys.exit(f"{out} exists. Use --replace to choose again; this is allowed only before the test.")

    frozen = freeze(args.runs, args.reference, args.candidates, args.seeds, args.select_seeds or args.seeds, args.ensemble)
    write_json(out, frozen)
    print(frozen["rule"])
    for config, mae in sorted(frozen["selection_val_mae"].items(), key=lambda kv: kv[1]):
        print(f"  {config:20s} {mae:.4f}" + ("   <- selected" if config == frozen["selected"] else ""))
    print(f"Frozen for the test: {', '.join(r['run'] for r in frozen['runs'])}")
    for r in frozen["runs"]:
        if r["stop_reason"] == "time_limit":
            print(f"WARNING: {r['run']} was cut by its time limit at best epoch {r['best_epoch']}")
    if len({r["code_sha256"] for r in frozen["runs"]}) > 1:
        print("WARNING: the frozen runs were trained with different versions of the code")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
