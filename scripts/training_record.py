"""Copy the small files of every finished run into results/training/, because runs/ is too large for git.

    python scripts/training_record.py

Writes to results/training/:
- runs.json: one entry per run with configuration, seed, validation scores, best epoch, epochs run, stop reason,
  parameters, minutes, commit, SHA-256 of the training code and of the checkpoint.
- <run>/config.json, metrics.json, log.csv (the learning curve), unchanged apart from line endings.
- evaluate.log: the output of the one test evaluation, with the folder of the GPU machine removed.
Every run folder with a metrics.json is taken, so no finished run can be left out by hand. Reads no test data.
"""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from freeze import HORIZONS, ROOT, problems_of, read_json, sha256, write_json  # noqa: E402

FILES = ["config.json", "metrics.json", "log.csv"]
PRIVATE = re.compile(r"/root/|/home/|[A-Za-z]:[\\/]|[\\/]Users[\\/]|\S@\S|\b\d{1,3}(\.\d{1,3}){3}\b")     # paths, logins, addresses


def copy_text(source, target, remove=None):
    text = source.read_text(encoding="utf-8")
    if remove:
        text = re.sub(remove, "", text)
    if PRIVATE.search(text):
        sys.exit(f"{source} holds something that looks private: {PRIVATE.search(text)[0]!r}")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8", newline="\n")


def entry(run_dir):
    m = read_json(run_dir / "metrics.json")
    found = problems_of(run_dir, m["config"], m["seed"])
    if found:
        sys.exit("\n".join(found))
    env = m["environment"]
    return {"run": run_dir.name, "config": m["config"], "seed": m["seed"],
            "val_mae": {h: m["val"][h]["MAE"] for h in HORIZONS}, "best_epoch": m["best_epoch"],
            "epochs_run": m["epochs_run"], "stop_reason": m["stop_reason"], "parameters": m["parameters"],
            "minutes": round(m["minutes"], 1), "device": env["device"], "git_commit": env["git_commit"],
            "git_dirty": env["git_dirty"], "code_sha256": env["code_sha256"],
            "checkpoint_sha256": sha256(run_dir / "best.pt")}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", type=Path, default=ROOT / "runs")
    p.add_argument("--results", type=Path, default=ROOT / "results")
    p.add_argument("--evaluate-log", type=Path, default=ROOT / "logs" / "evaluate.log")
    args = p.parse_args(argv)
    out = args.results / "training"
    folders = sorted(f.parent for f in args.runs.glob("*/metrics.json"))
    if not folders:
        sys.exit(f"No finished run in {args.runs}")
    runs = sorted((entry(f) for f in folders), key=lambda r: (r["config"], r["seed"]))
    for folder in folders:
        for name in FILES:
            copy_text(folder / name, out / folder.name / name)
    if args.evaluate_log.is_file():
        copy_text(args.evaluate_log, out / "evaluate.log", remove=r"/root/[^/\s]+/")
    write_json(out / "runs.json", {
        "note": "All finished runs. val_mae in mph at 15, 30, 60 minutes and the mean of the 12 steps, at the best epoch. "
                "code_sha256 covers train.py, src/ and configs/ at git_commit (see environment() in train.py).",
        "runs": runs})
    print(f"{len(runs)} runs written to {out}")


if __name__ == "__main__":
    main()
