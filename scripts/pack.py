"""Pack what the GPU machine needs into one archive: code, configurations, data, tests and results files.

    python scripts/pack.py                     # writes pod.tar.gz
    python scripts/pack.py --frozen-runs       # also the checkpoints listed in results/frozen_runs.json, for evaluate.py

On the machine: tar xzf pod.tar.gz && cd metr-la && pip install -r requirements-dev.txt
The commit is stored in the file GIT_COMMIT, because the .git folder is left out. Uncommitted changes are an error, so
that every run can be traced to a commit; --allow-dirty packs them and marks the commit as "-dirty".
"""
import argparse
import io
import json
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NEEDED = ["train.py", "freeze.py", "evaluate.py", "aggregate.py", "baselines.py", "requirements.txt", "requirements-dev.txt",
          "pyproject.toml", "EXPERIMENT_PLAN.md", "src", "configs", "data", "scripts", "tests", "results"]


def git(*args):
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, encoding="utf-8", check=True).stdout


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=ROOT / "pod.tar.gz")
    p.add_argument("--allow-dirty", action="store_true")
    p.add_argument("--frozen-runs", action="store_true")
    args = p.parse_args(argv)
    commit = git("rev-parse", "HEAD").strip()
    changes = git("status", "--porcelain", "--", *NEEDED)
    if changes:
        if not args.allow_dirty:
            sys.exit(f"Commit these changes first, or use --allow-dirty:\n{changes}")
        commit += "-dirty"
    listed = git("ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", *NEEDED).split("\0")
    files = sorted({f for f in listed if f and (ROOT / f).is_file()})
    if args.frozen_runs:
        frozen = json.loads((ROOT / "results" / "frozen_runs.json").read_text(encoding="utf-8"))
        files += [f"runs/{r['run']}/{name}" for r in frozen["runs"] for name in ("config.json", "metrics.json", "best.pt")]
    with tarfile.open(args.out, "w:gz", compresslevel=6) as tar:
        for f in files:
            tar.add(ROOT / f, f"metr-la/{f}")
        note = (commit + "\n").encode()
        info = tarfile.TarInfo("metr-la/GIT_COMMIT")
        info.size = len(note)
        tar.addfile(info, io.BytesIO(note))
    print(f"{args.out}: {len(files) + 1} files, {args.out.stat().st_size / 1e6:.0f} MB, commit {commit}")


if __name__ == "__main__":
    main()
