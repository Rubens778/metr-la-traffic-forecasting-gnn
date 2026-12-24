"""Run training jobs on the GPU machine, several at a time. Failures are reported and give a non-zero exit code.

    nohup python scripts/run_jobs.py gwn_seed1 gwn_seed2 stt_seed1 --parallel 2 --max-minutes 240 > jobs.log 2>&1 &

A job is the name of its run folder: <config>_seed<k>. The output of each job goes to logs/<job>.log and the state of
all jobs to logs/status.json. Give the same command again after any interruption: finished runs are skipped and
unfinished ones continue from their last epoch. A lock prevents two launchers, or a launcher and a training left over
from a killed one, from writing to the same runs.

--max-minutes is the total for this machine, including earlier launches (saved in logs/status.json). When it is
reached, running jobs are stopped; they can be resumed later with a larger limit.
Exit code: 0 = every job finished, 1 = at least one failed, 3 = time limit reached.
"""
import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def take_lock(path):
    """An open file locked by the system. The lock ends with the last process holding the file, even after a kill."""
    f = open(path, "a")
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        sys.exit("Another launcher, or a training it started, is still running here.")
    return f


def start(job, args, lock):
    config, seed = re.fullmatch(r"(.+)_seed(\d+)", job).groups()
    log = open(args.logs / f"{job}.log", "a", encoding="utf-8")
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONUTF8": "1"}
    if (ROOT / "GIT_COMMIT").is_file():                            # written by scripts/pack.py
        env.setdefault("GIT_COMMIT", (ROOT / "GIT_COMMIT").read_text(encoding="utf-8").strip())
    keep_lock = {} if os.name == "nt" else {"pass_fds": [lock.fileno()]}      # a leftover training keeps the lock
    return subprocess.Popen([sys.executable, str(args.script), "--config", config, "--seed", seed, "--runs", str(args.runs)],
                            stdout=log, stderr=subprocess.STDOUT, env=env, cwd=ROOT, **keep_lock)


def stop(processes):
    for p in processes:
        p.terminate()
    for p in processes:
        try:
            p.wait(20)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("jobs", nargs="+", help="for example gwn_seed1 stt_both_seed2")
    p.add_argument("--parallel", type=int, default=1, help="jobs running at the same time on the GPU")
    p.add_argument("--max-minutes", type=float, required=True, help="total time limit, including earlier launches")
    p.add_argument("--runs", type=Path, default=ROOT / "runs")
    p.add_argument("--logs", type=Path, default=ROOT / "logs")
    p.add_argument("--script", type=Path, default=ROOT / "train.py", help=argparse.SUPPRESS)      # for the tests
    p.add_argument("--poll", type=float, default=2.0, help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    args.runs, args.logs = args.runs.resolve(), args.logs.resolve()
    jobs = list(dict.fromkeys(args.jobs))
    for job in jobs:
        match = re.fullmatch(r"(.+)_seed(\d+)", job)
        if not match or not (ROOT / "configs" / f"{match[1]}.toml").is_file():
            sys.exit(f"{job}: expected <config>_seed<k> with an existing configs/<config>.toml")

    args.logs.mkdir(parents=True, exist_ok=True)
    lock = take_lock(args.logs / "launcher.lock")
    status_file = args.logs / "status.json"
    used = json.loads(status_file.read_text(encoding="utf-8"))["minutes_used"] if status_file.is_file() else 0.0
    begin = time.monotonic()
    state = {job: "finished" if (args.runs / job / "metrics.json").is_file() else "waiting" for job in jobs}
    running, saved_at = {}, 0.0

    def minutes():
        return used + (time.monotonic() - begin) / 60

    def save():
        tmp = status_file.with_suffix(".tmp")
        tmp.write_text(json.dumps({"minutes_used": round(minutes(), 2), "jobs": state}, indent=2), encoding="utf-8")
        os.replace(tmp, status_file)

    def update(job, text):
        state[job] = text
        print(f"[{minutes():7.1f} min] {job}: {text}", flush=True)
        save()

    def interrupted(*_):
        raise SystemExit("Launcher stopped by a signal")

    signal.signal(signal.SIGTERM, interrupted)
    for job in jobs:
        update(job, state[job])
    try:
        while running or "waiting" in state.values():
            if minutes() >= args.max_minutes:
                break
            for job, process in list(running.items()):
                if process.poll() is not None:
                    del running[job]
                    done = (args.runs / job / "metrics.json").is_file()
                    if process.returncode == 0 and done:
                        update(job, "finished")
                    else:
                        update(job, f"FAILED (exit code {process.returncode}{'' if done else ', no metrics.json'}), "
                                    f"see {args.logs / job}.log")
            for job in jobs:
                if state[job] == "waiting" and len(running) < args.parallel:
                    running[job] = start(job, args, lock)
                    update(job, "running")
            if time.monotonic() - saved_at > 30:
                save()
                saved_at = time.monotonic()
            time.sleep(args.poll)
    finally:
        stop(running.values())
        for job in running:
            update(job, "stopped before the end, can be resumed")
        save()

    failed = [j for j in jobs if state[j].startswith("FAILED")]
    unfinished = [j for j in jobs if state[j] != "finished" and j not in failed]
    print(f"{len(jobs) - len(failed) - len(unfinished)} of {len(jobs)} jobs finished in {minutes():.1f} min")
    if unfinished:
        print(f"TIME LIMIT of {args.max_minutes:g} min reached, not finished: {', '.join(unfinished)}")
    if failed:
        print(f"FAILED: {', '.join(failed)}")
    return 1 if failed else 3 if unfinished else 0


if __name__ == "__main__":
    sys.exit(main())
