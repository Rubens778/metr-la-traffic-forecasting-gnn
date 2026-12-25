"""Train one configuration with one seed. Uses training and validation data only; `evaluate.py` scores the test set.

    python train.py --config stt_both --seed 1                 # full run (GPU)
    python train.py --config stt_both --seed 1 --smoke 200     # timing gate: 200 batches, prints a time forecast

Writes runs/<config>_seed<k>/: config.json, log.csv, last.pt (to resume), best.pt (lowest validation MAE) and, only
when the run has finished, metrics.json. The same command resumes an interrupted run and skips a finished one.
Loss: masked MAE in mph, as in DCRNN and Graph WaveNet. A NaN or infinite value stops the run with an error.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
import subprocess
import time
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.metrics import horizon_table, masked_mae_torch, masked_metrics
from src.models import Batches, Forecaster, load_batches, random_hiding

ROOT = Path(__file__).resolve().parent
EVAL_BATCH = 64          # some CUDA attention kernels are limited to 65,535 for batch * sensors * heads
CHECK_EVERY = 50         # steps between checks for NaN (each check waits for the GPU)


# ---------------------------------------------------------------- configuration and provenance
def load_config(name):
    """Read configs/<name>.toml; `extends` names a base file whose sections are updated."""
    cfg = tomllib.loads((ROOT / "configs" / f"{name}.toml").read_text(encoding="utf-8"))
    base = load_config(cfg.pop("extends")) if "extends" in cfg else {}
    merged = {s: {**base.get(s, {}), **cfg.get(s, {})} for s in ("model", "train", "hiding")}
    return {"name": name, **merged}


def environment(device):
    """Commit, code hash, library versions and hardware. GIT_COMMIT covers machines without the .git folder."""
    def git(*args):
        try:
            return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return ""

    code = [ROOT / "train.py", *sorted((ROOT / "src").rglob("*.py")), *sorted((ROOT / "configs").glob("*.toml"))]
    sha = hashlib.sha256()
    for path in code:
        sha.update(path.relative_to(ROOT).as_posix().encode() + path.read_bytes().replace(b"\r\n", b"\n"))
    return {"git_commit": os.environ.get("GIT_COMMIT") or git("rev-parse", "HEAD") or "unknown",
            "git_dirty": bool(git("status", "--porcelain", "--", "train.py", "src", "configs")),
            "code_sha256": sha.hexdigest(), "python": platform.python_version(), "torch": torch.__version__,
            "numpy": np.__version__, "pandas": pd.__version__, "cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"}


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def save_checkpoint(path, obj):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)          # never leaves a half-written checkpoint


# ---------------------------------------------------------------- prediction (also used by evaluate.py)
def autocast(device, enabled):
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=enabled and device.type == "cuda")


def first(anchors, limit):
    return anchors[:limit] if limit else anchors


@torch.no_grad()
def predict(model, data, split, hidden=None, limit=0):
    """Forecasts in mph, numpy (samples, sensors, 12), in the order of data.anchors[split].

    `hidden`: optional boolean array (samples, sensors); True hides that sensor's whole input window. It works for
    every model (they see 0 mph, as for a real gap) and is meant for the robustness check.
    """
    if split not in data.anchors:
        raise ValueError(f"{split!r} is not loaded; the test set needs load_batches(include_test=True)")
    model.eval()
    anchors = torch.from_numpy(first(data.anchors[split], limit)).to(data.device)
    preds = []
    for i in range(0, len(anchors), EVAL_BATCH):
        hide = None
        if hidden is not None:
            hide = torch.from_numpy(np.asarray(hidden[i:i + EVAL_BATCH], dtype=bool)).to(data.device)[:, None, :]
        inputs, _ = data.get(split, anchors[i:i + EVAL_BATCH], hide)
        with autocast(data.device, model.amp):
            preds.append(model(inputs).cpu())
    out = torch.cat(preds).numpy()
    if not np.isfinite(out).all():
        raise FloatingPointError(f"non-finite predictions on {split}")
    return out


def targets(data, split, limit=0):
    """True speeds in mph (0 = missing), numpy (samples, sensors, 12), aligned with `predict`."""
    a = first(data.anchors[split], limit)
    return data.d.speed[a[:, None] + np.arange(1, 13)].transpose(0, 2, 1)


@torch.no_grad()
def mean_gate(model, data, split, limit=0):
    """Average weight of the calendar profile at each of the 12 horizons (idea 1), or None."""
    if not model.profile_residual:
        return None
    model.eval()
    anchors, parts = torch.from_numpy(first(data.anchors[split], limit)).to(data.device), []
    for a in anchors.split(EVAL_BATCH):
        with autocast(data.device, model.amp):
            parts.append(model(data.get(split, a)[0], return_gate=True)[1].sum((0, 1)))
    return (torch.stack(parts).sum(0) / (len(anchors) * data.speed.shape[1])).tolist()


def build_model(cfg, data):
    model = Forecaster(cfg["model"], data.speed.shape[1], data.d.adj, data.scaler).to(data.device)
    model.amp = cfg["train"]["amp"]
    return model


def load_run(run_dir, device="cpu", data=None):
    """The best-validation model of a finished run. Pass `data` (from load_batches) to avoid reading it again."""
    run_dir = Path(run_dir)
    if not (run_dir / "metrics.json").is_file():
        raise FileNotFoundError(f"{run_dir} has no metrics.json: the run did not finish")
    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    model = build_model(cfg, data or load_batches(device)).to(device)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device, weights_only=True))
    return model.eval()


# ---------------------------------------------------------------- training
def learning_rate(cfg, step, total):
    """Constant, or a linear warm-up over 1% of the steps followed by a cosine down to lr / 100."""
    if cfg["schedule"] == "constant":
        return cfg["lr"]
    if cfg["schedule"] != "cosine":
        raise ValueError(f"unknown schedule {cfg['schedule']!r}")
    warm = max(1, total // 100)
    if step < warm:
        return cfg["lr"] * (step + 1) / warm
    cos = 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
    return cfg["lr"] * (0.01 + 0.99 * cos)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)        # also seeds every GPU
    # Data order and initial weights are fixed by the seed. GPU kernels are not forced to be deterministic (slower),
    # so two GPU runs with one seed can differ slightly; results are reported over several seeds.
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")


def without_time_limit(cfg):
    return {**cfg, "train": {k: v for k, v in cfg["train"].items() if k != "max_minutes"}}


def train_step(model, opt, data, anchors, cfg, lr, hide_rng):
    """One optimiser step. Returns the loss and whether predictions and gradients were finite, both on the device."""
    for group in opt.param_groups:
        group["lr"] = lr
    hidden = random_hiding(len(anchors), data.speed.shape[1], cfg["hiding"], hide_rng) if model.missing_aware else None
    inputs, y = data.get("train", anchors, hidden)
    opt.zero_grad(set_to_none=True)
    with autocast(data.device, model.amp):
        pred = model(inputs)
    loss = masked_mae_torch(pred, y)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["train"]["clip"])
    opt.step()
    return loss.detach(), torch.isfinite(norm) & torch.isfinite(pred).all()     # the caller stops on False


def start_run(cfg, seed, data):
    """Seeded model and optimiser."""
    set_seed(seed)
    model = build_model(cfg, data)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["train"]["lr"], weight_decay=cfg["train"]["weight_decay"],
                           fused=data.device.type == "cuda")
    return model, opt


def epoch_order(data, seed, epoch):
    """Shuffled training anchors and the generator for random hiding. Both depend on (seed, epoch) only."""
    key = 1000 * seed + epoch
    order = torch.randperm(len(data.anchors["train"]), generator=torch.Generator().manual_seed(key))
    return torch.from_numpy(data.anchors["train"])[order].to(data.device), torch.Generator(data.device).manual_seed(key)


def train(cfg, seed, data, run_dir, max_batches=0, stop_after=0, log=print):
    """Train or resume a run. For checks only: `max_batches` limits training and validation batches per epoch,
    `stop_after` interrupts after that epoch."""
    run_dir, tc, dev = Path(run_dir), cfg["train"], data.device
    if (run_dir / "metrics.json").is_file():
        log(f"{run_dir.name}: already finished, skipped")
        return json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    run_dir.mkdir(parents=True, exist_ok=True)
    model, opt = start_run(cfg, seed, data)
    bs = tc["batch_size"]
    per_epoch = math.ceil(len(data.anchors["train"]) / bs)
    per_epoch = min(per_epoch, max_batches) if max_batches else per_epoch
    total = per_epoch * tc["epochs"]
    val_limit = max_batches * EVAL_BATCH
    truth = targets(data, "val", val_limit)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    history, best, elapsed = [], {"mae": float("inf"), "epoch": 0}, 0.0
    full_cfg = {**cfg, "seed": seed, "max_batches": max_batches, "parameters": sum(p.numel() for p in model.parameters())}
    if (run_dir / "last.pt").is_file():
        ck = torch.load(run_dir / "last.pt", map_location=dev, weights_only=True)
        if without_time_limit(ck["config"]) != without_time_limit(full_cfg):
            raise ValueError(f"{run_dir} was started with another configuration; delete it or use another folder")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        torch.set_rng_state(ck["rng"].cpu())
        if dev.type == "cuda" and ck["cuda_rng"] is not None:
            torch.cuda.set_rng_state(ck["cuda_rng"].cpu(), dev)
        history, best, elapsed = ck["history"], ck["best"], ck["elapsed"]
        log(f"{run_dir.name}: resumed after epoch {len(history)}")
    write_json(run_dir / "config.json", full_cfg)
    env = environment(dev)
    log(f"{run_dir.name}: {full_cfg['parameters']:,} parameters, {per_epoch} steps per epoch, {env['device']}")

    stop = "completed"
    for epoch in range(len(history) + 1, tc["epochs"] + 1):
        if epoch - 1 - best["epoch"] >= tc["patience"]:
            stop = "early_stop"
            break
        if history and elapsed + history[-1]["seconds"] > tc["max_minutes"] * 60:
            stop = "time_limit"
            break
        start = time.perf_counter()
        order, hide_rng = epoch_order(data, seed, epoch)
        model.train()
        loss_sum, finite = torch.zeros((), device=dev), torch.ones((), dtype=torch.bool, device=dev)
        for i in range(per_epoch):
            lr = learning_rate(tc, (epoch - 1) * per_epoch + i, total)
            loss, ok = train_step(model, opt, data, order[i * bs:(i + 1) * bs], cfg, lr, hide_rng)
            loss_sum += loss
            finite &= ok
            if ((i + 1) % CHECK_EVERY == 0 or i + 1 == per_epoch) and not finite:
                raise FloatingPointError(f"{run_dir.name}: NaN or infinite value in epoch {epoch}, by step {i + 1}")
        train_mae = loss_sum.item() / per_epoch
        train_seconds = time.perf_counter() - start
        val_mae = masked_metrics(predict(model, data, "val", limit=val_limit), truth)["MAE"]
        seconds = time.perf_counter() - start
        elapsed += seconds
        history.append({"epoch": epoch, "lr": lr, "train_mae": train_mae, "val_mae": val_mae,
                        "train_seconds": round(train_seconds, 2), "seconds": round(seconds, 2)})
        log(f"{run_dir.name} epoch {epoch:3d} | train {train_mae:.4f} | val {val_mae:.4f} | {seconds:.1f} s")
        if val_mae < best["mae"]:
            best = {"mae": val_mae, "epoch": epoch}
            save_checkpoint(run_dir / "best.pt", model.state_dict())
        save_checkpoint(run_dir / "last.pt", {
            "config": full_cfg, "model": model.state_dict(), "optimizer": opt.state_dict(), "rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state(dev) if dev.type == "cuda" else None,
            "history": history, "best": best, "elapsed": elapsed})
        with open(run_dir / "log.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, history[0])
            writer.writeheader()
            writer.writerows(history)
        if stop_after and epoch >= stop_after:
            return None

    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=dev, weights_only=True))
    result = {"config": cfg["name"], "seed": seed, "stop_reason": stop, "epochs_run": len(history), "best_epoch": best["epoch"],
              "val": horizon_table(predict(model, data, "val", limit=val_limit), truth), "val_mean_gate": mean_gate(model, data, "val", val_limit),
              "seconds_per_epoch": float(np.median([h["seconds"] for h in history])), "minutes": elapsed / 60,
              "peak_gpu_gb": torch.cuda.max_memory_allocated(dev) / 1e9 if dev.type == "cuda" else None,
              "parameters": full_cfg["parameters"], "max_batches": max_batches, "environment": env}
    write_json(run_dir / "metrics.json", result)
    log(f"{run_dir.name}: {stop}, best epoch {best['epoch']}, validation MAE {best['mae']:.4f}")
    return result


def smoke(cfg, seed, data, steps):
    """Timing gate: a few training and validation batches, then a time forecast. Saves nothing."""
    dev, tc, bs = data.device, cfg["train"], cfg["train"]["batch_size"]
    model, opt = start_run(cfg, seed, data)
    order, hide_rng = epoch_order(data, seed, 1)

    def clock():
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        return time.perf_counter()

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    warm, losses = min(20, steps // 2), []
    for i in range(steps):
        if i == warm:
            start = clock()
        lr = learning_rate(tc, i, steps * tc["epochs"])
        loss, ok = train_step(model, opt, data, order[i * bs:(i + 1) * bs], cfg, lr, hide_rng)
        if not ok:
            raise FloatingPointError(f"{cfg['name']}: NaN or infinite value at step {i + 1}")
        losses.append(loss.item())
    step_s = (clock() - start) / (steps - warm)
    n_val = min(EVAL_BATCH * max(1, steps // 10), len(data.anchors["val"]))
    start = clock()
    predict(model, data, "val", limit=n_val)
    val_s = (clock() - start) * len(data.anchors["val"]) / n_val
    epoch_s = step_s * math.ceil(len(order) / bs) + val_s
    memory = f"{torch.cuda.max_memory_allocated(dev) / 1e9:.1f} GB peak GPU memory" if dev.type == "cuda" else "CPU"
    print(f"{cfg['name']}: {sum(p.numel() for p in model.parameters()):,} parameters | {step_s:.3f} s/step | validation "
          f"{val_s:.0f} s | {epoch_s:.0f} s/epoch | {epoch_s * tc['epochs'] / 3600:.2f} h for {tc['epochs']} epochs | {memory} "
          f"| training MAE {np.mean(losses[:5]):.2f} -> {np.mean(losses[-5:]):.2f} mph", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, nargs="+", help="names of files in configs/, without .toml")
    p.add_argument("--seed", type=int, default=[1], nargs="+")
    p.add_argument("--device", default="cuda", help="without a GPU this fails; pass cpu for local checks")
    p.add_argument("--runs", default=str(ROOT / "runs"), help="output folder")
    p.add_argument("--max-minutes", type=float, help="override the time limit of the config")
    p.add_argument("--max-batches", type=int, default=0, help="limit training and validation batches (local checks only)")
    p.add_argument("--epochs", type=int, help="override the number of epochs (local checks only)")
    p.add_argument("--smoke", type=int, default=0, help="time this many batches and exit")
    args = p.parse_args()
    data = load_batches(torch.device(args.device))
    failed = []
    for seed in args.seed:                       # all configurations of one seed first
        for name in args.config:
            cfg = load_config(name)
            if args.epochs:
                cfg["train"]["epochs"] = args.epochs
            if args.max_minutes:
                cfg["train"]["max_minutes"] = args.max_minutes
            try:
                if args.smoke:
                    smoke(cfg, seed, data, args.smoke)
                else:
                    train(cfg, seed, data, Path(args.runs) / f"{name}_seed{seed}", args.max_batches,
                          log=lambda m: print(m, flush=True))
            except (FloatingPointError, torch.cuda.OutOfMemoryError) as e:     # the other runs are still useful
                failed.append(f"{name}_seed{seed}: {e}")
                print("FAILED", failed[-1], flush=True)
    if failed:
        raise SystemExit("Failed runs:\n" + "\n".join(failed))


if __name__ == "__main__":
    main()
