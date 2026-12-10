"""Train and evaluate Graph WaveNet on METR-LA with the standard protocol.

    python train.py --seed 1            # full run (100 epochs, GPU recommended)
    python train.py --seed 1 --epochs 1 --max_batches 5 --device cpu   # smoke test

Hyperparameters are the defaults of the authors' reference code (nnzhan/Graph-WaveNet, train.py):
batch 64, Adam lr 1e-3, weight decay 1e-4, dropout 0.3, grad clip 5, 100 epochs, masked MAE loss
on inverse-scaled predictions; the epoch with the lowest validation MAE is evaluated on test.
"""
import argparse
import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from src.data import HORIZON, SEQ_LEN, double_transition, load_metr_la
from src.metrics import horizon_table, masked_metrics, masked_mae_torch
from src.model import GraphWaveNet

ROOT = Path(__file__).resolve().parent


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Seeded, but cuDNN autotuning + TF32 are enabled for GPU speed; run-to-run variation is
    # captured by reporting mean +/- std over seeds.
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


class Windows:
    """Gathers (x, y) batches straight from the full series on the device."""

    def __init__(self, d, device):
        feats = np.stack([d.scaler.transform(d.speed),
                          np.repeat(d.time_in_day[:, None], d.speed.shape[1], 1)], 0)
        self.x = torch.from_numpy(feats.astype(np.float32)).to(device)   # (2, T, N)
        self.y = torch.from_numpy(d.speed).to(device)                     # (T, N)
        self.in_off = torch.arange(-SEQ_LEN + 1, 1, device=device)
        self.out_off = torch.arange(1, HORIZON + 1, device=device)

    def batch(self, anchors):
        x = self.x[:, anchors[:, None] + self.in_off, :]       # (2, B, 12, N)
        y = self.y[anchors[:, None] + self.out_off, :]         # (B, 12, N)
        return x.permute(1, 0, 3, 2).contiguous(), y.transpose(1, 2).contiguous()


@torch.no_grad()
def predict(model, win, anchors, scaler, bs):
    model.eval()
    preds, trues = [], []
    for i in range(0, len(anchors), bs):
        x, y = win.batch(anchors[i:i + bs])
        preds.append(scaler.inverse_transform(model(x)).cpu())
        trues.append(y.cpu())
    return torch.cat(preds).numpy(), torch.cat(trues).numpy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--variant", choices=["paper", "tuned"], default="paper",
                   help="paper: reference-code defaults. tuned: lr 2e-3 halved at epochs 1 and 50 "
                        "(BasicTS Graph WaveNet METR-LA config). Pick between them on VALIDATION MAE only.")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--clip", type=float, default=5.0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--max_batches", type=int, default=0, help="limit batches per epoch (smoke tests only)")
    p.add_argument("--out", default=str(ROOT / "results"))
    args = p.parse_args()

    set_seed(args.seed)
    dev = torch.device(args.device)
    d = load_metr_la()
    win = Windows(d, dev)
    supports = [torch.from_numpy(a).to(dev) for a in double_transition(d.adj)]
    model = GraphWaveNet(d.speed.shape[1], supports, dropout=args.dropout).to(dev)
    if args.variant == "tuned":
        args.lr = 2e-3
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = (torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[1, 50], gamma=0.5)
             if args.variant == "tuned" else None)

    t_train = torch.from_numpy(d.t_train).to(dev)
    t_val = torch.from_numpy(d.t_val).to(dev)
    t_test = torch.from_numpy(d.t_test).to(dev)
    gen = torch.Generator(device="cpu").manual_seed(args.seed)
    print(f"samples train/val/test = {len(t_train)}/{len(t_val)}/{len(t_test)}; "
          f"scaler mean={d.scaler.mean:.4f} std={d.scaler.std:.4f}; params={sum(p.numel() for p in model.parameters())}")

    best_val, best_state, best_epoch, log = float("inf"), None, -1, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        perm = t_train[torch.randperm(len(t_train), generator=gen).to(dev)]
        losses = []
        for bi, i in enumerate(range(0, len(perm), args.batch_size)):
            if args.max_batches and bi >= args.max_batches:
                break
            x, y = win.batch(perm[i:i + args.batch_size])
            opt.zero_grad()
            loss = masked_mae_torch(d.scaler.inverse_transform(model(x)), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            opt.step()
            losses.append(loss.item())
        if sched is not None:
            sched.step()
        train_time = time.time() - t0
        vp, vt = predict(model, win, t_val, d.scaler, args.batch_size)
        val_mae = masked_metrics(vp, vt)["MAE"]
        log.append({"epoch": epoch, "train_mae": float(np.mean(losses)), "val_mae": val_mae, "epoch_seconds": train_time})
        print(f"epoch {epoch:3d} | train MAE {np.mean(losses):.4f} | val MAE {val_mae:.4f} | {train_time:.1f}s", flush=True)
        if val_mae < best_val:
            best_val, best_epoch = val_mae, epoch
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    tp, tt = predict(model, win, t_test, d.scaler, args.batch_size)
    res = {"model": "Graph WaveNet", "variant": args.variant, "seed": args.seed, "best_epoch": best_epoch, "best_val_mae": best_val,
           "test": horizon_table(tp, tt), "args": vars(args), "log": log}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"gwn_{args.variant}_seed{args.seed}" + ("_smoke" if args.max_batches else "")
    (out / f"{tag}.json").write_text(json.dumps(res, indent=2))
    ckpt = ROOT / "checkpoints"
    ckpt.mkdir(exist_ok=True)
    torch.save(best_state, ckpt / f"{tag}.pt")
    for k, v in res["test"].items():
        print(f"{k:9s} MAE {v['MAE']:.3f}  RMSE {v['RMSE']:.3f}  MAPE {v['MAPE']:.2f}%")


if __name__ == "__main__":
    main()
