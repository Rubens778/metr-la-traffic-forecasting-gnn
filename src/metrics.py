"""Masked metrics used by DCRNN / Graph WaveNet: entries whose ground truth is 0 (missing) are ignored.

A NaN or infinite prediction is an error, also where the target is missing: it means the model has diverged.
The numpy metrics raise. The training loss becomes NaN or infinite, and train.py stops on it; raising here would make
the GPU wait at every step.

`masked_mae_torch` follows the masked MAE of liyaguang/DCRNN and nnzhan/Graph-WaveNet (MIT, see THIRD_PARTY_NOTICES.md).
"""
import numpy as np
import torch


def masked_mae_torch(pred: torch.Tensor, true: torch.Tensor) -> torch.Tensor:
    """Training loss: MAE in mph over the non-missing targets of the batch."""
    mask = (true != 0).float()
    mask = mask / mask.mean().clamp_min(1e-8)
    return (torch.abs(pred - true) * mask).mean()        # NaN * 0 is NaN, so masked entries are not hidden either


def check_forecast(pred: np.ndarray, true: np.ndarray) -> None:
    if pred.shape != true.shape:
        raise ValueError(f"Predictions {pred.shape} and targets {true.shape} differ in shape")
    bad = int(pred.size - np.isfinite(pred).sum())
    if bad:
        raise ValueError(f"{bad} of {pred.size} predictions are NaN or infinite")


def masked_metrics(pred: np.ndarray, true: np.ndarray) -> dict:
    """pred/true in mph, same shape. Returns MAE, RMSE (mph) and MAPE (%) over non-missing entries."""
    check_forecast(pred, true)
    pred = pred.astype(np.float64)
    true = true.astype(np.float64)
    m = true != 0
    if not m.any():
        raise ValueError("Every target is missing: there is nothing to score")
    err = pred[m] - true[m]
    return {
        "MAE": float(np.abs(err).mean()),
        "RMSE": float(np.sqrt((err ** 2).mean())),
        "MAPE": float((np.abs(err) / np.abs(true[m])).mean() * 100),
    }


def horizon_table(pred: np.ndarray, true: np.ndarray, horizons=(3, 6, 12)) -> dict:
    """pred/true: (S, N, 12). Metrics at the given 1-based horizons plus the average over all 12 steps."""
    out = {f"h{h}": masked_metrics(pred[..., h - 1], true[..., h - 1]) for h in horizons}
    out["avg_1_12"] = masked_metrics(pred, true)
    return out
