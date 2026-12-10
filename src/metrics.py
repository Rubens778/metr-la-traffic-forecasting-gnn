"""Masked metrics used by DCRNN / Graph WaveNet: entries whose ground truth is 0 (missing) are ignored."""
import numpy as np
import torch


def masked_mae_torch(pred: torch.Tensor, true: torch.Tensor) -> torch.Tensor:
    mask = (true != 0).float()
    mask = mask / mask.mean().clamp_min(1e-8)
    loss = torch.abs(pred - true) * mask
    return torch.nan_to_num(loss).mean()


def masked_metrics(pred: np.ndarray, true: np.ndarray) -> dict:
    """pred/true in mph, any shape. Returns MAE, RMSE (mph) and MAPE (%) over non-missing entries."""
    pred = pred.astype(np.float64)
    true = true.astype(np.float64)
    m = true != 0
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
