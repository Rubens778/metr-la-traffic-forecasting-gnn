"""Builds the results table: Graph WaveNet mean +/- std over seeds for each variant, the variant
selected on VALIDATION MAE, baselines on the same test set, and published numbers for reference.

    python aggregate.py
"""
import json
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parent / "results"
H = ["h3", "h6", "h12"]
PUBLISHED = {  # Wu et al. (IJCAI 2019), Table 2, METR-LA; HA from Li et al. (ICLR 2018), Table 1
    "Graph WaveNet (paper)": {"h3": (2.69, 5.15, 6.90), "h6": (3.07, 6.22, 8.37), "h12": (3.53, 7.37, 10.01)},
    "DCRNN (paper)": {"h3": (2.77, 5.38, 7.30), "h6": (3.15, 6.45, 8.80), "h12": (3.60, 7.60, 10.50)},
    "HA (DCRNN paper)": {"h3": (4.16, 7.80, 13.0), "h6": (4.16, 7.80, 13.0), "h12": (4.16, 7.80, 13.0)},
}


def fmt_runs(runs, h):
    cells = []
    for m in ("MAE", "RMSE", "MAPE"):
        v = np.array([r["test"][h][m] for r in runs])
        cells.append(f"{v.mean():.2f} ± {v.std(ddof=1):.2f}" if len(v) > 1 else f"{v[0]:.2f}")
    return " / ".join(cells)


def main():
    runs = [json.loads(p.read_text()) for p in sorted(R.glob("gwn_*_seed*.json")) if "smoke" not in p.name]
    by_var = {}
    for r in runs:
        by_var.setdefault(r["variant"], []).append(r)
    head = "| Model | 15 min (H3) MAE / RMSE / MAPE% | 30 min (H6) | 60 min (H12) |\n|---|---|---|---|"
    lines = [head]
    for v, rs in sorted(by_var.items()):
        val = np.mean([r["best_val_mae"] for r in rs])
        lines.append(f"| Graph WaveNet, ours ({v}; {len(rs)} seeds; val MAE {val:.3f}) | " + " | ".join(fmt_runs(rs, h) for h in H) + " |")
    if (R / "baselines.json").exists():
        for name, t in json.loads((R / "baselines.json").read_text()).items():
            lines.append(f"| {name} | " + " | ".join(f"{t[h]['MAE']:.2f} / {t[h]['RMSE']:.2f} / {t[h]['MAPE']:.2f}" for h in H) + " |")
    for name, t in PUBLISHED.items():
        lines.append(f"| {name} | " + " | ".join(" / ".join(f"{x:.2f}" for x in t[h]) for h in H) + " |")
    print("\n".join(lines))
    if by_var:
        best = min(by_var, key=lambda v: np.mean([r["best_val_mae"] for r in by_var[v]]))
        print(f"\nVariant selected on validation MAE: {best}")
        for r in by_var[best]:
            print(f"  seed {r['seed']}: best epoch {r['best_epoch']}, mean epoch time {np.mean([l['epoch_seconds'] for l in r['log']]):.1f}s")


if __name__ == "__main__":
    main()
