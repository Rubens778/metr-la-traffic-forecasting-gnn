"""Draw the two figures of the README from committed files only (no model, no forecasts needed).

    pip install -r requirements-figures.txt
    python scripts/figures.py

- figures/mae_by_horizon.png: test MAE at 15, 30 and 60 minutes, our runs and published numbers.
  From results/test_metrics.json, frozen_runs.json and published.json.
- figures/forecast_day.png: observed speed and the forecasts made 60 minutes earlier, for one sensor and one day.
  From results/forecast_day.csv. scripts/error_groups.py chose the sensor and the day by a fixed rule.

Blue and orange stay apart for colour-blind readers; every series also differs in shape or line width and is named.
"""
import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from freeze import ROOT, read_json  # noqa: E402

BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#d55e00", "#191919", "#666666", "#e4e4e4"
PANELS = [("h3", "15 minutes ahead"), ("h6", "30 minutes ahead"), ("h12", "60 minutes ahead")]
NAMES = {"gwn": "Graph WaveNet", "stt": "Transformer", "stt_missing": "Transformer, missing-aware",
         "stt_profile": "Transformer, profile", "stt_both": "Transformer, both ideas"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": INK, "axes.edgecolor": GRID, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1,
                     "axes.axisbelow": True, "figure.dpi": 100, "savefig.dpi": 200, "savefig.facecolor": "white"})


def titled(fig, title, *lines):
    """Title and caption lines at the top left; returns the height that is left for the axes."""
    height = fig.get_figheight()
    fig.text(0.015, 1 - 0.12 / height, title, fontsize=14, fontweight="bold", va="top")
    for i, line in enumerate(lines):
        fig.text(0.015, 1 - (0.42 + 0.22 * i) / height, line, fontsize=10.5, color=MUTED, va="top")
    return 1 - (0.5 + 0.22 * len(lines)) / height


def mae_by_horizon(results, out):
    frozen, test = read_json(results / "frozen_runs.json"), read_json(results / "test_metrics.json")
    source = results / "published.json"
    published = read_json(source if source.is_file() else ROOT / "results" / "published.json")["models"]
    configs = list(dict.fromkeys([*frozen["reference"], frozen["selected"]]))
    rows = [(f"{m['name']} ({m['authors'].split()[-1]})", {h: [float(m[h][0])] for h, _ in PANELS}, False) for m in published]
    rows += [(NAMES.get(c, c), {h: [test["runs"][f"{c}_seed{s}"]["test"][h]["MAE"] for s in frozen["seeds"]]
                                for h, _ in PANELS}, True) for c in configs]
    n_pub = len(published)
    y = [i + (0.7 if ours else 0) for i, (_, _, ours) in enumerate(rows)]            # a gap between the two blocks
    values = {h: [v for _, cells, _ in rows for v in cells[h]] for h, _ in PANELS}
    span = max(max(v) - min(v) for v in values.values()) + 0.2                      # same scale in every panel

    fig, axes = plt.subplots(1, 3, figsize=(9, 4.3), sharey=True)
    top = titled(fig, "Test error on METR-LA: this project and published models",
                 f"Mean absolute error in mph, lower is better. Ours: mean of {len(frozen['seeds'])} seeds, line = lowest to highest seed.",
                 "Published numbers are copied from the papers. Differences below about 0.05 mph between papers mean little.")
    for ax, (h, title) in zip(axes, PANELS):
        middle = (max(values[h]) + min(values[h])) / 2
        for pos, (_, cells, ours) in zip(y, rows):
            v = cells[h]
            if ours:
                ax.plot([min(v), max(v)], [pos, pos], color=BLUE, lw=2, solid_capstyle="round")
            ax.plot(np.mean(v), pos, "o" if ours else "D", ms=9 if ours else 7, color=BLUE if ours else "white",
                    mec=BLUE if ours else MUTED, mew=1.8)
            ax.annotate(f"{np.mean(v):.2f}", (max(v), pos), (9, 0), textcoords="offset points", va="center",
                        fontsize=10.5, fontweight="bold" if ours else "normal")
        ax.set_xlim(middle - span / 2 + 0.05, middle + span / 2 + 0.05)          # room for the numbers on the right
        ax.xaxis.set_major_locator(plt.MultipleLocator(0.1))
        ax.set_title(title, fontsize=11.5, loc="left")
        ax.set_xlabel("MAE (mph)", fontsize=10.5)
        ax.tick_params(length=0, labelsize=10)
        ax.grid(axis="y", visible=False)
        ax.spines["left"].set_visible(False)
    axes[0].set_ylim(-0.5, y[-1] + 0.8)
    axes[0].set_yticks(y, [r[0] for r in rows], fontsize=10.5)
    handles = [plt.Line2D([], [], marker="o", ms=9, color=BLUE, lw=2), plt.Line2D([], [], marker="D", ms=7, ls="", mfc="white",
                                                                               mec=MUTED, mew=1.8)]
    fig.tight_layout(rect=(0, 0.07, 1, top), w_pad=1.5)
    fig.legend(handles, ["This project", f"Published ({n_pub} papers)"], loc="lower left", ncols=2, frameon=False,
               bbox_to_anchor=(0.005, -0.005), fontsize=10.5)
    fig.savefig(out / "mae_by_horizon.png")
    plt.close(fig)


def forecast_day(results, out):
    with open(results / "forecast_day.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    frozen = read_json(results / "frozen_runs.json")
    selected, reference, seed = frozen["selected"], frozen["reference"][0], frozen["seeds"][0]
    times = [datetime.fromisoformat(r["time"]) for r in rows]
    observed = np.array([float(r["observed"]) if r["observed"] else np.nan for r in rows])

    def column(config):
        return np.array([float(r[f"{config}_seed{seed}_60min"]) for r in rows])

    fig, ax = plt.subplots(figsize=(9, 4.4))
    top = titled(fig, "One day of forecasts made 60 minutes ahead",
                 f"Sensor {rows[0]['sensor']}, {times[0]:%A} {times[0].day} {times[0]:%B %Y} (test period). Chosen by rule, not by eye: the sensor with the median",
                 f"test error of {selected} and, among its complete weekdays, the day with the median error. Both forecasts: seed {seed}.")
    ax.plot(times, observed, color=INK, lw=1.4, label="Observed speed")
    for config, colour, style in ((reference, ORANGE, (0, (4, 1.5))), (selected, BLUE, "-")):
        values = column(config)
        mae = np.nanmean(np.abs(values - observed))
        ax.plot(times, values, color=colour, lw=2, ls=style, label=f"{NAMES.get(config, config)} (MAE {mae:.1f} mph)")
    ax.set_ylim(0, 75)
    ax.set_xlim(times[0], times[-1])
    ax.set_ylabel("Speed (mph)")
    ax.set_xlabel("Time of day (the time that is forecast)")
    ax.xaxis.set_major_locator(mdates.HourLocator(byhour=range(0, 24, 3)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.tick_params(length=0, colors=MUTED, pad=7)
    fig.tight_layout(rect=(0, 0.07, 1, top))
    fig.legend(*ax.get_legend_handles_labels(), loc="lower left", ncols=3, frameon=False, bbox_to_anchor=(0.005, -0.005),
               fontsize=10.5)
    fig.savefig(out / "forecast_day.png")
    plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=ROOT / "results")
    p.add_argument("--out", type=Path, default=ROOT / "figures")
    args = p.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    mae_by_horizon(args.results, args.out)
    forecast_day(args.results, args.out)
    print(f"Wrote {args.out / 'mae_by_horizon.png'} and {args.out / 'forecast_day.png'}")


if __name__ == "__main__":
    main()
