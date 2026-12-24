"""Build the results tables from saved files only (no model, no GPU, no predictions needed).

    python aggregate.py

Reads from results/: frozen_runs.json, test_metrics.json, test_daily_errors.csv, baselines.json, published.json.
Writes to results/: results_table.md, results_table.csv, comparisons.csv.
Stops with an error if a frozen run or an expected seed has no test result, or if the files do not belong together.

Comparisons are paired by seed. Their 95% intervals come from a block bootstrap over the days of the test set: whole
days are drawn with replacement, because errors within a day are correlated. The interval covers the choice of test
days, not the choice of training seed. "Clear" follows EXPERIMENT_PLAN.md: with at least 3 seeds, the mean difference is
larger than the seed spread, which is the larger of the two ranges (highest minus lowest seed).
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

from freeze import ROOT, read_json, sha256

HORIZONS = {"h3": "15 min", "h6": "30 min", "h12": "60 min", "avg_1_12": "Mean of 12 steps"}
METRICS = ["MAE", "RMSE", "MAPE"]
DRAWS = 10_000


def load(results):
    """All input files, after checking that every frozen run and every expected seed was scored."""
    names = ["frozen_runs.json", "test_metrics.json", "test_daily_errors.csv", "baselines.json", "published.json"]
    missing = [n for n in names if not (results / n).is_file()]
    if missing:
        sys.exit(f"Missing in {results}: {', '.join(missing)}")
    frozen, test, baselines, published = (read_json(results / n) for n in names if n.endswith(".json"))
    if test["frozen_sha256"] != sha256(results / "frozen_runs.json"):
        sys.exit("test_metrics.json was made from another frozen_runs.json")
    with open(results / "test_daily_errors.csv", encoding="utf-8", newline="") as f:
        daily = list(csv.DictReader(f))

    configs = list(dict.fromkeys([*frozen["reference"], frozen["selected"]]))
    expected = {f"{c}_seed{s}" for c in configs for s in frozen["seeds"]}
    problems = []
    for source, found in [("frozen_runs.json", {r["run"] for r in frozen["runs"]}), ("test_metrics.json", set(test["runs"])),
                          ("test_daily_errors.csv", {r["run"] for r in daily} - {e["name"] for e in frozen["ensembles"]})]:
        problems += [f"{run} is missing in {source}" for run in sorted(expected - found)]
        problems += [f"{run} in {source} was not expected" for run in sorted(found - expected)]
    problems += [f"{e['name']} is missing in test_metrics.json" for e in frozen["ensembles"] if e["name"] not in test["ensembles"]]
    if problems:
        sys.exit("Cannot build the tables:\n  " + "\n  ".join(problems))
    return frozen, test, daily, baselines, published, configs


def over_seeds(tables, horizon, metric):
    values = np.array([t[horizon][metric] for t in tables])
    return float(values.mean()), float(values.std(ddof=1)) if len(values) > 1 else None


def show(mean, std=None, digits=2):
    return f"{mean:.{digits}f}" + ("" if std is None else f" ± {std:.{digits}f}")


def markdown(header, rows):
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def bootstrap(daily, configs, seeds):
    """{(config, horizon, metric): DRAWS values of the seed mean}. Every configuration sees the same draws of days."""
    days = sorted({r["day"] for r in daily})
    rng = np.random.default_rng(0)
    weights = rng.multinomial(len(days), np.full(len(days), 1 / len(days)), size=DRAWS).astype(float)
    sums = {(r["run"], r["horizon"], r["day"]): [float(r[k]) for k in ("n", "abs_error", "squared_error", "percent_error")]
            for r in daily}
    out = {}
    for config in configs:
        for h in HORIZONS:
            draws = np.array([weights @ np.array([sums[f"{config}_seed{s}", h, d] for d in days]) for s in seeds])
            n = draws[..., 0]                                            # (seeds, DRAWS)
            out[config, h, "MAE"] = (draws[..., 1] / n).mean(0)
            out[config, h, "RMSE"] = np.sqrt(draws[..., 2] / n).mean(0)
            out[config, h, "MAPE"] = (draws[..., 3] / n).mean(0)
    return out, len(days)


def verdict(a, b):
    """The rule of EXPERIMENT_PLAN.md for the scores of two configurations, one value per seed."""
    if min(len(a), len(b)) < 3:
        return "fewer than 3 seeds"
    return "yes" if abs(np.mean(a) - np.mean(b)) > max(np.ptp(a), np.ptp(b)) else "no"


def compare(frozen, test, daily, configs):
    """Every tested configuration minus the first reference, and the selected one minus the other references."""
    draws, n_days = bootstrap(daily, configs, frozen["seeds"])
    first, chosen = frozen["reference"][0], frozen["selected"]
    pairs = [(c, first) for c in configs if c != first] + [(chosen, r) for r in frozen["reference"][1:] if r != chosen]
    rows = []
    for a, b in pairs:
        for h in HORIZONS:
            for m in METRICS:
                x, y = ([test["runs"][f"{c}_seed{s}"]["test"][h][m] for s in frozen["seeds"]] for c in (a, b))
                diff = np.subtract(x, y).tolist()
                low, high = np.percentile(draws[a, h, m] - draws[b, h, m], [2.5, 97.5])
                rows.append({"model": a, "minus": b, "horizon": h, "metric": m, "mean_difference": float(np.mean(diff)),
                             "std_over_seeds": float(np.std(diff, ddof=1)) if len(diff) > 1 else None,
                             "ci95_low": float(low), "ci95_high": float(high), "clear": verdict(x, y),
                             **{f"seed{s}": x for s, x in zip(frozen["seeds"], diff)}})
    return rows, n_days


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=ROOT / "results")
    results = p.parse_args(argv).results
    frozen, test, daily, baselines, published, configs = load(results)
    seeds, three = frozen["seeds"], ["h3", "h6", "h12"]
    by_config = {c: [test["runs"][f"{c}_seed{s}"] for s in seeds] for c in configs}

    # ---- main table, and the same numbers as a long CSV
    flat, main_rows = [], []

    def add(name, kind, cells, n_seeds, source):
        """cells: {horizon: [(mean, std) for MAE, RMSE, MAPE]}"""
        for h, triple in cells.items():
            for m, (mean, std) in zip(METRICS, triple):
                flat.append({"model": name, "kind": kind, "horizon": h, "metric": m, "mean": mean, "std": std,
                             "seeds": n_seeds, "source": source})

    def tested_rows(key, kind):
        rows = []
        for c, runs in by_config.items():
            cells = {h: [over_seeds([r[key] for r in runs], h, m) for m in METRICS] for h in HORIZONS}
            add(c, kind, cells, len(seeds), "test_metrics.json")
            rows.append([f"**{c}** (selected)" if c == frozen["selected"] else c,
                         *(" / ".join(show(*x) for x in cells[h]) for h in HORIZONS)])
        for name, e in test["ensembles"].items():
            cells = {h: [(e[key][h][m], None) for m in METRICS] for h in HORIZONS}
            add(name, f"{kind}_ensemble", cells, len(e["members"]), "test_metrics.json")
            rows.append([f"{name} ({len(e['members'])} seeds averaged)", *(" / ".join(show(*x) for x in cells[h]) for h in HORIZONS)])
        return rows

    for name, t in baselines.items():
        cells = {h: [(t[h][m], None) for m in METRICS] for h in HORIZONS}
        add(name, "baseline", cells, None, "baselines.json")
        main_rows.append([name, *(" / ".join(show(*x) for x in cells[h]) for h in HORIZONS)])
    main_rows += tested_rows("test", "ours")
    for e in published["models"]:
        add(e["name"], "published", {h: [(float(x), None) for x in e[h]] for h in three}, None, f"{e['table']}, {e['url']}")
        main_rows.append([f"*{e['name']} ({e['authors']}, [{e['table']}]({e['url']}))*", *(" / ".join(e[h]) for h in three), "-"])
    purged_rows = tested_rows("test_purged", "ours_purged")

    # ---- robustness
    robust_rows = []
    for c in frozen["robustness"]["configs"]:
        cells = [show(*over_seeds([r["test"] for r in by_config[c]], "avg_1_12", "MAE"))]
        for share in frozen["robustness"]["hidden_shares"]:
            entries = [r for r in test["robustness"] if r["config"] == c and r["hidden_share"] == share]
            if sorted(r["seed"] for r in entries) != sorted(seeds):
                sys.exit(f"The robustness test of {c} with {share:.0%} hidden sensors does not cover seeds {seeds}")
            for part in ("all_sensors", "hidden_sensors"):
                add(c, f"robustness_{share:g}_{part}", {h: [over_seeds([r[part] for r in entries], h, m) for m in METRICS]
                                                        for h in HORIZONS}, len(seeds), "test_metrics.json")
            cells.append(" / ".join(show(*over_seeds([r[part] for r in entries], "avg_1_12", "MAE"))
                                    for part in ("all_sensors", "hidden_sensors")))
        robust_rows.append([c, *cells])

    # ---- validation scores used for the selection
    val, base = frozen["validation_mae"], frozen["reference"][-1]
    val_rows = []
    for c, v in val.items():
        shared = [s for s in v["seeds"] if s in val[base]["seeds"]]
        x, y = ([val[k]["avg_1_12"][val[k]["seeds"].index(s)] for s in shared] for k in (c, base))
        val_rows.append([f"**{c}** (selected)" if c == frozen["selected"] else c, str(len(v["seeds"])),
                         *(show(float(np.mean(v[h])), float(np.std(v[h], ddof=1)) if len(v[h]) > 1 else None, 3) for h in HORIZONS),
                         *(["-", "-"] if c == base else [f"{np.mean(x) - np.mean(y):+.3f}", verdict(x, y)])])

    comparisons, n_days = compare(frozen, test, daily, configs)
    comparison_rows = [[r["model"], r["minus"], HORIZONS[r["horizon"]], ", ".join(f"{r[f'seed{s}']:+.3f}" for s in seeds),
                        f"{r['mean_difference']:+.3f}", f"{r['ci95_low']:+.3f} to {r['ci95_high']:+.3f}", r["clear"]]
                       for r in comparisons if r["metric"] == "MAE"]

    head = ["Model", *HORIZONS.values()]
    text = f"""# Results on METR-LA

Generated by `python aggregate.py` from the files in this folder. Do not edit by hand.

## Test set: MAE (mph) / RMSE (mph) / MAPE (%)
Our models: mean ± standard deviation over seeds {', '.join(map(str, seeds))}. Zero (missing) targets are excluded.
Published numbers are copied from the papers (rows in italics) and were not rerun here.

{markdown(head, main_rows)}

## Paired differences in test MAE (mph; negative = the first model is better)
95% intervals: block bootstrap over the {n_days} days of the test set, {DRAWS:,} draws, mean over seeds.
Clear: the mean difference is larger than the spread between seeds (rule fixed in `EXPERIMENT_PLAN.md`).
RMSE and MAPE are in `comparisons.csv`.

{markdown(["Model", "Minus", "Horizon", "Per seed", "Mean", "95% interval", "Clear"], comparison_rows)}

## Purged test set
The {test['purged_windows']:,} of {test['test_windows']:,} test windows that share no row with the validation windows. Same columns as above.

{markdown(head, purged_rows)}

## Robustness: input sensors hidden at random in each test window
MAE (mph), mean of the 12 steps: all sensors / only the hidden sensors.

{markdown(["Model", "None hidden", *(f"{s:.0%} hidden" for s in frozen["robustness"]["hidden_shares"])], robust_rows)}

## Model selection: validation MAE (mph)
{frozen['rule']}. Frozen {frozen['created']}, before the test.
The last two columns compare the mean of the 12 steps with `{base}` on the same seeds.

{markdown(["Model", "Seeds", *HORIZONS.values(), f"Minus {base}", "Clear"], val_rows)}
"""
    if test["repeat_reason"]:
        text += f"\n**The test set was scored more than once.** Reason given: {test['repeat_reason']}. See `test_log.jsonl`.\n"
    (results / "results_table.md").write_text(text, encoding="utf-8", newline="\n")
    for name, rows in [("results_table.csv", flat), ("comparisons.csv", comparisons)]:
        with open(results / name, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    print(text)


if __name__ == "__main__":
    main()
