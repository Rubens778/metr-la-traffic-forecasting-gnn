"""Build the results tables from saved files only (no model, no GPU, no predictions needed).

    python aggregate.py

Reads from results/: frozen_runs.json, test_metrics.json, test_daily_errors.csv, baselines.json, published.json, and
if they exist validation_hidden_sensors.json, training/runs.json and error_groups.csv (written by scripts/).
Writes to results/: results_table.md, results_table.csv, comparisons.csv.
With --results other_folder, for models that you trained yourself, baselines.json and published.json are read from
results/ when the other folder does not have them: they do not depend on the trained models.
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

from freeze import HORIZONS as HORIZON_KEYS, ROOT, read_json, sha256
from train import load_config

HORIZONS = {"h3": "15 min", "h6": "30 min", "h12": "60 min", "avg_1_12": "Mean of 12 steps"}
METRICS = ["MAE", "RMSE", "MAPE"]
DRAWS = 10_000
IDEAS = {"profile_residual": "calendar-profile residual (idea 1)",
         "missing_aware": "missing-aware inputs together with random hiding in training (idea 2)"}


def load(results):
    """All input files, after checking that every frozen run and every expected seed was scored."""
    names = ["frozen_runs.json", "test_metrics.json", "test_daily_errors.csv", "baselines.json", "published.json"]
    paths = {n: results / n for n in names}
    for n in ("baselines.json", "published.json"):
        if not paths[n].is_file():
            paths[n] = ROOT / "results" / n
    missing = [n for n in names if not paths[n].is_file()]
    if missing:
        sys.exit(f"Missing in {results}: {', '.join(missing)}")
    frozen, test, baselines, published = (read_json(paths[n]) for n in names if n.endswith(".json"))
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


# ---------------------------------------------------------------- sections of results_table.md
def mean_val(frozen, config):
    return float(np.mean(frozen["validation_mae"][config]["avg_1_12"]))


def gain_section(frozen, test):
    """The gain over the first reference, split into the plain backbone (last reference) and the selected idea."""
    first, base, chosen = frozen["reference"][0], frozen["reference"][-1], frozen["selected"]
    if len({first, base, chosen}) < 3:
        return ""
    on_test = {c: float(np.mean([test["runs"][f"{c}_seed{s}"]["test"]["avg_1_12"]["MAE"] for s in frozen["seeds"]]))
               for c in (first, base, chosen)}
    on_val = {c: mean_val(frozen, c) for c in (first, base, chosen)}
    rows = []
    for name, mae in (("Test", on_test), ("Validation", on_val)):
        total, parts = mae[chosen] - mae[first], (mae[base] - mae[first], mae[chosen] - mae[base])
        share = [f" ({100 * p / total:.0f}%)" if max(parts) < 0 else "" for p in parts]
        rows.append([name, *(f"{p:+.3f}{t}" for p, t in zip(parts, share)), f"{total:+.3f}"])
    ideas = " and ".join(text for key, text in IDEAS.items() if load_config(chosen)["model"][key])
    return f"""
## The two parts of the gain
Mean MAE over the 12 steps and the seeds (mph). The first part is the change of backbone from `{first}` to `{base}`: a
published architecture (STAEformer style) that also reads the day of week. Only the second part is an idea of this project: {ideas}.
No run separates the steps inside that second part, so the table does not show which of them helps.

{markdown(["Data", f"Backbone: {base} - {first}", f"Idea: {chosen} - {base}", f"Total: {chosen} - {first}"], rows)}
"""


def hidden_note(results, frozen):
    """Who was trained with hidden sensors, if only some of the models were."""
    tested = frozen["robustness"]["configs"]
    aware = [c for c in tested if load_config(c)["model"]["missing_aware"]]
    if not aware or len(aware) == len(tested):
        return ""
    share = max(load_config(c)["hiding"]["max_sensor_share"] for c in aware)
    fair = " A simple\nweekly-profile fill removes most of their loss; see the next table." \
        if (results / "validation_hidden_sensors.json").is_file() else ""
    return (f"\n**This table alone is not a fair comparison.** Only {' and '.join(f'`{c}`' for c in aware)} was trained with hidden "
            f"sensors, with the same kind of hiding and shares up to {share:.0%}.\nThe other models read 0 mph for a hidden sensor.{fair}\n")


def fair_hidden_section(results, frozen):
    """The same test on validation, where every model gets the weekly profile for hidden and missing inputs."""
    path = results / "validation_hidden_sensors.json"
    if not path.is_file():
        return ""
    saved = read_json(path)
    if saved["frozen_sha256"] != sha256(results / "frozen_runs.json"):
        sys.exit(f"{path.name} was made from another frozen_runs.json")
    shares = sorted({e["hidden_share"] for e in saved["entries"]})
    mae, rows = {}, []

    def cells(name, entries):
        out = []
        for share in shares:
            tables = [e for e in entries if e["hidden_share"] == share]
            if sorted(e["seed"] for e in tables) != sorted(frozen["seeds"]):
                sys.exit(f"{path.name}: {name} with {share:.0%} hidden sensors does not cover seeds {frozen['seeds']}")
            stats = [over_seeds([t[part] for t in tables], "avg_1_12", "MAE") for part in ("all_sensors", "hidden_sensors")
                     if part in tables[0]]
            mae[name, share] = stats[0][0]
            out.append(" / ".join(show(*x) for x in stats))
        return out

    fills = {"zero": "0 mph", "profile": "weekly profile", "own": "weekly profile and missing flag (its own)"}
    for config in dict.fromkeys(e["config"] for e in saved["entries"]):
        for fill, text in fills.items():
            entries = [e for e in saved["entries"] if (e["config"], e["fill"]) == (config, fill)]
            if entries:
                rows.append([config, text, *cells((config, fill), entries)])
    rows.append(["Weekly profile alone", "-", *cells("profile", saved["weekly_profile_alone"])])
    top, own = shares[-1], [c for c, fill in dict.fromkeys(k for k, _ in mae if k != "profile") if fill == "own"]
    closed = [f"{100 * (mae[(c, 'zero'), top] - mae[(c, 'profile'), top]) / (mae[(c, 'zero'), top] - mae[(own[0], 'own'), top]):.0f}% "
              f"of the gap between `{c}` and `{own[0]}`" for c in frozen["reference"] if own and ((c, "zero"), top) in mae]
    w = saved["windows"]
    return f"""
### Fair comparison: the same fill for every model (validation)
MAE (mph), mean of the 12 steps: all sensors / only the hidden sensors. No model was retrained. Hidden and missing inputs
are replaced by the sensor's weekly profile, taken from the training rows. All models with the same seed lose the same sensors.
Validation windows: {w['used']:,} of {w['of']:,}, every {w['every']}th, so the numbers differ slightly from the table of the model selection.
With {top:.0%} hidden, this fill alone closes {' and '.join(closed)} (MAE over all sensors).

{markdown(["Model", "Hidden inputs become", *(f"{s:.0%} hidden" if s else "None hidden" for s in shares)], rows)}
"""


def ties(frozen):
    """Candidates that the rule of the plan cannot tell from the selected one."""
    val, chosen = frozen["validation_mae"], frozen["selected"]
    out = []
    for c in frozen["selection_val_mae"]:
        a, b = val[chosen]["avg_1_12"], val[c]["avg_1_12"]
        if c != chosen and len(a) == len(b) and verdict(a, b) == "no":
            out.append(f"`{c}` ({np.mean(b) - np.mean(a):.3f} behind, seed range {max(np.ptp(a), np.ptp(b)):.3f})")
    if not out:
        return ""
    return (f"**By the rule of the plan, `{chosen}` is tied with {' and with '.join(out)}.** It was selected because the plan takes the "
            "lowest mean, not because it is clearly better.\n")


def untested_rows(results, frozen):
    """Validation rows and a sentence for finished runs that were neither candidates nor tested."""
    path, val = results / "training" / "runs.json", frozen["validation_mae"]
    first, base = frozen["reference"][0], frozen["reference"][-1]
    runs = read_json(path)["runs"] if path.is_file() else []
    rows, text = [], ""
    for c in sorted({r["config"] for r in runs} - set(val)):
        mine = [r for r in runs if r["config"] == c]
        scores = {h: [r["val_mae"][h] for r in mine] for h in HORIZON_KEYS}
        x, y, z = scores["avg_1_12"], val[base]["avg_1_12"], val[first]["avg_1_12"]
        rows.append([f"{c} (validation only, not tested)", str(len(mine)),
                     *(show(*over_seeds([{h: {"MAE": v}} for v in scores[h]], h, "MAE"), 3) for h in HORIZONS),
                     f"{np.mean(x) - np.mean(y):+.3f}", verdict(x, y)])
        what = "`gwn_dow` is Graph WaveNet with the day of week as an extra input, planned to separate the effect of that input. " \
            if c == "gwn_dow" else ""
        answer = {"yes": "a clear difference", "no": "no clear difference"}.get(verdict(x, z), verdict(x, z))
        text += f"{what}`{c}` minus `{first}`: {np.mean(x) - np.mean(z):+.3f} ({answer}).\n"
    return rows, text


def training_section(results):
    path = results / "training" / "runs.json"
    if not path.is_file():
        return ""
    runs = read_json(path)["runs"]
    stop = {"early_stop": "no improvement", "completed": "all epochs done", "time_limit": "time limit"}
    rows = [[r["run"], f"{r['val_mae']['avg_1_12']:.4f}", str(r["best_epoch"]), str(r["epochs_run"]), stop[r["stop_reason"]],
             f"{r['parameters']:,}", f"{r['minutes']:.0f}"] for r in runs]
    return f"""
## All {len(runs)} training runs
Every finished run, also those that were not selected. Learning curves, settings, commit and checksums are in `training/`.

{markdown(["Run", "Validation MAE", "Best epoch", "Epochs run", "Stopped because", "Parameters", "Minutes"], rows)}
"""


def error_section(results, frozen):
    path = results / "error_groups.csv"
    if not path.is_file():
        return ""
    with open(path, encoding="utf-8", newline="") as f:
        table = [r for r in csv.DictReader(f) if r["split"] != "horizon"]
    first, base, chosen = frozen["reference"][0], frozen["reference"][-1], frozen["selected"]
    configs = list(dict.fromkeys([first, base, chosen]))
    rows = [[r["split"].capitalize(), r["group"], f"{100 * float(r['share_of_targets']):.1f}%", *(f"{float(r[f'mae_{c}']):.3f}" for c in configs),
             f"{float(r[f'mae_{chosen}']) - float(r[f'mae_{first}']):+.3f}",
             *(f"{100 * float(r[f'share_of_gain_over_{c}']):.0f}%" for c in configs if c != chosen)] for r in table]
    head = ["Split by", "Group", "Share of targets", *configs, f"{chosen} - {first}", *(f"Share of gain over {c}" for c in configs if c != chosen)]
    return f"""
## Where the test errors are
MAE (mph) over the 12 steps, mean of the seeds, from the saved test forecasts. The groups were chosen after the test: they
describe the result and prove nothing by themselves. "Input" means the sensor's own 12 readings before the forecast.
The 12 single horizons are in `error_groups.csv`, the single sensors in `error_sensors.csv`.

{markdown(head, rows)}
"""


def notes(published, comparisons):
    unclear = [f"{r['model']} - {r['minus']} at {HORIZONS[r['horizon']]} ({r['metric']})".replace("at Mean of 12 steps", "over the 12 steps")
               for r in comparisons if r["clear"] == "no"]
    lines = [
        "\"Clear\" is a rule of thumb for few seeds, not a significance test. Test differences that are not clear: "
        + (", ".join(unclear) or "none") + ".",
        "The bootstrap covers the choice of days inside this one test period. It says nothing about other seasons or cities.",
        "RMSE over the 12 steps is computed over all values together. The Graph WaveNet code averages 12 RMSE values instead. "
        "The columns for 15, 30 and 60 minutes are not affected.",
        "The settings of the models were not tuned. The weekly profile has two constants (smoothing and prior in `src/features.py`), "
        "chosen from a 5 x 3 grid by leave-one-week-out error on the training rows only.",
        "Idea 2 was partly motivated by counts of missing readings that included the test period (12.1% there, 7.1% in training). "
        "No test score was used for it.",
        "\"Scored once\" holds for the trained models of this version. The simple baselines, and the models of the first version "
        "of this repository, were scored on the same test period before.",
        "Graph WaveNet stops after 20 epochs without improvement; its authors run all 100. The transformer follows the STAEformer "
        "paper, but its 30 epochs, cosine schedule and early stopping are our choices.",
        "A GPU and a CPU do not give bit-identical forecasts. Scores agree within 0.01 mph; single forecasts can differ by some mph."]
    if "stronger_results" in published:
        lines.append(published["stronger_results"])
    return "\n".join(f"- {line}" for line in lines)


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

    extra_rows, extra_text = untested_rows(results, frozen)
    val_rows += extra_rows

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
{gain_section(frozen, test)}
## Purged test set
The {test['purged_windows']:,} of {test['test_windows']:,} test windows that share no row with the validation windows. Same columns as above.

{markdown(head, purged_rows)}

## Robustness: input sensors hidden at random in each test window
MAE (mph), mean of the 12 steps: all sensors / only the hidden sensors.
{hidden_note(results, frozen)}
{markdown(["Model", "None hidden", *(f"{s:.0%} hidden" for s in frozen["robustness"]["hidden_shares"])], robust_rows)}
{fair_hidden_section(results, frozen)}{error_section(results, frozen)}
## Model selection: validation MAE (mph)
{frozen['rule']}. Frozen {frozen['created']}, before the test.
The last two columns compare the mean of the 12 steps with `{base}` on the same seeds.
{ties(frozen)}{extra_text}
{markdown(["Model", "Seeds", *HORIZONS.values(), f"Minus {base}", "Clear"], val_rows)}
{training_section(results)}
## Notes
{notes(published, comparisons)}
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
