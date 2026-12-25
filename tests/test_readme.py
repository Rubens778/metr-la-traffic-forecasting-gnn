"""The numbers on the front page are the numbers in the saved result files."""
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
README = (ROOT / "README.md").read_text(encoding="utf-8")


def load(name):
    return json.loads((ROOT / "results" / name).read_text(encoding="utf-8"))


def table(name):
    with open(ROOT / "results" / name, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def cells(start):
    """Cells after the first one, in the only table row that starts with this text."""
    rows = [x for x in README.splitlines() if x.startswith(f"| {start} |")]
    assert len(rows) == 1, (start, len(rows))
    return [c.strip(" *") for c in rows[0].strip("|").split("|")[1:]]


@pytest.mark.parametrize("row, config", [("Graph WaveNet, trained here", "gwn"), ("Transformer, trained here", "stt"),
                                         ("**Transformer with missing-aware inputs**", "stt_missing")])
def test_main_table(row, config):
    runs = [r["test"] for r in load("test_metrics.json")["runs"].values() if r["config"] == config]
    assert len(runs) == 3
    assert cells(row) == [f"{np.mean([r[h]['MAE'] for r in runs]):.2f}" for h in ("h3", "h6", "h12")]


def test_published_rows():
    models = {m["name"]: m for m in load("published.json")["models"]}
    for row, name in (("*Graph WaveNet, published (2019)*", "Graph WaveNet"), ("*STAEformer, published (2023)*", "STAEformer"),
                      ("*D2STGNN, published (2022)*", "D2STGNN")):
        assert cells(row) == [models[name][h][0] for h in ("h3", "h6", "h12")]


def test_differences_and_days():
    rows = {(r["model"], r["minus"]): r for r in table("comparisons.csv") if r["horizon"] == "avg_1_12" and r["metric"] == "MAE"}
    sums = defaultdict(lambda: np.zeros(2))
    for r in table("test_daily_errors.csv"):
        if r["horizon"] == "avg_1_12" and "_seed" in r["run"]:
            sums[r["run"], r["day"]] += [float(r["abs_error"]), float(r["n"])]
    days = sorted({d for _, d in sums})

    def mae(config, day):
        return np.mean([np.divide(*sums[f"{config}_seed{s}", day]) for s in (1, 2, 3)])

    for row, a, b in (("Transformer, against Graph WaveNet", "stt", "gwn"), ("Missing-aware, against plain transformer", "stt_missing", "stt"),
                      ("**Missing-aware, against Graph WaveNet**", "stt_missing", "gwn")):
        r = rows[a, b]
        better = sum(mae(a, d) < mae(b, d) for d in days)
        assert cells(row) == [f"{float(r['mean_difference']):+.3f}", f"[{float(r['ci95_low']):+.3f}, {float(r['ci95_high']):+.3f}]",
                              f"{better} of {len(days)}"]


def test_answer():
    mean = {c: np.mean([r["test"]["avg_1_12"]["MAE"] for r in load("test_metrics.json")["runs"].values() if r["config"] == c])
            for c in ("gwn", "stt", "stt_missing")}
    assert f"from {mean['gwn']:.2f} to {mean['stt_missing']:.2f} mph, about {100 * (1 - mean['stt_missing'] / mean['gwn']):.0f}%" in README
    assert 0.7 < (mean["gwn"] - mean["stt"]) / (mean["gwn"] - mean["stt_missing"]) < 0.8           # "three quarters"


@pytest.mark.parametrize("row, group", [
    ("Weekday rush hours", "Weekday rush, 06:00-09:59 and 15:00-18:59"), ("Night, 22:00 to 05:59", "Night, 22:00 to 05:59"),
    ("Sensor's last hour complete", "All 12 present"), ("Sensor's last hour completely missing", "All 12 missing"),
    ("Sudden slowdown, from 50 mph or more to below 40", "Sudden drop: last reading 50 mph or more, target below 40")])
def test_error_groups(row, group):
    r = next(r for r in table("error_groups.csv") if r["group"] == group)
    assert cells(row) == [f"{100 * float(r['share_of_targets']):.1f}%"] + [f"{float(r[f'mae_{c}']):.2f}" for c in ("gwn", "stt", "stt_missing")]


def test_bad_sensor_and_validation_numbers():
    r = next(r for r in table("error_sensors.csv") if r["sensor"] == "773012")
    assert f"({float(r['mae_stt_missing']):.2f} against {float(r['mae_gwn']):.2f})" in README
    runs = load("training/runs.json")["runs"]
    val = {c: np.mean([r["val_mae"]["avg_1_12"] for r in runs if r["config"] == c]) for c in ("gwn", "gwn_dow", "stt_both", "stt_missing")}
    assert f"({val['gwn_dow']:.2f} against {val['gwn']:.2f})" in README
    assert f"({val['stt_both']:.3f} against {val['stt_missing']:.3f})" in README and f"{len(runs)} training runs" in README


def test_hidden_sensors():
    saved = load("validation_hidden_sensors.json")
    half = [e for e in saved["entries"] if e["hidden_share"] == 0.5]
    for row, entries in (("Graph WaveNet, hidden sensors read as 0 mph", [e for e in half if (e["config"], e["fill"]) == ("gwn", "zero")]),
                         ("Graph WaveNet, filled with the usual speed", [e for e in half if (e["config"], e["fill"]) == ("gwn", "profile")]),
                         ("Transformer, filled with the usual speed", [e for e in half if (e["config"], e["fill"]) == ("stt", "profile")]),
                         ("Missing-aware transformer", [e for e in half if e["config"] == "stt_missing"]),
                         ("Usual speed alone, no model", [e for e in saved["weekly_profile_alone"] if e["hidden_share"] == 0.5])):
        assert len(entries) == 3
        assert cells(row) == [f"{np.mean([e[k]['avg_1_12']['MAE'] for e in entries]):.2f}" for k in ("all_sensors", "hidden_sensors")]


def test_links_and_placeholders():
    assert "@" not in README and "pending" not in README
    links = re.findall(r"\]\(([^)#]+)\)", README) + re.findall(r'src="([^"]+)"', README)
    assert links and not [x for x in links if not x.startswith("http") and not (ROOT / x).exists()]
