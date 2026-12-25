"""Freeze, evaluate, aggregate and the job launcher, on invented data and fake runs. No METR-LA score is computed."""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

import aggregate
import evaluate
import freeze
from src.metrics import horizon_table
from train import load_run, predict, targets

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import run_jobs  # noqa: E402

CHOICE = ["--reference", "gwn", "--candidates", "stt", "stt_profile", "--seeds", "1", "2", "--ensemble"]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


class Project:
    """A temporary copy of the fake runs with its own results folder."""

    def __init__(self, folder, fake_runs):
        self.runs, self.results, self.predictions = folder / "runs", folder / "results", folder / "predictions"
        shutil.copytree(fake_runs, self.runs)
        self.results.mkdir()          # empty, as for a stranger: aggregate.py finds the baselines in results/

    def freeze(self, *args):
        freeze.main([*(args or CHOICE), "--runs", str(self.runs), "--results", str(self.results)])
        return read(self.results / "frozen_runs.json")

    def evaluate(self, *args):
        evaluate.main([*args, "--device", "cpu", "--runs", str(self.runs), "--results", str(self.results),
                       "--predictions", str(self.predictions)])

    def aggregate(self):
        aggregate.main(["--results", str(self.results)])


@pytest.fixture
def project(tmp_path, fake_runs, small_batches, monkeypatch):
    monkeypatch.setattr(evaluate, "load_batches", lambda device, include_test: small_batches(include_test))
    return Project(tmp_path, fake_runs)


@pytest.fixture(scope="module")
def scored(tmp_path_factory, fake_runs, small_batches):
    """A project after freeze, the test evaluation and aggregate. Read-only."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(evaluate, "load_batches", lambda device, include_test: small_batches(include_test))
        p = Project(tmp_path_factory.mktemp("scored"), fake_runs)
        p.freeze()
        p.evaluate()
        p.aggregate()
    return p


@pytest.fixture
def scored_copy(scored, tmp_path):
    copy = object.__new__(Project)
    copy.results = tmp_path / "results"
    shutil.copytree(scored.results, copy.results)
    return copy


# ---------------------------------------------------------------- freeze
def test_freeze_selects_on_validation_and_records_hashes(project):
    frozen = project.freeze()
    means = {c: np.mean([read(project.runs / f"{c}_seed{s}" / "metrics.json")["val"]["avg_1_12"]["MAE"] for s in (1, 2)])
             for c in ("stt", "stt_profile")}
    chosen = min(means, key=means.get)
    assert frozen["selected"] == chosen
    assert [r["run"] for r in frozen["runs"]] == ["gwn_seed1", "gwn_seed2", f"{chosen}_seed1", f"{chosen}_seed2"]
    assert all(r["checkpoint_sha256"] == freeze.sha256(project.runs / r["run"] / "best.pt") for r in frozen["runs"])
    assert frozen["ensembles"] == [{"name": f"{chosen}_ensemble", "members": [f"{chosen}_seed1", f"{chosen}_seed2"]}]
    assert "test" not in {k for r in frozen["runs"] for k in r}


def test_freeze_needs_every_seed_and_complete_runs(project):
    with pytest.raises(SystemExit, match="gwn_seed3: missing"):
        project.freeze(*CHOICE[:-4], "--seeds", "1", "2", "3")
    path = project.runs / "stt_seed2" / "metrics.json"
    path.write_text(json.dumps({**read(path), "max_batches": 5}), encoding="utf-8")
    with pytest.raises(SystemExit, match="stt_seed2: shortened"):
        project.freeze()
    path.unlink()                                      # a run that crashed before the end
    with pytest.raises(SystemExit, match="stt_seed2: missing metrics.json"):
        project.freeze()
    path = project.runs / "gwn_seed1" / "config.json"
    path.write_text(json.dumps({**read(path), "hiding": {}}), encoding="utf-8")
    with pytest.raises(SystemExit, match="gwn_seed1: its settings differ"):
        project.freeze()
    assert not (project.results / "frozen_runs.json").exists()


def test_selected_model_needs_every_seed_too(project):
    """Selection on seed 1 only, then the winner lacks seed 2."""
    chosen = project.freeze(*CHOICE, "--select-seeds", "1")["selected"]
    shutil.rmtree(project.runs / f"{chosen}_seed2")
    with pytest.raises(SystemExit, match=f"{chosen}_seed2: missing"):
        project.freeze(*CHOICE, "--select-seeds", "1", "--replace")


# ---------------------------------------------------------------- evaluate
def test_check_does_not_use_the_test_set(project, small_batches, monkeypatch):
    project.freeze()
    before, loaded = sorted(project.results.iterdir()), []

    def load(device, include_test):
        loaded.append(include_test)
        return small_batches(include_test)

    monkeypatch.setattr(evaluate, "load_batches", load)
    project.evaluate("--check")
    assert loaded == [False]                           # the test windows are not even loaded
    assert sorted(project.results.iterdir()) == before and not project.predictions.exists()
    project.evaluate()
    assert loaded == [False, True]


def test_scores_follow_from_the_saved_predictions(scored, small_batches):
    data, result = small_batches(True), read(scored.results / "test_metrics.json")
    truth = targets(data, "test")
    for name, r in {**result["runs"], **result["ensembles"]}.items():
        path = scored.predictions / r["predictions"]["file"]
        pred = np.load(path)
        assert pred.dtype == np.float16 and r["predictions"]["sha256"] == freeze.sha256(path)
        assert horizon_table(pred, truth) == r["test"]
        assert horizon_table(pred[23:], truth[23:]) == r["test_purged"]        # 23 windows touch validation rows
    name, e = next(iter(result["ensembles"].items()))
    members = [np.load(scored.predictions / f"{m}.npy").astype(np.float64) for m in e["members"]]
    assert np.allclose(np.load(scored.predictions / f"{name}.npy"), np.mean(members, 0), atol=0.04)      # float16 steps are 0.06 above 64 mph
    assert len(result["robustness"]) == 4 * 3


def test_hidden_sensor_scores_cover_only_the_hidden_sensors(scored, small_batches):
    data, result = small_batches(True), read(scored.results / "test_metrics.json")
    truth = targets(data, "test")
    for r in [r for r in result["robustness"] if r["run"] == "gwn_seed2"]:
        hidden = evaluate.hide_sensors(*truth.shape[:2], r["hidden_share"], 2)
        error = np.abs(predict(load_run(scored.runs / "gwn_seed2", "cpu", data), data, "test", hidden).astype(np.float64) - truth)
        for part, sensors in (("all_sensors", np.ones_like(hidden)), ("hidden_sensors", hidden)):
            for h, step in (("h3", 2), ("h12", 11)):
                chosen = sensors & (truth[..., step] != 0)
                assert r[part][h]["MAE"] == pytest.approx(error[..., step][chosen].mean(), rel=1e-6)
        assert r["all_sensors"] != r["hidden_sensors"]


def test_test_set_is_scored_once(project):
    project.freeze()
    project.evaluate()
    with pytest.raises(SystemExit, match="already been scored"):
        project.evaluate()
    with pytest.raises(SystemExit, match="can no longer change"):
        project.freeze(*CHOICE, "--replace")
    (project.results / "test_metrics.json").unlink()   # deleting the result is not enough
    with pytest.raises(SystemExit, match="already been scored"):
        project.evaluate()
    project.evaluate("--repeat", "disk failure")
    log = [json.loads(line) for line in (project.results / "test_log.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [(e["event"], e.get("repeat_reason")) for e in log] == [
        ("started", None), ("finished", None), ("started", "disk failure"), ("finished", None)]
    project.aggregate()
    assert "scored more than once" in (project.results / "results_table.md").read_text(encoding="utf-8")


def test_changed_checkpoint_or_model_stops_before_the_test(project, monkeypatch):
    run = project.freeze()["runs"][0]
    path = project.runs / run["run"] / "best.pt"
    original = path.read_bytes()
    state = torch.load(path, weights_only=True)
    torch.save({k: v * 1.5 if v.is_floating_point() else v for k, v in state.items()}, path)
    with pytest.raises(SystemExit, match="not the frozen checkpoint"):
        project.evaluate()
    path.write_bytes(original)
    real = evaluate.predict
    monkeypatch.setattr(evaluate, "predict", lambda *a: real(*a) + 1)          # code that no longer gives the same forecast
    with pytest.raises(SystemExit, match="does not reproduce its validation MAE"):
        project.evaluate()
    assert not (project.results / "test_log.jsonl").exists()


def test_hidden_sensors_are_exact_and_repeatable():
    hidden = evaluate.hide_sensors(500, 207, 0.3, seed=1)
    assert (hidden.sum(1) == 62).all() and 0.2 < hidden.mean(0).min() and hidden.mean(0).max() < 0.4
    assert np.array_equal(hidden, evaluate.hide_sensors(500, 207, 0.3, seed=1))
    assert not np.array_equal(hidden, evaluate.hide_sensors(500, 207, 0.3, seed=2))


# ---------------------------------------------------------------- aggregate
def test_table_holds_mean_and_standard_deviation(scored):
    runs = read(scored.results / "test_metrics.json")["runs"]
    a, b = (runs[f"gwn_seed{s}"]["test"]["h12"]["MAE"] for s in (1, 2))
    text = (scored.results / "results_table.md").read_text(encoding="utf-8")
    assert f"{(a + b) / 2:.2f} ± {abs(a - b) / 2 ** 0.5:.2f}" in text
    assert "2.77 / 5.38 / 7.3 |" in text and "Table 2" in text and "3.49 / 6.39 / 8.60" in text


def test_daily_sums_give_the_test_metrics(scored):
    _, test, daily, *_ = aggregate.load(scored.results)
    for h in aggregate.HORIZONS:
        rows = [r for r in daily if (r["run"], r["horizon"]) == ("gwn_seed1", h)]
        n, ae, se, pe = (sum(float(r[k]) for r in rows) for k in ("n", "abs_error", "squared_error", "percent_error"))
        assert test["runs"]["gwn_seed1"]["test"][h] == pytest.approx({"MAE": ae / n, "RMSE": (se / n) ** 0.5, "MAPE": pe / n})


def test_bootstrap_of_a_constant_difference_has_no_width():
    daily = [{"run": f"{c}_seed1", "horizon": h, "day": str(day), "n": 10, "abs_error": 10 * (day + shift),
              "squared_error": 10, "percent_error": 10} for c, shift in (("a", 1), ("b", 3)) for h in aggregate.HORIZONS
             for day in range(5)]
    draws, n_days = aggregate.bootstrap(daily, ["a", "b"], [1])
    assert n_days == 5 and np.allclose(draws["b", "h3", "MAE"] - draws["a", "h3", "MAE"], 2)
    assert draws["a", "h3", "MAE"].std() > 0.1


def test_clear_means_larger_than_the_seed_spread():
    assert aggregate.verdict([3.00, 3.02, 3.04], [3.10, 3.10, 3.11]) == "yes"      # 0.083 against a range of 0.04
    assert aggregate.verdict([3.00, 3.05, 3.10], [3.10, 3.10, 3.11]) == "no"       # 0.053 against a range of 0.10
    assert aggregate.verdict([3.0, 3.0], [9.0, 9.0]) == "fewer than 3 seeds"


def test_missing_seed_stops_the_table(scored_copy):
    path = scored_copy.results / "test_metrics.json"
    content = read(path)
    del content["runs"]["gwn_seed2"]
    path.write_text(json.dumps(content), encoding="utf-8")
    with pytest.raises(SystemExit, match="gwn_seed2 is missing in test_metrics.json"):
        scored_copy.aggregate()


def test_results_of_another_frozen_list_stop_the_table(scored_copy):
    path = scored_copy.results / "frozen_runs.json"
    path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="another frozen_runs.json"):
        scored_copy.aggregate()


def test_parts_of_the_gain_and_ties():
    val = {"gwn": [2.77, 2.78, 2.79], "stt": [2.74, 2.75, 2.76], "stt_missing": [2.70, 2.71, 2.72], "stt_both": [2.71, 2.72, 2.73]}
    mae = {"gwn": 3.10, "stt": 3.00, "stt_missing": 2.90}
    frozen = {"reference": ["gwn", "stt"], "selected": "stt_missing", "seeds": [1, 2, 3],
              "validation_mae": {c: {"avg_1_12": v} for c, v in val.items()},
              "selection_val_mae": {"stt": 2.75, "stt_missing": 2.71, "stt_both": 2.72}}
    test = {"runs": {f"{c}_seed{s}": {"test": {"avg_1_12": {"MAE": m}}} for c, m in mae.items() for s in (1, 2, 3)}}
    text = aggregate.gain_section(frozen, test)
    assert "| Test | -0.100 (50%) | -0.100 (50%) | -0.200 |" in text
    assert "| Validation | -0.030 (43%) | -0.040 (57%) | -0.070 |" in text and "random hiding" in text
    tied = aggregate.ties(frozen)
    assert "`stt_both` (0.010 behind, seed range 0.020)" in tied and "`stt`" not in tied
    assert aggregate.gain_section({**frozen, "selected": "stt"}, test) == ""


def test_fair_hidden_sensor_table(tmp_path):
    frozen = {"reference": ["gwn", "stt"], "seeds": [1, 2], "robustness": {"configs": ["gwn", "stt", "stt_missing"]}}
    freeze.write_json(tmp_path / "frozen_runs.json", frozen)
    assert aggregate.fair_hidden_section(tmp_path, frozen) == "" and "next table" not in aggregate.hidden_note(tmp_path, frozen)

    def scores(mae, share):
        parts = ("all_sensors", "hidden_sensors") if share else ("all_sensors",)
        return {"hidden_share": share, **{part: {"avg_1_12": {"MAE": mae}} for part in parts}}

    at_half = {("gwn", "zero"): 7.0, ("gwn", "profile"): 4.0, ("stt", "zero"): 5.0, ("stt", "profile"): 4.0, ("stt_missing", "own"): 3.0}
    entries = [{"config": c, "fill": f, "seed": s, **scores(mae if share else 2.0, share)}
               for (c, f), mae in at_half.items() for s in (1, 2) for share in (0.0, 0.5)]
    alone = [{"seed": s, **scores(4.5, share)} for s in (1, 2) for share in (0.0, 0.5)]
    saved = {"frozen_sha256": freeze.sha256(tmp_path / "frozen_runs.json"), "windows": {"used": 10, "of": 50, "every": 5},
             "entries": entries, "weekly_profile_alone": alone}
    path = tmp_path / "validation_hidden_sensors.json"
    freeze.write_json(path, saved)
    text = aggregate.fair_hidden_section(tmp_path, frozen)
    assert "| gwn | weekly profile | 2.00 ± 0.00 | 4.00 ± 0.00 / 4.00 ± 0.00 |" in text
    assert "75% of the gap between `gwn` and `stt_missing`" in text and "50% of the gap between `stt`" in text
    note = aggregate.hidden_note(tmp_path, frozen)
    assert "Only `stt_missing` was trained with hidden sensors" in note and "next table" in note
    freeze.write_json(path, {**saved, "entries": entries[1:]})
    with pytest.raises(SystemExit, match="does not cover seeds"):
        aggregate.fair_hidden_section(tmp_path, frozen)
    freeze.write_json(path, {**saved, "frozen_sha256": "other"})
    with pytest.raises(SystemExit, match="another frozen_runs.json"):
        aggregate.fair_hidden_section(tmp_path, frozen)


def test_untested_runs_are_in_the_validation_table(scored_copy):
    folder = scored_copy.results / "training"
    folder.mkdir()
    runs = [{"run": f"gwn_dow_seed{s}", "config": "gwn_dow", "seed": s, "val_mae": dict.fromkeys(freeze.HORIZONS, 50.0 + s),
             "best_epoch": 1, "epochs_run": 2, "stop_reason": "early_stop", "parameters": 10, "minutes": 1.0} for s in (1, 2, 3)]
    (folder / "runs.json").write_text(json.dumps({"runs": runs}), encoding="utf-8")
    scored_copy.aggregate()
    text = (scored_copy.results / "results_table.md").read_text(encoding="utf-8")
    assert "| gwn_dow (validation only, not tested) | 3 | 52.000 ± 1.000 |" in text and "| gwn_dow_seed3 | 53.0000 |" in text


# ---------------------------------------------------------------- job launcher
FAKE_TRAINING = """
import argparse, pathlib, sys, time
p = argparse.ArgumentParser()
for a in ("--config", "--seed", "--runs"): p.add_argument(a)
a = p.parse_args()
folder = pathlib.Path(a.runs) / f"{a.config}_seed{a.seed}"
folder.mkdir(parents=True, exist_ok=True)
with open(folder / "starts", "a") as f: f.write("x")
if a.seed == "7": sys.exit(5)                                  # crashes
if a.seed == "8": sys.exit(0)                                  # ends early without an error code
if a.seed == "9": time.sleep(60)
(folder / "metrics.json").write_text("{}")
"""


@pytest.fixture
def launch(tmp_path):
    (tmp_path / "fake.py").write_text(FAKE_TRAINING, encoding="utf-8")

    def run(*jobs, minutes=1.0):
        return run_jobs.main([*jobs, "--parallel", "2", "--max-minutes", str(minutes), "--poll", "0.05", "--script",
                              str(tmp_path / "fake.py"), "--runs", str(tmp_path / "runs"), "--logs", str(tmp_path / "logs")])
    run.folder = tmp_path
    return run


def test_launcher_reports_failures_and_resumes(launch, capsys):
    assert launch("gwn_seed1", "gwn_seed7", "gwn_seed8", "stt_seed1") == 1
    out = capsys.readouterr().out
    assert "FAILED: gwn_seed7, gwn_seed8" in out and "exit code 5" in out and "2 of 4 jobs finished" in out
    assert launch("gwn_seed1", "stt_seed1") == 0                                     # finished work is not repeated
    assert (launch.folder / "runs" / "gwn_seed1" / "starts").read_text() == "x"


def test_launcher_stops_at_the_total_time_limit(launch):
    assert launch("gwn_seed9", "gwn_seed1", minutes=0.05) == 3
    state = read(launch.folder / "logs" / "status.json")
    assert state["jobs"]["gwn_seed9"].startswith("stopped") and state["minutes_used"] >= 0.05
    assert launch("gwn_seed2", minutes=0.05) == 3                                    # the limit counts earlier launches
    assert not (launch.folder / "runs" / "gwn_seed2").exists()


def test_launcher_refuses_a_second_copy_and_unknown_jobs(launch):
    (launch.folder / "logs").mkdir()
    lock = run_jobs.take_lock(launch.folder / "logs" / "launcher.lock")
    with pytest.raises(SystemExit, match="still running"):
        launch("gwn_seed1")
    lock.close()
    with pytest.raises(SystemExit, match="expected"):
        launch("nothing_seed1")
