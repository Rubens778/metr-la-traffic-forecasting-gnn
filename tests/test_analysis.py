"""The scripts that describe the result: error groups, the fair hidden-sensor comparison and the training record."""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

import freeze
from train import load_run, predict

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import error_groups  # noqa: E402
import hidden_sensors  # noqa: E402
import training_record  # noqa: E402


def test_error_groups_cover_every_target_once(small_batches):
    data = small_batches(True)
    d, anchors = data.d, data.anchors["test"]
    y = error_groups.windows(d, anchors)[1]
    rng = np.random.default_rng(0)
    errors = {c: np.where(y != 0, rng.uniform(0, top, y.shape), 0) for c, top in (("gwn", 6), ("stt", 5), ("stt_missing", 4))}
    table = error_groups.group_table(errors, y, error_groups.groups(d, anchors), "stt_missing")
    assert table[0]["mae_gwn"] == pytest.approx(errors["gwn"][y != 0].mean()) and table[0]["targets"] == (y != 0).sum()
    splits = {r["split"] for r in table} - {"special cases"}
    assert len(splits) == 6
    for split in splits:
        rows = [r for r in table if r["split"] == split]
        assert sum(r["targets"] for r in rows) == (y != 0).sum()
        assert sum(r["share_of_gain_over_gwn"] for r in rows) == pytest.approx(1)


def test_error_groups_look_at_the_right_rows(small_batches):
    data = small_batches(True)
    d, anchors = data.d, data.anchors["test"][:50]
    found = {name: np.broadcast_to(mask, (50, 6, 12)) for _, name, mask in error_groups.groups(d, anchors)}
    names = ("All 12 present", "1 to 11 missing", "Below 40 mph", "Night, 22:00 to 05:59", "At least one such step",
             "Sudden drop: last reading 50 mph or more, target below 40")
    n_true = dict.fromkeys(names, 0)
    for i, t in enumerate(anchors):
        for sensor in range(6):
            before = d.speed[t - 11:t + 1]
            missing = int((before[:, sensor] == 0).sum())
            for h in range(12):
                target, hour = d.speed[t + 1 + h, sensor], d.index[t + 1 + h].hour
                expected = (missing == 0, 0 < missing < 12, target < 40, hour >= 22 or hour < 6,
                            any((row == 0).all() for row in before), before[-1, sensor] >= 50 and target < 40)
                for name, value in zip(names, expected):
                    assert found[name][i, sensor, h] == value, (name, i, sensor, h)
                    n_true[name] += value
    assert all(n_true[name] for name in names[:3])                       # the check is not empty


def test_profile_fill_replaces_only_hidden_and_missing_inputs(small_batches, fake_runs):
    data = small_batches(False)
    data.anchors["val"] = data.anchors["val"][:20]
    model = load_run(fake_runs / "gwn_seed1", "cpu", data)
    hidden = hidden_sensors.hide_sensors(20, 6, 0.5, 1)
    seen = {}
    model.register_forward_pre_hook(lambda m, args: seen.update(args[0]))
    filled = predict(hidden_sensors.ProfileFill(model), data, "val", hidden)
    rows = data.anchors["val"][:, None] + np.arange(-11, 1)
    speed = data.d.speed[rows]                                                       # mph, (20, 12, 6)
    lost = (speed == 0) | hidden[:, None, :]
    expected = np.where(lost, data.profile["val"].numpy()[rows], speed)
    assert np.allclose(data.scaler.inverse_transform(seen["speed"].numpy()), expected, atol=1e-3)
    assert not np.allclose(filled, predict(model, data, "val", hidden))
    assert torch.equal(seen["observed"], torch.from_numpy(~lost).float())


def test_training_record_holds_every_finished_run(fake_runs, tmp_path):
    args = ["--runs", str(fake_runs), "--results", str(tmp_path), "--evaluate-log", str(tmp_path / "evaluate.txt")]
    (tmp_path / "evaluate.txt").write_text("Wrote /root/work/results/x.json\n", encoding="utf-8")
    training_record.main(args)
    runs = json.loads((tmp_path / "training" / "runs.json").read_text(encoding="utf-8"))["runs"]
    assert {r["run"] for r in runs} == {f.name for f in fake_runs.iterdir()} and len(runs) == 6
    assert all(r["checkpoint_sha256"] == freeze.sha256(fake_runs / r["run"] / "best.pt") for r in runs)
    assert (tmp_path / "training" / "evaluate.log").read_text(encoding="utf-8") == "Wrote results/x.json\n"
    assert (tmp_path / "training" / "gwn_seed1" / "log.csv").is_file()
    (tmp_path / "evaluate.txt").write_text("connected to 10.20.30.40\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="looks private"):
        training_record.main(args)


def test_training_record_refuses_shortened_runs(fake_runs, tmp_path):
    shutil.copytree(fake_runs / "gwn_seed1", tmp_path / "runs" / "gwn_seed1")
    path = tmp_path / "runs" / "gwn_seed1" / "metrics.json"
    path.write_text(json.dumps({**json.loads(path.read_text(encoding="utf-8")), "max_batches": 3}), encoding="utf-8")
    with pytest.raises(SystemExit, match="shortened run"):
        training_record.main(["--runs", str(tmp_path / "runs"), "--results", str(tmp_path)])
