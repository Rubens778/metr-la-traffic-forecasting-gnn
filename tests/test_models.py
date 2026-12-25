"""Models, inputs and training loop, on a small synthetic network (5 sensors, 4 weeks). Runs on CPU in about a minute."""
import dataclasses
import subprocess
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

import train as T
from src.data import MetrLA, double_transition, fit_scaler
from src.features import build_features
from src.models import Batches, Forecaster, random_hiding
from src.models.graph_wavenet import GraphWaveNet

ROOT = Path(__file__).resolve().parent.parent
N = 5
STT, GWN = ["stt", "stt_profile", "stt_missing", "stt_both"], ["gwn", "gwn_dow", "gwn_dow_profile", "gwn_dow_missing", "gwn_dow_both"]


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    torch.set_num_threads(1)


@pytest.fixture(scope="module")
def d():
    """Daily rush-hour pattern plus noise, 5% single gaps and one network-wide outage; speeds in mph."""
    rng = np.random.default_rng(0)
    index = pd.date_range("2012-03-01", periods=28 * 288, freq="5min")
    hour = (index.hour + index.minute / 60).to_numpy()
    dip = 25 * np.exp(-((hour - 17) ** 2) / 4) * (index.dayofweek < 5)
    speed = 62 - dip[:, None] * rng.uniform(0.5, 1.2, N) + rng.normal(0, 2, (len(index), N))
    speed[rng.random(speed.shape) < 0.05] = 0
    speed[3000:3030] = 0
    speed = speed.astype(np.float32)
    anchors = np.arange(11, len(index) - 12)
    a, b = round(0.7 * len(anchors)), round(0.8 * len(anchors))
    adj = (rng.random((N, N)) * (rng.random((N, N)) < 0.6) + np.eye(N)).astype(np.float32)
    return MetrLA(speed, (hour / 24).astype(np.float32), index, list(range(N)), adj,
                  anchors[:a], anchors[a:b], anchors[b:], fit_scaler(speed, anchors[:a]))


@pytest.fixture(scope="module")
def data(d):
    return Batches(d, build_features(d))


def config(name, **train):
    """The real configuration with small layers."""
    cfg = T.load_config(name)
    cfg["train"].update(train)
    if cfg["model"]["backbone"] == "st_transformer":
        cfg["model"].update(embed_dim=4, adaptive_dim=4, ff_dim=16, heads=2)
    else:
        cfg["model"].update(residual_channels=16, dilation_channels=16, skip_channels=32, end_channels=32)
    return cfg


def make(name, data, seed=0):
    torch.manual_seed(seed)
    return T.build_model(config(name), data).eval()


def anchors_of(data, split="val", n=6, step=37):
    return torch.from_numpy(data.anchors[split][::step][:n])


# ---------------------------------------------------------------- Graph WaveNet port
def set_simple_weights(model):
    with torch.no_grad():
        for k, p in enumerate(model.parameters()):
            p.copy_(0.2 * torch.sin(torch.arange(p.numel(), dtype=torch.float32) * 0.7 + k).view_as(p))
    return model.eval()


def small_gwn(cls):
    adj = np.eye(4, dtype=np.float32) + np.diag(np.full(3, 0.5, np.float32), 1)
    return set_simple_weights(cls(4, [torch.from_numpy(a) for a in double_transition(adj)]))


def test_graph_wavenet_equals_the_audited_port():
    """src/model.py at tag pre-upgrade is the version the audit compared with the authors' code (difference 0.0)."""
    old = subprocess.run(["git", "show", "pre-upgrade:src/model.py"], cwd=ROOT, capture_output=True, text=True)
    if old.returncode:
        pytest.skip("git history not available")
    module = types.ModuleType("old_model")
    exec(old.stdout, module.__dict__)
    x = torch.randn(3, 2, 4, 12)
    old_model, new_model = small_gwn(module.GraphWaveNet), small_gwn(GraphWaveNet)
    assert torch.equal(old_model(x), new_model(x))
    old_model.train(), new_model.train()
    torch.manual_seed(1)
    a = old_model(x)
    torch.manual_seed(1)
    assert torch.equal(a, new_model(x))


def test_reference_run_gives_graph_wavenet_the_published_inputs(d, data):
    """Channels are z-scored speed (gaps stay scaled 0 mph) and time of day; the output is un-scaled to mph."""
    model, a = make("gwn", data), anchors_of(data)
    rows = a.numpy()[:, None] + np.arange(-11, 1)
    speed = (d.speed[rows] - d.scaler.mean) / d.scaler.std
    x = np.stack([speed, np.repeat(d.time_in_day[rows][:, :, None], N, 2)], 1).transpose(0, 1, 3, 2)
    with torch.no_grad():
        expected = model.backbone(torch.from_numpy(x.astype(np.float32))) * d.scaler.std + d.scaler.mean
        assert torch.allclose(model(data.get("val", a)[0]), expected, atol=1e-4)
    assert sum(p.numel() for p in GraphWaveNet(207, [torch.eye(207)] * 2).parameters()) == 300_952    # audited count


# ---------------------------------------------------------------- shapes and switches
@pytest.mark.parametrize("name", STT + GWN)
def test_output_shape_and_gradients(name, data):
    model = make(name, data)
    inputs, y = data.get("train", anchors_of(data, "train"))
    pred = model(inputs)
    assert pred.shape == y.shape == (6, N, 12) and pred.dtype == torch.float32
    pred.sum().backward()
    # In Graph WaveNet the last graph convolution feeds only a next layer that does not exist, as in the authors' code.
    unused = {k for k, p in model.named_parameters() if p.grad is None}
    assert all(k.startswith(("backbone.gconv.7.", "backbone.bn.7.")) for k in unused)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_mixed_precision_stays_close_to_full_precision(data):
    model, (inputs, _) = make("stt_both", data), data.get("val", anchors_of(data))
    with torch.no_grad():
        full = model(inputs)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            mixed = model(inputs)
    assert mixed.dtype == torch.float32 and (full - mixed).abs().max() < 0.3 and len(mixed.unique()) > 0.9 * mixed.numel()


def test_ablation_configs_differ_only_in_their_switch():
    for base, names in (("stt", STT), ("gwn_dow", GWN[1:])):
        reference = T.load_config(base)
        for name, profile, missing in zip(names, (False, True, False, True), (False, False, True, True)):
            cfg = T.load_config(name)
            assert (cfg["model"].pop("profile_residual"), cfg["model"].pop("missing_aware")) == (profile, missing)
            assert cfg["train"] == reference["train"] and cfg["hiding"] == reference["hiding"]
            assert cfg["model"] == {k: v for k, v in reference["model"].items() if k not in ("profile_residual", "missing_aware")}


@pytest.mark.parametrize("name", STT + GWN)
def test_each_switch_changes_only_what_it_should(name, data):
    """Without its switch a model must ignore the profile at the target, the profile at the input and the flag."""
    model, (inputs, _) = make(name, data), data.get("val", anchors_of(data))
    inputs["observed"] = inputs["observed"].clone()
    inputs["observed"][:, 3] = 0

    def moved(key, value):
        with torch.no_grad():
            return not torch.equal(model(inputs), model({**inputs, key: value}))

    assert moved("profile_out", inputs["profile_out"] + 5) == model.profile_residual
    assert moved("profile_in", inputs["profile_in"] + 1) == model.missing_aware
    assert moved("observed", 1 - inputs["observed"]) == model.missing_aware
    assert moved("day", (inputs["day"] + 1) % 7) == (name != "gwn")


def test_profile_correction_formula(d, data):
    """A gate of 0 is the plain backbone; a gate of 1 with no correction is exactly the profile at the target time."""
    model, a = make("stt_profile", data), anchors_of(data)
    inputs, _ = data.get("val", a)
    head = model.backbone.head
    with torch.no_grad():
        assert torch.allclose(model(inputs, return_gate=True)[1], torch.tensor(0.5))         # before training
        head.bias[12:] = -50
        plain = model.backbone(inputs["speed"][..., None], inputs["slot"], inputs["day"])[..., :12]
        assert torch.allclose(model(inputs), plain * d.scaler.std + d.scaler.mean, atol=1e-3)
        head.weight[:], head.bias[:12], head.bias[12:] = 0, 0, 50
        profile = build_features(d).profile_eval[a.numpy()[:, None] + np.arange(1, 13)].transpose(0, 2, 1)
        assert torch.allclose(model(inputs), torch.from_numpy(profile), atol=1e-3)


@pytest.mark.parametrize("split", ["train", "val"])
def test_missing_inputs_are_filled_with_the_split_profile(split, d, data):
    f, a = build_features(d), anchors_of(data, split, 40)
    inputs, _ = data.get(split, a)
    filled = torch.where(inputs["observed"] > 0, inputs["speed"], inputs["profile_in"])
    expected = f.filled_for_split(split)[a.numpy()[:, None] + np.arange(-11, 1)]
    assert np.allclose(filled.numpy(), expected, atol=1e-5)


def test_random_hiding_rates_and_shapes():
    cfg = {"p_sensors": 0.3, "max_sensor_share": 0.5, "p_block": 0.0}
    hide = random_hiding(4000, 50, cfg, torch.Generator().manual_seed(0))
    assert hide.shape == (4000, 12, 50) and torch.equal(hide.any(1), hide.all(1))             # whole hour or not at all
    assert abs(hide.float().mean().item() - 0.3 * 0.25) < 0.01
    hide = random_hiding(4000, 50, {**cfg, "p_sensors": 0.0, "p_block": 0.1}, torch.Generator().manual_seed(0))
    assert torch.equal(hide.any(2), hide.all(2))                                              # every sensor at once
    assert abs(hide.any(2).any(1).float().mean().item() - 0.1) < 0.02


# ---------------------------------------------------------------- no future information
@pytest.mark.parametrize("name", ["stt_both", "gwn_dow_both", "gwn"])
@pytest.mark.parametrize("split", ["train", "val"])
def test_forecasts_do_not_depend_on_the_targets(name, split, d, data):
    """Replace every reading after the anchor inside the target window, rebuild all features, compare forecasts."""
    a = anchors_of(data, split, 1) + 700
    changed = d.speed.copy()
    t = int(a[0])
    changed[t + 1:t + 13] = 5.0
    other = Batches(dataclasses.replace(d, speed=changed), build_features(dataclasses.replace(d, speed=changed)))
    model = make(name, data)
    with torch.no_grad():
        assert torch.allclose(model(data.get(split, a)[0]), model(other.get(split, a)[0]), atol=1e-5)
    assert not torch.equal(data.get(split, a)[1], other.get(split, a)[1])


def test_training_data_stops_after_the_last_validation_target(d, data):
    assert len(data.target) == len(data.speed) == d.t_val[-1] + 13
    with pytest.raises(ValueError):
        T.predict(make("stt", data), data, "test")
    assert "test" in Batches(d, build_features(d), include_test=True).anchors


# ---------------------------------------------------------------- training loop
@pytest.mark.parametrize("name", ["gwn", "stt", "stt_both"])
def test_overfits_a_few_batches(name, data):
    torch.manual_seed(0)
    cfg = config(name)
    model = Forecaster({**cfg["model"], "dropout": 0.0}, N, data.d.adj, data.scaler)
    opt = torch.optim.Adam(model.parameters(), lr=5e-3)
    inputs, y = data.get("train", torch.from_numpy(data.d.t_train[200:3800:150]))
    losses = []
    for _ in range(150):
        opt.zero_grad()
        loss = T.masked_mae_torch(model(inputs), y)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < 0.5 * losses[0] and losses[-1] < 1.7      # the noise alone gives about 1.6


@pytest.mark.parametrize("name", ["gwn", "stt_both"])
def test_resumed_run_equals_uninterrupted_run(name, data, tmp_path):
    cfg, quiet = config(name, epochs=3, batch_size=16), lambda m: None
    whole = T.train(cfg, 1, data, tmp_path / "a", max_batches=6, log=quiet)
    assert T.train(cfg, 1, data, tmp_path / "b", max_batches=6, stop_after=2, log=quiet) is None
    parts = T.train(cfg, 1, data, tmp_path / "b", max_batches=6, log=quiet)
    assert whole["val"] == parts["val"] and whole["best_epoch"] == parts["best_epoch"]
    a, b = (torch.load(tmp_path / r / "last.pt", weights_only=True)["model"] for r in "ab")
    assert all(torch.equal(a[k], b[k]) for k in a)
    model = T.load_run(tmp_path / "a", data=data)
    again = T.predict(model, data, "val", limit=6 * T.EVAL_BATCH)            # the same shortened validation
    assert T.horizon_table(again, T.targets(data, "val", 6 * T.EVAL_BATCH)) == whole["val"]
    assert T.predict(model, data, "val").shape == (len(data.anchors["val"]), N, 12)


def test_early_stop_time_limit_and_nan(data, tmp_path):
    quiet = {"max_batches": 2, "log": lambda m: None}
    stopped = T.train(config("stt", lr=0.0, epochs=9, patience=2), 1, data, tmp_path / "early", **quiet)
    assert (stopped["stop_reason"], stopped["epochs_run"], stopped["best_epoch"]) == ("early_stop", 3, 1)
    limited = T.train(config("stt", epochs=9, max_minutes=0), 1, data, tmp_path / "time", **quiet)
    assert (limited["stop_reason"], limited["epochs_run"]) == ("time_limit", 1)
    with pytest.raises(FloatingPointError):
        T.train(config("stt", clip=float("nan"), epochs=2), 1, data, tmp_path / "nan", **quiet)
    assert not (tmp_path / "nan" / "metrics.json").exists()


def test_hidden_sensors_reach_every_model_as_missing(data):
    model = make("gwn", data)
    hidden = np.zeros((len(data.anchors["val"]), N), bool)
    base = T.predict(model, data, "val")
    assert np.array_equal(base, T.predict(model, data, "val", hidden))
    hidden[:, 2] = True
    assert not np.allclose(base, T.predict(model, data, "val", hidden))
    inputs, _ = data.get("val", anchors_of(data), torch.ones(1, 1, N, dtype=torch.bool))
    assert (inputs["observed"] == 0).all() and torch.allclose(inputs["speed"], torch.tensor(data.scaled_zero))
