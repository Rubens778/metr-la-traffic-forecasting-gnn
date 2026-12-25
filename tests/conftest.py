"""Shared by all tests: one CPU thread, and a small synthetic data set with fake finished runs for the evaluation."""
import json

import numpy as np
import pandas as pd
import pytest
import torch

import train as T
from src.data import MetrLA, fit_scaler
from src.features import build_features
from src.models import Batches

torch.set_num_threads(1)


@pytest.fixture(scope="session")
def small_batches():
    """Function (include_test) -> Batches for 6 sensors and 3 weeks of invented speeds with 5% missing readings."""
    rng = np.random.default_rng(0)
    index = pd.date_range("2012-03-01", periods=21 * 288, freq="5min")
    hour = (index.hour + index.minute / 60).to_numpy()
    speed = 60 - 25 * np.exp(-((hour - 17) ** 2) / 4)[:, None] * rng.uniform(0.5, 1.2, 6) + rng.normal(0, 2, (len(index), 6))
    speed[rng.random(speed.shape) < 0.05] = 0
    speed = speed.astype(np.float32)
    anchors = np.arange(11, len(index) - 12)
    a, b = round(0.7 * len(anchors)), round(0.8 * len(anchors))
    train, val, test = anchors[:a], anchors[b - 150:b], anchors[b:b + 400]          # few windows, to be quick
    d = MetrLA(speed, (hour / 24).astype(np.float32), index, list(range(6)), np.eye(6, dtype=np.float32),
               train, val, test, fit_scaler(speed, train))
    features = build_features(d)
    return lambda include_test: Batches(d, features, "cpu", include_test)


@pytest.fixture(scope="session")
def fake_runs(small_batches, tmp_path_factory):
    """Run folders written by train.py itself: one epoch on 32 windows, then relabelled with the full number of epochs."""
    runs, data = tmp_path_factory.mktemp("made") / "runs", small_batches(False)
    data.anchors["train"] = data.anchors["train"][::100][:32]
    for config in ("gwn", "stt", "stt_profile"):
        for seed in (1, 2):
            cfg, folder = T.load_config(config), runs / f"{config}_seed{seed}"
            T.train({**cfg, "train": {**cfg["train"], "epochs": 1}}, seed, data, folder, log=lambda m: None)
            content = json.loads((folder / "config.json").read_text(encoding="utf-8"))
            content["train"]["epochs"] = cfg["train"]["epochs"]
            (folder / "config.json").write_text(json.dumps(content), encoding="utf-8")
    return runs
