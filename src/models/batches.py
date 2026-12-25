"""Builds model inputs and targets directly on the training device from the full series."""
import numpy as np
import torch

from src.data import HORIZON, SEQ_LEN, load_metr_la
from src.features import build_features


class Batches:
    """Input windows t-11 .. t and targets t+1 .. t+12 for anchors t of one split.

    Without `include_test` the arrays are cut after the last validation target, so training cannot reach the test
    period. (The first 11 test windows share a few target rows with validation, as in the standard DCRNN split.)
    """

    def __init__(self, d, f, device="cpu", include_test=False):
        end = len(d.speed) if include_test else d.t_val[-1] + HORIZON + 1

        def put(a):
            return torch.from_numpy(np.ascontiguousarray(a[:end])).to(device)

        self.d, self.device, self.scaler = d, torch.device(device), d.scaler
        self.anchors = {"train": d.t_train, "val": d.t_val}
        if include_test:
            self.anchors["test"] = d.t_test
        self.target = put(d.speed)                                        # mph, 0 = missing
        self.speed, self.observed = put(f.speed_scaled), put(f.observed)
        self.time_in_day, self.slot, self.day = put(f.time_in_day), put(f.slot_in_day), put(f.day_of_week)
        self.profile = {"train": put(f.profile_for_split("train"))}       # leaves out the window's own week
        self.profile["val"] = self.profile["test"] = put(f.profile_for_split("val"))
        self.scaled_zero = float(d.scaler.transform(0.0))
        self.in_rows = torch.arange(-SEQ_LEN + 1, 1, device=device)
        self.out_rows = torch.arange(1, HORIZON + 1, device=device)

    def get(self, split, anchors, hidden=None):
        """Returns (inputs, target). `hidden`: boolean, broadcastable to (B, 12, N); True = pretend it is missing."""
        rows = anchors[:, None] + self.in_rows
        future = anchors[:, None] + self.out_rows
        speed, observed = self.speed[rows], self.observed[rows]
        if hidden is not None:
            speed = speed.masked_fill(hidden, self.scaled_zero)           # what a lost reading looks like in the data
            observed = observed.masked_fill(hidden, 0.0)
        profile = self.profile[split]
        inputs = {"speed": speed, "observed": observed, "time_in_day": self.time_in_day[rows],
                  "slot": self.slot[rows], "day": self.day[rows],
                  "profile_in": self.scaler.transform(profile[rows]),
                  "profile_out": profile[future].transpose(1, 2)}         # (B, N, 12), known in advance
        return inputs, self.target[future].transpose(1, 2)


def load_batches(device="cpu", include_test=False):
    """METR-LA ready for training (default) or, with include_test, for the one final evaluation."""
    d = load_metr_la()
    return Batches(d, build_features(d), device, include_test)


def random_hiding(b, n, cfg, generator):
    """Training-time hiding for `missing_aware`: (b, 12, n) boolean, True = hide.

    With probability p_sensors a window loses a random share (up to max_sensor_share) of its sensors for the whole
    hour. Independently, with probability p_block all sensors are lost for a block of 1-12 steps, because most gaps
    in METR-LA are network-wide outages.
    """
    def rand(*shape):
        return torch.rand(shape, generator=generator, device=generator.device)

    share = rand(b, 1) * cfg["max_sensor_share"] * (rand(b, 1) < cfg["p_sensors"])
    sensors = rand(b, n) < share
    start, length = (rand(2, b, 1) * SEQ_LEN).long()
    steps = torch.arange(SEQ_LEN, device=generator.device)
    block = (steps >= start) & (steps <= start + length) & (rand(b, 1) < cfg["p_block"])
    return sensors[:, None, :] | block[:, :, None]
