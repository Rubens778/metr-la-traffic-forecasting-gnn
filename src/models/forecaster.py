"""Backbone plus the two ideas of this project. Each idea is one switch, so the four combinations are ablations.

Idea 1, `profile_residual`: the forecast is a correction added to the sensor's weekly profile P at the TARGET time,

    y(t+h) = mean + std * r_h + g_h * (P(t+h) - mean),   0 < g_h < 1,

where the backbone outputs r and g for every sensor and horizon. g starts at 0.5 everywhere. If g is 0 this is the
plain backbone. The training profile leaves out the target's own week, so it is slightly LOW when the target is high.
A network free to use a negative weight could exploit that; the sigmoid forbids it.

Idea 2, `missing_aware`: missing inputs are replaced by the profile instead of 0 mph, the backbone gets an
observed/missing flag (as in GRU-D, Che et al. 2018, https://arxiv.org/abs/1606.01865), and training randomly hides
more sensors and time blocks (`random_hiding`). The loss still covers every real target.
"""
import torch
import torch.nn as nn

from src.data import HORIZON, SEQ_LEN, double_transition
from src.models.graph_wavenet import GraphWaveNet
from src.models.st_transformer import STTransformer


class Forecaster(nn.Module):
    """Maps an input dictionary from `Batches.get` to mph forecasts of shape (B, N, 12)."""

    def __init__(self, cfg, num_nodes, adj, scaler):
        super().__init__()
        cfg = dict(cfg)
        self.kind = cfg.pop("backbone")
        self.profile_residual = cfg.pop("profile_residual")
        self.missing_aware = cfg.pop("missing_aware")
        self.day_channel = cfg.pop("day_channel", False)       # Graph WaveNet only; the transformer always embeds it
        self.mean, self.std = scaler.mean, scaler.std
        out_dim = HORIZON * (2 if self.profile_residual else 1)
        extra = int(self.missing_aware)
        if self.kind == "graph_wavenet":
            supports = [torch.from_numpy(a) for a in double_transition(adj)]
            self.backbone = GraphWaveNet(num_nodes, supports, in_dim=2 + self.day_channel + extra, out_dim=out_dim, **cfg)
            last = self.backbone.end_conv_2
        elif self.kind == "st_transformer":
            self.backbone = STTransformer(num_nodes, in_dim=1 + extra, out_dim=out_dim, steps=SEQ_LEN, **cfg)
            last = self.backbone.head
        else:
            raise ValueError(f"unknown backbone {self.kind!r}")
        if self.profile_residual:                              # g = sigmoid(0) = 0.5 before training
            with torch.no_grad():
                last.weight[HORIZON:] = 0
                last.bias[HORIZON:] = 0

    def _apply(self, fn, *args, **kwargs):
        super()._apply(fn, *args, **kwargs)
        if self.kind == "graph_wavenet":                       # fixed matrices are a plain list in the original port
            self.backbone.supports = [fn(a) for a in self.backbone.supports]
        return self

    def forward(self, inp, return_gate=False):
        speed, observed = inp["speed"], inp["observed"]        # (B, T, N)
        if self.missing_aware:
            speed = torch.where(observed > 0, speed, inp["profile_in"])
        channels = [speed]
        if self.kind == "graph_wavenet":
            channels.append(inp["time_in_day"][:, :, None].expand_as(speed))
            if self.day_channel:
                channels.append((inp["day"] / 7)[:, :, None].expand_as(speed))
        if self.missing_aware:
            channels.append(observed)
        if self.kind == "graph_wavenet":
            out = self.backbone(torch.stack(channels, 1).transpose(2, 3).contiguous())       # (B, C, N, T)
        else:
            out = self.backbone(torch.stack(channels, -1), inp["slot"], inp["day"])
        out = out.float()                                      # leave mixed precision before going back to mph
        pred = out[..., :HORIZON] * self.std + self.mean
        gate = None
        if self.profile_residual:
            gate = torch.sigmoid(out[..., HORIZON:])
            pred = pred + gate * (inp["profile_out"] - self.mean)
        return (pred, gate) if return_gate else pred
