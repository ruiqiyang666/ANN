"""Piecewise-linear lifetime and health network definitions."""

import torch
from torch import nn
from torch.nn import functional as F


class LifetimeNet(nn.Module):
    def __init__(self, width, kind="residual", bins=None, outputs=3):
        super().__init__()
        self.kind = kind
        self.register_buffer(
            "bins", torch.tensor(bins, dtype=torch.float32) if bins is not None else torch.empty(0)
        )
        dim = width if kind == "residual" else width * 8
        self.hidden1 = nn.Linear(dim, 192)
        self.hidden2 = nn.Linear(192, 96)
        self.output = nn.Linear(96, outputs)

    def forward(self, x, trace=False):
        z = (
            x
            if self.kind == "residual"
            else (
                (x[:, :, None] - self.bins[:, :-1])
                / (self.bins[:, 1:] - self.bins[:, :-1]).clamp_min(0.02)
            )
            .clamp(0, 1)
            .flatten(1)
        )
        a = F.silu(self.hidden1(z))
        b = F.silu(self.hidden2(a))
        o = self.output(b)
        return (o, [z, a, b, o]) if trace else o
