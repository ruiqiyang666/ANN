"""Trusted lifecycle checkpoint loading and lifespan prediction."""

import torch
import numpy as np
from pathlib import Path
from networks.lifetime import LifetimeNet


class LifetimePredictor:
    def __init__(self, folder):
        self.path = Path(folder) / "lifetime.pt"
        self.stamp = None

    def predict(self, flat, history):
        stamp = self.path.stat().st_mtime_ns
        if stamp != self.stamp:
            self.c = torch.load(self.path, map_location="cpu", weights_only=True)
            c = self.c
            self.net = LifetimeNet(c["width"], c["kind"], c["bins"])
            self.net.load_state_dict(c["state_dict"])
            self.net.eval()
            self.stamp = stamp
        c = self.c
        h = np.clip((np.asarray(history) - c["history_mean"]) / c["history_std"], -12, 12).astype(
            np.float32
        )
        x = np.c_[flat, h[None]] if c["history"] else flat
        with torch.inference_mode():
            raw, acts = self.net(torch.tensor(x), trace=True)
        values = np.maximum(0, raw.numpy()[0] * c["scales"])
        values[2] = min(100, values[2])
        acts = acts[1:]
        names = ["历史表征", "隐藏层", "寿命输出"]
        graph = {
            "layers": [{"name": name, "units": a.shape[1]} for name, a in zip(names, acts)],
            "connections": [
                {"from": i, "to": i + 1, "weights": layer.weight.detach().numpy().tolist()}
                for i, layer in enumerate([self.net.hidden2, self.net.output])
            ],
        }
        return (
            values,
            c,
            graph,
            [{"name": name, "values": a[0].numpy().tolist()} for name, a in zip(names, acts)],
        )
