"""Batch and constant-memory causal lifecycle history features."""

import numpy as np
from domain.contract import NUMERIC, ENERGIZED

HISTORY_NAMES = (
    ["observed_hours", "energized_hours", "completed_parts", "baseline_samples"]
    + [f"ema300_{k}" for k in NUMERIC]
    + [f"ema1800_{k}" for k in NUMERIC]
    + [f"drift_{k}" for k in NUMERIC]
)


def history_features(frame, indices=None):
    """Every row depends only on its prefix; initial baseline freezes after 240 arc samples."""
    active = frame.operation_state.isin(ENERGIZED).to_numpy()
    n = len(frame)
    count = np.cumsum(active)
    x = frame[NUMERIC].astype(float)
    masked = x.where(np.broadcast_to(active[:, None], x.shape))
    short = masked.ewm(alpha=2 / 301, adjust=False, ignore_na=True).mean().fillna(0).to_numpy()
    long = masked.ewm(alpha=2 / 1801, adjust=False, ignore_na=True).mean().fillna(0).to_numpy()
    initial = active & (count <= 240)
    baseline = (
        np.cumsum(x.to_numpy() * initial[:, None], axis=0)
        / np.maximum(np.cumsum(initial), 1)[:, None]
    )
    st = frame.operation_state.to_numpy()
    parts = np.cumsum((st == "powder_clear") & np.r_[False, st[:-1] == "spraying"])
    z = np.column_stack(
        [
            np.arange(1, n + 1) / 3600,
            count / 3600,
            parts,
            np.minimum(count, 240) / 240,
            short,
            long,
            short - baseline,
        ]
    ).astype(np.float32)
    return z if indices is None else z[indices]


class HistoryState:
    """Constant-memory online equivalent; reset on stream gaps/replacement."""

    def __init__(self):
        self.n = 0
        self.arc = 0
        self.parts = 0
        self.previous = None
        self.sum = np.zeros(19)
        self.short = np.zeros(19)
        self.long = np.zeros(19)

    def step(self, row):
        self.n += 1
        state = row["operation_state"]
        x = np.array([row[k] for k in NUMERIC], float)
        if state in ENERGIZED:
            self.arc += 1
            if self.arc <= 240:
                self.sum += x
            if self.arc == 1:
                self.short = x.copy()
                self.long = x.copy()
            else:
                self.short += (x - self.short) * 2 / 301
                self.long += (x - self.long) * 2 / 1801
        self.parts += int(state == "powder_clear" and self.previous == "spraying")
        self.previous = state
        return np.r_[
            self.n / 3600,
            self.arc / 3600,
            self.parts,
            min(self.arc, 240) / 240,
            self.short,
            self.long,
            self.short - self.sum / max(min(self.arc, 240), 1),
        ].astype(np.float32)
