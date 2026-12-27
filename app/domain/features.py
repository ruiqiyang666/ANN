"""Causal statistics for the current 60-second input window."""

import numpy as np
from domain.contract import NUMERIC, STATES


def feature_rows(frame, indices=None):
    """Exactly causal 60 s, no target/ID/future/replacement/diagnostic-message input."""
    n = len(frame)
    idx = np.arange(59, n) if indices is None else np.asarray(indices)
    idx = idx[idx >= 59]
    a = frame[NUMERIC].to_numpy(float)
    windows = a[idx[:, None] - np.arange(59, -1, -1)]
    st = frame["operation_state"].to_numpy()
    changed = np.r_[True, st[1:] != st[:-1]]
    start = np.maximum.accumulate(np.where(changed, np.arange(n), 0))
    # Operational message flag is safe; fault/error text never becomes a feature.
    msgs = frame["machine_message"].fillna("").astype(str)
    msg_state = msgs.str.startswith("SIM_STATE_").to_numpy()[idx].astype(float)
    feature = np.column_stack(
        [
            a[idx],
            windows.mean(1),
            windows.std(1),
            (windows[:, -1] - windows[:, 0]) / 59,
            *[(st[idx] == s).astype(float) for s in STATES],
            np.minimum(idx - start[idx], 600),
            msg_state,
        ]
    )
    return feature.astype(np.float32)
