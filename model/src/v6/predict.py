"""Generate as-of forecasts from observed X, seconds and published products without y."""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from data import HERE, KEYS, SECOND_FIELDS, Inputs, cycle_inputs, v5
from evaluation import replay
from experiment import forecast

OUTPUT = KEYS + [
    "predicted_minutes_to_event", "predicted_event_at", "suggested_notification_at",
    "notification_delta_minutes", "display_countdown_minutes", "event_at_representable",
    "at_zero", "alarm_triggered", "alarm_active",
]


def run(directory, artifact, as_of):
    compact = (directory / "state_1s.parquet").is_file()
    x = pd.read_parquet(directory / ("X_10s.parquet" if compact else "X.parquet")).sort_values(["cycle_id", "timestamp"])
    if as_of is not None:
        x = x.loc[x.timestamp.le(as_of)]
    if x.empty or x[KEYS].duplicated().any():
        raise ValueError("No decisions at this cutoff, or duplicate decision keys")
    products = pd.read_parquet(directory / "products.parquet", columns=v5.PRODUCT_FIELDS)
    frames = []
    for cid, group in x.groupby("cycle_id", sort=False):
        cut = group.timestamp.max()
        s = pd.read_parquet(directory / ("state_1s.parquet" if compact else "seconds.parquet"),
                            columns=None if compact else SECOND_FIELDS,
                            filters=[("cycle_id", "=", cid), ("timestamp", "<=", cut)])
        p = products.loc[products.cycle_id.eq(cid) & products.label_available_at.le(cut)]
        y = group[KEYS].assign(status=0, minutes_to_event=np.nan, minutes_to_event_lower_bound=np.nan)
        xx, yy, audit, seq = cycle_inputs(group, y, p, s, pd.NaT, "members" in artifact)
        ready = Inputs(xx, yy, pd.DataFrame([audit]), seq)
        frames.append(replay(yy, *forecast(artifact, ready))[OUTPUT])
    return pd.concat(frames, ignore_index=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True, help="Directory with X, seconds and products parquet")
    parser.add_argument("--model", type=Path, default=HERE / "results/model.joblib")
    parser.add_argument("--as-of", type=pd.Timestamp, help="Inclusive local Beijing timestamp")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.as_of is not None and args.as_of.tz is not None:
        parser.error("--as-of must be a timezone-naive Beijing timestamp")
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.set_num_threads(4)
    selected = joblib.load(args.model)
    if selected["lead_minutes"] != 20.:
        raise ValueError("Unexpected notification lead")
    rows = run(args.inputs, selected["model"], args.as_of)
    if args.out.suffix.lower() == ".csv":
        rows.to_csv(args.out, index=False, encoding="utf-8-sig")
    else:
        rows.to_parquet(args.out, index=False, compression="zstd")
    print(f"{selected['candidate']}: {len(rows)} as-of forecasts")
