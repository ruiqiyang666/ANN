"""Annotation-backed sample evidence; never infer product boundaries or failures."""

import numpy as np
import pandas as pd

from domain.real_contract import REAL_FIELDS, load_annotation_notes


def annotation_catalog(source, rules):
    notes = {row["field"]: row for row in load_annotation_notes(source)}
    fields = {row["key"]: row for row in REAL_FIELDS}
    return [dict(rule | notes[rule["field"]],
                 name=fields[rule["field"]]["name"], unit=fields[rule["field"]]["unit"],
                 basis="product_mean" if "平均值" in notes[rule["field"]]["note"] else "powder_alarm")
            for rule in rules if rule["field"] in notes]


def sample_episodes(frame, rules):
    """Split evidence by direction, eligibility and exact one-second continuity.

    Query the requested window before calling: statistics then describe only its
    visible samples. Duplicate timestamps also split runs, preserving provenance.
    """
    if frame.empty:
        return []
    timestamps = frame.timestamp.astype("int64").to_numpy()
    rows = []
    for rule in rules:
        key = rule["field"]
        values = frame[key].to_numpy(dtype=float)
        eligible = frame[rule["scope"]].to_numpy(dtype=bool) & np.isfinite(values)
        for direction, limit in (("low", rule["low"]), ("high", rule["high"])):
            if limit is None:
                continue
            indices = np.flatnonzero(eligible & ((values < limit) if direction == "low" else (values > limit)))
            if not len(indices):
                continue
            breaks = np.flatnonzero((np.diff(indices) != 1) |
                                    (np.diff(timestamps[indices]) != 1_000_000_000)) + 1
            for selected in np.split(indices, breaks):
                first, last = frame.iloc[selected[0]], frame.iloc[selected[-1]]
                samples = values[selected]
                rows.append(dict(
                    field=key, direction=direction, limit=float(limit),
                    basis=rule["basis"], source=rule["source"],
                    start=pd.Timestamp(first.timestamp).isoformat(timespec="seconds"),
                    end=pd.Timestamp(last.timestamp).isoformat(timespec="seconds"),
                    count=int(len(selected)), min=float(samples.min()), max=float(samples.max()),
                    mean=float(samples.mean()),
                    start_file=first.source_file, start_row=int(first.source_row),
                    end_file=last.source_file, end_row=int(last.source_row),
                    product_result=None,
                ))
    return sorted(rows, key=lambda row: (row["start"], row["field"], row["direction"]))
