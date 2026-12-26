"""Read the immutable split and build causal clock, product and history inputs."""
from dataclasses import dataclass
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("v5_features", HERE.parent / "v5/features.py")
v5 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v5)

KEYS = v5.KEYS
SEQUENCE = [
    "Voltage", "Power", "Current", "active_feedrate", "active_pressure",
    "Cooling_water_flow", "outlet_minus_inlet_temp", "Argon",
    "voltage_product_last", "station_is_2",
]
WINDOWS = {"10m_12h": ((10, 60), (12, 3600)), "30m_48h": ((15, 120), (24, 7200))}
CLOCKS = [
    "since_first_observation_h", "observed_power_on_h", "observed_processing_h",
    "unobserved_power_h", "published_products_so_far", "powered_share_24h",
    "powered_share_72h", "processing_share_24h", "power_coverage_24h",
    "power_run_elapsed_s",
]
LONG_SUMMARIES = [f"{c}_{h}h" for c in ("Voltage", "Power", "voltage_product_last") for h in (6, 24)]
VIEWS = {
    "v5_voltage": v5.FEATURES["voltage_trend"],
    "usage": CLOCKS,
    "full": list(dict.fromkeys(v5.FEATURES["multisensor"] + CLOCKS + LONG_SUMMARIES)),
}
TRAIN = tuple(f"L{i:03}" for i in range(7))
ROLES = {"train": TRAIN, "validation": ("L008", "L009"), "test": ("L012", "L014"),
         "latest_observation": ("L016", "L017")}
SECOND_FIELDS = KEYS + ["Current", "Power", "Station_1", "Station_2"]
LEAD = 20.
HOUR = 3600


@dataclass
class Inputs:
    x: pd.DataFrame
    y: pd.DataFrame
    audit: pd.DataFrame
    sequence: dict

    def select(self, ids):
        mask = self.y.cycle_id.isin(ids).to_numpy()
        return Inputs(self.x.loc[mask].reset_index(drop=True), self.y.loc[mask].reset_index(drop=True),
                      self.audit.loc[self.audit.cycle_id.isin(ids)].copy(),
                      {k: tuple(v[mask] for v in vs) for k, vs in self.sequence.items()})


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_metadata(dataset):
    split = json.loads((dataset / "split.json").read_text("utf-8"))
    for role, ids in ROLES.items():
        got = split["out_of_time_observation_cycles"] if role == "latest_observation" else split["splits"][role]
        if tuple(got) != ids:
            raise ValueError(f"Unexpected partition for {role}")
    events = pd.read_csv(dataset / "events.csv", parse_dates=["event_at", "countdown_zero_at"])
    if (split["target_event"] != "first_product_start_of_reviewed_terminal_low_voltage_run"
            or split["lead_minutes"] != LEAD or events.cycle_id.duplicated().any()
            or not events.countdown_zero_at.eq(events.event_at - pd.Timedelta(minutes=LEAD)).all()
            or not events[["first_mean_v", "second_mean_v"]].lt(51).all().all()
            or any(set(events.loc[events.split.eq(role), "cycle_id"]) != set(ROLES[role])
                   for role in ("train", "validation", "test"))):
        raise ValueError("The event catalogue does not match the frozen target")
    return events.set_index("cycle_id")


def verify_snapshot(dataset):
    proof = json.loads((dataset / "verification.json").read_text("utf-8"))
    mismatches = [name for name, h in proof["files"].items() if digest(dataset / name) != h]
    if mismatches or not proof["passed"]:
        raise ValueError(f"Modified V5 dataset files: {mismatches}")
    return proof["files"]


def segment_windows(x, width, count, fields):
    """Window means in elapsed, nonoverlapping bins ending at the decision."""
    shape = (len(x), count, len(fields))
    out = np.full(shape, np.nan, dtype=np.float32)
    offsets = width * np.arange(count, -1, -1)
    for _, rows in x.groupby("segment_id", sort=False):
        t = v5.seconds(rows.timestamp)
        edges = t.searchsorted(t[:, None] - offsets, side="right")
        value = rows[fields].to_numpy(dtype=float)
        valid = np.isfinite(value)
        sums = np.vstack((np.zeros(len(fields)), np.cumsum(np.where(valid, value, 0.), axis=0)))
        counts = np.vstack((np.zeros(len(fields), dtype=int), np.cumsum(valid, axis=0)))
        n = np.diff(counts[edges], axis=1)
        out[rows.index] = np.diff(sums[edges], axis=1) / np.where(n, n, np.nan)
    return out


def cycle_inputs(x, y, p, s, terminal, sequences):
    s = s.sort_values("timestamp").reset_index(drop=True)
    x = x.reset_index(drop=True)
    t, at = v5.seconds(s.timestamp), v5.seconds(x.timestamp)
    ix = t.searchsorted(at)
    seg = s.segment_id.to_numpy()
    if (np.any(np.diff(t) <= 0) or np.any(np.diff(at) <= 0) or np.any(ix >= len(t))
            or not np.array_equal(at, t[ix]) or not np.array_equal(x.segment_id, seg[ix])):
        raise ValueError("Anchor must match its own ordered cycle and segment")
    features = v5.make_features(x, p, s)
    if 'power_known' in s:
        power_known, powered = s.power_known, s.powered
        stations_known, processing = s.stations_known, s.processing
    else:
        power_known = np.isfinite(s.Current) & np.isfinite(s.Power)
        powered = power_known & s.Current.gt(100) & s.Power.gt(5)
        stations_known = s[["Station_1", "Station_2"]].notna().all(axis=1)
        processing = powered & (s.Station_1.abs().gt(50) | s.Station_2.abs().gt(50))
    power_acc, process_acc, known_acc = [
        np.r_[0, arr.to_numpy(dtype=np.int64).cumsum()] for arr in (powered, processing, power_known)
    ]
    np.testing.assert_allclose(features.observed_power_on_h, power_acc[ix + 1] / HOUR,
                               rtol=1e-6, atol=1e-6)
    age = at - t[0] + 1
    features["since_first_observation_h"] = age / HOUR
    features["observed_processing_h"] = process_acc[ix + 1] / HOUR
    completed = p.loc[p.label_valid.eq(1)]
    pub = np.sort(np.maximum(v5.seconds(completed.label_available_at),
                             v5.seconds(completed.end) + v5.PUBLICATION_BUFFER_S))
    features["published_products_so_far"] = pub.searchsorted(at, side="right")
    for hours in (24, 72):
        left = t.searchsorted(at - hours * HOUR, side="right")
        observed = known_acc[ix + 1] - known_acc[left]
        still = np.where(observed > 0, observed, np.nan)
        features[f"powered_share_{hours}h"] = (power_acc[ix + 1] - power_acc[left]) / still
        if hours == 24:
            features["power_coverage_24h"] = observed / HOUR
            features["processing_share_24h"] = (process_acc[ix + 1] - process_acc[left]) / still
    for hours in (6, 24):
        fields = ["Voltage", "Power", "voltage_product_last"]
        features[[f"{c}_{hours}h" for c in fields]] = segment_windows(features, hours * HOUR, 1, fields)[:, 0, :]
    seq = {name: tuple(segment_windows(features, width, n, SEQUENCE) for n, width in config)
           for name, config in WINDOWS.items()} if sequences else {}
    duration = (t[-1] - t[0] + 1) / HOUR
    y = y.reset_index(drop=True).copy()
    y["remaining_observed_power_minutes"] = np.nan
    if pd.notna(terminal):
        event = v5.seconds([terminal])[0]
        ep = t.searchsorted(event)
        if ep == len(t) or t[ep] != event:
            raise ValueError("Review endpoint missing from seconds grid")
        delta = event - at
        np.testing.assert_allclose(y.loc[y.status.eq(1), "minutes_to_event"], delta[y.status.eq(1)] / 60.,
                                   rtol=1e-6)
        eligible = y.status.eq(1).to_numpy() & (seg[ix] == seg[ep])
        # Left-closed physical interval [decision, T), with the true T withheld from features.
        eligible &= (known_acc[ep] - known_acc[ix]) >= .995 * delta
        y.loc[eligible, "remaining_observed_power_minutes"] = (power_acc[ep] - power_acc[ix[eligible]]) / 60.
    cuts = s.timestamp.diff().dt.total_seconds().fillna(1).sub(1).clip(lower=0)
    row = dict(cycle_id=x.cycle_id.iat[0], first_observed=s.timestamp.iat[0], last_observed=s.timestamp.iat[-1],
               terminal_at=terminal, calendar_h=duration, recorded_h=len(s) / HOUR,
               absent_h=cuts.sum() / HOUR, largest_gap_h=cuts.max() / HOUR,
               segments=s.segment_id.nunique(), powered_h=power_acc[-1] / HOUR,
               power_known_h=known_acc[-1] / HOUR, processing_h=process_acc[-1] / HOUR,
               station_known_h=stations_known.sum() / HOUR, published_products=len(completed),
               exact_rows=int(y.status.eq(1).sum()), censored_rows=int(y.status.eq(2).sum()),
               unlabelled_rows=int(y.status.eq(0).sum()), powered_exact_rows=int(y.remaining_observed_power_minutes.notna().sum()),
               max_exact_remaining_h=y.minutes_to_event.max() / 60.,
               max_lower_bound_h=y.minutes_to_event_lower_bound.max() / 60.)
    return features, y, row, seq


def load_role(dataset, role, events, sequences=True):
    folder = dataset / role
    x, y = [pd.read_parquet(folder / f"{name}.parquet").sort_values(["cycle_id", "timestamp"]).reset_index(drop=True)
            for name in ("X", "y")]
    if x[KEYS].duplicated().any() or not x[KEYS].equals(y[KEYS]) or set(x.cycle_id) != set(ROLES[role]):
        raise ValueError(f"Input keys do not agree for {role}")
    products = pd.read_parquet(folder / "products.parquet", columns=v5.PRODUCT_FIELDS)
    results = []
    for cid, sub in x.groupby("cycle_id", sort=False):
        s = pd.read_parquet(folder / "seconds.parquet", columns=SECOND_FIELDS, filters=[("cycle_id", "=", cid)])
        t = events.at[cid, "event_at"] if cid in events.index else pd.NaT
        results.append(cycle_inputs(sub, y.loc[sub.index], products.loc[products.cycle_id.eq(cid)], s, t, sequences))
    return Inputs(pd.concat([r[0] for r in results], ignore_index=True),
                  pd.concat([r[1] for r in results], ignore_index=True),
                  pd.DataFrame([r[2] for r in results]).assign(split=role),
                  {name: tuple(np.concatenate([r[3][name][i] for r in results]) for i in range(2))
                   for name in WINDOWS} if sequences else {})
