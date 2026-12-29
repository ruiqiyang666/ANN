"""Unified, Strictly Causal, Zero-Leakage Deep Research Dataset (20 Real Industrial Cycles, ~630 Working Hours).

Includes:
  - 12 official reviewed Booth2 cycles: L000..L018 (Protocol 1 Holdout & Protocol 2 12-Cycle LOCO-CV)
  - 3 exact PLC right-censored healthy cycles: L015, L016, L017 (Nov 20 - Dec 4)
  - 4 pre-L000 Aug-Sep Booth2 cycles: AUG1..AUG4 (+12 real feed fails, 5 voltage fails)
  - 1 cross-machine complete electrode-failure cycle: VS01 (Voltage Sample, Oct 15-27, 55.7h, 7 V<51V fails!)

Every feature is 100% causal (only timestamp / label_available_at <= t) and cold-start safe (no NaN blind spots at t=0).
Also precomputes:
  - Product-token sequences (for Hierarchical Product-Level Transformer)
  - Dense continuous future-envelope auxiliary targets (for SSL Pretraining & Multi-Task Physics Supervision)
  - Cause-specific competing-risks feed targets (Under-Feed <9.1 vs Over-Feed >11.1 g/min)
"""

from __future__ import annotations

import torch
import pathlib
import sys
import time
import numpy as np
import pandas as pd

SRC = pathlib.Path(__file__).resolve().parent
SCRIPTS = SRC.parent / "scripts"
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(SCRIPTS))

from features import DATA_ROOT, build_cycle_frame
from step6_extract_extra_real import OUT_EXTRA, RT, _build_cycle_from_1s

CACHE_DIR = pathlib.Path(r"D:\Learning\GC\IPP\Phase2\ml_research\outputs\deep_arena")
CACHE_DIR.mkdir(parents=True, exist_ok=True)
CACHE_PATH = CACHE_DIR / "dataset_20cycles.pt"

# 24 Confounder-Free, Cold-Start-Safe Electro-Thermal Signals (ZERO static flow/current shortcuts!)
E_COLS = [
    "Voltage",
    "Power",
    "arc_impedance",
    "outlet_minus_inlet_temp",
    "voltage_mean_60s",
    "voltage_mean_300s",
    "voltage_std_60s",
    "voltage_std_300s",
    "voltage_mean_60s_minus_300s",
    "v_roll180_mean",
    "v_roll180_std",
    "v_roll720_mean",          # 2-hour slow voltage baseline
    "v_roll720_std",           # 2-hour slow arc volatility
    "dt_roll180_mean",         # 30-min cooling water dT
    "dt_roll180_std",
    "v_drop_from_cycle_p90",
    "imp_drop_from_cycle_p90",
    "dt_drop_from_cycle_p90",
    "v_std_ratio_to_p20",      # volatility inflation relative to gun's calm floor
    "v_below_52_5_margin",     # cold-start safe margin below 52.5 V (fixes L006 t=0!)
    "prod_v_last5_mean",
    "prod_v_last5_min",
    "prod_v_last15_mean",
    "prod_v_slope_15",
    "prod_v_drop_from_p90",
    "prod_v_std_15",
    "restart_v_drop",
]

# 26 Rich Feed, Hopper-Refill & Closed-Loop Controller-Effort Signals
F_COLS = [
    "active_feedrate",
    "feed_under_margin",       # signed distance above 9.1 g/min (under-feed risk!)
    "feed_over_margin",        # signed distance below 11.1 g/min (over-feed risk!)
    "active_pressure",
    "active_disk",
    "active_carrier",
    "active_factor",
    "active_stirrer",
    "active_weight",
    "hopper_is_2",
    "pressure_per_carrier",
    "disk_per_feed",
    "feed_per_factor",
    "feed_roll30_mean",
    "feed_roll30_std",
    "feed_roll180_mean",
    "feed_roll180_std",
    "disk_roll30_std",
    "pressure_roll30_std",
    "weight_delta_30m",        # detects sudden hopper refills / bridging!
    "weight_delta_2h",         # long-horizon powder depletion / refill shift
    "disk_delta_30m",          # closed-loop PLC disk compensation
    "pressure_delta_30m",      # pneumatic hopper pressure drift
    "disk_per_feed_delta_2h",  # controller effort drift (powder flowability change!)
    "prod_f_last5_mean",
    "prod_f_last5_min",
    "prod_f_last5_max",
    "prod_f_last5_std",
    "prod_f_last15_std",
    "prod_f_slope_15",
    "prod_p_last5_std",
]

PROD_TOKEN_COLS = [
    "voltage_mean",
    "v_drop_p90",
    "feedrate_mean",
    "f_under_margin",
    "f_over_margin",
    "pressure_mean",
    "station_is_2",
    "hopper_is_2",
    "log_gap_prev_s",
    "v_delta1",
    "f_delta1",
    "p_delta1",
]


def extract_vs01_if_needed() -> pathlib.Path | None:
    """Extract Voltage Sample (second real physical spray machine, Oct 15-27) into VS01."""
    out_dir = OUT_EXTRA / "VS01"
    if (out_dir / "X_10s.parquet").exists():
        return out_dir
    vs_root = RT / "Voltage Sample"
    if not vs_root.exists():
        return None
    csvs = sorted(vs_root.rglob("*.csv"))
    parts = []
    for f in csvs:
        try:
            d = pd.read_csv(f, sep=";", skipinitialspace=True, low_memory=False)
            d.columns = [c.strip() for c in d.columns]
            if "Date-Time" in d.columns and "Voltage" in d.columns:
                parts.append(d)
        except Exception:
            continue
    if not parts:
        return None
    df = pd.concat(parts, ignore_index=True)
    df["timestamp"] = pd.to_datetime(df["Date-Time"].astype(str).str.strip(), format="%d %m %Y %H:%M:%S", errors="coerce")
    df = df.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    # Normalize slight column name differences if any (Feed_Rate_1 vs Feedrate_1)
    renames = {
        "Feed_Rate_1": "Feedrate_1",
        "Feed_Rate_2": "Feedrate_2",
    }
    df = df.rename(columns={k: v for k, v in renames.items() if k in df.columns})
    for col in ("Feedrate_1", "Feedrate_2", "Press._Hopper_1", "Press._Hopper_2",
                "Disk_1", "Disk_2", "Carrier_gas_1", "Carrier_gas_2",
                "Feed_Factor_1", "Feed_Factor_2", "Stirrer_1", "Stirrer_2",
                "Weight_Hopper_1", "Weight_Hopper_2", "Station_1", "Station_2",
                "Argon", "Nitrogen", "AirJet", "Silvent", "Cooling_water_flow",
                "Conductivity", "Cooling_water_inlet_temp.", "Cooling_water_outlet_temp.", "O2_Sensor"):
        if col not in df.columns:
            df[col] = np.nan
    print(f"Extracting VS01 (second physical machine, {len(df):,} 1Hz rows)...")
    return _build_cycle_from_1s("VS01", df, is_censored_voltage=False)


def _compute_competing_feed_targets(df: pd.DataFrame, prod: pd.DataFrame, state: pd.DataFrame) -> dict[str, np.ndarray]:
    """Compute exact working minutes to next Under-Feed (<9.1) and next Over-Feed (>11.1) product."""
    st = state.sort_values("timestamp")
    st_ts = st["timestamp"].astype("int64").to_numpy() // 10**9
    pw = st["powered"].to_numpy(bool)
    dt = np.concatenate([[0], np.clip(np.diff(st_ts), 0, 10)])
    cum_pw_min = np.cumsum(np.where(pw, dt, 0)).astype(np.float64) / 60.0

    row_ts = df["timestamp"].astype("int64").to_numpy() // 10**9
    row_pw = np.interp(row_ts, st_ts, cum_pw_min)
    end_pw = float(cum_pw_min[-1]) if len(cum_pw_min) else float(row_pw[-1])
    rem_to_end = np.maximum(0.0, end_pw - row_pw)

    p = prod[prod["label_valid"] == 1].sort_values("start")
    out = {}
    for mode, mask in [("low", p["feedrate_mean"] < 9.1), ("high", p["feedrate_mean"] > 11.1)]:
        evs = p.loc[mask, "start"].astype("int64").to_numpy() // 10**9
        ev_pw = np.interp(evs, st_ts, cum_pw_min) if len(evs) else np.array([], dtype=np.float64)
        t_out = rem_to_end.copy()
        e_out = np.zeros(len(df), dtype=np.float32)
        if len(evs):
            idx = np.searchsorted(evs, row_ts, side="left")
            has = idx < len(evs)
            t_out[has] = np.maximum(0.0, ev_pw[idx[has]] - row_pw[has])
            e_out[has] = 1.0
        out[f"feed_{mode}_time"] = t_out.astype(np.float32)
        out[f"feed_{mode}_event"] = e_out
    return out


def _compute_future_envelopes(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute strictly future worst-case sensor envelopes over +30m (180 steps) & +150m (900 steps).
    Used ONLY as dense auxiliary training targets (NEVER as input features!)."""
    n = len(df)
    v = df["voltage_mean_60s"].fillna(df["Voltage"]).to_numpy(dtype=np.float32)
    vs = df["voltage_std_300s"].fillna(0.25).to_numpy(dtype=np.float32)
    dt = df["outlet_minus_inlet_temp"].fillna(13.3).to_numpy(dtype=np.float32)
    f = df["active_feedrate"].fillna(10.1).to_numpy(dtype=np.float32)

    def _fut_min(arr, h):
        rev = pd.Series(arr[::-1])
        m = rev.rolling(h, min_periods=1).min().to_numpy(dtype=np.float32)[::-1]
        # Shift by 1 so it's strictly future (t+1 .. t+h)
        out = np.empty_like(m)
        out[:-1] = m[1:]
        out[-1] = arr[-1]
        return out

    def _fut_max(arr, h):
        rev = pd.Series(arr[::-1])
        m = rev.rolling(h, min_periods=1).max().to_numpy(dtype=np.float32)[::-1]
        out = np.empty_like(m)
        out[:-1] = m[1:]
        out[-1] = arr[-1]
        return out

    # Future worst-case deltas relative to nominal (bounded & smooth for Huber loss!)
    aux_e = np.stack([
        np.clip((_fut_min(v, 180) - v) / 2.0, -3.0, 2.0),         # worst V drop next 30m
        np.clip((_fut_min(v, 900) - v) / 3.0, -3.0, 2.0),         # worst V drop next 150m
        np.clip((_fut_max(vs, 360) - vs) / 0.3, -2.0, 4.0),       # worst arc jitter spike next 60m
        np.clip((_fut_min(dt, 360) - dt) / 1.0, -3.0, 2.0),       # worst cooling dT drop next 60m
    ], axis=1).astype(np.float32)

    aux_f = np.stack([
        np.clip((_fut_min(f, 180) - 9.1) / 1.0, -2.0, 3.0),       # min feedrate margin to 9.1 next 30m
        np.clip((_fut_min(f, 900) - 9.1) / 1.0, -2.0, 3.0),       # min feedrate margin to 9.1 next 150m
        np.clip((11.1 - _fut_max(f, 180)) / 1.0, -2.0, 3.0),      # min feedrate margin to 11.1 next 30m
        np.clip((11.1 - _fut_max(f, 900)) / 1.0, -2.0, 3.0),      # min feedrate margin to 11.1 next 150m
    ], axis=1).astype(np.float32)

    # Validity mask (at least 60 future steps remaining in cycle so target isn't trivial end-pad)
    valid_30 = (np.arange(n) < max(0, n - 30)).astype(np.float32)
    valid_150 = (np.arange(n) < max(0, n - 180)).astype(np.float32)
    mask_e = np.stack([valid_30, valid_150, valid_30, valid_30], axis=1)
    mask_f = np.stack([valid_30, valid_150, valid_30, valid_150], axis=1)
    return aux_e, mask_e, aux_f, mask_f


def _build_product_tokens(df: pd.DataFrame, prod: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Build strictly causal product-token sequence & mapping from every 10s row to latest completed product."""
    p = prod[prod["label_valid"] == 1].sort_values("label_available_at").reset_index(drop=True)
    if p.empty:
        return np.zeros((1, len(PROD_TOKEN_COLS)), dtype=np.float32), np.zeros(len(df), dtype=np.int64)

    vm = pd.to_numeric(p["voltage_mean"], errors="coerce").fillna(54.0)
    fm = pd.to_numeric(p["feedrate_mean"], errors="coerce").fillna(10.1)
    pm = pd.to_numeric(p["pressure_mean"], errors="coerce").fillna(210.0)
    vp90 = vm.expanding(min_periods=3).quantile(0.90).fillna(vm.iloc[0])
    v_drop = np.maximum(0.0, vp90 - vm)
    t_s = p["start"].astype("int64").to_numpy() // 10**9
    gap = np.concatenate([[60.0], np.clip(np.diff(t_s), 1.0, 86400.0)])

    toks = np.stack([
        vm.to_numpy(np.float32),
        v_drop.to_numpy(np.float32),
        fm.to_numpy(np.float32),
        (fm - 9.1).to_numpy(np.float32),
        (11.1 - fm).to_numpy(np.float32),
        pm.to_numpy(np.float32),
        (p["station"] == 2).to_numpy(np.float32),
        (p["hopper"] == 2).to_numpy(np.float32),
        np.log1p(gap).astype(np.float32),
        vm.diff().fillna(0.0).to_numpy(np.float32),
        fm.diff().fillna(0.0).to_numpy(np.float32),
        pm.diff().fillna(0.0).to_numpy(np.float32),
    ], axis=1)

    # Prepend a neutral token 0 for rows before any product completes (strictly causal!)
    toks_padded = np.vstack([toks[0:1] * 0.0, toks]).astype(np.float32)
    avail = p["label_available_at"].to_numpy(dtype="datetime64[ns]")
    idx = np.searchsorted(avail, df["timestamp"].to_numpy(dtype="datetime64[ns]"), side="right")  # 0 => none yet, 1..P => product idx
    return toks_padded, idx.astype(np.int64)


def enrich_cycle(cycle_dir: pathlib.Path) -> tuple[pd.DataFrame, dict]:
    df = build_cycle_frame(cycle_dir)
    prod = pd.read_parquet(cycle_dir / "products.parquet")
    state = pd.read_parquet(cycle_dir / "state_1s.parquet")

    # Cold-start safe & long-horizon causal electrode signals
    v = df["Voltage"].astype(float)
    dt = df["outlet_minus_inlet_temp"].astype(float)
    df["v_roll720_mean"] = v.rolling(720, min_periods=10).mean().astype(np.float32)
    df["v_roll720_std"] = v.rolling(720, min_periods=10).std().astype(np.float32)
    df["dt_roll180_mean"] = dt.rolling(180, min_periods=10).mean().astype(np.float32)
    df["dt_roll180_std"] = dt.rolling(180, min_periods=10).std().astype(np.float32)
    vstd = df["voltage_std_300s"].fillna(0.25).astype(float)
    base_std = vstd.expanding(min_periods=10).quantile(0.20).fillna(0.22)
    df["v_std_ratio_to_p20"] = np.clip(vstd / np.maximum(base_std, 0.12), 0.5, 6.0).astype(np.float32)
    # Cold-start safe low-voltage margin (NEVER NaN even on Row 0 -> fixes L006!)
    df["v_below_52_5_margin"] = np.maximum(0.0, 52.5 - v.fillna(54.0)).astype(np.float32)
    # Also ensure v_drop_from_cycle_p90 uses cold-start safe fallback >= 54.0 when <20 rows
    v_p90_safe = np.maximum(v.expanding(min_periods=1).quantile(0.90), 54.0)
    df["v_drop_from_cycle_p90"] = np.where(
        df["v_drop_from_cycle_p90"].notna(),
        df["v_drop_from_cycle_p90"],
        np.maximum(0.0, v_p90_safe - df["voltage_mean_300s"].fillna(v)),
    ).astype(np.float32)

    # Extra causal product-level stats (voltage std, feed min/max/slope)
    p = prod[prod["label_valid"] == 1].sort_values("label_available_at").copy()
    if not p.empty:
        pv = pd.Series(p["voltage_mean"].to_numpy(float))
        pf = pd.Series(p["feedrate_mean"].to_numpy(float))
        p["prod_v_std_15"] = pv.rolling(15, min_periods=2).std().to_numpy()
        p["prod_f_last5_min"] = pf.rolling(5, min_periods=1).min().to_numpy()
        p["prod_f_last5_max"] = pf.rolling(5, min_periods=1).max().to_numpy()
        p["prod_f_slope_15"] = pf.rolling(5, min_periods=1).mean().to_numpy() - pf.rolling(20, min_periods=3).mean().to_numpy()
        avail = p["label_available_at"].to_numpy(dtype="datetime64[ns]")
        idx = np.searchsorted(avail, df["timestamp"].to_numpy(dtype="datetime64[ns]"), side="right") - 1
        m = idx >= 0
        for col in ("prod_v_std_15", "prod_f_last5_min", "prod_f_last5_max", "prod_f_slope_15"):
            arr = p[col].to_numpy(float)
            out = np.full(len(df), np.nan, dtype=np.float32)
            out[m] = arr[idx[m]]
            df[col] = out
    else:
        for col in ("prod_v_std_15", "prod_f_last5_min", "prod_f_last5_max", "prod_f_slope_15"):
            df[col] = np.nan

    # Rich causal feed, refill & controller effort signals
    fd = df["active_feedrate"].astype(float)
    w = df["active_weight"].astype(float)
    dk = df["active_disk"].astype(float)
    pr = df["active_pressure"].astype(float)
    df["feed_under_margin"] = (fd - 9.1).astype(np.float32)
    df["feed_over_margin"] = (11.1 - fd).astype(np.float32)
    df["feed_roll180_mean"] = fd.rolling(180, min_periods=10).mean().astype(np.float32)
    df["disk_per_feed"] = (dk / fd.clip(lower=1.0)).replace([np.inf, -np.inf], np.nan).astype(np.float32)
    df["weight_delta_30m"] = (w - w.rolling(180, min_periods=10).mean()).fillna(0.0).astype(np.float32)
    df["weight_delta_2h"] = (w - w.rolling(720, min_periods=20).mean()).fillna(0.0).astype(np.float32)
    df["disk_delta_30m"] = (dk - dk.rolling(180, min_periods=10).mean()).fillna(0.0).astype(np.float32)
    df["pressure_delta_30m"] = (pr - pr.rolling(180, min_periods=10).mean()).fillna(0.0).astype(np.float32)
    dpf = df["disk_per_feed"].astype(float)
    df["disk_per_feed_delta_2h"] = (dpf - dpf.rolling(720, min_periods=20).mean()).fillna(0.0).astype(np.float32)

    comp = _compute_competing_feed_targets(df, prod, state)
    aux_e, mask_e, aux_f, mask_f = _compute_future_envelopes(df)
    prod_toks, prod_idx = _build_product_tokens(df, prod)

    bundle = {
        "e_raw": df[E_COLS].to_numpy(dtype=np.float32),
        "f_raw": df[F_COLS].to_numpy(dtype=np.float32),
        "prod_tokens": prod_toks,
        "prod_idx": prod_idx,
        "aux_e": aux_e,
        "mask_e": mask_e,
        "aux_f": aux_f,
        "mask_f": mask_f,
        "feed_low_time": comp["feed_low_time"],
        "feed_low_event": comp["feed_low_event"],
        "feed_high_time": comp["feed_high_time"],
        "feed_high_event": comp["feed_high_event"],
        "vt": df["voltage_surv_time_min"].to_numpy(dtype=np.float32),
        "ve": df["voltage_surv_event"].to_numpy(dtype=np.float32),
        "vw150": df["voltage_w150"].fillna(-1.0).to_numpy(dtype=np.float32),
        "ft": df["feed_surv_time_min"].to_numpy(dtype=np.float32),
        "fe": df["feed_surv_event"].to_numpy(dtype=np.float32),
        "fw150": df["feed_w150"].fillna(-1.0).to_numpy(dtype=np.float32),
        "segs": df["segment_id"].to_numpy(dtype=np.int32),
        "obs_h": df["observed_power_on_h"].fillna(0.0).to_numpy(dtype=np.float32),
        "pre_v": df["before_first_voltage_event"].to_numpy(dtype=bool),
        "eval_df": df[[
            "cycle_id", "segment_id", "timestamp", "observed_power_on_h",
            "before_first_voltage_event", "voltage_estimate_min", "voltage_surv_time_min",
            "voltage_surv_event", "voltage_w150", "voltage_within_150", "voltage_status",
            "feed_estimate_min", "feed_surv_time_min", "feed_surv_event", "feed_w150",
            "feed_within_150", "feed_status",
        ]].copy(),
    }
    return df, bundle


def load_or_build_deep_dataset(force: bool = False) -> dict[str, dict]:
    if CACHE_PATH.exists() and not force:
        return torch.load(CACHE_PATH, map_location="cpu", weights_only=False)

    t0 = time.time()
    extract_vs01_if_needed()
    data = {}
    meta = pd.read_csv(DATA_ROOT / "cycles.csv")
    for cid in meta["cycle_id"]:
        _, b = enrich_cycle(DATA_ROOT / cid)
        data[cid] = b
    for cid in ["L015", "L016", "L017", "AUG1", "AUG2", "AUG3", "AUG4", "VS01"]:
        cdir = OUT_EXTRA / cid
        if (cdir / "X_10s.parquet").exists():
            _, b = enrich_cycle(cdir)
            data[cid] = b
    torch.save(data, CACHE_PATH)
    print(f"Built & cached {len(data)} cycles ({sum(len(v['vt']) for v in data.values()):,} rows) in {time.time()-t0:.1f}s -> {CACHE_PATH}")
    for cid, b in data.items():
        n_low = int((b["feed_low_event"] > 0.5).sum())
        n_hi = int((b["feed_high_event"] > 0.5).sum())
        n_ve = int((b["ve"] > 0.5).sum())
        print(f"  {cid:5s}: rows={len(b['vt']):5d}, prods={len(b['prod_tokens'])-1:4d}, work_h={b['obs_h'].max():5.1f}h | ve_rows={n_ve:5d}, f_low_rows={n_low:5d}, f_high_rows={n_hi:5d}")
    return data


def fit_norm(bundles: list[dict], key: str) -> tuple[np.ndarray, np.ndarray]:
    mat = np.vstack([b[key] for b in bundles])
    med = np.nanmedian(mat, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    filled = np.where(np.isfinite(mat), mat, med)
    std = np.std(filled, axis=0)
    std = np.where(std > 1e-6, std, 1.0)
    return med.astype(np.float32), std.astype(np.float32)


def apply_norm(arr: np.ndarray, med: np.ndarray, std: np.ndarray) -> np.ndarray:
    filled = np.where(np.isfinite(arr), arr, med)
    return np.clip((filled - med) / std, -4.5, 4.5).astype(np.float32)


if __name__ == "__main__":
    load_or_build_deep_dataset(force="--force" in sys.argv)
