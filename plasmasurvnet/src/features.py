"""Strictly causal physics-guided feature engineering for Booth2 dual-channel modeling.

Zero future leakage: every rolling, expanding, product-level, and restart feature
uses ONLY observations with timestamp / label_available_at <= current decision timestamp.
"""

from __future__ import annotations

import pathlib
import numpy as np
import pandas as pd

DATA_ROOT = pathlib.Path(r"D:\Learning\GC\IPP\Phase2\ml_research\data\booth2_12cycles\dataset")

# Feature groups explicitly separated by physical mechanism for Sensor-Gating & Dual Heads
ELECTRODE_FEATURES = [
    # Core multi-scale voltage & arc instability (11/11 cycles consistent)
    "Voltage",
    "voltage_mean_60s",
    "voltage_mean_300s",
    "voltage_std_60s",
    "voltage_std_300s",
    "mode_voltage_sd_5m",
    "voltage_mean_60s_minus_300s",
    "mode_voltage_delta_ref",
    "mode_voltage_low_share_5m",
    "v_roll180_mean",
    "v_roll180_std",
    # Self-normalized electro-thermal physics (removes unit-to-unit offset & filters L014 false dip!)
    "arc_impedance",
    "v_drop_from_cycle_p90",
    "imp_drop_from_cycle_p90",
    "outlet_minus_inlet_temp",
    "dt_drop_from_cycle_p90",
    "cooling_heat_flux",
    "thermal_efficiency",
    "electro_thermal_coupling",
    # Causal product-level voltage trajectory
    "prod_v_last5_mean",
    "prod_v_last5_min",
    "prod_v_last15_mean",
    "prod_v_slope_15",
    "prod_v_drop_from_p90",
    "prod_v_p10_last10",
    "prod_v_below_52_share",
    "prod_v_below_52_5_share",
    "et_dip_persist_min",
    "restart_v_drop",
    # Cumulative working exposure & thermal shock restarts
    "eff_age_h",
    "observed_power_on_h",
    "power_run_elapsed_s",
    "cum_restarts",
    "cum_products",
    "Power",
    "Current",
]

FEED_FEATURES = [
    # Active hopper pneumatic & mechanical readings
    "active_feedrate",
    "active_pressure",
    "active_disk",
    "active_carrier",
    "active_factor",
    "active_stirrer",
    "active_weight",
    "hopper_is_2",
    # Physics ratios & tolerance-band margin
    "feed_dev_from_10_1",
    "feed_margin",
    "feed_per_disk",
    "feed_per_factor",
    "pressure_per_carrier",
    # Short & medium volatility (5/6 cycles consistent)
    "feed_roll30_mean",
    "feed_roll30_std",
    "feed_roll180_std",
    "feed_margin_roll30_min",
    "feed_per_disk_roll30_std",
    "disk_roll30_std",
    "pressure_roll30_std",
    # Causal product-level feed stability
    "prod_f_last5_mean",
    "prod_f_last5_std",
    "prod_f_last15_std",
    "prod_f_last5_min_margin",
    "prod_f_last1_dev",
    "prod_p_last5_std",
    # Context
    "O2_Sensor",
    "Voltage",
]

ALL_FEATURES = list(dict.fromkeys(ELECTRODE_FEATURES + FEED_FEATURES))


def _count_causal_restarts(state_df: pd.DataFrame, ts_series: pd.Series) -> np.ndarray:
    s = state_df.sort_values("timestamp")
    ts = s["timestamp"].to_numpy(dtype="datetime64[ns]")
    pw = s["powered"].to_numpy(dtype=bool)
    restarts = []
    in_power = False
    last_off_start = None
    for i in range(len(pw)):
        if pw[i] and not in_power:
            if last_off_start is None or ((ts[i] - last_off_start) / np.timedelta64(1, "s")) >= 60.0:
                restarts.append(ts[i])
            in_power = True
        elif not pw[i] and in_power:
            last_off_start = ts[i]
            in_power = False
    r_arr = np.array(restarts, dtype="datetime64[ns]")
    return np.searchsorted(r_arr, ts_series.to_numpy(dtype="datetime64[ns]"), side="right").astype(np.float32)


def _attach_causal_products(df: pd.DataFrame, prod_df: pd.DataFrame) -> pd.DataFrame:
    p = prod_df[prod_df["label_valid"] == 1].sort_values("label_available_at").copy()
    feat_cols = [
        "prod_v_last5_mean",
        "prod_v_last5_min",
        "prod_v_last15_mean",
        "prod_v_slope_15",
        "prod_v_drop_from_p90",
        "prod_v_p10_last10",
        "prod_v_below_52_share",
        "prod_v_below_52_5_share",
        "restart_v_drop",
        "prod_f_last5_mean",
        "prod_f_last5_std",
        "prod_f_last15_std",
        "prod_f_last5_min_margin",
        "prod_f_last1_dev",
        "prod_p_last5_std",
        "cum_products",
    ]
    if p.empty:
        for col in feat_cols:
            df[col] = np.nan
        return df

    v = pd.Series(p["voltage_mean"].to_numpy(dtype=float))
    f = pd.Series(p["feedrate_mean"].to_numpy(dtype=float))
    pr = pd.Series(p["pressure_mean"].to_numpy(dtype=float))
    f_margin = pd.Series(np.minimum(f - 9.1, 11.1 - f))

    p["prod_v_last5_mean"] = v.rolling(5, min_periods=1).mean().to_numpy()
    p["prod_v_last5_min"] = v.rolling(5, min_periods=1).min().to_numpy()
    p["prod_v_last15_mean"] = v.rolling(15, min_periods=3).mean().to_numpy()
    p["prod_v_slope_15"] = p["prod_v_last5_mean"] - v.rolling(30, min_periods=5).mean().to_numpy()
    p["prod_v_drop_from_p90"] = v.expanding(min_periods=5).quantile(0.90).to_numpy() - p["prod_v_last5_mean"]
    p["prod_v_p10_last10"] = v.rolling(10, min_periods=2).quantile(0.10).to_numpy()
    p["prod_v_below_52_share"] = (v < 52.0).astype(float).rolling(10, min_periods=1).mean().to_numpy()
    p["prod_v_below_52_5_share"] = (v < 52.5).astype(float).rolling(10, min_periods=1).mean().to_numpy()
    # Post-restart thermal-shock voltage drop: when gap between consecutive products >= 5 min, track drop
    t_start = p["start"].astype("int64").to_numpy() // 10**9
    gap_prev = np.concatenate([[0], np.diff(t_start)])
    v_np = v.to_numpy()
    r_drop = np.zeros(len(p), dtype=float)
    last_drop = 0.0
    for i in range(1, len(p)):
        if gap_prev[i] >= 300:  # >= 5 min shutdown/restart gap
            pre_med = float(np.median(v_np[max(0, i - 3) : i]))
            last_drop = max(0.0, pre_med - v_np[i])
        else:
            last_drop *= 0.92  # smooth decay until next restart
        r_drop[i] = last_drop
    p["restart_v_drop"] = r_drop
    p["prod_f_last5_mean"] = f.rolling(5, min_periods=1).mean().to_numpy()
    p["prod_f_last5_std"] = f.rolling(5, min_periods=2).std().to_numpy()
    p["prod_f_last15_std"] = f.rolling(15, min_periods=3).std().to_numpy()
    p["prod_f_last5_min_margin"] = f_margin.rolling(5, min_periods=1).min().to_numpy()
    p["prod_f_last1_dev"] = np.abs(f - 10.1).to_numpy()
    p["prod_p_last5_std"] = pr.rolling(5, min_periods=2).std().to_numpy()
    p["cum_products"] = np.arange(1, len(p) + 1, dtype=float)

    avail = p["label_available_at"].to_numpy(dtype="datetime64[ns]")
    idx = np.searchsorted(avail, df["timestamp"].to_numpy(dtype="datetime64[ns]"), side="right") - 1
    mask = idx >= 0
    for col in feat_cols:
        arr = p[col].to_numpy(dtype=float)
        out = np.full(len(df), np.nan, dtype=np.float32)
        out[mask] = arr[idx[mask]]
        df[col] = out
    return df


def build_cycle_frame(cycle_dir: pathlib.Path) -> pd.DataFrame:
    """Load one cycle directory and build all strictly causal physics features + targets."""
    x = pd.read_parquet(cycle_dir / "X_10s.parquet").sort_values("timestamp").copy()
    y = pd.read_parquet(cycle_dir / "y_10s.parquet").sort_values("timestamp").copy()
    prod = pd.read_parquet(cycle_dir / "products.parquet")
    state = pd.read_parquet(cycle_dir / "state_1s.parquet")

    # Electro-thermal physics
    x["arc_impedance"] = x["Voltage"] / np.maximum(x["Current"], 1.0)
    x["thermal_efficiency"] = x["Power"] / np.maximum(x["outlet_minus_inlet_temp"], 0.5)
    x["cooling_heat_flux"] = x["Cooling_water_flow"] * x["outlet_minus_inlet_temp"]

    # Causal self-normalized drops from each gun's own 90th-percentile baseline
    v_p90 = x["Voltage"].expanding(min_periods=20).quantile(0.90)
    imp_p90 = x["arc_impedance"].expanding(min_periods=20).quantile(0.90)
    dt_p90 = x["outlet_minus_inlet_temp"].expanding(min_periods=20).quantile(0.90)
    x["v_drop_from_cycle_p90"] = np.maximum(0.0, v_p90 - x["voltage_mean_300s"])
    x["imp_drop_from_cycle_p90"] = np.maximum(0.0, imp_p90 - x["arc_impedance"].rolling(30, min_periods=5).mean())
    x["dt_drop_from_cycle_p90"] = np.maximum(0.0, dt_p90 - x["outlet_minus_inlet_temp"].rolling(30, min_periods=5).mean())
    x["electro_thermal_coupling"] = x["v_drop_from_cycle_p90"] * x["dt_drop_from_cycle_p90"]
    # Causal persistence (working minutes) where BOTH voltage AND cooling dT are simultaneously depressed
    # Filters out brief transient L014 false dips where cooling dT stays flat!
    both_depressed = ((x["v_drop_from_cycle_p90"] > 1.2) & (x["dt_drop_from_cycle_p90"] > 0.25)).to_numpy(dtype=np.float32)
    segs_x = x["segment_id"].to_numpy()
    persist = np.zeros(len(x), dtype=np.float32)
    run_steps = 0.0
    for i in range(len(x)):
        if i > 0 and segs_x[i] != segs_x[i - 1]:
            run_steps *= 0.5  # decay partially across recording gaps
        if both_depressed[i] > 0.5:
            run_steps += 1.0 / 6.0  # each 10s step = 1/6 working min
        else:
            run_steps = max(0.0, run_steps - 0.5 / 6.0)
        persist[i] = run_steps
    x["et_dip_persist_min"] = persist
    # Effective gun age in working hours: prefer real PLC gun_min when present, fallback to observed_power_on_h
    gun_h = pd.to_numeric(x["gun_min"], errors="coerce") / 60.0
    x["eff_age_h"] = gun_h.fillna(x["observed_power_on_h"]).fillna(0.0).astype(np.float32)

    # Online gun-specific Bayesian wear-rate physics (strictly causal expanding OLS!)
    age = x["eff_age_h"].to_numpy(dtype=np.float64)
    v300 = x["voltage_mean_300s"].fillna(x["Voltage"]).to_numpy(dtype=np.float64)
    dt_val = x["outlet_minus_inlet_temp"].fillna(13.3).to_numpy(dtype=np.float64)
    n_pts = np.arange(1, len(x) + 1, dtype=np.float64)
    # Expanding sufficient statistics: sum(t), sum(t^2), sum(v), sum(t*v)
    s_t = np.cumsum(age)
    s_t2 = np.cumsum(age * age)
    s_v = np.cumsum(v300)
    s_tv = np.cumsum(age * v300)
    s_dt = np.cumsum(dt_val)
    s_tdt = np.cumsum(age * dt_val)
    var_t = np.maximum(s_t2 - (s_t * s_t) / n_pts, 0.0)
    # Empirical-Bayes ridge shrinkage on slope (prior = -0.07 V/h, weight = 400 pts ~ 1.1h)
    prior_strength = 400.0
    cov_tv = s_tv - (s_t * s_v) / n_pts
    cov_tdt = s_tdt - (s_t * s_dt) / n_pts
    v_slope = (cov_tv + prior_strength * (-0.07)) / (var_t + prior_strength)
    dt_slope = (cov_tdt + prior_strength * (-0.015)) / (var_t + prior_strength)
    x["v_wear_rate_per_h"] = np.clip(v_slope, -2.0, 0.5).astype(np.float32)
    x["dt_wear_rate_per_h"] = np.clip(dt_slope, -0.8, 0.3).astype(np.float32)
    # Physical linear-wear extrapolated remaining hours to 51.0 V
    eff_drop_rate = np.clip(-v_slope, 0.04, 1.5)
    x["physics_extrap_rul_h"] = np.clip(np.maximum(0.0, v300 - 51.0) / eff_drop_rate, 0.0, 42.0).astype(np.float32)
    # Self-normalized volatility growth & Triple-Resonance electro-thermal confirmation
    vstd = x["voltage_std_300s"].fillna(0.25).to_numpy(dtype=np.float32)
    base_std = pd.Series(vstd).expanding(min_periods=20).quantile(0.20).to_numpy(dtype=np.float32)
    x["v_volatility_growth"] = np.clip(vstd / np.maximum(base_std, 0.12), 0.5, 6.0).astype(np.float32)
    vd = x["v_drop_from_cycle_p90"].fillna(0.0).to_numpy(dtype=np.float32)
    dtd = x["dt_drop_from_cycle_p90"].fillna(0.0).to_numpy(dtype=np.float32)
    x["et_triple_score"] = (
        np.clip((vd - 0.8) / 1.5, 0.0, 2.5)
        * np.clip((dtd - 0.15) / 0.45, 0.0, 2.5)
        * np.clip((vstd - 0.28) / 0.30, 0.0, 2.5)
    ).astype(np.float32)

    x["v_roll180_mean"] = x["Voltage"].rolling(180, min_periods=15).mean()
    x["v_roll180_std"] = x["Voltage"].rolling(180, min_periods=15).std()

    # Feed physics & volatility
    x["feed_per_disk"] = x["active_feedrate"] / np.maximum(x["active_disk"], 0.1)
    x["feed_per_factor"] = x["active_feedrate"] / np.maximum(x["active_factor"], 0.1)
    x["pressure_per_carrier"] = x["active_pressure"] / np.maximum(x["active_carrier"], 0.1)
    x["feed_dev_from_10_1"] = np.abs(x["active_feedrate"] - 10.1)
    x["feed_margin"] = np.minimum(x["active_feedrate"] - 9.1, 11.1 - x["active_feedrate"])
    x["feed_roll30_mean"] = x["active_feedrate"].rolling(30, min_periods=5).mean()
    x["feed_roll30_std"] = x["active_feedrate"].rolling(30, min_periods=5).std()
    x["feed_roll180_std"] = x["active_feedrate"].rolling(180, min_periods=15).std()
    x["feed_margin_roll30_min"] = x["feed_margin"].rolling(30, min_periods=5).min()
    x["feed_per_disk_roll30_std"] = x["feed_per_disk"].rolling(30, min_periods=5).std()
    x["disk_roll30_std"] = x["active_disk"].rolling(30, min_periods=5).std()
    x["pressure_roll30_std"] = x["active_pressure"].rolling(30, min_periods=5).std()

    # Causal restarts & product history
    x["cum_restarts"] = _count_causal_restarts(state, x["timestamp"])
    x = _attach_causal_products(x, prod)

    df = x.merge(y, on=["cycle_id", "segment_id", "timestamp"], how="inner")

    # Mark pre-first-event mask (exact scope used by V7/V7.2/V7.3 first-event evaluation!)
    first_v_ev = df["voltage_event_at"].dropna().min()
    df["before_first_voltage_event"] = (df["timestamp"] <= first_v_ev) if pd.notna(first_v_ev) else True

    # Unified working-time lower bound in minutes (for right-censored survival loss!)
    for ch in ("voltage", "feed"):
        est = pd.to_numeric(df[f"{ch}_estimate_min"], errors="coerce")
        w_lo = pd.to_numeric(df[f"{ch}_work_lower_min"], errors="coerce")
        p_lo = pd.to_numeric(df[f"{ch}_power_lower_s"], errors="coerce") / 60.0
        lower_min = w_lo.fillna(p_lo).fillna(0.0)
        df[f"{ch}_surv_time_min"] = np.where(est.notna(), est, lower_min).astype(np.float32)
        df[f"{ch}_surv_event"] = (df[f"{ch}_status"] == 1).astype(np.int8)
        df[f"{ch}_w150"] = pd.to_numeric(df[f"{ch}_within_150"], errors="coerce")
    return df


def load_all_cycles(data_root: pathlib.Path = DATA_ROOT) -> dict[str, pd.DataFrame]:
    meta = pd.read_csv(data_root / "cycles.csv")
    return {cid: build_cycle_frame(data_root / cid) for cid in meta["cycle_id"]}
