"""Booth2 electrode research frame: causal per-origin features, risk and life targets.

Everything is computed inside one electrode cycle and only from origins at or
before the current one. Life is measured in *processing time* (origins x 10 s),
because calendar time contains nights and stoppages.
"""
from pathlib import Path

import numpy as np
import pandas as pd

STEP_H = 10 / 3600  # one processing origin
SENSORS28 = ["Argon", "Nitrogen", "AirJet", "Silvent", "Current", "Power", "Voltage", "Cooling_water_flow",
             "Conductivity", "Cooling_water_inlet_temp.", "Cooling_water_outlet_temp.", "Feedrate_1", "Disk_1",
             "Carrier_gas_1", "Feed_Factor_1", "Press._Hopper_1", "Stirrer_1", "Weight_Hopper_1", "Feedrate_2",
             "Disk_2", "Carrier_gas_2", "Feed_Factor_2", "Press._Hopper_2", "Stirrer_2", "Weight_Hopper_2",
             "Station_1", "Station_2", "O2_Sensor"]
W = {"5m": 30, "30m": 180, "3h": 1080}  # processing-time windows in origins


def roll(s, n, fn, minp=None):
    r = s.rolling(n, min_periods=minp or max(3, n // 6))
    return getattr(r, fn)() if isinstance(fn, str) else fn(r)


def slope(s, n):
    """Least-squares slope per processing hour over the last n origins."""
    x = np.arange(len(s), dtype="float64")
    sx, sy = pd.Series(x, index=s.index), s
    m = max(6, n // 6)
    cov = sx.rolling(n, min_periods=m).cov(sy)
    var = sx.rolling(n, min_periods=m).var()
    return cov / var / STEP_H


def cycle_features(q):
    """q: one cycle's origins in time order, with the 28 `_last` / `_mean60s` columns."""
    out = pd.DataFrame(index=q.index)
    n = len(q)
    t = q.timestamp.astype("int64").to_numpy() // 10**9
    gap = np.r_[0, np.diff(t)]
    out["age_h"] = np.arange(n) * STEP_H
    out["gap_s"] = np.minimum(gap, 86400)
    restart = gap > 600
    out["restarts"] = np.cumsum(restart)
    last_restart = np.maximum.accumulate(np.where(restart | (np.arange(n) == 0), np.arange(n), 0))
    out["since_restart_h"] = (np.arange(n) - last_restart) * STEP_H
    out["idle_h_cum"] = np.cumsum(np.where(restart, gap, 0)) / 3600
    v, sd = q["Voltage_mean60s"], q["Voltage_std60s"]
    out["v60"], out["vsd60"], out["v_last"] = v, sd, q["Voltage_last"]
    for name, k in W.items():
        out[f"v_med_{name}"] = roll(v, k, "median")
        out[f"v_q10_{name}"] = roll(v, k, lambda r: r.quantile(.1))
        out[f"v_std_{name}"] = roll(v, k, "std")
        out[f"vsd_mean_{name}"] = roll(sd, k, "mean")
        out[f"v_low53_{name}"] = roll((v < 53).astype(float), k, "mean")
        out[f"v_low52_{name}"] = roll((v < 52).astype(float), k, "mean")
    out["v_min_30m"] = roll(q["Voltage_last"], 180, "min")
    out["v_slope_30m"], out["v_slope_3h"], out["v_slope_10h"] = slope(v, 180), slope(v, 1080), slope(v, 3600)
    out["vsd_slope_3h"] = slope(sd, 1080)
    # cycle-to-date references (available once the cycle has run for a while)
    base = v.expanding(min_periods=180).median()
    peak = out["v_med_3h"].expanding(min_periods=1).max()
    out["v_base"], out["v_peak3h"] = base, peak
    out["v_first1h"] = v.iloc[:360].median() if n >= 360 else np.nan
    out.loc[out.index[:min(360, n)], "v_first1h"] = np.nan
    out["d_5m_3h"] = out["v_med_3h"] - out["v_med_5m"]
    out["d_30m_base"] = base - out["v_med_30m"]
    out["d_peak_30m"] = peak - out["v_med_30m"]
    out["d_peak_3h"] = peak - out["v_med_3h"]
    out["d_first_30m"] = out["v_first1h"] - out["v_med_30m"]
    out["vsd_ratio"] = out["vsd_mean_30m"] / sd.expanding(min_periods=180).median()
    out["margin51_30m"] = out["v_med_30m"] - 51
    out["margin51_q10"] = out["v_q10_30m"] - 51
    # thermal and electrical context from the other sensors
    flow = q["Cooling_water_flow_mean60s"]
    dT = q["Cooling_water_outlet_temp._mean60s"] - q["Cooling_water_inlet_temp._mean60s"]
    power = q["Power_mean60s"]
    loss = flow * dT * 4.186 / 60  # kW carried away by the cooling water (flow in l/min)
    out["cool_dT"], out["cool_loss_kw"], out["cool_flow"] = dT, loss, flow
    out["therm_eff"] = 1 - loss / power.where(power > 5)
    out["power"], out["current"] = power, q["Current_mean60s"]
    out["resistance"] = v / q["Current_mean60s"].where(q["Current_mean60s"] > 100) * 1000
    out["argon"], out["nitrogen"] = q["Argon_mean60s"], q["Nitrogen_mean60s"]
    out["inlet_T"] = q["Cooling_water_inlet_temp._mean60s"]
    out["o2"] = q["O2_Sensor_mean60s"]
    f1, f2 = q["Feedrate_1_last"] > 0, q["Feedrate_2_last"] > 0
    single = f1 ^ f2
    out["feed_act"] = np.where(single, np.where(f1, q["Feedrate_1_mean60s"], q["Feedrate_2_mean60s"]), np.nan)
    out["press_act"] = np.where(single, np.where(f1, q["Press._Hopper_1_mean60s"], q["Press._Hopper_2_mean60s"]), np.nan)
    out["carrier_act"] = np.where(single, np.where(f1, q["Carrier_gas_1_mean60s"], q["Carrier_gas_2_mean60s"]), np.nan)
    out["hopper"] = np.where(single, np.where(f1, 1.0, 2.0), np.nan)
    for col in ["therm_eff", "cool_loss_kw", "cool_dT", "power", "feed_act", "press_act", "argon", "nitrogen"]:
        s = out[col]
        out[f"{col}_med_30m"] = roll(s, 180, "median")
        out[f"{col}_med_3h"] = roll(s, 1080, "median")
        out[f"{col}_d_base"] = out[f"{col}_med_30m"] - s.expanding(min_periods=180).median()
    out["therm_eff_slope_3h"] = slope(out["therm_eff"], 1080)
    out["power_std_30m"] = roll(power, 180, "std")
    return out



def raw_channels(frame):
    """Frozen v4 bench2.py causal channel transformation, in manifest order."""
    out = pd.DataFrame(index=frame.index)
    out["v_c"] = frame.v60 - frame.v_base
    out["log_vsd"] = np.log(frame.vsd60.clip(lower=.02))
    out["vlast_dev"] = frame.v_last - frame.v60
    for col in ("therm_eff", "cool_dT", "power"):
        out[f"{col}_c"] = frame[col] - (frame[f"{col}_med_30m"] - frame[f"{col}_d_base"])
    out["since_restart_h"] = frame.since_restart_h.clip(upper=4)
    out["restart"] = (frame.gap_s > 600).astype(float)
    return out
