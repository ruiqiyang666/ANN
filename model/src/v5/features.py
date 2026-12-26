"""Causal model features for one Booth2 electrode cycle and its published products."""
import numpy as np
import pandas as pd

KEYS = ["cycle_id", "segment_id", "timestamp"]
PRODUCT_SIGNAL = ["voltage_mean", "feedrate_mean", "pressure_mean"]
PRODUCT_FIELDS = ["cycle_id", "start", "end", "label_available_at", "label_valid",
                  "station", "hopper", *PRODUCT_SIGNAL]
SHORT = ["Voltage", "voltage_mean_60s", "voltage_std_60s"]
VOLTAGE_TREND = ["voltage_mean_300s", "Voltage_history_20m", "Voltage_history_60m",
                 "voltage_change_5_20m", "voltage_change_20_60m"]
VOLTAGE = SHORT + VOLTAGE_TREND + ["voltage_std_300s", "voltage_mean_60s_minus_300s",
                   "mode_voltage_mean_5m", "mode_voltage_sd_5m", "mode_voltage_low_share_5m",
                   "mode_voltage_ref_20_120m", "mode_voltage_delta_ref", "voltage_product_last",
                   "voltage_products_15m", "voltage_products_60m", "voltage_products_delta_15_60m",
                   "voltage_products_same_mode_30m", "voltage_products_same_mode_delta_30_120m"]
SENSORS = ["Current", "Power", "Argon", "Nitrogen", "AirJet", "Silvent", "Cooling_water_flow",
           "Conductivity", "Cooling_water_inlet_temp.", "Cooling_water_outlet_temp.", "O2_Sensor",
           "outlet_minus_inlet_temp", "active_feedrate", "active_pressure", "active_station_rpm",
           "hopper_is_2", "station_is_2", "mode_warm_stable", "power_run_elapsed_s",
           "feedrate_products_15m", "pressure_products_15m", "Power_history_20m", "Power_history_60m",
           "active_feedrate_history_20m", "active_pressure_history_20m"]
FEATURES = {"voltage_60s": SHORT, "voltage_trend": VOLTAGE_TREND,
            "voltage_multiscale": VOLTAGE, "multisensor": VOLTAGE + SENSORS}
MONOTONE_UP = {"Voltage", "voltage_mean_60s", "voltage_mean_300s", "mode_voltage_mean_5m",
               "mode_voltage_delta_ref", "voltage_product_last", "voltage_products_15m",
               "voltage_products_delta_15_60m", "voltage_products_same_mode_30m",
               "voltage_products_same_mode_delta_30_120m", *VOLTAGE_TREND}
PUBLICATION_BUFFER_S = 5
HISTORY_SENSOR_WINDOWS = {
    20: ["Voltage", "Power", "active_feedrate", "active_pressure"],
    60: ["Voltage", "Power", "active_feedrate", "active_pressure"],
}


def seconds(values):
    return np.asarray(values, dtype="datetime64[s]").astype(np.int64)


def past_mean(times, values, anchors, recent_min, older_min=0, minimum=2):
    valid = np.isfinite(values)
    times, values = times[valid], values[valid]
    start = times.searchsorted(anchors - 60 * recent_min, side="right")
    end = times.searchsorted(anchors - 60 * older_min, side="right")
    total = np.r_[0., values.cumsum(dtype=np.float64)]
    count = end - start
    return (total[end] - total[start]) / np.where(count >= minimum, count, np.nan)


def product_history(anchors, products, observed_seconds):
    """Require complete valid products, known mode and availability in the same receipt segment."""
    derived = [name for name in FEATURES["multisensor"] if name.startswith((
        "voltage_product", "feedrate_products", "pressure_products"))]
    history = pd.DataFrame(np.nan, index=anchors.index, columns=derived)
    products = products.loc[products.label_valid.eq(1)].copy().reset_index(drop=True)
    seen = observed_seconds[["timestamp", "segment_id"]].sort_values("timestamp")
    t, seg = seconds(seen.timestamp), seen.segment_id.to_numpy()
    if len(t) == 0 or np.any(np.diff(t) <= 0):
        raise ValueError("One ordered seconds grid is required for each cycle")
    observed = pd.Series(seg, index=t)
    products["available_s"] = np.maximum(seconds(products.label_available_at),
                                          seconds(products.end) + PUBLICATION_BUFFER_S)
    products["segment_id"] = observed.reindex(seconds(products.start)).to_numpy()
    end_seg = observed.reindex(seconds(products.end)).to_numpy()
    avail_seg = observed.reindex(products.available_s).to_numpy()
    products = products.loc[(products.segment_id == end_seg) & (end_seg == avail_seg)]
    products = products.sort_values("available_s", kind="stable")
    for segment, x in anchors.groupby("segment_id", sort=False):
        group = products.loc[products.segment_id.eq(segment)]
        pt, at = group.available_s.to_numpy(), seconds(x.timestamp)
        v = group.voltage_mean.to_numpy(dtype=float)
        latest = pt.searchsorted(at, side="right") - 1
        last = np.full(len(at), np.nan)
        if len(pt):
            valid = (latest >= 0) & (at - pt[np.maximum(latest, 0)] <= 15 * 60)
            last[valid] = v[latest[valid]]
        history.loc[x.index, "voltage_product_last"] = last
        v15 = past_mean(pt, v, at, 15)
        v60 = past_mean(pt, v, at, 60, minimum=3)
        history.loc[x.index, "voltage_products_15m"] = v15
        history.loc[x.index, "voltage_products_60m"] = v60
        history.loc[x.index, "voltage_products_delta_15_60m"] = v15 - v60
        for sensor in ("feedrate", "pressure"):
            val = group[sensor + "_mean"].to_numpy(dtype=float)
            history.loc[x.index, sensor + "_products_15m"] = past_mean(pt, val, at, 15)
        for (station, hopper), mode in group.groupby(["station", "hopper"], sort=False):
            mode_x = x.loc[x.station_is_2.eq(station - 1) & x.hopper_is_2.eq(hopper - 1)]
            if mode_x.empty:
                continue
            b, value = mode.available_s.to_numpy(), mode.voltage_mean.to_numpy(dtype=float)
            q = seconds(mode_x.timestamp)
            recent = past_mean(b, value, q, 30)
            earlier = past_mean(b, value, q, 120, older_min=30, minimum=3)
            history.loc[mode_x.index, "voltage_products_same_mode_30m"] = recent
            history.loc[mode_x.index, "voltage_products_same_mode_delta_30_120m"] = recent - earlier
    return history


def add_sensor_history(rows):
    """Summarize available production readings in elapsed clock windows."""
    for minutes, sensors in HISTORY_SENSOR_WINDOWS.items():
        columns = [f"{name}_history_{minutes}m" for name in sensors]
        rows[columns] = np.nan
        for _, segment in rows.groupby(["cycle_id", "segment_id"], sort=False):
            history = segment.set_index("timestamp")[sensors].rolling(f"{minutes}min", min_periods=6).mean()
            rows.loc[segment.index, columns] = history.to_numpy()
    return rows


def make_features(anchors, products, observed_seconds):
    frames = []
    for cid, x in anchors.groupby("cycle_id", sort=False):
        p = products.loc[products.cycle_id.eq(cid)]
        s = observed_seconds.loc[observed_seconds.cycle_id.eq(cid)]
        history = product_history(x, p, s)
        frames.append(pd.concat([x, history], axis=1))
    rows = add_sensor_history(pd.concat(frames).reindex(anchors.index))
    rows["voltage_change_5_20m"] = rows.voltage_mean_300s - rows.Voltage_history_20m
    rows["voltage_change_20_60m"] = rows.Voltage_history_20m - rows.Voltage_history_60m
    return rows
