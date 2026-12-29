"""Strict zero-leakage evaluation metrics for both Time-Forward Holdout (V7-compatible) and LOCO-CV."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


# Exact V7/V7.2/V7.3 holdout split for direct apple-to-apple benchmarking
V7_TRAIN = ["L000", "L001", "L002", "L003", "L004", "L005", "L006"]
V7_VAL = ["L008", "L009"]
V7_TEST = ["L012", "L014", "L018"]

ALL_CYCLES = ["L000", "L001", "L002", "L003", "L004", "L005", "L006", "L008", "L009", "L012", "L014", "L018"]


def concordance_index(y_true: np.ndarray, y_pred: np.ndarray, event: np.ndarray | None = None, max_pairs: int = 80000) -> float:
    """Fast Harrell's C-Index (supports right-censored pairs when event is provided)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ev = np.ones_like(y_true, dtype=bool) if event is None else np.asarray(event, dtype=bool)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true, y_pred, ev = y_true[mask], y_pred[mask], ev[mask]
    n = len(y_true)
    if n < 20 or ev.sum() < 5:
        return float("nan")
    rng = np.random.default_rng(42)
    ev_idx = np.flatnonzero(ev)
    i = rng.choice(ev_idx, size=max_pairs, replace=True)
    j = rng.integers(0, n, size=max_pairs)
    valid = (y_true[i] < y_true[j]) & (i != j)
    if valid.sum() < 50:
        return float("nan")
    ti, tj = y_pred[i[valid]], y_pred[j[valid]]
    conc = (ti < tj).sum() + 0.5 * (ti == tj).sum()
    return float(conc / valid.sum())


def evaluate_voltage_predictions(
    df: pd.DataFrame,
    pred_rul_min: np.ndarray,
    pred_prob_150: np.ndarray | None = None,
    *,
    first_event_only: bool = True,
    alarm_threshold: float = 0.5,
    rul_alarm_threshold: float = 150.0,
) -> dict:
    """Compute exact V7-compatible MAE + C-Index + 150-min alarm AUC/AP/Brier + early FPR + per-cycle lead time."""
    sub = df.copy()
    sub["_pred_rul"] = np.asarray(pred_rul_min, dtype=float)
    if pred_prob_150 is not None:
        sub["_pred_p150"] = np.clip(np.asarray(pred_prob_150, dtype=float), 0.0, 1.0)
    else:
        # Smoothly map RUL prediction to probability if classifier head absent
        sub["_pred_p150"] = 1.0 / (1.0 + np.exp((sub["_pred_rul"] - rul_alarm_threshold) / 45.0))

    if first_event_only:
        sub = sub[sub["before_first_voltage_event"] == True].copy()

    # Exact timed points (comparable to V7.2/V7.3 first-event metrics!)
    exact_mask = sub["voltage_estimate_min"].notna()
    ex = sub.loc[exact_mask]
    y_true = ex["voltage_estimate_min"].to_numpy(dtype=float)
    y_pred = ex["_pred_rul"].to_numpy(dtype=float)

    mae_all = float(np.mean(np.abs(y_pred - y_true))) if len(ex) else float("nan")
    near_m = (y_true >= 120.0) & (y_true <= 180.0)
    end_m = y_true <= 120.0
    mae_near = float(np.mean(np.abs(y_pred[near_m] - y_true[near_m]))) if near_m.any() else float("nan")
    mae_end = float(np.mean(np.abs(y_pred[end_m] - y_true[end_m]))) if end_m.any() else float("nan")
    med_ae = float(np.median(np.abs(y_pred - y_true))) if len(ex) else float("nan")

    # Right-censored C-index across ALL points (including L018!)
    c_idx = concordance_index(
        sub["voltage_surv_time_min"].to_numpy(),
        sub["_pred_rul"].to_numpy(),
        sub["voltage_surv_event"].to_numpy(),
    )

    # 150-min classification metrics
    cls_m = sub["voltage_w150"].notna()
    y_cls = sub.loc[cls_m, "voltage_w150"].to_numpy(dtype=int)
    p_cls = sub.loc[cls_m, "_pred_p150"].to_numpy(dtype=float)
    if len(y_cls) and len(np.unique(y_cls)) == 2:
        roc_auc = float(roc_auc_score(y_cls, p_cls))
        pr_auc = float(average_precision_score(y_cls, p_cls))
        brier = float(brier_score_loss(y_cls, p_cls))
    else:
        roc_auc = pr_auc = brier = float("nan")

    # Early false-alarm rate: points confirmed > 300 working min away (or censored > 300 min)
    far_m = (sub["voltage_surv_time_min"] > 300.0) & (sub["voltage_w150"] == 0)
    triggered = sub["_pred_p150"] >= alarm_threshold
    early_fpr = float(triggered[far_m].mean()) if far_m.any() else 0.0

    # Smoothness: count jumps > 30 min between consecutive 10s decisions in same cycle
    jumps30 = 0
    per_cycle = {}
    for cid, g in sub.groupby("cycle_id", sort=False):
        pr = g["_pred_rul"].to_numpy()
        if len(pr) > 1:
            jumps30 += int((np.abs(np.diff(pr)) > 30.0).sum())
        # Confirmed first alert: 3 consecutive points >= alarm_threshold
        tr = (g["_pred_p150"].to_numpy() >= alarm_threshold).astype(int)
        run3 = np.convolve(tr, np.ones(3, dtype=int), mode="same") >= 3 if len(tr) >= 3 else tr >= 1
        # Strictly causal confirmation: indices where tr[i]==1 and tr[i-1]==1 and tr[i-2]==1
        conf_idx = [i for i in range(2, len(tr)) if tr[i] and tr[i - 1] and tr[i - 2]]
        first_lead = None
        if conf_idx:
            i0 = conf_idx[0]
            val = g["voltage_estimate_min"].iloc[i0]
            first_lead = round(float(val), 1) if pd.notna(val) else f"censored(>{float(g['voltage_surv_time_min'].iloc[i0]):.0f}m)"
        gx = g[g["voltage_estimate_min"].notna()]
        c_mae = round(float(np.mean(np.abs(gx["_pred_rul"] - gx["voltage_estimate_min"]))), 1) if len(gx) else None
        c_near = gx[gx["voltage_estimate_min"].between(120, 180)]
        c_near_mae = round(float(np.mean(np.abs(c_near["_pred_rul"] - c_near["voltage_estimate_min"]))), 1) if len(c_near) else None
        c_end = gx[gx["voltage_estimate_min"] <= 120]
        c_end_mae = round(float(np.mean(np.abs(c_end["_pred_rul"] - c_end["voltage_estimate_min"]))), 1) if len(c_end) else None
        per_cycle[cid] = {
            "n_exact": int(len(gx)),
            "mae": c_mae,
            "near_mae": c_near_mae,
            "end_mae": c_end_mae,
            "first_alert_lead_min": first_lead,
        }

    return {
        "n_exact": int(len(ex)),
        "mae": round(mae_all, 2),
        "median_ae": round(med_ae, 2),
        "near_120_180_mae": round(mae_near, 2),
        "end_le120_mae": round(mae_end, 2),
        "c_index": round(c_idx, 4) if np.isfinite(c_idx) else None,
        "auc_150": round(roc_auc, 4) if np.isfinite(roc_auc) else None,
        "ap_150": round(pr_auc, 4) if np.isfinite(pr_auc) else None,
        "brier_150": round(brier, 4) if np.isfinite(brier) else None,
        "early_fpr_gt300m": round(early_fpr, 4),
        "jumps_gt30m": jumps30,
        "per_cycle": per_cycle,
    }


def evaluate_feed_predictions(
    df: pd.DataFrame,
    pred_rul_min: np.ndarray,
    pred_prob_150: np.ndarray | None = None,
    alarm_threshold: float = 0.5,
) -> dict:
    sub = df.copy()
    sub["_pred_rul"] = np.asarray(pred_rul_min, dtype=float)
    if pred_prob_150 is not None:
        sub["_pred_p150"] = np.clip(np.asarray(pred_prob_150, dtype=float), 0.0, 1.0)
    else:
        sub["_pred_p150"] = 1.0 / (1.0 + np.exp((sub["_pred_rul"] - 150.0) / 45.0))

    ex = sub[sub["feed_estimate_min"].notna()]
    y_true = ex["feed_estimate_min"].to_numpy(dtype=float)
    y_pred = ex["_pred_rul"].to_numpy(dtype=float)
    mae = float(np.mean(np.abs(y_pred - y_true))) if len(ex) else float("nan")
    med_ae = float(np.median(np.abs(y_pred - y_true))) if len(ex) else float("nan")
    near_m = (y_true >= 120.0) & (y_true <= 180.0)
    end_m = y_true <= 120.0
    mae_near = float(np.mean(np.abs(y_pred[near_m] - y_true[near_m]))) if near_m.any() else float("nan")
    mae_end = float(np.mean(np.abs(y_pred[end_m] - y_true[end_m]))) if end_m.any() else float("nan")

    c_idx = concordance_index(
        sub["feed_surv_time_min"].to_numpy(),
        sub["_pred_rul"].to_numpy(),
        sub["feed_surv_event"].to_numpy(),
    )
    cls_m = sub["feed_w150"].notna()
    y_cls = sub.loc[cls_m, "feed_w150"].to_numpy(dtype=int)
    p_cls = sub.loc[cls_m, "_pred_p150"].to_numpy(dtype=float)
    if len(y_cls) and len(np.unique(y_cls)) == 2:
        roc_auc = float(roc_auc_score(y_cls, p_cls))
        pr_auc = float(average_precision_score(y_cls, p_cls))
        brier = float(brier_score_loss(y_cls, p_cls))
        pos = y_cls == 1
        neg = y_cls == 0
        recall = float((p_cls[pos] >= alarm_threshold).mean())
        fpr = float((p_cls[neg] >= alarm_threshold).mean())
    else:
        roc_auc = pr_auc = brier = recall = fpr = float("nan")

    return {
        "n_exact": int(len(ex)),
        "mae": round(mae, 2) if np.isfinite(mae) else None,
        "median_ae": round(med_ae, 2) if np.isfinite(med_ae) else None,
        "near_120_180_mae": round(mae_near, 2) if np.isfinite(mae_near) else None,
        "end_le120_mae": round(mae_end, 2) if np.isfinite(mae_end) else None,
        "c_index": round(c_idx, 4) if np.isfinite(c_idx) else None,
        "auc_150": round(roc_auc, 4) if np.isfinite(roc_auc) else None,
        "ap_150": round(pr_auc, 4) if np.isfinite(pr_auc) else None,
        "brier_150": round(brier, 4) if np.isfinite(brier) else None,
        "recall_150": round(recall, 4) if np.isfinite(recall) else None,
        "fpr_150": round(fpr, 4) if np.isfinite(fpr) else None,
    }
