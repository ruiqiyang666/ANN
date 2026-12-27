"""Baseline inference, uncertainty ranges and parameter contributions."""

import time
from pathlib import Path
import joblib
import numpy as np
from domain.contract import FIELDS, NUMERIC, STATES, FAULT_NAMES
from domain.features import feature_rows
from domain.risk import risk_level


def classifier_prob(model, X, count=6):
    prob = np.zeros((len(X), count))
    prob[:, model.classes_.astype(int)] = model.predict_proba(X)
    return prob


def parameter_contributions(bundle, X, prob):
    """Grouped parameter ablation: change a parameter's 4 features to the training state baseline.
    This explains model sensitivity, not physical causality. All 19 numeric parameters compete.
    """
    count = len(X)
    state = X[:, 76:86].argmax(1)
    classes = prob.argmax(1)
    raw = np.zeros((count, 19))
    for begin in range(0, count, 512):
        stop = min(count, begin + 512)
        source = X[begin:stop]
        k = len(source)
        altered = np.repeat(source, 19, axis=0)
        j = np.tile(np.arange(19), k)
        ix = np.arange(k * 19)
        st = np.repeat(state[begin:stop], 19)
        altered[ix, j] = bundle["normal_mean"][st, j]
        altered[ix, 19 + j] = bundle["normal_mean"][st, j]
        altered[ix, 38 + j] = bundle["normal_std"][st, j]
        altered[ix, 57 + j] = 0
        p = classifier_prob(bundle["clf"], altered)
        cls = np.repeat(classes[begin:stop], 19)
        raw[begin:stop] = np.maximum(
            0,
            (np.repeat(prob[np.arange(begin, stop), classes[begin:stop]], 19) - p[ix, cls]).reshape(
                k, 19
            ),
        )
    raw[classes == 0] = 0
    scores = np.divide(
        raw, raw.sum(1, keepdims=True), out=np.zeros_like(raw), where=raw.sum(1, keepdims=True) > 0
    )
    return scores, raw


def load_model(out):
    # Only our locally produced trusted artifact; no model upload endpoint.
    return joblib.load(Path(out) / "模型.joblib")


def predict_window(bundle, frame):
    started = time.perf_counter()
    current = frame.iloc[-1]
    n = len(frame)
    if n < 60:
        return {"status": "warming_up", "needed": 60 - n, "outputs": None}
    last = frame.iloc[-60:]
    if len(last.gun_id.unique()) != 1 or not np.all(np.diff(last.seq.to_numpy()) == 1):
        return {"status": "gap_or_replacement", "outputs": None}
    values = last[NUMERIC].to_numpy()
    if (
        not np.isfinite(values).all()
        or (values < 0).any()
        or not last.operation_state.isin(STATES).all()
    ):
        return {"status": "invalid_input", "outputs": None}
    X = feature_rows(frame, [n - 1])
    p = (bundle["reg"].predict(X) * bundle["scale"])[0]
    prob = classifier_prob(bundle["clf"], X)[0]
    future = classifier_prob(bundle["forecast"], X)[0]
    eta = float(np.clip(bundle["eta"].predict(X)[0], 0, 300))
    state = STATES.index(current.operation_state)
    z = np.abs(
        (current[NUMERIC].to_numpy(float) - bundle["normal_mean"][state])
        / bundle["normal_std"][state]
    )
    stable = last.operation_state.iloc[-10:].nunique() == 1
    deviations = (
        [
            {"parameter": NUMERIC[i], "sigma": round(float(z[i]), 2)}
            for i in np.argsort(-z)
            if z[i] > 3
        ]
        if stable
        else []
    )
    anomaly = int(prob.argmax())
    confidence = float(1 - prob[0])
    next_kind = int(future.argmax())
    attribution, raw_contribution = (
        parameter_contributions(bundle, X, prob[None, :])
        if anomaly
        else (np.zeros((1, 19)), np.zeros((1, 19)))
    )
    roots = np.argsort(-attribution[0])[:3]
    health = float(np.clip(p[2], 0, 100))
    tankhealth = float(np.clip(p[3], 0, 100))
    available = current.operation_state not in ["maintenance"]
    rul = max(0, float(p[0]))
    pieces = max(0, int(round(p[1])))
    risk = risk_level(rul, bool(deviations)) if available else "unavailable"
    reasons = []
    if available and rul <= 24:
        reasons.append(
            f"预测剩余带电寿命 {rul:.2f} h，进入 {4 if rul <= 4 else 12 if rul <= 12 else 24} h 阈值"
        )
    if deviations:
        reasons.append("同工况参数偏离训练基准超过3σ")
    if anomaly:
        reasons.append(FAULT_NAMES[anomaly])
    output = {
        "rul_hours": rul if available else None,
        "rul_pieces": pieces if available else None,
        "rul_interval_hours": [max(0, rul - bundle["conformal"][0]), rul + bundle["conformal"][0]]
        if available
        else None,
        "rul_interval_pieces": [
            max(0, int(pieces - bundle["conformal"][1])),
            int(pieces + bundle["conformal"][1]),
        ]
        if available
        else None,
        "interval_nominal": 0.9,
        "pressure_now": float(current.powder_tank_pressure),
        "pressure_60s": max(0, float(p[4])),
        "pressure_trend": "上升"
        if p[4] - current.powder_tank_pressure > 0.03
        else "下降"
        if p[4] - current.powder_tank_pressure < -0.03
        else "平稳",
        "gun_health": health if available else None,
        "tank_health": tankhealth,
        "anomaly_type": FAULT_NAMES[anomaly],
        "anomaly_probability": confidence,
        "next_anomaly_type": FAULT_NAMES[next_kind],
        "anomaly_300s_probability": float(1 - future[0]),
        "predicted_anomaly_eta_s": 0.0 if anomaly else eta if 1 - future[0] >= 0.5 else None,
        "warning_level": risk,
        "warning_reasons": reasons,
        "sigma_deviations": deviations,
        "root_candidates": [
            {
                "parameter": NUMERIC[i],
                "name": FIELDS[i]["name"],
                "score": float(attribution[0, i]),
                "probability_drop": float(raw_contribution[0, i]),
                "sigma": float(z[i]),
            }
            for i in roots
        ]
        if raw_contribution.sum() > 0
        else [],
        "root_status": "model_contribution"
        if raw_contribution.sum() > 0
        else "no_positive_evidence",
        "model_version": bundle["version"],
        "input_parameters": {
            f["key"]: (
                float(current[f["key"]]) if f["type"] == "number" else str(current[f["key"]])
            )
            for f in FIELDS
        },
        "timestamp": current.timestamp.isoformat(),
        "gun_id": int(current.gun_id),
        "seq": int(current.seq),
    }
    output["latency_ms"] = (time.perf_counter() - started) * 1000
    return {"status": "maintenance" if not available else "ok", "outputs": output}
