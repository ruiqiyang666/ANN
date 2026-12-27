"""Inference adapter for the locally selected neural model; baseline remains available."""

import torch  # Must precede PyArrow/Numpy native imports on this Windows installation.
import json
import time
import threading
from pathlib import Path
import numpy as np
from networks.multitask import MultiTaskNet, encode_frame, normalize_inputs, decode
from domain.contract import NUMERIC, STATES, FIELDS, FAULT_NAMES
from domain.risk import risk_level


class NeuralPredictor:
    def __init__(self, out):
        self.folder = Path(out) / "neural"
        self.lock = threading.RLock()
        self.stamp = None
        self.net = None
        from inference.lifetime import LifetimePredictor

        self.lifetime = LifetimePredictor(self.folder)
        self.tank_stamp = None
        self.tank_net = None

    def summary(self):
        p = self.folder / "summary.json"
        return json.loads(p.read_text(encoding="utf8")) if p.exists() else None

    def ready(self):
        return (self.folder / "summary.json").exists() and (self.folder / "active.pt").exists()

    def load(self):
        path = self.folder / "active.pt"
        stamp = path.stat().st_mtime_ns
        if self.stamp != stamp:
            c = torch.load(path, map_location="cpu", weights_only=True)
            net = MultiTaskNet(c["arch"])
            net.load_state_dict(c["state_dict"])
            net.eval()
            self.net = net
            self.checkpoint = c
            self.stamp = stamp

    def predict(self, frame, baseline, trace=False):
        from inference.baseline import predict_window

        if not self.ready():
            return predict_window(baseline, frame)
        if len(frame) < 60:
            return {"status": "warming_up", "needed": 60 - len(frame), "outputs": None}
        last = frame.iloc[-60:]
        current = frame.iloc[-1]
        if last.gun_id.nunique() != 1 or not np.all(np.diff(last.seq.to_numpy()) == 1):
            return {"status": "gap_or_replacement", "outputs": None}
        if (
            not np.isfinite(last[NUMERIC].to_numpy()).all()
            or (last[NUMERIC].to_numpy() < 0).any()
            or not last.operation_state.isin(STATES).all()
        ):
            return {"status": "invalid_input", "outputs": None}
        start = time.perf_counter()
        with self.lock, torch.inference_mode():
            self.load()
            c = self.checkpoint
            rawseq, rawflat = encode_frame(frame)
            seq, flat = normalize_inputs(rawseq, rawflat, c["stats"])
            raw, activations = self.net(
                torch.from_numpy(seq), torch.from_numpy(flat), activations=True
            )
            values = raw.numpy()
            reg, prob, future, eta = decode(values, np.array([current.powder_tank_pressure]))
            tank_path = self.folder / "tank_health.pt"
            if tank_path.exists():
                if self.tank_stamp != tank_path.stat().st_mtime_ns:
                    from networks.lifetime import LifetimeNet

                    tc = torch.load(tank_path, map_location="cpu", weights_only=True)
                    self.tank_net = LifetimeNet(88, "ple", tc["bins"], 1)
                    self.tank_net.load_state_dict(tc["state_dict"])
                    self.tank_net.eval()
                    self.tank_stamp = tank_path.stat().st_mtime_ns
                reg[0, 3] = float(self.tank_net(torch.from_numpy(flat))[0, 0].clamp(0, 1) * 100)
            lifetime = None
            if self.lifetime.path.exists() and frame.attrs.get("lifetime_history") is not None:
                lifetime = self.lifetime.predict(flat, frame.attrs["lifetime_history"])
                reg[0, :3] = lifetime[0]
            p = reg[0]
            pr = prob[0]
            fp = future[0]
            anomaly = int(pr.argmax())
            next_kind = int(fp.argmax())
            state = STATES.index(current.operation_state)
            z = np.abs(
                (current[NUMERIC].to_numpy(float) - baseline["normal_mean"][state])
                / baseline["normal_std"][state]
            )
            deviations = (
                [
                    {"parameter": NUMERIC[i], "sigma": round(float(z[i]), 2)}
                    for i in np.argsort(-z)
                    if z[i] > 3
                ]
                if last.operation_state.iloc[-10:].nunique() == 1
                else []
            )
            roots = []
            if anomaly:
                q = np.repeat(rawseq, 19, 0)
                x = np.repeat(rawflat, 19, 0)
                state_ids = np.array([STATES.index(s) for s in last.operation_state])
                for j in range(19):
                    q[j, :, j] = baseline["normal_mean"][state_ids, j]
                    x[j, j] = x[j, 19 + j] = baseline["normal_mean"][state, j]
                    x[j, 38 + j] = baseline["normal_std"][state, j]
                    x[j, 57 + j] = 0
                q, x = normalize_inputs(q, x, c["stats"])
                altered = self.net(torch.from_numpy(q), torch.from_numpy(x)).numpy()
                altered_probs = decode(altered, np.repeat(current.powder_tank_pressure, 19))[1]
                contribution = np.maximum(0, pr[anomaly] - altered_probs[:, anomaly])
                total = float(contribution.sum())
                if total > 1e-8:
                    for j in np.argsort(-contribution)[:3]:
                        if contribution[j] <= 1e-8:
                            continue
                        roots.append(
                            {
                                "parameter": NUMERIC[j],
                                "name": FIELDS[j]["name"],
                                "score": float(contribution[j] / total),
                                "probability_drop": float(contribution[j]),
                                "sigma": float(z[j]),
                            }
                        )
            available = current.operation_state != "maintenance"
            rul = float(p[0])
            pieces = int(round(float(p[1])))
            level = risk_level(rul, bool(deviations)) if available else "unavailable"
            reasons = []
            if available and rul <= 24:
                reasons.append(
                    f"预计剩余带电寿命 {rul:.2f} 小时，进入 {4 if rul <= 4 else 12 if rul <= 12 else 24} 小时寿命阈值"
                )
            if deviations:
                reasons.append("稳定工况参数偏离同工况参考超过 3σ")
            if anomaly:
                reasons.append(FAULT_NAMES[anomaly])
            half = lifetime[1]["conformal"] if lifetime else c["conformal"]
            output = {
                "rul_hours": rul if available else None,
                "rul_pieces": pieces if available else None,
                "rul_interval_hours": [max(0, rul - half[0]), rul + half[0]] if available else None,
                "rul_interval_pieces": [max(0, int(pieces - half[1])), int(pieces + half[1])]
                if available
                else None,
                "interval_nominal": 0.9,
                "pressure_now": float(current.powder_tank_pressure),
                "pressure_60s": float(p[4]),
                "pressure_trend": "上升"
                if p[4] - current.powder_tank_pressure > 0.03
                else "下降"
                if p[4] - current.powder_tank_pressure < -0.03
                else "平稳",
                "gun_health": float(p[2]) if available else None,
                "tank_health": float(p[3]),
                "anomaly_type": FAULT_NAMES[anomaly],
                "anomaly_probability": float(1 - pr[0]),
                "next_anomaly_type": FAULT_NAMES[next_kind],
                "anomaly_300s_probability": float(1 - fp[0]),
                "predicted_anomaly_eta_s": 0.0
                if anomaly
                else float(eta[0])
                if 1 - fp[0] >= 0.5
                else None,
                "warning_level": level,
                "warning_reasons": reasons,
                "sigma_deviations": deviations,
                "root_candidates": roots,
                "root_status": "model_contribution"
                if roots
                else "normal_operation"
                if not anomaly
                else "no_positive_evidence",
                "model_version": c["version"],
                "model_name": c["model_name"],
                "model_type": "neural_network",
                "input_parameters": {
                    f["key"]: (
                        float(current[f["key"]])
                        if f["type"] == "number"
                        else str(current[f["key"]])
                    )
                    for f in FIELDS
                },
                "timestamp": current.timestamp.isoformat(),
                "gun_id": int(current.gun_id),
                "seq": int(current.seq),
            }
            output["history_context"] = (
                "完整观测周期" if lifetime else "近期窗口；未提供完整周期历史"
            )
            if lifetime:
                output["model_name"] = "Lifecycle-PLE 模型组"
                output["model_version"] = lifetime[1]["version"] + "+" + c["version"]
            if self.tank_net is not None:
                output["model_version"] += "+healthple-20261007"
            result = {"status": "ok" if available else "maintenance", "outputs": output}
            if trace:
                # Exact dense readout head, not fictitious edges for temporal attention/convolutions.
                names = ["融合表征", "隐藏层1", "隐藏层2", "原始输出"]
                layers = [
                    {"name": name, "units": int(a.shape[1])} for name, a in zip(names, activations)
                ]
                result["neural"] = {
                    "model_type": "neural_network",
                    "input_parameter_count": 21,
                    "real_neuron_activations_available": True,
                    "sample_id": c["version"] + ":" + str(current.seq),
                    "model_name": c["model_name"],
                    "scope": "dense_readout_head",
                    "note": "显示真实多任务全连接输出头；时序编码器在此之前计算。输出节点为未反归一化的回归值和分类 logits，右侧为转换后的结果。",
                    "graph": {
                        "layers": layers,
                        "connections": [
                            {
                                "from": i,
                                "to": i + 1,
                                "weights": layer.weight.detach().numpy().tolist(),
                            }
                            for i, layer in enumerate(
                                [self.net.hidden1, self.net.hidden2, self.net.output]
                            )
                        ],
                    },
                    "activation_layers": [
                        {"name": name, "values": a[0].numpy().tolist()}
                        for name, a in zip(names, activations)
                    ],
                }
            if trace and lifetime:
                result["neural"].update(
                    model_name="Lifecycle-PLE 寿命网络",
                    graph=lifetime[2],
                    activation_layers=lifetime[3],
                    note="显示寿命网络真实全连接输出头，SiLU 激活；分段线性编码与首层投影在此前计算。三个节点是标准化寿命小时、件数和健康度。异常 logits 与压力由 Patch-Attention、料斗健康由 Health-PLE 独立计算。",
                )
            output["latency_ms"] = (time.perf_counter() - start) * 1000
            return result
