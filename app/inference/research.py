"""Research candidates of the electrode life models (v5, v6), shown from their held-out predictions.

The v5 and v6 research runs wrote, for every processing origin, what the fold model that never
saw that origin's electrode cycle predicted. This adapter serves those recorded predictions on
the same replay as the other life models, so every candidate can be read on the realtime page
beside the released ones.

It runs no weights: a model here is its ledger. Nothing is recomputed per request, the models are
not released, and the page says so. See scripts/package_life_ledger.py for what the bundle holds
and which checks it passed when it was written.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from inference.electrode import sha256

HORIZONS = (1.0, 4.0, 8.0)
HOLD_SECONDS = 60  # the latest origin stays the current prediction between products


class LedgerBundle:
    """Validated, read-only access to one exported ledger; `models` holds the selectable models."""

    def __init__(self, folder):
        self.folder = Path(folder).resolve()
        self.manifest = json.loads((self.folder / "manifest.json").read_text(encoding="utf-8"))
        m = self.manifest
        if m.get("kind") != "life_ledger_v1":
            raise ValueError("Not a life-ledger bundle")
        self.version = m["version"]
        with np.load(self.folder / "ledger.npz", allow_pickle=False) as stored:
            self.arrays = {key: np.asarray(stored[key]) for key in stored.files}
        self.times = self.arrays["t"].astype("int64")
        if len(self.times) != int(m["origins"]) or not np.all(np.diff(self.times) > 0):
            raise ValueError("Ledger origins must be chronological and complete")
        self.curve_hours = [float(h) for h in m["horizons_hours"]]
        self.horizon_index = [int(np.flatnonzero(np.isclose(self.curve_hours, h))[0]) for h in HORIZONS]
        self.policy, self.rate = dict(m["alarm_policy"]), float(m["products_per_processing_hour"])
        self.cycle_ids = list(m["cycle_ids"])
        self.segments = [dict(segment) for segment in m["showcase_segments"]]
        self.segment = self.segments[0]
        self.models = {spec["id"]: LedgerModel(self, spec) for spec in m["models"]}

    def verify(self):
        for name, expected in self.manifest["files"].items():
            if sha256(self.folder / name) != expected:
                raise RuntimeError(f"Bundle artifact changed: {name}")
        return True


class LedgerModel:
    """One research candidate; the interface matches the other replay models."""

    def __init__(self, bundle, spec):
        self.bundle, self.spec = bundle, dict(spec)
        self.id, self.version = spec["id"], f"{bundle.version}:{spec['id']}"
        self.segment, self.segments = bundle.segment, bundle.segments
        a = bundle.arrays
        self.curve, self.q = a[f"{self.id}_curve"].astype("float64"), a[f"{self.id}_quant"].astype("float64")
        self.warn, self.threshold = a[f"{self.id}_warn"].astype("float64"), a[f"{self.id}_threshold"].astype("float64")
        self.emitted, self.active = a[f"{self.id}_emitted"], a[f"{self.id}_active"]
        self.confirmations, self.last_alarm = a[f"{self.id}_confirmations"], a[f"{self.id}_last_alarm"]
        self.x, self.z = a[f"x_{spec['feature_set']}"], a[f"z_{spec['feature_set']}"]
        self.features = list(spec["features"])
        if not (len(self.curve) == len(bundle.times) and self.x.shape[1] == len(self.features)
                and np.isfinite(self.curve).all() and np.isfinite(self.q).all() and np.all(np.diff(self.q, axis=1) >= -1e-6)):
            raise ValueError(f"{self.id}: the ledger is incomplete or its quantiles are not ordered")

    def verify(self):
        return self.bundle.verify()

    def summary(self):
        b, spec, m = self.bundle, self.spec, self.bundle.manifest
        return {
            "id": self.id, "kind": "survival", "version": self.version, "bundle": b.version, "generation": spec["generation"],
            "research": True, "held_out_replay": True,
            "name": spec["name"], "name_en": spec["name_en"], "short": spec["short"], "short_en": spec["short_en"],
            "describe": spec["describe"], "describe_en": spec["describe_en"], "family": spec["family"],
            "source": m["source"], "features": len(self.features), "sensors": int(m["sensors"]), "members": [spec["source_name"]],
            "warning": spec["warning"], "alarm_policy": b.policy, "origin_seconds": 10, "hold_seconds": HOLD_SECONDS,
            "horizons": list(HORIZONS), "curve_hours": b.curve_hours, "cap_hours": float(m["cap_hours"]),
            "interval": [m["quantiles"][0], m["quantiles"][2]], "products_per_processing_hour": b.rate,
            "segment": dict(name=self.segment["name"], label=self.segment["label"]),
            "segments": [dict(name=segment["name"], label=segment["label"]) for segment in self.segments],
            "limits": m["limits"], "evaluation": spec["evaluation"],
        }

    def position(self, stamp):
        """Latest processing origin at or before `stamp`, at most HOLD_SECONDS old."""
        times = self.bundle.times
        i = int(np.searchsorted(times, stamp, side="right")) - 1
        if i < 0 or stamp - int(times[i]) > HOLD_SECONDS:
            return None
        return i

    def outputs(self, stamp):
        """Prediction block for one replayed second, or the reason there is none."""
        b, i = self.bundle, self.position(stamp)
        if i is None:
            return dict(status="idle", reason="当前不在加工原点：模型只在确认加工的 10 秒原点更新",
                        model_version=self.version, model_id=self.id)
        origin, last, active = int(b.times[i]), int(self.last_alarm[i]), bool(self.active[i])
        q, threshold, score = self.q[i], float(self.threshold[i]), float(self.warn[i])
        age = float(b.arrays["age_h"][i])
        order = np.argsort(-np.abs(self.z[i]))[:6]
        return dict(
            status="ok", reason="", model_version=self.version, model_id=self.id, model_name=self.spec["name"],
            score=score, threshold=threshold, above=bool(score >= threshold),
            alarm_active=active, alarm_emitted=bool(self.emitted[i]),
            confirmations=int(self.confirmations[i]), confirm_needed=int(b.policy["confirm_origins"]),
            alarm_at=pd.Timestamp(last, unit="s").isoformat() if active and last >= 0 else None,
            alarm_age_s=int(stamp - last) if active and last >= 0 else None,
            rul_hours=float(q[1]), rul_interval_hours=[float(q[0]), float(q[2])],
            rul_pieces=int(q[1] * b.rate), rul_interval_pieces=[int(q[0] * b.rate), int(q[2] * b.rate)],
            horizons=[dict(hours=h, probability=float(self.curve[i, k])) for h, k in zip(HORIZONS, b.horizon_index)],
            curve=[float(v) for v in self.curve[i]], base=[float(v) for v in b.arrays["base"][i]],
            age_hours=age, age_pieces=int(age * b.rate),
            origin=pd.Timestamp(origin, unit="s").isoformat(), origin_age_s=int(stamp - origin),
            cycle_id=b.cycle_ids[int(b.arrays["cycle"][i])], held_out=True, recorded=True,
            inputs=[dict(key=self.features[k], value=float(self.x[i, k]) if np.isfinite(self.x[i, k]) else None,
                         z=float(self.z[i, k])) for k in order],
        )

    def neural_payload(self, stamp, seq):
        """No weights are run here, so there are no activations to draw; the page shows the curve."""
        return None
