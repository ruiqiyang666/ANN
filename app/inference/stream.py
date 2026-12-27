"""Ordered live input buffering, validation, timeout and reset behavior."""

from collections import deque
import numpy as np
import pandas as pd
from domain.contract import FIELDS, STATES
from inference.baseline import predict_window


class LivePredictor:
    """Actual one-record ingestion, bounded memory, late/gap/unit protection."""

    def __init__(self, bundle):
        self.bundle = bundle
        self.buffer = deque(maxlen=701)
        self.retired = set()
        self.last_time = None
        self.last_seq = None
        self.gun = None

    def heartbeat(self, now):
        now = pd.Timestamp(now)
        if now.tzinfo is None:
            raise ValueError("heartbeat timestamp must include timezone")
        if self.last_time is not None and (now - self.last_time).total_seconds() > 3:
            self.buffer.clear()
            return {"status": "stale", "outputs": None}
        return {"status": "alive" if self.last_time is not None else "empty", "outputs": None}

    def push(self, record):
        try:
            stamp = pd.Timestamp(record["timestamp"])
            seq = record["seq"]
            gun = record["gun_id"]
            if stamp.tzinfo is None or pd.isna(stamp):
                raise ValueError("Timezone required")
            if isinstance(seq, bool) or not isinstance(seq, (int, np.integer)):
                raise ValueError("seq must be integer")
            if isinstance(gun, bool) or not isinstance(gun, (int, np.integer)):
                raise ValueError("gun_id must be integer")
        except (KeyError, ValueError, TypeError):
            self.buffer.clear()
            return {"status": "invalid_metadata", "outputs": None}
        if self.last_time is not None and (stamp <= self.last_time or seq <= self.last_seq):
            return {"status": "late_or_duplicate", "outputs": None}
        if gun in self.retired:
            return {"status": "retired_gun", "outputs": None}
        if self.gun is not None and gun != self.gun:
            self.retired.add(self.gun)
            self.buffer.clear()
        if self.last_time is not None and (
            (stamp - self.last_time).total_seconds() != 1 or seq != self.last_seq + 1
        ):
            self.buffer.clear()
        self.gun = gun
        self.last_time = stamp
        self.last_seq = seq
        try:
            for f in FIELDS:
                value = record[f["key"]]
                if f["type"] == "number":
                    if isinstance(value, (bool, str)) or not np.isfinite(value) or value < 0:
                        raise ValueError("invalid numeric value")
                elif not isinstance(value, str):
                    raise ValueError("invalid text value")
            if record["operation_state"] not in STATES:
                raise ValueError("unknown state")
            for k, u in record.get("units", {}).items():
                expected = next((f["unit"] for f in FIELDS if f["key"] == k), None)
                if expected is None or u != expected:
                    raise ValueError("unit mismatch")
        except (KeyError, ValueError, TypeError):
            self.buffer.clear()
            return {"status": "invalid_input", "outputs": None}
        clean = {f["key"]: record[f["key"]] for f in FIELDS}
        clean.update(timestamp=stamp, seq=int(seq), gun_id=int(gun))
        self.buffer.append(clean)
        if len(self.buffer) < 60:
            return {"status": "warming_up", "needed": 60 - len(self.buffer), "outputs": None}
        return predict_window(self.bundle, pd.DataFrame(self.buffer))
