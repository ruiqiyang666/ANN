"""New, correlated 1 Hz samples calibrated from existing training observations.

No historical row, target or stored prediction is replayed. Canonical model inputs
and the instrument rail are two explicitly related views of each generated sample.
"""

from collections import deque
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
from domain.contract import NUMERIC, STATES
from domain.real_contract import REAL_FIELDS
from inference.history import HistoryState

PAIRED = ("Feedrate", "Carrier_gas", "Press._Hopper", "Disk", "Stirrer", "Feed_Factor", "Weight_Hopper", "Station")

class SimulationProfile:
    basis = "training_distribution"

    @classmethod
    def code_defaults(cls):
        """Fictional display inputs only; no learned distribution or predictions."""
        profile = cls.__new__(cls)
        profile.basis = "code_defaults"
        nominal = dict(
            gun_current=520., power_supply_voltage=56.6, gun_voltage=55., net_power=28.6,
            primary_gas_flow=24., secondary_gas_flow=8., shroud_gas_flow=12.,
            cooling_gas_flow=10., cooling_water_flow=12., cooling_water_conductivity=5.,
            kerosene_back_pressure=2., air_jet=3., silvent_air_knife=2.,
            feeder_carrier_gas=4., powder_tank_pressure=.18, feeder_vibrator_pressure=2.,
            feeder_disk_speed=20., feeder_stirrer_speed=30., powder_feed_rate=10.,
        )
        profile.mean = np.array([[nominal[key] for key in NUMERIC] for _ in STATES])
        for state in ("powder_clear", "exchange", "feed_prepare"):
            profile.mean[STATES.index(state), NUMERIC.index("powder_feed_rate")] = 0
        profile.std = profile.mean * .025
        profile.transforms = [np.eye(len(NUMERIC)) for _ in STATES]
        profile.instrument = {}
        profile.disk_full_scale = 30.
        profile.stirrer_full_scale = 45.
        return profile

    def __init__(self, frame, bundle, instrument=None):
        normal = frame[frame.y_anomaly.eq(0)] if "y_anomaly" in frame else frame
        self.mean = np.asarray(bundle["normal_mean"], dtype=float).copy()
        self.std = np.maximum(np.asarray(bundle["normal_std"], dtype=float), 1e-6)
        self.transforms = []
        for i, state in enumerate(STATES):
            rows = normal.loc[normal.operation_state.eq(state), NUMERIC].iloc[::5]
            correlation = rows.corr().fillna(0).to_numpy() if len(rows) > 20 else np.eye(19)
            np.fill_diagonal(correlation, 1)
            # Shrink the estimate so highly correlated channels remain well-conditioned.
            correlation = .85 * correlation + .15 * np.eye(19)
            values, vectors = np.linalg.eigh(correlation)
            self.transforms.append(vectors @ np.diag(np.sqrt(np.maximum(values, 1e-8))))
        self.instrument = instrument or {}
        # Simulation-only full-scale calibration for speed -> displayed setting percent.
        self.disk_full_scale = max(float(frame.feeder_disk_speed.max()) * 1.2, 1)
        self.stirrer_full_scale = max(float(frame.feeder_stirrer_speed.max()) * 1.2, 1)


class SimulatedStream:
    def __init__(self, profile, seed=None, now=None):
        self.profile = profile
        self.rng = np.random.default_rng(seed)
        self.buffer = deque(maxlen=701)
        self.instrument_buffer = deque(maxlen=60)
        self.history = HistoryState()
        self.history_value = None
        self.seq = -1
        self.start = (now or datetime.now(timezone(timedelta(hours=8)))).replace(microsecond=0)
        self.start -= timedelta(seconds=59)
        self.noise = self.rng.normal(size=19)
        self.phase = self.rng.uniform(0, 2 * np.pi, size=19)
        self.active_channels = self._choose_channels()
        self.weight = np.array([self._initial("Weight_Hopper_1", 4.), self._initial("Weight_Hopper_2", 5.)])

    def _initial(self, key, fallback):
        value = self.profile.instrument.get(key)
        return float(value) if isinstance(value, (int, float)) and np.isfinite(value) and value > 0 else fallback

    def _choose_channels(self):
        # Each parameter pair has its own active side; keep both columns represented.
        return dict(zip(PAIRED, map(int, self.rng.permutation([1, 1, 1, 1, 2, 2, 2, 2]))))

    def append(self, count=1):
        for _ in range(count):
            self.seq += 1
            if self.seq > 0 and self.seq % 300 == 0:
                self.active_channels = self._choose_channels()
            phase = self.seq % 300
            state = "spraying" if phase < 240 else "powder_clear" if phase < 255 else "exchange" if phase < 285 else "feed_prepare"
            sid = STATES.index(state)
            self.noise = .94 * self.noise + np.sqrt(1 - .94 ** 2) * self.rng.normal(size=19)
            correlated = self.profile.transforms[sid] @ self.noise
            slow = np.sin(self.seq / 38 + self.phase) * .2
            values = np.maximum(0, self.profile.mean[sid] + self.profile.std[sid] * (.4 * correlated + slow))
            row = dict(zip(NUMERIC, map(float, values)))
            # Smooth, intermittent operating variation; its outcome is decided by the model.
            excursion = max(0., np.sin(np.pi * (phase - 150) / 75)) if 150 < phase < 225 else 0.
            row["cooling_water_flow"] *= 1 - .38 * excursion
            row["gun_voltage"] *= 1 + .035 * excursion
            row.update(
                timestamp=pd.Timestamp(self.start + timedelta(seconds=self.seq)),
                seq=self.seq, gun_id=1, operation_state=state,
                machine_message="SIM_STATE_" + state.upper(),
            )
            self.buffer.append(row)
            self.history_value = self.history.step(row)
            self.instrument_buffer.append(self._instrument(row))

    def _instrument(self, row):
        direct = {
            "Argon": "primary_gas_flow", "Nitrogen": "secondary_gas_flow",
            "AirJet": "air_jet", "Silvent": "silvent_air_knife", "Current": "gun_current",
            "Power": "net_power", "Voltage": "gun_voltage", "Cooling_water_flow": "cooling_water_flow",
            "Conductivity": "cooling_water_conductivity",
        }
        result = {key: row[field] for key, field in direct.items()}
        inlet = self._initial("Cooling_water_inlet_temp.", 20.) + .15 * np.sin(self.seq / 90)
        result.update({
            "Cooling_water_inlet_temp.": inlet,
            "Cooling_water_outlet_temp.": inlet + 6 + .04 * row["net_power"] / max(row["cooling_water_flow"], .2),
            "O2_Sensor": self._initial("O2_Sensor", 20.9) + .03 * np.sin(self.seq / 17),
        })
        feed = row["powder_feed_rate"]
        hopper = self.active_channels["Weight_Hopper"] - 1
        self.weight[hopper] = max(.1, self.weight[hopper] - feed / 60000)
        for i in (1, 2):
            values = {
                "Feedrate": feed,
                "Carrier_gas": row["feeder_carrier_gas"],
                "Press._Hopper": row["powder_tank_pressure"] * 1000,
                "Disk": min(100., row["feeder_disk_speed"] / self.profile.disk_full_scale * 100),
                "Stirrer": min(100., row["feeder_stirrer_speed"] / self.profile.stirrer_full_scale * 100),
                "Feed_Factor": feed / max(row["feeder_disk_speed"], .1),
                "Weight_Hopper": float(self.weight[i - 1]),
                "Station": (9 + .3 * np.sin(self.seq / 19 + i)) if row["operation_state"] == "spraying" else 0.,
            }
            result.update({f"{key}_{i}": value if self.active_channels[key] == i else 0. for key, value in values.items()})
        result.update(timestamp=row["timestamp"].isoformat(), seq=row["seq"], active_channels=self.active_channels.copy())
        return result

    def frame(self):
        frame = pd.DataFrame(self.buffer)
        frame.attrs["lifetime_history"] = self.history_value
        return frame

    def instrument_snapshot(self, session_id):
        rows = list(self.instrument_buffer)
        current = rows[-1]
        fields = [dict(f, unit="µS/cm") if f["key"] == "Conductivity" else f for f in REAL_FIELDS]
        return dict(
            data_source="simulated", simulation_basis=self.profile.basis,
            source=dict(id=session_id, name="代码生成的演示模拟输入" if self.profile.basis == "code_defaults" else "基于已有数据分布的模拟输入"),
            timestamp=current["timestamp"], seq=current["seq"], fields=fields,
            active_channels=current["active_channels"],
            inputs={f["key"]: current[f["key"]] for f in fields},
            window=dict(rows=rows, count=len(rows), continuous=True),
        )
