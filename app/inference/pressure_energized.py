"""Optional research forecast of operating time to the next hopper-pressure episode."""
from pathlib import Path

import numpy as np

MODEL_FILE = 'models/pressure_energized.npz'
INPUTS = ('now_Feedrate_1', 'now_Feedrate_2', 'now_Press._Hopper_1', 'now_Press._Hopper_2',
          'active1_Press._Hopper_1_mean_300s', 'active2_Press._Hopper_2_mean_300s',
          'active1_Press._Hopper_1_std_300s', 'active2_Press._Hopper_2_std_300s',
          'active1_Press._Hopper_1_slope_per_hour_300s', 'active2_Press._Hopper_2_slope_per_hour_300s',
          'product_pressure_mean', 'product_available')


def margin(pressure):
    distance = min(pressure-100, 250-pressure)
    return np.sign(distance) * np.log1p(abs(distance))


class EnergizedPressureModel:
    def __init__(self, path: Path, feature_names):
        with np.load(path, allow_pickle=False) as saved:
            if saved['target'].item() != 'energized_hours_to_next_pressure_episode' or saved['inputs'].tolist() != list(INPUTS):
                raise ValueError('Unexpected energized pressure model contract')
            self.beta, self.center, self.scale = (saved[k] for k in ('beta','median','scale'))
            self.validation = {}
            if {'heldout_episodes','event_mean_distance_hours'}.issubset(saved.files):
                count, distance = int(saved['heldout_episodes'].item()), float(saved['event_mean_distance_hours'].item())
                if count > 0 and np.isfinite(distance) and distance >= 0:
                    self.validation = {'heldout_episodes': count, 'event_mean_distance_hours': distance}
        if (self.beta.shape != (11,) or self.center.shape != (5,) or self.scale.shape != (5,)
                or not all(np.isfinite(a).all() for a in (self.beta,self.center,self.scale))
                or not (self.scale > 0).all()):
            raise ValueError('Invalid energized pressure coefficients')
        self.columns = [feature_names.index(name) for name in INPUTS]

    def estimate(self, features):
        row = np.asarray(features, dtype='float64')[self.columns]
        last = row[10] if row[11] == 1 else np.nan
        if row[0] > 0 and row[1] <= 0:
            pressure, mean, std, slope = row[2:10:2]
        elif row[1] > 0 and row[0] <= 0:
            pressure, mean, std, slope = row[3:10:2]
        else:
            pressure = mean = std = slope = np.nan
        toward_limit = slope if mean >= 175 else -slope
        values = np.array([margin(pressure), margin(mean), margin(last), std, toward_limit])
        missing = ~np.isfinite(values)
        if missing.all():
            return None
        scaled = np.clip((np.where(missing, self.center, values)-self.center)/self.scale, -8, 8)
        hours = float(np.log(2) * np.exp(self.beta[0] + scaled @ self.beta[1:6] + missing @ self.beta[6:]))
        return {'hours': hours, 'status': 'research', **self.validation} if np.isfinite(hours) else None
