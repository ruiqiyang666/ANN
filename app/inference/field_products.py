"""Completed products, using the original training segmentation and validity rules."""
import numpy as np
import pandas as pd

RULES = {'station_threshold_rpm': 50, 'minimum_station_samples': 15, 'maximum_sampling_gap_seconds': 2, 'minimum_sampling_coverage': 0.95, 'voltage_failure_below_v': 51, 'feedrate_failure_below': 9.1, 'feedrate_failure_above': 11.1, 'pressure_failure_below': 100, 'pressure_failure_above': 250, 'powered_current_above_a': 100, 'powered_power_above_kw': 5}

def contiguous_runs(d, mask, maxgap=2):
    mask = mask.fillna(False)
    gap = d.timestamp.diff().dt.total_seconds()
    starts = mask & (~mask.shift(fill_value=False) | gap.gt(maxgap))
    group = starts.cumsum()
    for _, q in d[mask].groupby(group[mask], sort=False):
        yield q

def failure_bits(voltage, feed, pressure, cfg):
    values = np.asarray([voltage, feed, pressure], dtype=float)
    if not np.isfinite(values).all():
        return (None, None, None)
    v, f, p = np.round(values, 10)
    return (int(v < cfg['voltage_failure_below_v']), int(f < cfg['feedrate_failure_below'] or f > cfg['feedrate_failure_above']), int(p < cfg['pressure_failure_below'] or p > cfg['pressure_failure_above']))

def extract_products(d, cfg, station_threshold=None, minimum=None):
    rows = []
    threshold = cfg['station_threshold_rpm'] if station_threshold is None else station_threshold
    minimum = cfg['minimum_station_samples'] if minimum is None else minimum
    gap = d.timestamp.diff().dt.total_seconds()
    maxgap = cfg['maximum_sampling_gap_seconds']
    for station in [1, 2]:
        active = d[f'Station_{station}'].gt(threshold)
        for q in contiguous_runs(d, active, maxgap):
            if len(q) < minimum:
                continue
            left, right = (int(q.index[0]), int(q.index[-1]))
            start, end = (q.timestamp.iloc[0], q.timestamp.iloc[-1])
            f1 = q.Feedrate_1.gt(0)
            f2 = q.Feedrate_2.gt(0)
            n1, n2 = (int(f1.sum()), int(f2.sum()))
            hopper = 1 if n1 > n2 else 2 if n2 > n1 else None
            record = dict(station=station, start=start, end=end, samples=len(q), coverage=len(q) / ((end - start).total_seconds() + 1), hopper=hopper, dual_feed_samples=int((f1 & f2).sum()), other_station_running_samples=int(q[f'Station_{3 - station}'].gt(threshold).sum()), left_boundary_observed=left > 0 and gap.iloc[left] <= maxgap and (not active.iloc[left - 1]), right_boundary_observed=right < len(d) - 1 and gap.iloc[right + 1] <= maxgap and (not active.iloc[right + 1]), label_available_at=d.timestamp.iloc[right + 1] if right < len(d) - 1 and (not active.iloc[right + 1]) and (gap.iloc[right + 1] <= maxgap) else pd.NaT, conflict_samples=int(q.timestamp_conflict.sum()), source_start=q.source_id.iloc[0], source_row_start=int(q.source_row.iloc[0]), source_end=q.source_id.iloc[-1], source_row_end=int(q.source_row.iloc[-1]), voltage_mean=np.nan, feedrate_mean=np.nan, pressure_mean=np.nan, spray_samples=0, current_median=np.nan, argon_median=np.nan, nitrogen_median=np.nan, powered_fraction=np.nan, zero_feed_samples=np.nan, label_missing_values=0)
            # A rotating station without an identifiable feeding hopper is still
            # an invalid observed segment. Keep the full feature schema missing
            # rather than omitting columns required by the frozen model.
            record.update(voltage_std=np.nan, voltage_min=np.nan, voltage_max=np.nan)
            if hopper:
                selected_feed = q[f'Feedrate_{hopper}']
                z = q[selected_feed.gt(0)]
                record.update(spray_samples=len(z), voltage_mean=z.Voltage.mean(), feedrate_mean=z[f'Feedrate_{hopper}'].mean(), pressure_mean=z[f'Press._Hopper_{hopper}'].mean(), voltage_std=z.Voltage.std(), voltage_min=z.Voltage.min(), voltage_max=z.Voltage.max(), current_median=z.Current.median(), argon_median=z.Argon.median(), nitrogen_median=z.Nitrogen.median(), powered_fraction=((z.Current > cfg['powered_current_above_a']) & (z.Power > cfg['powered_power_above_kw'])).mean(), zero_feed_samples=int(selected_feed.eq(0).sum()), label_missing_values=int(q[[f'Feedrate_{hopper}']].isna().sum().sum() + z[['Voltage', f'Press._Hopper_{hopper}']].isna().sum().sum()), station_voltage_mean=q.Voltage.mean(), station_feedrate_mean=selected_feed.mean(), station_pressure_mean=q[f'Press._Hopper_{hopper}'].mean(), within_current_range=q.Current.max() - q.Current.min(), within_argon_range=q.Argon.max() - q.Argon.min(), within_nitrogen_range=q.Nitrogen.max() - q.Nitrogen.min())
            bits = failure_bits(record['voltage_mean'], record['feedrate_mean'], record['pressure_mean'], cfg)
            record.update(voltage_fail=bits[0], feedrate_fail=bits[1], hopper_pressure_fail=bits[2])
            reasons = []
            if not hopper:
                reasons.append('unknown_active_hopper')
            if not record['left_boundary_observed'] or not record['right_boundary_observed']:
                reasons.append('unobserved_product_boundary')
            if record['coverage'] < cfg['minimum_sampling_coverage']:
                reasons.append('sampling_coverage_below_minimum')
            if record['dual_feed_samples']:
                reasons.append('both_hoppers_feeding')
            if record['other_station_running_samples']:
                reasons.append('both_stations_running')
            if record['conflict_samples']:
                reasons.append('timestamp_conflict')
            if record['label_missing_values']:
                reasons.append('missing_rule_values')
            if any((x is None for x in bits)):
                reasons.append('unknown_rule_mean')
            record['quality_flags'] = ';'.join(reasons)
            record['label_valid'] = int(not reasons)
            record['failure'] = int(any(bits)) if not reasons else None
            record['failure_type'] = '|'.join((name for name, flag in zip(['voltage', 'feedrate', 'hopper_pressure'], bits) if flag == 1)) if not reasons else 'unknown'
            if record['failure'] == 0:
                record['failure_type'] = 'none'
            alternate = failure_bits(record.get('station_voltage_mean', np.nan), record.get('station_feedrate_mean', np.nan), record.get('station_pressure_mean', np.nan), cfg)
            record['averaging_scope_disagreement'] = bits != alternate
            rows.append(record)
    return rows
