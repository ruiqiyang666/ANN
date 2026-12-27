"""Causal feature construction for the frozen 28-input model.
Uses the original v2/v4 feature formulas and accepts a separate completed-product stream.
"""
import numpy as np
import pandas as pd

PRODUCT_FIELDS = (
    "voltage_mean", "voltage_std", "voltage_min", "voltage_max",
    "feedrate_mean", "pressure_mean", "current_median", "argon_median", "nitrogen_median",
    "hopper", "station", "coverage", "voltage_fail", "feedrate_fail", "hopper_pressure_fail",
)

def time_seconds(values):
    return np.asarray(values, dtype='datetime64[s]').astype('int64')
sec = time_seconds

def masked_window_statistics(values, valid, ends, left, clock):
    """Statistics fit only observed operating rows, with slopes per clock hour."""
    a = np.where(valid, values, 0).astype('float64')

    def csum(x):
        return np.r_[0.0, np.cumsum(x, dtype='float64')]
    c = csum(valid)
    sx = csum(a)
    sx2 = csum(a * a)
    st = csum(clock * valid)
    st2 = csum(clock * clock * valid)
    stx = csum(clock * a)
    n = c[ends + 1] - c[left]
    total = sx[ends + 1] - sx[left]
    mean = total / np.maximum(n, 1)
    std = np.sqrt(np.maximum(0, (sx2[ends + 1] - sx2[left]) / np.maximum(n, 1) - mean * mean))
    tsum = st[ends + 1] - st[left]
    txsum = stx[ends + 1] - stx[left]
    den = st2[ends + 1] - st2[left] - tsum * tsum / np.maximum(n, 1)
    slope = (txsum - tsum * mean) / np.maximum(den, 1e-08)
    mean[n < 1] = np.nan
    std[n < 2] = np.nan
    slope[(n < 10) | (den < 1e-06)] = np.nan
    return (mean, std, slope, n)

def window_stats(v, valid, ends, left, clock):

    def cs(a):
        return np.r_[0.0, np.cumsum(a, dtype=float)]

    def diff(a):
        return a[ends + 1] - a[left]
    a = np.where(valid, v, 0)
    n = diff(cs(valid))
    mean = diff(cs(a)) / np.maximum(n, 1)
    std = np.sqrt(np.maximum(0, diff(cs(a * a)) / np.maximum(n, 1) - mean * mean))
    st = diff(cs(clock * valid))
    den = diff(cs(clock * clock * valid)) - st * st / np.maximum(n, 1)
    slope = (diff(cs(clock * a)) - st * mean) / np.maximum(den, 1e-08)
    mean[n < 1] = np.nan
    std[n < 2] = np.nan
    slope[(n < 10) | (den < 1e-06)] = np.nan
    return (mean, std, slope, n)

def build_features(fields, t, x, seen, block, ends, all_products):
    if all_products.empty or all_products.label_available_at.isna().all():
        # The original feature contract represents unavailable products with NaNs.
        # Keep indexing well-defined before the first completed product.
        all_products = pd.DataFrame([{
            "start": pd.Timestamp(0), "label_available_at": pd.Timestamp(0), "label_valid": 0,
            **dict.fromkeys(PRODUCT_FIELDS, np.nan),
        }])
    FIELDS = fields
    index = np.arange(len(t))
    newblock = index == block
    powered = (x[:, 4] > 100) & (x[:, 5] > 5) & seen[:, 4] & seen[:, 5]
    prior_power = np.r_[False, powered[:-1]] & ~newblock
    off_start = np.maximum.accumulate(np.where(~powered & prior_power | newblock, index, 0))
    restart = powered & ~prior_power & (index - off_start >= 60)
    operation_start = np.maximum.accumulate(np.where(newblock | restart, index, 0))
    spray = powered & ((x[:, 25] > 50) & seen[:, 25] | (x[:, 26] > 50) & seen[:, 26])
    active1 = spray & (x[:, 11] > 0) & seen[:, 11]
    active2 = spray & (x[:, 18] > 0) & seen[:, 18]
    now = t[ends]
    feature_arrays = []
    names = []

    def add(name, value):
        names.append(name)
        feature_arrays.append(np.asarray(value, dtype='float32'))
    for c, name in enumerate(FIELDS):
        add('now_' + name, np.where(seen[ends, c], x[ends, c], np.nan))
        add('observed_' + name, seen[ends, c])
    for name, mask in [('powered', powered), ('spray', spray), ('hopper1_active', active1), ('hopper2_active', active2)]:
        add('now_' + name, mask[ends])
    add('observed_operation_hours', (now - t[operation_start[ends]]) / 3600)
    energy = np.r_[0.0, np.cumsum(np.where(powered, x[:, 5], 0), dtype=float)]
    charge = np.r_[0.0, np.cumsum(np.where(powered, x[:, 4], 0), dtype=float)]
    add('observed_operation_kwh', (energy[ends + 1] - energy[operation_start[ends]]) / 3600)
    add('observed_operation_amp_hours', (charge[ends + 1] - charge[operation_start[ends]]) / 3600)
    clock = index.astype('float64') / 3600
    scopes = [('powered', powered, [0, 1, 4, 5, 6, 7, 9, 10]), ('spray', spray, [6]), ('active1', active1, [11, 13, 15]), ('active2', active2, [18, 20, 22])]
    for scope, mask, cols in scopes:
        for c in cols:
            for window in [300, 900, 3600]:
                left = np.maximum(operation_start[ends], np.searchsorted(t, now - window + 1))
                mean, std, slope, n = masked_window_statistics(x[:, c], mask & seen[:, c], ends, left, clock)
                for label, values in [('mean', mean), ('std', std), ('slope_per_hour', slope), ('coverage', n / window)]:
                    add(f'{scope}_{FIELDS[c]}_{label}_{window}s', values)
    p = all_products[all_products.label_available_at.notna()].sort_values('label_available_at').reset_index(drop=True)
    pt = time_seconds(p.label_available_at)
    ps = time_seconds(p.start)
    pi = np.searchsorted(pt, now, 'right') - 1
    safe = np.maximum(pi, 0)
    prev = p.iloc[safe]
    usable = (pi >= 0) & prev.label_valid.eq(1).to_numpy() & (pt[safe] >= t[operation_start[ends]]) & (now - pt[safe] <= 1800) & (ps[safe] >= now - 3600)
    for f in PRODUCT_FIELDS:
        add('product_' + f, np.where(usable, prev[f].to_numpy(dtype=float), np.nan))
    add('product_available', usable)
    add('product_age_seconds', np.where(usable, now - pt[safe], np.nan))
    trends = np.full((len(p), 6), np.nan)
    pv = p.voltage_mean.to_numpy()
    pc = p.current_median.to_numpy()
    pa = p.argon_median.to_numpy()
    pn = p.nitrogen_median.to_numpy()
    pok = p.label_valid.eq(1).to_numpy()
    for j in range(len(p)):
        a = np.searchsorted(pt, pt[j] - 1800)
        q = np.arange(a, j + 1)
        at_index = max(0, np.searchsorted(t, pt[j], 'right') - 1)
        q = q[ps[q] >= t[operation_start[at_index]]]
        q = q[pok[q] & (np.abs(pc[q] - pc[j]) <= 10) & (np.abs(pa[q] - pa[j]) <= 1) & (np.abs(pn[q] - pn[j]) <= 0.5)]
        if len(q) < 3:
            continue
        u = (pt[q] - pt[q[-1]]) / 3600
        v = pv[q]
        center = u - u.mean()
        den = np.sum(center ** 2)
        if den <= 1e-08:
            continue
        trends[j] = [len(q), np.sum(center * (v - v.mean())) / den, v[-1] - v[0], np.std(v), v[-1] - 51, (pt[q[-1]] - pt[q[0]]) / 3600]
    for j, n in enumerate(['count', 'voltage_slope_per_hour', 'voltage_delta', 'voltage_std', 'voltage_margin_51', 'observed_hours']):
        add('matched_product_' + n, np.where(usable, trends[safe, j], np.nan))
    stats = np.column_stack(feature_arrays).astype('float32')
    del feature_arrays, clock
    extra = []

    def add(n, a):
        names.append(n)
        extra.append(np.asarray(a, dtype='float32'))
    powered = (x[:, 4] > 100) & (x[:, 5] > 5) & seen[:, 4] & seen[:, 5]
    clock = np.arange(len(t), dtype=float) / 3600
    left = np.maximum(block[ends], np.searchsorted(t, now - 7199))
    for col in [6, 4, 0, 1]:
        mean, std, slope, n = window_stats(x[:, col], powered & seen[:, col], ends, left, clock)
        for label, a in [('mean', mean), ('std', std), ('slope_per_hour', slope), ('coverage', n / 7200)]:
            add(f'history_{FIELDS[col]}_{label}_7200s', a)
        if col == 6:
            add('history_observed_powered_hours', n / 3600)
    available = all_products[all_products.label_available_at.notna()].sort_values('label_available_at').reset_index(drop=True)
    pt = sec(available.label_available_at)
    ps = sec(available.start)
    pv = available.voltage_mean.to_numpy()
    pc = available.current_median.to_numpy()
    pa = available.argon_median.to_numpy()
    pn = available.nitrogen_median.to_numpy()
    pok = available.label_valid.eq(1).to_numpy()
    long = np.full((len(ends), 9), np.nan, dtype='float32')
    for j, n in enumerate(now):
        a = np.searchsorted(pt, max(n - 7200, int(t[block[ends[j]]])))
        b = np.searchsorted(pt, n, 'right')
        q = np.arange(a, b)
        if len(q) < 3:
            continue
        last = b - 1
        q = q[pok[q] & (ps[q] >= n - 10800) & (np.abs(pc[q] - pc[last]) <= 10) & (np.abs(pa[q] - pa[last]) <= 1) & (np.abs(pn[q] - pn[last]) <= 0.5)]
        if len(q) < 3:
            continue
        u = (pt[q] - pt[q[-1]]) / 3600
        v = pv[q]
        center = u - u.mean()
        den = center @ center
        if den <= 1e-08:
            continue
        slope = float(center @ (v - v.mean()) / den)
        drop = float(v.max() - v[-1])
        margin = float(v[-1] - 51)
        long[j] = [drop, slope, float(v.std()), len(q), margin, float(slope > 0.1), float(slope < -0.1), float(drop < 0.25), float((n - pt[q[-1]]) / 3600)]
    for j, n in enumerate(['peak_drop', 'voltage_slope', 'voltage_std', 'count', 'margin_51', 'rising', 'falling', 'near_peak', 'age_hours']):
        add('phase_' + n if n in ['rising', 'falling', 'near_peak'] else 'matched_long_' + n, long[:, j])
    return (names, np.column_stack([stats, *extra]).astype('float32'))
