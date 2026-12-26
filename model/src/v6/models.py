"""Comparable tabular and sequence regressors on the same cycle-balanced labels."""
import copy
import math

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler
from threadpoolctl import threadpool_limits
import torch
from torch import nn
from torch.nn import functional as F

from data import VIEWS

BAND_CUTS = [20, 30, 120, 480, 1440, 2880]
BANDS = ["0–20 min", "20–30 min", "30–120 min", "2–8 h", "8–24 h", "24–48 h", ">48 h"]
SEEDS = (17, 53, 89)
MAX_EPOCHS = 24
PATIENCE = 5
CONFIGS = {
    "compact": dict(window="10m_12h", width=12, depth=1, dropout=.10, alpha=.002, loss="exact"),
    "long": dict(window="30m_48h", width=20, depth=2, dropout=.22, alpha=.008, loss="exact"),
    "aft": dict(window="30m_48h", width=20, depth=2, dropout=.22, alpha=.008, loss="censored_aft"),
}
TABULAR = {
    "observed_lifetime": ("simple", "usage"),
    "ridge_usage": ("ridge", "usage"),
    "ridge_full": ("ridge", "full"),
    "hgb_full": ("hgb", "full"),
    "hgb_v5_voltage": ("hgb", "v5_voltage"),
    "ridge_v5_voltage": ("ridge", "v5_voltage"),
    "ridge_v5_voltage_cap_control": ("ridge_clipped_control", "v5_voltage"),
    "powered_to_calendar": ("powered_to_calendar", "full"),
}
# The clipped Ridge is an explicitly matched v5-style research control only.
TABULAR_MAIN = tuple(k for k in TABULAR if k != "ridge_v5_voltage_cap_control")


def band_index(target):
    return np.searchsorted(BAND_CUTS, target, side="left")


def encode_target(minutes):
    return np.log1p(np.asarray(minutes) / 60.)


def inverse_target(log_value):
    value = np.maximum(np.asarray(log_value, dtype=np.float64), 0.)
    with np.errstate(over="raise", invalid="raise"):
        minutes = 60. * np.expm1(value)
    if not np.isfinite(minutes).all():
        raise FloatingPointError("Non-finite duration")
    return minutes


def balanced(y, idx, target, natural=None):
    """Assign equal cycle totals, and partly balance duration bands within cycles."""
    groups = pd.DataFrame({"cycle": y.cycle_id.iloc[idx].to_numpy(),
                           "band": band_index(target if natural is None else natural),
                           "status": y.status.iloc[idx].to_numpy()})
    same = groups.groupby(["cycle", "band", "status"], observed=True).band.transform("size")
    n = groups.groupby("cycle", observed=True).band.transform("size")
    bucket = 1. / same
    weight = .55 / n + .45 * bucket / bucket.groupby(groups.cycle).transform("sum")
    return weight.to_numpy() / weight.sum()


def subset_supervision(data, use_bound=False, stride=1, powered=False):
    y = data.y
    exact = y.status.eq(1)
    mask = (exact | y.status.eq(2)) if use_bound else exact
    if powered:
        mask = exact & y.remaining_observed_power_minutes.notna()
    # A fixed chronological stride within each cycle reduces redundant gradients.
    selection = y.loc[mask].groupby("cycle_id", sort=False).cumcount().mod(stride).eq(0)
    idx = selection[selection].index.to_numpy()
    duration = y.minutes_to_event.fillna(y.minutes_to_event_lower_bound).to_numpy()[idx]
    label = y.remaining_observed_power_minutes.to_numpy()[idx] if powered else duration
    return idx, label, balanced(y, idx, label, duration), exact.to_numpy()[idx]


def fit_tabular(name, data):
    family, view = TABULAR[name]
    x = data.x[VIEWS[view]].replace([np.inf, -np.inf], np.nan)
    model = dict(kind=family, view=view, columns=VIEWS[view])
    if family == "simple":
        # These are observation spans, not inferred installation-to-failure ages.
        known_start = ~data.audit.cycle_id.isin(["L000", "L014"])
        spans = data.audit.loc[known_start, "calendar_h"].to_numpy() * 60.
        model["spans"] = spans
        return model
    idx, target, w, _ = subset_supervision(data, powered=(family == "powered_to_calendar"))
    log_y = encode_target(np.minimum(target, 120.) if family == "ridge_clipped_control" else target)
    if family == "hgb":
        reg = HistGradientBoostingRegressor(max_iter=130, max_leaf_nodes=11, min_samples_leaf=96,
                                             learning_rate=.06, l2_regularization=4.,
                                             max_bins=63, early_stopping=False, random_state=6)
        with threadpool_limits(limits=4):
            reg.fit(x.iloc[idx], log_y, sample_weight=w * len(w))
    else:
        reg = make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
                            RobustScaler(quantile_range=(10, 90)), Ridge(alpha=.08))
        reg.fit(x.iloc[idx], log_y, ridge__sample_weight=w)
    if family == "powered_to_calendar":
        table = data.audit
        valid = table.power_known_h.ge(.90 * table.calendar_h)
        model["duty_prior"] = float((table.loc[valid, "powered_h"] / table.loc[valid, "power_known_h"]).median())
        if not 0 < model["duty_prior"] <= 1:
            raise ValueError("No usable powered duty prior")
    return dict(model, estimator=reg, fitted_rows=len(idx))


def predict_tabular(model, data):
    if model["kind"] == "simple":
        hours = data.x.since_first_observation_h.to_numpy() * 60.
        spans = model["spans"]
        typical = np.median(spans)
        # Condition on the observed span so far. Beyond all support, use a
        # small residual rather than pretending that the event already happened.
        values = [np.median(spans[spans > t]) - t if np.any(spans > t) else typical / 10. for t in hours]
        return np.asarray(values), None
    frame = data.x[model["columns"]].replace([np.inf, -np.inf], np.nan)
    with threadpool_limits(limits=4):
        raw = inverse_target(model["estimator"].predict(frame))
    if model["kind"] == "ridge_clipped_control":
        raw = np.minimum(raw, 120.)
    if model["kind"] != "powered_to_calendar":
        return raw, None
    observed_hours = data.x.power_coverage_24h.to_numpy() * 24.
    recent = data.x.powered_share_24h.fillna(model["duty_prior"]).to_numpy()
    prior_hours = 12.
    duty = (recent * observed_hours + model["duty_prior"] * prior_hours) / (observed_hours + prior_hours)
    return raw / duty, raw


def fit_transform(arr):
    flat = arr.reshape(-1, arr.shape[-1])
    present = np.any(np.isfinite(flat), axis=0)
    location, scale = np.zeros(flat.shape[-1]), np.ones(flat.shape[-1])
    if np.any(present):
        quantiles = np.nanquantile(flat[:, present], [.1, .5, .9], axis=0)
        location[present] = quantiles[1]
        spread = quantiles[2] - quantiles[0]
        scale[present] = np.where(spread > 1e-6, spread, 1.)
    return location.astype("float32"), scale.astype("float32")


def tensor_inputs(data, config, transforms=None, indices=None):
    use = slice(None) if indices is None else indices
    inputs = [data.x[VIEWS["full"]].to_numpy(dtype="float32")[use],
              *(q[use] for q in data.sequence[config["window"]])]
    if transforms is None:
        transforms = [fit_transform(a) for a in inputs]
    normalized = []
    for a, (center, scale) in zip(inputs, transforms):
        valid = np.isfinite(a)
        scaled = np.clip((a - center) / scale, -12., 12.)
        normalized.append(torch.from_numpy(np.concatenate(
            [np.where(valid, scaled, 0.), valid.astype("float32")], axis=-1)))
    return tuple(normalized), transforms


class CausalBlock(nn.Module):
    def __init__(self, dim, dilation, dropout):
        super().__init__()
        self.left = 2 * dilation
        self.conv = nn.Conv1d(dim, dim, kernel_size=3, dilation=dilation)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return x + self.dropout(F.gelu(self.conv(F.pad(x, (self.left, 0)))))


class HistoryEncoder(nn.Module):
    def __init__(self, family, size, config, steps):
        super().__init__()
        width, depth, dropout = (config[n] for n in ("width", "depth", "dropout"))
        self.family = family
        if family == "gru":
            self.temporal = nn.GRU(size, width, num_layers=depth, batch_first=True,
                                   dropout=dropout if depth > 1 else 0.)
        else:
            self.input = nn.Linear(size, width)
            self.temporal = nn.Sequential(*(CausalBlock(width, 2 ** i, dropout) for i in range(depth)))
            # Combine the last token with the mean across the entire causal window.
        self.time_position = nn.Parameter(torch.zeros(steps, size))

    def forward(self, x):
        x = x + self.time_position
        if self.family == "gru":
            h, _ = self.temporal(x)
        else:
            h = self.temporal(self.input(x).transpose(1, 2)).transpose(1, 2)
        return torch.cat([h[:, -1], h.mean(dim=1)], dim=1)


class Regressor(nn.Module):
    def __init__(self, family, config, dims):
        super().__init__()
        (tab_dim, short, long) = dims
        width = config["width"]
        self.short = HistoryEncoder(family, short[1], config, short[0])
        self.long = HistoryEncoder(family, long[1], config, long[0])
        self.tabular = nn.Sequential(nn.Linear(tab_dim, width), nn.GELU())
        self.out = nn.Sequential(nn.Dropout(config["dropout"]), nn.Linear(5 * width, width),
                                 nn.GELU(), nn.Linear(width, 1))
        nn.init.constant_(self.out[-1].bias, 2.)
        if config["loss"] == "censored_aft":
            self.raw_scale = nn.Parameter(torch.tensor(.2))
        self.loss = config["loss"]

    def forward(self, tab, short, long):
        return self.out(torch.cat([self.tabular(tab), self.short(short), self.long(long)], dim=-1)).squeeze(-1)

    def per_row_loss(self, pred, target, exact):
        if self.loss == "exact":
            return F.smooth_l1_loss(pred, target, reduction="none", beta=.55)
        sigma = F.softplus(self.raw_scale) + .15
        z = (pred - target) / sigma
        density = .5 * z.square() + torch.log(sigma) + .5 * math.log(2. * math.pi)
        survival = -torch.special.log_ndtr(z)
        return torch.where(exact, density, survival)


def init_model(family, config, tensors):
    dims = [tensors[0].shape[-1], *[tuple(t.shape[1:]) for t in tensors[1:]]]
    return Regressor(family, config, dims), dims


@torch.inference_mode()
def network_output(net, tensors, size=1024):
    net.eval()
    values = [net(*(a[start:start + size] for a in tensors))
              for start in range(0, len(tensors[0]), size)]
    return torch.cat(values).numpy()


def fit_network(family, config, seed, data, validation=None, fixed_epochs=None):
    torch.manual_seed(seed)
    idx, target, weight, exact = subset_supervision(data, config["loss"] != "exact", stride=3)
    tensors, transforms = tensor_inputs(data, config, indices=idx)
    duration = torch.as_tensor(encode_target(target), dtype=torch.float32)
    weights = torch.as_tensor(weight * len(idx), dtype=torch.float32)
    exact = torch.from_numpy(exact)
    if validation is not None:
        vi, vt, vw, _ = subset_supervision(validation, stride=2)
        v_tensors, _ = tensor_inputs(validation, config, transforms, vi)
        v_target = encode_target(vt)
    net, dims = init_model(family, config, tensors)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=config["alpha"])
    batch_size = 384
    curve = []
    best_metric, best, best_epoch = math.inf, None, 0
    for epoch in range(1, (fixed_epochs or MAX_EPOCHS) + 1):
        net.train()
        order = torch.randperm(len(idx))
        total = 0.
        for selected in order.split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            z = net(*(a[selected] for a in tensors))
            loss = (net.per_row_loss(z, duration[selected], exact[selected]) * weights[selected]).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 3.)
            optimizer.step()
            total += float(loss.detach()) * len(selected)
        train_output = network_output(net, tensors)
        exact_mask = exact.numpy()
        train_log_mae = np.average(np.abs(train_output[exact_mask] - duration.numpy()[exact_mask]),
                                   weights=weight[exact_mask])
        metric = None
        if validation is not None:
            val = network_output(net, v_tensors)
            metric = float(np.dot(np.abs(val - v_target), vw))
        curve.append(dict(epoch=epoch, weighted_train_objective=total / len(idx),
                          train_exact_log_mae=float(train_log_mae), validation_log_mae=metric))
        if metric is None or metric < best_metric - .0005:
            best = copy.deepcopy(net.state_dict())
            best_epoch = epoch
            best_metric = metric if metric is not None else best_metric
        if validation is not None and epoch >= best_epoch + PATIENCE:
            break
    if best is None:
        raise RuntimeError("Network fitting did not produce a finite checkpoint")
    checkpoint = dict(family=family, config=config, seed=seed, weights=best, transforms=transforms,
                      dims=dims, best_epoch=best_epoch,
                      parameter_count=sum(p.numel() for p in net.parameters()),
                      fitted_rows=len(idx), fitted_exact=int(exact.sum()), fitted_censored=int((~exact).sum()),
                      aft_scale=float((F.softplus(best["raw_scale"]) + .15).item()) if "raw_scale" in best else None)
    return checkpoint, curve


def predict_network(checkpoint, data):
    net = Regressor(checkpoint["family"], checkpoint["config"], checkpoint["dims"])
    net.load_state_dict(checkpoint["weights"])
    tensors, _ = tensor_inputs(data, checkpoint["config"], checkpoint["transforms"])
    return inverse_target(network_output(net, tensors))
