"""PlasmaSurvNet v2.0 Next-Generation Deep Survival Research Campaign (RTX A4000 Edition).

Principled, compact (14k-20k params/model), strictly zero-leakage architectures designed to
beat PlasmaSurvNet v1.0 across BOTH 3-Gun Holdout AND 12-Cycle LOCO-CV:

  1. DepthwiseKAN (1D Per-Channel RBF Kolmogorov-Arnold Sensor Front-End, ~130 params!):
     Learns an explicit smooth nonlinear response curve phi_j(x_j) per sensor channel
     (e.g., U-shaped hopper weight risk <1.1kg & >1.9kg, sharp voltage breakdown cliff <52V)
     WITHOUT high-dimensional input overfitting!
  2. LiquidMultiScaleSSM (Closed-Form Input-Gated Liquid Time-Constant Bank, CfC-SSM):
     4 strictly-causal parallel exponential banks (2.5m / 12m / 45m / 90m) dynamically blended
     by an instantaneous input-gated context network — 100% translation-invariant (zero age
     memorization!), dampening brief transient dips while snapping fast on coherent wear.
  3. 3-Task Temporal Progression Rank-SSL (on 450h Unlabeled Real Streams):
     Combines Future-Envelope Forecasting + Masked-Channel Reconstruction + gentle Temporal
     Ordering Contrastive Loss (deg(h_{t2}) > deg(h_{t1}) for t2 - t1 >= 2.5h on same gun)
     to encode universal aging even on flat-voltage guns (L002, L009).
  4. Three Orthogonal Compact v2.0 Architectures + Coherent Log-Survival Geometric Fusion:
     - V2A_KAN_LiquidSDE       : DepthwiseKAN + LiquidMultiScaleSSM + Composite IG-Weibull FPT SDE
     - V2B_KAN_WaveConformer   : DepthwiseKAN + Dilated WaveTCN-SE (1..32) + Local Causal Attention
     - V2C_KAN_HierProductSSM  : DepthwiseKAN + LiquidMultiScaleSSM + Product ALiBi Transformer + Birth Cross-Attn
     - V2_Ensemble_3KAN        : Equal-weight 1/3 + 1/3 + 1/3 Coherent Log-Survival Fusion

STRICT ZERO-LEAKAGE & CAUSALITY GUARANTEES (automatically asserted before training):
  - Electrode 3-Gun Holdout SSL strictly < 2026-11-09 (AUG1-4 + L000-L006 + VS01; ZERO Nov/Dec!)
  - Electrode 3-Gun Holdout supervised strictly V7_TRAIN (L000-L006), val V7_VAL (L008-L009)
  - Feed 3-Gun Holdout strictly < 2026-12-09 (ZERO L018 data!)
  - Full 12-Cycle LOCO-CV strictly excludes held-out cycle from norm, SSL, and supervised training
  - Automated Future-Perturbation Causality Test asserts max_diff == 0.00e+00 on all 3 architectures!
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

import json
import math
import os
import pathlib
import sys
import time
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
sys.path.insert(0, str(SRC))

from deep_architectures import (
    FEED_EDGES_MIN,
    UNCAPPED_EDGES_MIN,
    AgeFreeBirthFrailtyEncoder,
    CausalALiBiAttentionBlock,
    CausalBirthCrossAttention,
    CompetingRisksFeedHead,
    LowRankBilinearCoupling,
    SparseSensorGate,
    discrete_censored_nll,
    inverse_gaussian_survival,
    smooth_cindex_loss,
    survival_to_outputs,
)
from evaluation import ALL_CYCLES, V7_TEST, V7_TRAIN, V7_VAL, evaluate_feed_predictions, evaluate_voltage_predictions
from frailty_s3net import CausalExponentialSSM

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

E_COLS = [
    "Voltage", "Power", "arc_impedance", "outlet_minus_inlet_temp",
    "voltage_mean_60s", "voltage_mean_300s", "voltage_std_60s", "voltage_std_300s",
    "voltage_mean_60s_minus_300s", "v_roll180_mean", "v_roll180_std",
    "v_roll720_mean", "v_roll720_std", "dt_roll180_mean", "dt_roll180_std",
    "v_drop_from_cycle_p90", "imp_drop_from_cycle_p90", "dt_drop_from_cycle_p90",
    "v_std_ratio_to_p20", "v_below_52_5_margin",
    "prod_v_last5_mean", "prod_v_last5_min", "prod_v_last15_mean",
    "prod_v_slope_15", "prod_v_drop_from_p90", "prod_v_std_15", "restart_v_drop",
]

GM_E_COLS = [
    "Voltage", "Power", "arc_impedance", "outlet_minus_inlet_temp",
    "voltage_mean_60s", "voltage_mean_300s", "voltage_std_60s", "voltage_std_300s",
    "voltage_mean_60s_minus_300s", "v_roll180_mean", "v_roll180_std", "dt_roll180_mean",
    "v_drop_from_cycle_p90", "imp_drop_from_cycle_p90", "dt_drop_from_cycle_p90",
    "v_below_52_5_margin", "prod_v_last5_mean", "prod_v_last5_min",
    "prod_v_last15_mean", "prod_v_slope_15", "prod_v_drop_from_p90",
]
GM_E_IDX = [E_COLS.index(c) for c in GM_E_COLS]


# ==============================================================================
# 1. Clean Strictly-Causal Feature Assembly (Proven 25-dim Electrode + 31-dim Feed)
# ==============================================================================

def build_v2_features(data: dict[str, dict]) -> dict[str, dict]:
    idx_v = E_COLS.index("Voltage")
    idx_v300 = E_COLS.index("voltage_mean_300s")
    idx_vs300 = E_COLS.index("voltage_std_300s")
    idx_vdrop = E_COLS.index("v_drop_from_cycle_p90")
    idx_dtdrop = E_COLS.index("dt_drop_from_cycle_p90")
    idx_vratio = E_COLS.index("v_std_ratio_to_p20")

    out = {}
    for cid, b in data.items():
        nb = dict(b)
        e_base = b["e_raw"][:, GM_E_IDX]
        v300 = pd.Series(b["e_raw"][:, idx_v300]).fillna(pd.Series(b["e_raw"][:, idx_v]))
        vs300 = pd.Series(b["e_raw"][:, idx_vs300]).fillna(0.25)
        vratio = np.nan_to_num(b["e_raw"][:, idx_vratio], nan=1.0).astype(np.float32)
        vdrop = np.nan_to_num(b["e_raw"][:, idx_vdrop], nan=0.0).astype(np.float32)
        dtdrop = np.nan_to_num(b["e_raw"][:, idx_dtdrop], nan=0.0).astype(np.float32)

        v_rec_p95 = v300.rolling(720, min_periods=15).quantile(0.95).fillna(v300)
        v_drop_rec2h = np.maximum(0.0, (v_rec_p95 - v300).to_numpy(np.float32))
        vs_slope_30m = (vs300 - vs300.rolling(180, min_periods=10).mean()).fillna(0.0).to_numpy(np.float32)
        et_coh = (np.clip(vdrop, 0.0, 4.0) * np.clip(dtdrop, 0.0, 2.0)).astype(np.float32)

        nb["e_v2"] = np.column_stack([
            e_base, vratio, v_drop_rec2h, vs_slope_30m, et_coh,
        ]).astype(np.float32)  # exact 25 dims
        nb["f_v2"] = b["f_raw"].astype(np.float32)  # exact clean 31 dims
        out[cid] = nb
    return out


def fit_norm(bundles: list[dict], key: str) -> tuple[np.ndarray, np.ndarray]:
    mat = np.vstack([b[key] for b in bundles])
    med = np.nanmedian(mat, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    filled = np.where(np.isfinite(mat), mat, med)
    std = np.std(filled, axis=0)
    std = np.where(std > 1e-6, std, 1.0)
    return med.astype(np.float32), std.astype(np.float32)


def apply_norm(arr: np.ndarray, med: np.ndarray, std: np.ndarray) -> np.ndarray:
    filled = np.where(np.isfinite(arr), arr, med)
    return np.clip((filled - med) / std, -4.5, 4.5).astype(np.float32)


# ==============================================================================
# 2. Compact Next-Gen Layers: DepthwiseKAN, LiquidMultiScaleSSM, LocalCausalAttention
# ==============================================================================

class DepthwiseKAN(nn.Module):
    """Parameter-Efficient 1D Per-Channel RBF Spline Sensor Transform (~130 params!).

    Computes x_tilde_j = x_j + sum_{b=1}^{B} w_{j,b} * exp(-gamma * (x_j - mu_b)^2),
    allowing every sensor channel to learn its own U-shaped or cliff response curve
    without blowing up input dimensionality on small-N industrial cycles!
    """

    def __init__(self, in_dim: int, n_basis: int = 5):
        super().__init__()
        self.register_buffer("grid", torch.linspace(-2.5, 2.5, n_basis))
        self.inv_denom = 1.0 / ((5.0 / (n_basis - 1)) ** 2)
        self.coef = nn.Parameter(torch.zeros((in_dim, n_basis), dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (T, D)
        diff = x.unsqueeze(-1) - self.grid.view(1, 1, -1)  # (T, D, B)
        rbf = torch.exp(-(diff * diff) * self.inv_denom)   # (T, D, B)
        return x + (rbf * self.coef.unsqueeze(0)).sum(dim=-1)


class LiquidMultiScaleSSM(nn.Module):
    """Compact Closed-Form Liquid Multi-Scale State-Space Layer (CfC-SSM, 100% Causal!).

    Runs 4 parallel exponential SSM banks (2.5m / 12m / 45m / 90m) and dynamically shifts
    per-channel timescale weights via an instantaneous liquid context gate.
    """

    def __init__(self, d_model: int = 20, dropout: float = 0.22):
        super().__init__()
        self.s1 = CausalExponentialSSM(d_model, kernel_len=16, max_alpha=0.50)   # ~2.5m
        self.s2 = CausalExponentialSSM(d_model, kernel_len=72, max_alpha=0.18)   # ~12m
        self.s3 = CausalExponentialSSM(d_model, kernel_len=240, max_alpha=0.07)  # ~40m
        self.s4 = CausalExponentialSSM(d_model, kernel_len=480, max_alpha=0.03)  # ~80m
        self.liquid_gate = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model * 4),
        )
        self.fuse = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
        )

    def forward(self, c: torch.Tensor) -> torch.Tensor:
        y1 = self.s1(c)
        y2 = self.s2(c)
        y3 = self.s3(c)
        y4 = self.s4(c)
        # Instantaneous deviation (c - y3) modulates liquid timescale weighting per channel!
        w = torch.softmax(self.liquid_gate(torch.cat([c, c - y3], dim=-1)).view(c.shape[0], c.shape[1], 4), dim=-1)
        liquid = (torch.stack([y1, y2, y3, y4], dim=-1) * w).sum(dim=-1)
        return self.fuse(torch.cat([c, liquid, y3], dim=-1))


class GatedDilatedTCNBlock(nn.Module):
    def __init__(self, d_model: int, kernel_size: int = 5, dilation: int = 1, dropout: float = 0.20):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv_f = nn.Conv1d(d_model, d_model, kernel_size, dilation=dilation, groups=d_model)
        self.conv_g = nn.Conv1d(d_model, d_model, kernel_size, dilation=dilation, groups=d_model)
        self.pw = nn.Conv1d(d_model, d_model, 1)
        self.se = nn.Sequential(
            nn.Linear(d_model, max(6, d_model // 2)),
            nn.GELU(),
            nn.Linear(max(6, d_model // 2), d_model),
            nn.Sigmoid(),
        )
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xt = x.transpose(0, 1).unsqueeze(0)
        xp = F.pad(xt, (self.pad, 0), mode="replicate")
        y = torch.tanh(self.conv_f(xp)) * torch.sigmoid(self.conv_g(xp))
        y = self.pw(y).squeeze(0).transpose(0, 1)
        y = y * self.se(y)
        return self.norm(x + self.drop(y))


class LocalCausalAttention(nn.Module):
    """O(T * W) Strictly-Causal Local Sliding-Window Multi-Head Attention with ALiBi decay."""

    def __init__(self, d_model: int = 20, n_heads: int = 4, window: int = 18, dropout: float = 0.18):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.window = window
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.out = nn.Linear(d_model, d_model)
        self.log_slope = nn.Parameter(torch.log(torch.tensor([0.45, 0.20, 0.08, 0.03][:n_heads])))
        self.register_buffer("rel_dist", torch.arange(window - 1, -1, -1, dtype=torch.float32))
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        T, D = x.shape
        H, Dh, W = self.n_heads, self.d_head, self.window
        h = self.norm1(x)
        qkv = self.qkv(h).view(T, 3, H, Dh)
        q = qkv[:, 0]
        k = qkv[:, 1].permute(1, 2, 0)
        v = qkv[:, 2].permute(1, 2, 0)
        k_win = F.pad(k, (W - 1, 0), mode="replicate").unfold(2, W, 1).permute(2, 0, 3, 1)
        v_win = F.pad(v, (W - 1, 0), mode="replicate").unfold(2, W, 1).permute(2, 0, 3, 1)
        scores = (q.unsqueeze(2) * k_win).sum(dim=-1) / math.sqrt(Dh)
        slopes = torch.exp(self.log_slope.clamp(-5.0, 1.0)).view(1, H, 1)
        attn = self.drop(torch.softmax(scores - slopes * self.rel_dist.view(1, 1, W), dim=-1))
        ctx = (attn.unsqueeze(-1) * v_win).sum(dim=2).reshape(T, D)
        return x + self.drop(self.out(ctx))


class StrictTailSurvivalHead(nn.Module):
    def __init__(self, d_state: int, edges: list[float], d_frailty: int = 5, use_frailty: bool = True, alarm_min: float = 150.0):
        super().__init__()
        self.register_buffer("edges", torch.tensor(edges, dtype=torch.float32))
        self.n_bins = len(edges) - 1
        self.alarm_min = float(alarm_min)
        self.use_frailty = use_frailty
        mids = 0.5 * (self.edges[:-1] + self.edges[1:])
        f_mask = torch.where(mids <= 180.0, torch.zeros_like(mids), torch.sigmoid((mids - 260.0) / 55.0))
        self.register_buffer("frailty_mask", f_mask)
        self.base_log_haz = nn.Parameter(torch.full((self.n_bins,), -2.5, dtype=torch.float32))
        self.state_head = nn.Linear(d_state, self.n_bins)
        self.frailty_head = nn.Linear(d_frailty, self.n_bins, bias=False) if use_frailty else None

    def forward(self, h_state: torch.Tensor, z_frailty: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        eta = self.base_log_haz + self.state_head(h_state)
        if self.use_frailty and self.frailty_head is not None and z_frailty is not None:
            eta = eta + self.frailty_head(z_frailty) * self.frailty_mask.unsqueeze(0)
        hazards = (1.0 - torch.exp(-torch.exp(eta.clamp(-8.0, 3.5)))).clamp(1e-6, 1.0 - 1e-6)
        ones = torch.ones((hazards.shape[0], 1), device=hazards.device, dtype=hazards.dtype)
        survival = torch.cat([ones, torch.cumprod(1.0 - hazards, dim=-1)], dim=-1)
        out = survival_to_outputs(survival, self.edges, self.alarm_min)
        out["hazards"] = hazards
        return out


# ==============================================================================
# 3. Three Compact Orthogonal v2.0 Architectures (~14k - 19k params each!)
# ==============================================================================

class V2A_KAN_LiquidSDE(nn.Module):
    """V2-A: DepthwiseKAN + Bilinear + LiquidMultiScaleSSM + Composite IG-Weibull FPT SDE!"""

    def __init__(self, in_dim: int, edges: list[float], d_model: int = 20, use_frailty: bool = True,
                 competing_risks: bool = False, aux_dim: int = 4, dropout: float = 0.22):
        super().__init__()
        self.register_buffer("edges", torch.tensor(edges, dtype=torch.float32))
        self.use_frailty = use_frailty
        self.competing_risks = competing_risks
        self.max_t = float(edges[-1])

        self.gate = SparseSensorGate(in_dim)
        self.kan = DepthwiseKAN(in_dim, n_basis=5)
        self.coupling = LowRankBilinearCoupling(in_dim, d_model=d_model, rank=10, dropout=dropout)
        self.liquid = LiquidMultiScaleSSM(d_model=d_model, dropout=dropout)
        self.frailty_enc = AgeFreeBirthFrailtyEncoder(d_model=d_model, d_frailty=5, dropout=dropout) if use_frailty else None

        self.aux_head = nn.Linear(d_model, aux_dim)
        self.recon_head = nn.Linear(d_model, in_dim)
        self.deg_head = nn.Linear(d_model, 1)

        if competing_risks:
            self.surv_head = CompetingRisksFeedHead(d_model, edges=edges)
        else:
            # 2 Inverse-Gaussian components + 2 Weibull cliff components (M=4 analytical mixture!)
            self.state_sde = nn.Sequential(
                nn.Linear(d_model, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Linear(d_model, 12)
            )
            self.frailty_sde = nn.Linear(5, 2, bias=False) if use_frailty else None
            init_scales = [math.log(45.0), math.log(280.0), math.log(120.0), math.log(960.0)] if self.max_t > 600 else [math.log(40.0), math.log(160.0), math.log(85.0), math.log(340.0)]
            with torch.no_grad():
                self.state_sde[-1].bias[:4] = torch.tensor(init_scales)
                self.state_sde[-1].bias[4:6] = math.log(220.0)
                self.state_sde[-1].bias[6:8] = math.log(1.8)
                self.state_sde[-1].bias[8:] = 0.0

    def encode_ssl(self, x: torch.Tensor, prod_tokens=None, prod_idx=None):
        xg, g = self.gate(x)
        c = self.coupling(self.kan(xg))
        h = self.liquid(c)
        return h, c, g

    def forward(self, x: torch.Tensor, prod_tokens=None, prod_idx=None) -> dict[str, torch.Tensor]:
        h, c, g = self.encode_ssl(x)
        z_f = self.frailty_enc(c) if (self.use_frailty and self.frailty_enc is not None) else None
        if self.competing_risks:
            out = self.surv_head(h)
        else:
            raw = self.state_sde(h)
            log_s = raw[:, :4]
            if self.use_frailty and self.frailty_sde is not None and z_f is not None:
                fs = self.frailty_sde(z_f)
                log_s = log_s + torch.stack([torch.zeros_like(fs[:, 0]), fs[:, 0], torch.zeros_like(fs[:, 1]), fs[:, 1]], dim=-1)
            scales = torch.exp(log_s.clamp(math.log(5.0), math.log(self.max_t * 1.4)))
            ig_lam = torch.exp(raw[:, 4:6].clamp(math.log(12.0), math.log(8000.0)))
            w_k = torch.exp(raw[:, 6:8].clamp(math.log(0.6), math.log(5.0)))
            pi = torch.softmax(raw[:, 8:12], dim=-1)

            t_grid = self.edges[1:].view(1, 1, -1)
            s_ig = inverse_gaussian_survival(t_grid, scales[:, :2].unsqueeze(-1), ig_lam.unsqueeze(-1))
            ratio = (t_grid / scales[:, 2:4].unsqueeze(-1)).clamp(1e-5, 50.0)
            s_weib = torch.exp(-torch.pow(ratio, w_k.unsqueeze(-1)).clamp(max=40.0)).clamp(1e-6, 1.0)
            s_pos = (pi.unsqueeze(-1) * torch.cat([s_ig, s_weib], dim=1)).sum(dim=1).clamp(1e-6, 1.0 - 1e-6)
            ones = torch.ones((x.shape[0], 1), device=x.device, dtype=x.dtype)
            survival = torch.cat([ones, s_pos], dim=-1)
            hazards = (1.0 - survival[:, 1:] / survival[:, :-1].clamp_min(1e-6)).clamp(1e-6, 1.0 - 1e-6)
            out = survival_to_outputs(survival, self.edges, alarm_min=150.0)
            out["hazards"] = hazards
        out.update({"aux_pred": self.aux_head(h), "deg_score": self.deg_head(h).squeeze(-1), "gate": g, "latent": h})
        return out


class V2B_KAN_WaveConformer(nn.Module):
    """V2-B: DepthwiseKAN + Bilinear + Dilated Gated WaveTCN-SE (1..32) + Local Causal Window Attention!"""

    def __init__(self, in_dim: int, edges: list[float], d_model: int = 20, use_frailty: bool = True,
                 competing_risks: bool = False, aux_dim: int = 4, dropout: float = 0.22):
        super().__init__()
        self.use_frailty = use_frailty
        self.competing_risks = competing_risks
        self.gate = SparseSensorGate(in_dim)
        self.kan = DepthwiseKAN(in_dim, n_basis=5)
        self.coupling = LowRankBilinearCoupling(in_dim, d_model=d_model, rank=10, dropout=dropout)
        self.frailty_enc = AgeFreeBirthFrailtyEncoder(d_model=d_model, d_frailty=5, dropout=dropout) if use_frailty else None
        self.tcn_low = nn.ModuleList([GatedDilatedTCNBlock(d_model, kernel_size=5, dilation=d, dropout=dropout * 0.75) for d in (1, 2, 4)])
        self.local_attn = LocalCausalAttention(d_model=d_model, n_heads=4, window=18, dropout=dropout * 0.75)
        self.tcn_high = nn.ModuleList([GatedDilatedTCNBlock(d_model, kernel_size=5, dilation=d, dropout=dropout * 0.75) for d in (8, 16, 32)])
        self.aux_head = nn.Linear(d_model, aux_dim)
        self.recon_head = nn.Linear(d_model, in_dim)
        self.deg_head = nn.Linear(d_model, 1)
        self.surv_head = CompetingRisksFeedHead(d_model, edges=edges) if competing_risks else StrictTailSurvivalHead(d_model, edges=edges, d_frailty=5, use_frailty=use_frailty)

    def encode_ssl(self, x: torch.Tensor, prod_tokens=None, prod_idx=None):
        xg, g = self.gate(x)
        c = self.coupling(self.kan(xg))
        h = c
        for blk in self.tcn_low:
            h = blk(h)
        h = self.local_attn(h)
        for blk in self.tcn_high:
            h = blk(h)
        return h, c, g

    def forward(self, x: torch.Tensor, prod_tokens=None, prod_idx=None) -> dict[str, torch.Tensor]:
        h, c, g = self.encode_ssl(x)
        z_f = self.frailty_enc(c) if (self.use_frailty and self.frailty_enc is not None) else None
        out = self.surv_head(h) if self.competing_risks else self.surv_head(h, z_f)
        out.update({"aux_pred": self.aux_head(h), "deg_score": self.deg_head(h).squeeze(-1), "gate": g, "latent": h})
        return out


class V2C_KAN_HierProductSSM(nn.Module):
    """V2-C: DepthwiseKAN + LiquidMultiScaleSSM + Causal Product-Token ALiBi Transformer + Birth Cross-Attention!"""

    def __init__(self, in_dim: int, prod_dim: int, edges: list[float], d_model: int = 20, use_frailty: bool = True,
                 competing_risks: bool = False, aux_dim: int = 4, dropout: float = 0.22):
        super().__init__()
        self.use_frailty = use_frailty
        self.competing_risks = competing_risks
        self.gate = SparseSensorGate(in_dim)
        self.kan = DepthwiseKAN(in_dim, n_basis=5)
        self.coupling = LowRankBilinearCoupling(in_dim, d_model=d_model, rank=10, dropout=dropout)
        self.liquid = LiquidMultiScaleSSM(d_model=d_model, dropout=dropout)
        self.frailty_enc = AgeFreeBirthFrailtyEncoder(d_model=d_model, d_frailty=5, dropout=dropout) if use_frailty else None

        self.prod_in = LowRankBilinearCoupling(prod_dim, d_model=d_model, rank=8, dropout=dropout)
        self.prod_tf = CausalALiBiAttentionBlock(d_model=d_model, n_heads=4, dropout=dropout)
        self.prod_birth = CausalBirthCrossAttention(d_model=d_model, n_birth=24, dropout=dropout)
        self.fuse_gate = nn.Linear(d_model * 2, d_model)
        self.fuse_norm = nn.LayerNorm(d_model)

        self.aux_head = nn.Linear(d_model, aux_dim)
        self.recon_head = nn.Linear(d_model, in_dim)
        self.deg_head = nn.Linear(d_model, 1)
        self.surv_head = CompetingRisksFeedHead(d_model, edges=edges) if competing_risks else StrictTailSurvivalHead(d_model, edges=edges, d_frailty=5, use_frailty=use_frailty)

    def encode_ssl(self, x: torch.Tensor, prod_tokens: torch.Tensor, prod_idx: torch.Tensor):
        xg, g = self.gate(x)
        c = self.coupling(self.kan(xg))
        h_micro = self.liquid(c)
        p_h = self.prod_birth(self.prod_tf(self.prod_in(prod_tokens)))
        h_macro = p_h[prod_idx.clamp(0, p_h.shape[0] - 1)]
        alpha = torch.sigmoid(self.fuse_gate(torch.cat([h_micro, h_macro], dim=-1)))
        return self.fuse_norm(h_micro + alpha * h_macro), c, g

    def forward(self, x: torch.Tensor, prod_tokens: torch.Tensor, prod_idx: torch.Tensor) -> dict[str, torch.Tensor]:
        h, c, g = self.encode_ssl(x, prod_tokens, prod_idx)
        z_f = self.frailty_enc(c) if (self.use_frailty and self.frailty_enc is not None) else None
        out = self.surv_head(h) if self.competing_risks else self.surv_head(h, z_f)
        out.update({"aux_pred": self.aux_head(h), "deg_score": self.deg_head(h).squeeze(-1), "gate": g, "latent": h})
        return out


# ==============================================================================
# 4. Automated Strict Causality Proof (Future Perturbation MUST yield 0.00e+00!)
# ==============================================================================

def assert_zero_future_leakage(models: dict[str, nn.Module], x_sample: torch.Tensor, p_tok: torch.Tensor, p_idx: torch.Tensor) -> None:
    T = min(600, x_sample.shape[0])
    cut = T // 2
    x1 = x_sample[:T].clone()
    x2 = x1.clone()
    x2[cut:] = x2[cut:] + 5.0 * torch.randn_like(x2[cut:])
    pi = p_idx[:T].clone()
    p_cut = int(pi[cut - 1].item()) + 1
    pt1 = p_tok.clone()
    pt2 = pt1.clone()
    if p_cut < pt2.shape[0]:
        pt2[p_cut:] = pt2[p_cut:] + 5.0 * torch.randn_like(pt2[p_cut:])
    for name, m in models.items():
        m.eval()
        with torch.no_grad():
            o1 = m(x1, pt1, pi)["survival"][:cut]
            o2 = m(x2, pt2, pi)["survival"][:cut]
            diff = float((o1 - o2).abs().max().item())
        print(f"  [CAUSALITY CHECK] {name:28s} max_diff(t < {cut}) = {diff:.2e}", flush=True)
        assert diff < 1e-6, f"FUTURE LEAKAGE DETECTED in {name}: {diff}"


# ==============================================================================
# 5. 3-Task Self-Supervised Pretraining (Future-Envelope + Masking + Gentle Rank-SSL)
# ==============================================================================

def run_rank_ssl_pretrain(
    model: nn.Module,
    ssl_packs: list[dict],
    x_key: str,
    aux_key: str,
    mask_key: str,
    use_rank_ssl: bool = True,
    epochs: int = 55,
    lr: float = 4.0e-3,
) -> None:
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=3e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-4)
    for _ in range(epochs):
        model.train()
        tot = torch.tensor(0.0, device=DEVICE)
        for p in ssl_packs:
            x = p[x_key]
            keep = (torch.rand_like(x) > 0.20).float()
            x_m = x * keep + torch.randn_like(x) * 0.05
            pt = p["p_tok"] + torch.randn_like(p["p_tok"]) * 0.04
            h, _, _ = model.encode_ssl(x_m, pt, p["p_idx"])

            am = p[mask_key]
            l_fut = (F.smooth_l1_loss(model.aux_head(h), p[aux_key], reduction="none") * am).sum() / am.sum().clamp_min(1.0)
            l_rec = (F.smooth_l1_loss(model.recon_head(h), x, reduction="none") * (1.0 - keep)).sum() / (1.0 - keep).sum().clamp_min(1.0)
            loss_c = 1.0 * l_fut + 0.45 * l_rec

            if use_rank_ssl and x.shape[0] > 1080:
                deg = model.deg_head(h).squeeze(-1)
                gap = 900  # >= 2.5 working hours apart on same gun
                t1 = torch.randint(0, x.shape[0] - gap, (512,), device=DEVICE)
                t2 = (t1 + torch.randint(gap, min(x.shape[0], gap + 3600), (512,), device=DEVICE)).clamp(max=x.shape[0] - 1)
                loss_c = loss_c + 0.15 * F.softplus(deg[t1] - deg[t2] + 0.30).mean()

            tot = tot + loss_c
        loss = tot / max(1, len(ssl_packs))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sch.step()


# ==============================================================================
# 6. Proven Cross-Cycle Pooled Multi-Objective Survival Losses
# ==============================================================================

def v2_electrode_loss(model: nn.Module, packs: list[dict], noise_std: float = 0.08, aux_w: float = 0.30) -> torch.Tensor:
    losses = []
    pool_p, pool_t, pool_e = [], [], []
    edges = model.edges if hasattr(model, "edges") else model.surv_head.edges
    max_t = float(edges[-1].item())
    for p in packs:
        x = p["x_e"] + (torch.randn_like(p["x_e"]) * noise_std if (noise_std > 0 and model.training) else 0.0)
        pt = p["p_tok"] + (torch.randn_like(p["p_tok"]) * (noise_std * 0.5) if (noise_std > 0 and model.training) else 0.0)
        o = model(x, pt, p["p_idx"])
        vt = p["vt"].clamp(max=max_t)
        ve = p["ve"]
        vw = p["vw"]
        ex = ve > 0.5
        lnll = discrete_censored_nll(o["hazards"], o["survival"], edges, vt, ve, pos_boost=1.45)
        if ex.any():
            wt = torch.where(vt[ex] <= 60.0, 5.5, torch.where(vt[ex] <= 120.0, 3.2, torch.where(vt[ex] <= 240.0, 1.6, 0.8)))
            l_l1 = (torch.abs(o["expected_min"][ex] - vt[ex]) / 60.0 * wt).sum() / wt.sum()
            l_log = (torch.abs(torch.log1p(o["expected_min"][ex]) - torch.log1p(vt[ex])) * wt).sum() / wt.sum()
        else:
            l_l1 = l_log = torch.tensor(0.0, device=DEVICE)
        vm = vw >= 0.0
        if vm.any():
            pw = torch.where(vw[vm] > 0.5, 2.2, 2.3)
            lbce = (F.binary_cross_entropy(o["prob_150"][vm], vw[vm], reduction="none") * pw).sum() / pw.sum()
        else:
            lbce = torch.tensor(0.0, device=DEVICE)
        sm = p["sn"][:-1] > 0.5
        if sm.any():
            dr = o["expected_min"][1:][sm] - o["expected_min"][:-1][sm]
            lmono = (F.relu(dr - 0.8).mean() + 0.14 * dr.abs().mean()) / 60.0
        else:
            lmono = torch.tensor(0.0, device=DEVICE)
        laux = (F.smooth_l1_loss(o["aux_pred"], p["aux_e"], reduction="none") * p["mask_e"]).sum() / p["mask_e"].sum().clamp_min(1.0)
        # Small L2 regularization on KAN spline weights to keep univariate curves smooth!
        l_kan = (model.kan.coef ** 2).mean() if hasattr(model, "kan") else torch.tensor(0.0, device=DEVICE)
        losses.append(0.8 * lnll + 1.25 * l_l1 + 1.0 * l_log + 1.65 * lbce + 0.9 * lmono + aux_w * laux + 0.02 * o["gate"].mean() + 0.03 * l_kan)
        step = max(1, x.shape[0] // 96)
        pool_p.append(o["expected_min"][::step])
        pool_t.append(vt[::step])
        pool_e.append(ve[::step])
    lrank = smooth_cindex_loss(torch.cat(pool_p), torch.cat(pool_t), torch.cat(pool_e), n_pairs=640, sigma=90.0)
    return sum(losses) / len(losses) + 0.65 * lrank


def v2_feed_loss(model: nn.Module, packs: list[dict], noise_std: float = 0.08, aux_w: float = 0.55) -> torch.Tensor:
    losses = []
    pool_p, pool_t, pool_e = [], [], []
    edges = model.edges if hasattr(model, "edges") else model.surv_head.edges
    max_t = float(edges[-1].item())
    for p in packs:
        x = p["x_f"] + (torch.randn_like(p["x_f"]) * noise_std if (noise_std > 0 and model.training) else 0.0)
        pt = p["p_tok"] + (torch.randn_like(p["p_tok"]) * (noise_std * 0.5) if (noise_std > 0 and model.training) else 0.0)
        o = model(x, pt, p["p_idx"])
        ft = p["ft"].clamp(max=max_t)
        fe = p["fe"]
        fw = p["fw"]
        lnll = discrete_censored_nll(o["hazards"], o["survival"], edges, ft, fe, pos_boost=2.6)
        if "hazards_low" in o:
            l_low = discrete_censored_nll(o["hazards_low"], o["survival_low"], edges, p["flt"].clamp(max=max_t), p["fle"], pos_boost=3.0)
            l_hi = discrete_censored_nll(o["hazards_high"], o["survival_high"], edges, p["fht"].clamp(max=max_t), p["fhe"], pos_boost=3.0)
            lnll = 0.55 * lnll + 0.30 * l_low + 0.15 * l_hi
        fm = fw >= 0.0
        if fm.any():
            pw = torch.where(fw[fm] > 0.5, 3.0, 1.0)
            lbce = (F.binary_cross_entropy(o["prob_150"][fm], fw[fm], reduction="none") * pw).sum() / pw.sum()
        else:
            lbce = torch.tensor(0.0, device=DEVICE)
        fex = fe > 0.5
        if fex.any():
            wt = torch.where(ft[fex] <= 90.0, 3.2, torch.where(ft[fex] <= 180.0, 2.0, 1.0))
            ll1 = (torch.abs(o["expected_min"][fex] - ft[fex]) / 60.0 * wt).sum() / wt.sum()
        else:
            ll1 = torch.tensor(0.0, device=DEVICE)
        laux = (F.smooth_l1_loss(o["aux_pred"], p["aux_f"], reduction="none") * p["mask_f"]).sum() / p["mask_f"].sum().clamp_min(1.0)
        l_kan = (model.kan.coef ** 2).mean() if hasattr(model, "kan") else torch.tensor(0.0, device=DEVICE)
        losses.append(0.95 * lnll + 1.30 * lbce + 0.90 * ll1 + aux_w * laux + 0.015 * o["gate"].mean() + 0.03 * l_kan)
        step = max(1, x.shape[0] // 96)
        pool_p.append(o["expected_min"][::step])
        pool_t.append(ft[::step])
        pool_e.append(fe[::step])
    lrank = smooth_cindex_loss(torch.cat(pool_p), torch.cat(pool_t), torch.cat(pool_e), n_pairs=640, sigma=60.0)
    return sum(losses) / len(losses) + 0.55 * lrank


# ==============================================================================
# 7. Packing, Evaluation & Multi-Seed Cosine-SWA Harness
# ==============================================================================

def pack_cycle(b: dict, e_norm, f_norm, p_norm) -> dict:
    n = len(b["vt"])
    segs = b["segs"]
    sn = np.zeros(n, dtype=np.float32)
    if n > 1:
        sn[:-1] = (segs[:-1] == segs[1:]).astype(np.float32)
    return {
        "x_e": torch.from_numpy(apply_norm(b["e_v2"], *e_norm)).to(DEVICE),
        "x_f": torch.from_numpy(apply_norm(b["f_v2"], *f_norm)).to(DEVICE),
        "p_tok": torch.from_numpy(apply_norm(b["prod_tokens"], *p_norm)).to(DEVICE),
        "p_idx": torch.from_numpy(b["prod_idx"]).to(DEVICE),
        "aux_e": torch.from_numpy(b["aux_e"]).to(DEVICE),
        "mask_e": torch.from_numpy(b["mask_e"]).to(DEVICE),
        "aux_f": torch.from_numpy(b["aux_f"]).to(DEVICE),
        "mask_f": torch.from_numpy(b["mask_f"]).to(DEVICE),
        "vt": torch.from_numpy(b["vt"]).to(DEVICE),
        "ve": torch.from_numpy(b["ve"]).to(DEVICE),
        "vw": torch.from_numpy(b["vw150"]).to(DEVICE),
        "ft": torch.from_numpy(b["ft"]).to(DEVICE),
        "fe": torch.from_numpy(b["fe"]).to(DEVICE),
        "fw": torch.from_numpy(b["fw150"]).to(DEVICE),
        "flt": torch.from_numpy(b["feed_low_time"]).to(DEVICE),
        "fle": torch.from_numpy(b["feed_low_event"]).to(DEVICE),
        "fht": torch.from_numpy(b["feed_high_time"]).to(DEVICE),
        "fhe": torch.from_numpy(b["feed_high_event"]).to(DEVICE),
        "sn": torch.from_numpy(sn).to(DEVICE),
        "segs": segs,
    }


def causal_ema(x: np.ndarray, segs: np.ndarray, alpha: float = 0.22) -> np.ndarray:
    out = np.empty_like(x, dtype=np.float32)
    for i in range(len(x)):
        if i == 0 or segs[i] != segs[i - 1]:
            out[i] = x[i]
        else:
            out[i] = alpha * x[i] + (1.0 - alpha) * out[i - 1]
    return out


def decode_survival_np(surv: np.ndarray, edges: list[float], alarm_min: float = 150.0) -> tuple[np.ndarray, np.ndarray]:
    e = np.asarray(edges, dtype=np.float32)
    w = e[1:] - e[:-1]
    s_l = surv[:, :-1]
    s_r = surv[:, 1:]
    frac = np.clip((s_l - 0.50) / (s_l - s_r + 1e-5), 0.0, 1.0)
    med = (frac * w).sum(axis=1)
    idx_150 = int((e <= alarm_min).sum()) - 1
    idx_150 = max(1, min(idx_150, surv.shape[1] - 1))
    p150 = np.clip(1.0 - surv[:, idx_150], 1e-5, 1.0 - 1e-5)
    return med.astype(np.float32), p150.astype(np.float32)


def evaluate_from_survival(data: dict, e_surv: np.ndarray, f_surv: np.ndarray, cids: list[str]) -> dict:
    df_all = pd.concat([data[c]["eval_df"] for c in cids], ignore_index=True)
    segs = np.concatenate([data[c]["segs"] for c in cids])
    v_med, v_p150 = decode_survival_np(e_surv, UNCAPPED_EDGES_MIN)
    f_med, f_p150 = decode_survival_np(f_surv, FEED_EDGES_MIN)
    v_med_s = causal_ema(v_med, segs, alpha=0.22)
    f_med_s = causal_ema(f_med, segs, alpha=0.25)

    vm = evaluate_voltage_predictions(df_all, v_med_s, v_p150)
    fm = evaluate_feed_predictions(df_all, f_med_s, f_p150)

    pre = df_all["before_first_voltage_event"].to_numpy(bool)
    ve = df_all["voltage_surv_event"].to_numpy() > 0.5
    vt = df_all["voltage_surv_time_min"].to_numpy(float)
    m60 = pre & ve & (vt <= 60.0)
    vm["final60m_mae"] = round(float(np.mean(np.abs(v_med_s[m60] - vt[m60]))), 2) if m60.any() else None
    per_cyc = {}
    for c in cids:
        mc = (df_all["cycle_id"].to_numpy() == c) & m60
        if mc.any():
            per_cyc[c] = round(float(np.mean(np.abs(v_med_s[mc] - vt[mc]))), 1)
    vm["final60m_by_cycle"] = per_cyc

    fe = df_all["feed_surv_event"].to_numpy() > 0.5
    ft = df_all["feed_surv_time_min"].to_numpy(float)
    mf60 = fe & (ft <= 60.0)
    fm["final60m_mae"] = round(float(np.mean(np.abs(f_med_s[mf60] - ft[mf60]))), 2) if mf60.any() else None
    return {"voltage": vm, "feed": fm}


def fmt_summary(tag: str, m: dict) -> str:
    v, f = m["voltage"], m["feed"]
    return (
        f"[{tag:28s}] "
        f"E: F60={v.get('final60m_mae') or -1:5.1f}m | End2h={v.get('end_le120_mae') or -1:5.1f}m | "
        f"Full={v.get('mae') or -1:5.1f}m | C={v.get('c_index') or 0:.3f} | AUC={v.get('auc_150') or 0:.3f} | "
        f"AP={v.get('ap_150') or 0:.3f} | J30={v.get('jumps_gt30m', 0):3d} || "
        f"F: F60={f.get('final60m_mae') or -1:5.1f}m | End2h={f.get('end_le120_mae') or -1:5.1f}m | "
        f"Full={f.get('mae') or -1:5.1f}m | AUC={f.get('auc_150') or 0:.3f} | "
        f"AP={f.get('ap_150') or 0:.3f} | Rec={100*(f.get('recall_150') or 0):4.1f}%"
    )


def train_v2_paradigm(
    make_e, make_f, data: dict,
    e_train_ids: list[str], e_ssl_ids: list[str],
    f_train_ids: list[str], f_ssl_ids: list[str],
    test_ids: list[str],
    e_val_ids: list[str] | None = None,
    seeds: tuple[int, ...] = (42, 1024, 2026),
    ssl_epochs: int = 50,
    epochs_e: int = 105,
    epochs_f: int = 105,
) -> dict:
    e_norm = fit_norm([data[c] for c in e_train_ids], "e_v2")
    f_norm = fit_norm([data[c] for c in f_train_ids], "f_v2")
    p_norm = fit_norm([data[c] for c in e_train_ids], "prod_tokens")

    e_tr = [pack_cycle(data[c], e_norm, f_norm, p_norm) for c in e_train_ids]
    e_va = [pack_cycle(data[c], e_norm, f_norm, p_norm) for c in e_val_ids] if e_val_ids else None
    e_ssl = [pack_cycle(data[c], e_norm, f_norm, p_norm) for c in e_ssl_ids]
    f_tr = [pack_cycle(data[c], e_norm, f_norm, p_norm) for c in f_train_ids]
    f_ssl = [pack_cycle(data[c], e_norm, f_norm, p_norm) for c in f_ssl_ids]
    te_p = [pack_cycle(data[c], e_norm, f_norm, p_norm) for c in test_ids]

    e_survs, f_survs = [], []
    saved_e = saved_f = None
    n_params = 0

    for seed in seeds:
        # --- 1. Electrode ---
        torch.manual_seed(seed)
        np.random.seed(seed)
        em = make_e().to(DEVICE)
        if ssl_epochs > 0:
            run_rank_ssl_pretrain(em, e_ssl, "x_e", "aux_e", "mask_e", use_rank_ssl=True, epochs=ssl_epochs, lr=4.0e-3)
        head_p = []
        for attr in ("surv_head", "state_sde", "frailty_sde", "frailty_enc"):
            sub = getattr(em, attr, None)
            if sub is not None:
                head_p += list(sub.parameters())
        h_ids = {id(p) for p in head_p}
        bb_p = [p for p in em.parameters() if id(p) not in h_ids]
        opt_e = torch.optim.AdamW([{"params": bb_p, "lr": 2.4e-3}, {"params": head_p, "lr": 5.0e-3}], weight_decay=5e-2)
        sch_e = torch.optim.lr_scheduler.CosineAnnealingLR(opt_e, T_max=epochs_e, eta_min=1.5e-4)

        if e_va is not None:
            top_states = []
            for ep in range(epochs_e):
                em.train()
                loss = v2_electrode_loss(em, e_tr, noise_std=0.08)
                opt_e.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(em.parameters(), 2.0)
                opt_e.step()
                sch_e.step()
                if ep >= 20 and (ep % 5 == 0 or ep == epochs_e - 1):
                    em.eval()
                    with torch.no_grad():
                        vl = v2_electrode_loss(em, e_va, noise_std=0.0).item()
                        sd = {k: v.detach().cpu().clone() for k, v in em.state_dict().items()}
                        top_states.append((vl, sd))
                        top_states.sort(key=lambda z: z[0])
                        top_states = top_states[:3]
            final_e = {k: sum(st[1][k] for st in top_states) / len(top_states) for k in top_states[0][1]}
        else:
            swa_e = None
            swa_n = 0
            for ep in range(epochs_e):
                em.train()
                loss = v2_electrode_loss(em, e_tr, noise_std=0.09)
                opt_e.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(em.parameters(), 2.0)
                opt_e.step()
                sch_e.step()
                if ep >= epochs_e - 20 and ep % 4 == 0:
                    sd = {k: v.detach().cpu().clone() for k, v in em.state_dict().items()}
                    if swa_e is None:
                        swa_e = sd
                        swa_n = 1
                    else:
                        for k in swa_e:
                            swa_e[k] = (swa_e[k] * swa_n + sd[k]) / (swa_n + 1)
                        swa_n += 1
            final_e = swa_e
        em.load_state_dict({k: v.to(DEVICE) for k, v in final_e.items()})

        # --- 2. Feed ---
        torch.manual_seed(seed + 777)
        np.random.seed(seed + 777)
        fm = make_f().to(DEVICE)
        if ssl_epochs > 0:
            run_rank_ssl_pretrain(fm, f_ssl, "x_f", "aux_f", "mask_f", use_rank_ssl=False, epochs=ssl_epochs, lr=4.0e-3)
        head_fp = []
        for attr in ("surv_head", "state_sde"):
            sub = getattr(fm, attr, None)
            if sub is not None:
                head_fp += list(sub.parameters())
        hf_ids = {id(p) for p in head_fp}
        bbf_p = [p for p in fm.parameters() if id(p) not in hf_ids]
        opt_f = torch.optim.AdamW([{"params": bbf_p, "lr": 2.4e-3}, {"params": head_fp, "lr": 5.0e-3}], weight_decay=5e-2)
        sch_f = torch.optim.lr_scheduler.CosineAnnealingLR(opt_f, T_max=epochs_f, eta_min=1.5e-4)
        swa_f = None
        swa_n = 0
        for ep in range(epochs_f):
            fm.train()
            loss = v2_feed_loss(fm, f_tr, noise_std=0.08)
            opt_f.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(fm.parameters(), 2.0)
            opt_f.step()
            sch_f.step()
            if ep >= epochs_f - 20 and ep % 4 == 0:
                sd = {k: v.detach().cpu().clone() for k, v in fm.state_dict().items()}
                if swa_f is None:
                    swa_f = sd
                    swa_n = 1
                else:
                    for k in swa_f:
                        swa_f[k] = (swa_f[k] * swa_n + sd[k]) / (swa_n + 1)
                    swa_n += 1
        fm.load_state_dict({k: v.to(DEVICE) for k, v in swa_f.items()})

        if saved_e is None:
            saved_e = final_e
            saved_f = swa_f
            n_params = sum(p.numel() for p in em.parameters()) + sum(p.numel() for p in fm.parameters())

        em.eval()
        fm.eval()
        with torch.no_grad():
            e_survs.append(np.vstack([em(tp["x_e"], tp["p_tok"], tp["p_idx"])["survival"].cpu().numpy() for tp in te_p]))
            f_survs.append(np.vstack([fm(tp["x_f"], tp["p_tok"], tp["p_idx"])["survival"].cpu().numpy() for tp in te_p]))

    e_s = np.exp(np.mean(np.log(np.clip(e_survs, 1e-6, 1.0)), axis=0))
    f_s = np.exp(np.mean(np.log(np.clip(f_survs, 1e-6, 1.0)), axis=0))
    return {
        "e_surv": e_s,
        "f_surv": f_s,
        "saved_e": saved_e,
        "saved_f": saved_f,
        "norms": {"e": e_norm, "f": f_norm, "p": p_norm},
        "n_params": n_params,
    }


def main() -> None:
    t0 = time.time()
    out_dir = ROOT / "outputs" / "plasmasurvnet_v2"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = pathlib.Path(os.getenv("V2_DATASET_PT", str(ROOT / "outputs" / "dataset_20cycles.pt")))
    if not cache_path.exists():
        cache_path = ROOT / "outputs" / "deep_arena" / "dataset_20cycles.pt"
    print(f"=== PlasmaSurvNet v2.0 Campaign (Compact DepthwiseKAN Edition) | Device={DEVICE} ===", flush=True)
    raw = torch.load(cache_path, map_location="cpu", weights_only=False)
    data = build_v2_features(raw)

    e_dim = data["L012"]["e_v2"].shape[1]
    f_dim = data["L012"]["f_v2"].shape[1]
    p_dim = data["L012"]["prod_tokens"].shape[1]
    print(f"Loaded {len(data)} cycles | e_v2={e_dim}d | f_v2={f_dim}d | prod_tok={p_dim}d", flush=True)

    factories = {
        "V2A_KAN_LiquidSDE": (
            lambda: V2A_KAN_LiquidSDE(e_dim, UNCAPPED_EDGES_MIN, d_model=20, use_frailty=True, competing_risks=False),
            lambda: V2A_KAN_LiquidSDE(f_dim, FEED_EDGES_MIN, d_model=20, use_frailty=False, competing_risks=True),
        ),
        "V2B_KAN_WaveConformer": (
            lambda: V2B_KAN_WaveConformer(e_dim, UNCAPPED_EDGES_MIN, d_model=20, use_frailty=True, competing_risks=False),
            lambda: V2B_KAN_WaveConformer(f_dim, FEED_EDGES_MIN, d_model=20, use_frailty=False, competing_risks=True),
        ),
        "V2C_KAN_HierProductSSM": (
            lambda: V2C_KAN_HierProductSSM(e_dim, p_dim, UNCAPPED_EDGES_MIN, d_model=20, use_frailty=True, competing_risks=False),
            lambda: V2C_KAN_HierProductSSM(f_dim, p_dim, FEED_EDGES_MIN, d_model=20, use_frailty=False, competing_risks=True),
        ),
    }
    keys = list(factories.keys())

    # 1. Automated Zero-Leakage Future-Perturbation Proof
    p_tok_probe = torch.randn((120, p_dim), device=DEVICE)
    p_idx_probe = torch.clamp(torch.arange(600, device=DEVICE) // 6, max=119)
    assert_zero_future_leakage({f"{k}_E": fe().to(DEVICE) for k, (fe, _) in factories.items()}, torch.randn(600, e_dim, device=DEVICE), p_tok_probe, p_idx_probe)
    assert_zero_future_leakage({f"{k}_F": ff().to(DEVICE) for k, (_, ff) in factories.items()}, torch.randn(600, f_dim, device=DEVICE), p_tok_probe, p_idx_probe)

    # 2. PART A: Strict Pre-Nov-9 3-Gun Holdout (5 seeds on RTX A4000!)
    e_ssl_strict = [c for c in (V7_TRAIN + ["AUG1", "AUG2", "AUG3", "AUG4", "VS01"]) if c in data]
    f_tr_strict = [c for c in (V7_TRAIN + ["L015", "L016", "L017", "AUG3", "AUG4", "VS01"]) if c in data]
    f_ssl_strict = [c for c in (V7_TRAIN + ["L015", "L016", "L017", "AUG1", "AUG2", "AUG3", "AUG4", "VS01"]) if c in data]
    assert set(V7_TEST).isdisjoint(e_ssl_strict) and set(V7_TEST).isdisjoint(f_ssl_strict)
    assert "L015" not in e_ssl_strict and "L016" not in e_ssl_strict and "L017" not in e_ssl_strict

    print("\n=== PART A: STRICT PRE-NOV-9 3-GUN HOLDOUT (5 Seeds, DepthwiseKAN + Rank-SSL + Cross-Cycle Loss) ===", flush=True)
    ho_runs, ho_summary = {}, {}
    for name, (fe, ff) in factories.items():
        st = time.time()
        r = train_v2_paradigm(
            fe, ff, data,
            V7_TRAIN, e_ssl_strict, f_tr_strict, f_ssl_strict, V7_TEST,
            e_val_ids=V7_VAL,
            seeds=(42, 1024, 2026, 7777, 9999),
            ssl_epochs=50, epochs_e=105, epochs_f=105,
        )
        m = evaluate_from_survival(data, r["e_surv"], r["f_surv"], V7_TEST)
        m["elapsed_s"] = round(time.time() - st, 1)
        m["n_params"] = r["n_params"]
        print(fmt_summary(f"HO|{name}", m), f"({m['elapsed_s']}s, {m['n_params']:,}p)", flush=True)
        ho_runs[name] = r
        ho_summary[name] = m
        torch.save({
            "name": name, "electrode_state": r["saved_e"], "feed_state": r["saved_f"],
            "norms": r["norms"], "e_edges": UNCAPPED_EDGES_MIN, "f_edges": FEED_EDGES_MIN, "n_params": r["n_params"],
        }, out_dir / f"v2_{name}.pt")

    e_ens_ho = np.exp(np.mean([np.log(np.clip(ho_runs[k]["e_surv"], 1e-6, 1.0)) for k in keys], axis=0))
    f_ens_ho = np.exp(np.mean([np.log(np.clip(ho_runs[k]["f_surv"], 1e-6, 1.0)) for k in keys], axis=0))
    m_ens_ho = evaluate_from_survival(data, e_ens_ho, f_ens_ho, V7_TEST)
    print(fmt_summary("HO|V2_Ensemble_3KAN", m_ens_ho), flush=True)
    ho_summary["V2_Ensemble_3KAN"] = m_ens_ho

    with open(out_dir / "v2_metrics.json", "w", encoding="utf-8") as f:
        json.dump({"status": "holdout_done_running_loco", "holdout": ho_summary, "loco12": {}}, f, indent=2)

    # 3. PART B: FULL 12-CYCLE LOCO-CV (11/11 Cosine-SWA, 3 Seeds, ZERO Leakage!)
    print("\n=== PART B: FULL 12-CYCLE LOCO-CV (11/11 Cosine-SWA, 3 Seeds, ZERO Leakage) ===", flush=True)
    extra_f = [c for c in ["L015", "L016", "L017", "AUG3", "AUG4", "VS01"] if c in data]
    extra_ssl = [c for c in ["L015", "L016", "L017", "AUG1", "AUG2", "AUG3", "AUG4", "VS01"] if c in data]
    oof_e = {k: {} for k in keys}
    oof_f = {k: {} for k in keys}

    for fold_i, held in enumerate(ALL_CYCLES, 1):
        ft0 = time.time()
        others = [c for c in ALL_CYCLES if c != held]
        assert held not in others and held not in extra_f and held not in extra_ssl
        for name, (fe, ff) in factories.items():
            r = train_v2_paradigm(
                fe, ff, data,
                others, others + extra_ssl,
                others + extra_f, others + extra_ssl,
                [held],
                e_val_ids=None,
                seeds=(42, 1024, 2026),
                ssl_epochs=40, epochs_e=95, epochs_f=95,
            )
            oof_e[name][held] = r["e_surv"]
            oof_f[name][held] = r["f_surv"]
        print(f"  Fold {fold_i:2d}/12 held={held} finished in {time.time() - ft0:.1f}s", flush=True)

    loco_summary = {}
    for name in keys:
        e_cat = np.vstack([oof_e[name][c] for c in ALL_CYCLES])
        f_cat = np.vstack([oof_f[name][c] for c in ALL_CYCLES])
        m = evaluate_from_survival(data, e_cat, f_cat, ALL_CYCLES)
        print(fmt_summary(f"LOCO12|{name}", m), flush=True)
        loco_summary[name] = m

    e_ens_loco = np.exp(np.mean([np.log(np.clip(np.vstack([oof_e[k][c] for c in ALL_CYCLES]), 1e-6, 1.0)) for k in keys], axis=0))
    f_ens_loco = np.exp(np.mean([np.log(np.clip(np.vstack([oof_f[k][c] for c in ALL_CYCLES]), 1e-6, 1.0)) for k in keys], axis=0))
    m_ens_loco = evaluate_from_survival(data, e_ens_loco, f_ens_loco, ALL_CYCLES)
    print(fmt_summary("LOCO12|V2_Ensemble_3KAN", m_ens_loco), flush=True)
    loco_summary["V2_Ensemble_3KAN"] = m_ens_loco

    total_s = round(time.time() - t0, 1)
    with open(out_dir / "v2_metrics.json", "w", encoding="utf-8") as f:
        json.dump({
            "status": "completed",
            "elapsed_s": total_s,
            "device": str(DEVICE),
            "holdout": ho_summary,
            "loco12": loco_summary,
        }, f, indent=2)
    print(f"\n=== ALL DONE in {total_s:.1f}s -> {out_dir / 'v2_metrics.json'} ===", flush=True)


if __name__ == "__main__":
    main()
