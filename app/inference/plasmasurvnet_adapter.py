"""PlasmaSurvNet v2.0 Dashboard Adapter (Electrode-KAN-SDE v2.0 + Feed-KAN-WaveConformer v2.0).

Implements :class:`inference.model_interface.DualForecastPredictor` with:
  - Dual independent uncapped working-time predictions (0-36h Electrode, 0-7.5h Feed)
  - Real PyTorch layer activations & real connection weight matrices formatted as a
    2-lane grouped neural graph natively rendered by ``neural_view.js``
  - Zero runtime dependency on ``ml_research`` or datasets inside Git; weights are
    loaded from ``PHASE2_MODEL_WEIGHTS_DIR`` (default: ``local/.runtime/models/plasmasurvnet_v2``).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from collections import deque
from datetime import datetime
import math
import os
from pathlib import Path
import threading
import time
from typing import Any

import numpy as np

from inference.model_interface import (
    BEIJING_TZ,
    DEFAULT_WARNING_WINDOW_MIN,
    FEED_TARGET,
    VOLTAGE_TARGET,
    ChannelForecast,
    DualForecastResult,
)

UNCAPPED_EDGES_MIN = [
    0.0, 15.0, 30.0, 45.0, 60.0,
    90.0, 120.0, 150.0, 180.0,
    240.0, 330.0, 450.0, 600.0,
    840.0, 1140.0, 1500.0, 1800.0, 2160.0,
]

FEED_EDGES_MIN = [
    0.0, 15.0, 30.0, 45.0, 60.0,
    90.0, 120.0, 150.0, 180.0,
    240.0, 330.0, 450.0,
]

ELECTRODE_INPUT_NAMES = [
    "Voltage", "Power", "Impedance", "Cooling dT", "V mean 60s",
    "V mean 300s", "V std 60s", "V std 300s", "V 60s-300s", "V roll 30m",
    "V std 30m", "dT roll 30m", "V drop p90", "Imp drop p90", "dT drop p90",
    "V<52.5 margin", "Prod V 5m", "Prod V min5", "Prod V 15m", "Prod V slope",
    "Prod V drop", "V std ratio", "V drop 2h", "V std slope", "ET coherence",
]

FEED_INPUT_NAMES = [
    "Feedrate", "Under margin", "Over margin", "Hopper press", "Disk speed",
    "Carrier gas", "Feed factor", "Stirrer", "Hopper wt", "Hopper #2",
    "Press/Carrier", "Disk/Feed", "Feed/Factor", "Feed 5m mean", "Feed 5m std",
    "Feed 30m mean", "Feed 30m std", "Disk 5m std", "Press 5m std", "Wt d30m",
    "Wt d2h", "Disk d30m", "Press d30m", "Disk/F d2h", "Prod F 5m",
    "Prod F min5", "Prod F max5", "Prod F std5", "Prod F std15", "Prod F slope",
    "Prod P std5",
]


# ==============================================================================
# Self-Contained Inference-Only PyTorch Modules (Exact PlasmaSurvNet v2.0)
# ==============================================================================

class SparseSensorGate(nn.Module):
    def __init__(self, in_dim: int):
        super().__init__()
        self.logits = nn.Parameter(torch.full((in_dim,), 0.6))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        g = torch.sigmoid(self.logits)
        return x * g, g


class DepthwiseKAN(nn.Module):
    def __init__(self, in_dim: int, n_basis: int = 5):
        super().__init__()
        self.register_buffer("grid", torch.linspace(-2.5, 2.5, n_basis))
        self.inv_denom = 1.0 / ((5.0 / (n_basis - 1)) ** 2)
        self.coef = nn.Parameter(torch.zeros((in_dim, n_basis), dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        diff = x.unsqueeze(-1) - self.grid.view(1, 1, -1)
        rbf = torch.exp(-(diff * diff) * self.inv_denom)
        return x + (rbf * self.coef.unsqueeze(0)).sum(dim=-1)


class LowRankBilinearCoupling(nn.Module):
    def __init__(self, in_dim: int, d_model: int = 20, rank: int = 10):
        super().__init__()
        self.lin = nn.Linear(in_dim, d_model)
        self.proj_a = nn.Linear(in_dim, rank, bias=False)
        self.proj_b = nn.Linear(in_dim, rank, bias=False)
        self.proj_out = nn.Linear(rank, d_model, bias=False)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bilinear = F.gelu(self.proj_a(x)) * self.proj_b(x)
        return self.drop(F.gelu(self.norm(self.lin(x) + self.proj_out(bilinear))))


class CausalExponentialSSM(nn.Module):
    def __init__(self, channels: int, kernel_len: int = 96, max_alpha: float = 0.25):
        super().__init__()
        self.channels = channels
        self.kernel_len = kernel_len
        self.max_alpha = max_alpha
        self.raw_alpha = nn.Parameter(torch.full((channels,), -1.2))
        self.mix = nn.Conv1d(channels, channels, kernel_size=1)
        self.register_buffer("lags", torch.arange(kernel_len - 1, -1, -1, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        alpha = torch.sigmoid(self.raw_alpha) * self.max_alpha
        decay = (1.0 - alpha).clamp(1e-4, 0.9999).unsqueeze(-1)
        kernel = (decay ** self.lags.unsqueeze(0)) * alpha.unsqueeze(-1)
        kernel = kernel / kernel.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        xt = x.transpose(0, 1).unsqueeze(0)
        xp = F.pad(xt, (self.kernel_len - 1, 0), mode="replicate")
        y = F.conv1d(xp, kernel.unsqueeze(1), groups=self.channels)
        return self.mix(y).squeeze(0).transpose(0, 1)


class LiquidMultiScaleSSM(nn.Module):
    def __init__(self, d_model: int = 20):
        super().__init__()
        self.s1 = CausalExponentialSSM(d_model, kernel_len=16, max_alpha=0.50)
        self.s2 = CausalExponentialSSM(d_model, kernel_len=72, max_alpha=0.18)
        self.s3 = CausalExponentialSSM(d_model, kernel_len=240, max_alpha=0.07)
        self.s4 = CausalExponentialSSM(d_model, kernel_len=480, max_alpha=0.03)
        self.liquid_gate = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model * 4),
        )
        self.fuse = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(0.0),
        )

    def forward(self, c: torch.Tensor) -> torch.Tensor:
        y1 = self.s1(c)
        y2 = self.s2(c)
        y3 = self.s3(c)
        y4 = self.s4(c)
        w = torch.softmax(self.liquid_gate(torch.cat([c, c - y3], dim=-1)).view(c.shape[0], c.shape[1], 4), dim=-1)
        liquid = (torch.stack([y1, y2, y3, y4], dim=-1) * w).sum(dim=-1)
        return self.fuse(torch.cat([c, liquid, y3], dim=-1))


class AgeFreeBirthFrailtyEncoder(nn.Module):
    def __init__(self, d_model: int = 20, d_frailty: int = 5):
        super().__init__()
        self.raw_log_decays = nn.Parameter(torch.tensor([-5.8, -6.7], dtype=torch.float32))
        self.enc = nn.Sequential(
            nn.Linear(d_model * 2, 20),
            nn.LayerNorm(20),
            nn.GELU(),
            nn.Dropout(0.0),
            nn.Linear(20, d_frailty),
            nn.Tanh(),
        )

    def forward(self, c: torch.Tensor) -> torch.Tensor:
        T = c.shape[0]
        idx = torch.arange(T, device=c.device, dtype=c.dtype)
        sigs = []
        for k in range(2):
            decay = torch.exp(self.raw_log_decays[k].clamp(-7.8, -4.8))
            w = torch.exp(-decay * idx)
            w_cum = torch.cumsum(w, dim=0).clamp_min(1e-6).unsqueeze(-1)
            sigs.append(torch.cumsum(c * w.unsqueeze(-1), dim=0) / w_cum)
        return self.enc(torch.cat(sigs, dim=-1))


def _inverse_gaussian_survival(t: torch.Tensor, mu: torch.Tensor, lam: torch.Tensor) -> torch.Tensor:
    t = t.clamp_min(1e-3)
    s = torch.sqrt(lam / t)
    z1 = s * (t / mu - 1.0)
    z2 = -s * (t / mu + 1.0)
    term1 = torch.special.ndtr(z1)
    log_term2 = (2.0 * lam / mu) + torch.special.log_ndtr(z2)
    term2 = torch.exp(log_term2.clamp(max=0.0))
    cdf = (term1 + term2).clamp(0.0, 1.0 - 1e-6)
    return (1.0 - cdf).clamp(1e-6, 1.0)


def _survival_to_outputs(survival: torch.Tensor, edges: torch.Tensor, alarm_min: float = 150.0) -> dict[str, torch.Tensor]:
    widths = edges[1:] - edges[:-1]
    s_left = survival[:, :-1]
    s_right = survival[:, 1:]

    def _q(q_surv: float) -> torch.Tensor:
        frac = ((s_left - q_surv) / (s_left - s_right + 1e-5)).clamp(0.0, 1.0)
        return (frac * widths).sum(dim=-1)

    idx_150 = int((edges <= alarm_min).sum().item()) - 1
    idx_150 = max(1, min(idx_150, survival.shape[-1] - 1))
    prob_150 = (1.0 - survival[:, idx_150]).clamp(1e-5, 1.0 - 1e-5)
    return {
        "survival": survival,
        "expected_min": _q(0.50),
        "q25_min": _q(0.75),
        "q75_min": _q(0.25),
        "prob_150": prob_150,
    }


class ElectrodeKANSDEv2(nn.Module):
    """Electrode-KAN-SDE v2.0 (DepthwiseKAN + LiquidMultiScaleSSM + Composite IG-Weibull SDE)."""

    def __init__(self, in_dim: int = 25, edges: list[float] = UNCAPPED_EDGES_MIN, d_model: int = 20):
        super().__init__()
        self.register_buffer("edges", torch.tensor(edges, dtype=torch.float32))
        self.max_t = float(edges[-1])
        self.gate = SparseSensorGate(in_dim)
        self.kan = DepthwiseKAN(in_dim, n_basis=5)
        self.coupling = LowRankBilinearCoupling(in_dim, d_model=d_model, rank=10)
        self.liquid = LiquidMultiScaleSSM(d_model=d_model)
        self.frailty_enc = AgeFreeBirthFrailtyEncoder(d_model=d_model, d_frailty=5)
        self.aux_head = nn.Linear(d_model, 4)
        self.recon_head = nn.Linear(d_model, in_dim)
        self.deg_head = nn.Linear(d_model, 1)
        self.state_sde = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, 12),
        )
        self.frailty_sde = nn.Linear(5, 2, bias=False)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        xg, g = self.gate(x)
        xk = self.kan(xg)
        c = self.coupling(xk)
        h = self.liquid(c)
        z_f = self.frailty_enc(c)
        raw = self.state_sde(h)
        log_s = raw[:, :4]
        fs = self.frailty_sde(z_f)
        log_s = log_s + torch.stack([torch.zeros_like(fs[:, 0]), fs[:, 0], torch.zeros_like(fs[:, 1]), fs[:, 1]], dim=-1)
        scales = torch.exp(log_s.clamp(math.log(5.0), math.log(self.max_t * 1.4)))
        ig_lam = torch.exp(raw[:, 4:6].clamp(math.log(12.0), math.log(8000.0)))
        w_k = torch.exp(raw[:, 6:8].clamp(math.log(0.6), math.log(5.0)))
        pi = torch.softmax(raw[:, 8:12], dim=-1)
        t_grid = self.edges[1:].view(1, 1, -1)
        s_ig = _inverse_gaussian_survival(t_grid, scales[:, :2].unsqueeze(-1), ig_lam.unsqueeze(-1))
        ratio = (t_grid / scales[:, 2:4].unsqueeze(-1)).clamp(1e-5, 50.0)
        s_weib = torch.exp(-torch.pow(ratio, w_k.unsqueeze(-1)).clamp(max=40.0)).clamp(1e-6, 1.0)
        s_pos = (pi.unsqueeze(-1) * torch.cat([s_ig, s_weib], dim=1)).sum(dim=1).clamp(1e-6, 1.0 - 1e-6)
        ones = torch.ones((x.shape[0], 1), device=x.device, dtype=x.dtype)
        survival = torch.cat([ones, s_pos], dim=-1)
        out = _survival_to_outputs(survival, self.edges, alarm_min=150.0)
        out.update({"xg": xk, "c": c, "h": h, "gate": g})
        return out


class GatedDilatedTCNBlock(nn.Module):
    def __init__(self, d_model: int, kernel_size: int = 5, dilation: int = 1):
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
        self.drop = nn.Dropout(0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xt = x.transpose(0, 1).unsqueeze(0)
        xp = F.pad(xt, (self.pad, 0), mode="replicate")
        y = torch.tanh(self.conv_f(xp)) * torch.sigmoid(self.conv_g(xp))
        y = self.pw(y).squeeze(0).transpose(0, 1)
        y = y * self.se(y)
        return self.norm(x + self.drop(y))


class LocalCausalAttention(nn.Module):
    def __init__(self, d_model: int = 20, n_heads: int = 4, window: int = 18):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.window = window
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.out = nn.Linear(d_model, d_model)
        self.log_slope = nn.Parameter(torch.log(torch.tensor([0.45, 0.20, 0.08, 0.03][:n_heads])))
        self.register_buffer("rel_dist", torch.arange(window - 1, -1, -1, dtype=torch.float32))
        self.drop = nn.Dropout(0.0)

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


class CompetingRisksFeedHead(nn.Module):
    def __init__(self, d_state: int, edges: list[float] = FEED_EDGES_MIN, alarm_min: float = 150.0):
        super().__init__()
        self.register_buffer("edges", torch.tensor(edges, dtype=torch.float32))
        self.n_bins = len(edges) - 1
        self.alarm_min = float(alarm_min)
        self.base_low = nn.Parameter(torch.full((self.n_bins,), -2.8, dtype=torch.float32))
        self.base_high = nn.Parameter(torch.full((self.n_bins,), -3.2, dtype=torch.float32))
        self.head_low = nn.Linear(d_state, self.n_bins)
        self.head_high = nn.Linear(d_state, self.n_bins)

    def forward(self, h_state: torch.Tensor) -> dict[str, torch.Tensor]:
        h_low = (1.0 - torch.exp(-torch.exp((self.base_low + self.head_low(h_state)).clamp(-8.0, 3.5)))).clamp(1e-6, 1.0 - 1e-6)
        h_high = (1.0 - torch.exp(-torch.exp((self.base_high + self.head_high(h_state)).clamp(-8.0, 3.5)))).clamp(1e-6, 1.0 - 1e-6)
        ones = torch.ones((h_state.shape[0], 1), device=h_state.device, dtype=h_state.dtype)
        s_low = torch.cat([ones, torch.cumprod(1.0 - h_low, dim=-1)], dim=-1)
        s_high = torch.cat([ones, torch.cumprod(1.0 - h_high, dim=-1)], dim=-1)
        s_tot = (s_low * s_high).clamp(1e-6, 1.0)
        return _survival_to_outputs(s_tot, self.edges, self.alarm_min)


class FeedKANWaveConformerV2(nn.Module):
    """Feed-KAN-WaveConformer v2.0 (DepthwiseKAN + Dilated WaveTCN-SE + Local Causal Attention)."""

    def __init__(self, in_dim: int = 31, edges: list[float] = FEED_EDGES_MIN, d_model: int = 20):
        super().__init__()
        self.gate = SparseSensorGate(in_dim)
        self.kan = DepthwiseKAN(in_dim, n_basis=5)
        self.coupling = LowRankBilinearCoupling(in_dim, d_model=d_model, rank=10)
        self.tcn_low = nn.ModuleList([GatedDilatedTCNBlock(d_model, kernel_size=5, dilation=d) for d in (1, 2, 4)])
        self.local_attn = LocalCausalAttention(d_model=d_model, n_heads=4, window=18)
        self.tcn_high = nn.ModuleList([GatedDilatedTCNBlock(d_model, kernel_size=5, dilation=d) for d in (8, 16, 32)])
        self.aux_head = nn.Linear(d_model, 4)
        self.recon_head = nn.Linear(d_model, in_dim)
        self.deg_head = nn.Linear(d_model, 1)
        self.surv_head = CompetingRisksFeedHead(d_model, edges=edges)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        xg, g = self.gate(x)
        xk = self.kan(xg)
        c = self.coupling(xk)
        h = c
        for blk in self.tcn_low:
            h = blk(h)
        h = self.local_attn(h)
        for blk in self.tcn_high:
            h = blk(h)
        out = self.surv_head(h)
        out.update({"xg": xk, "c": c, "h": h, "gate": g})
        return out


# ==============================================================================
# Live 2-Lane Neural Graph Builder (Real PyTorch Weights + Real Activations)
# ==============================================================================

def _build_static_dual_graph(e_model: ElectrodeKANSDEv2, f_model: FeedKANWaveConformerV2) -> tuple[dict[str, Any], list[int], list[int], list[int], list[int]]:
    with torch.no_grad():
        w_e_in = e_model.coupling.lin.weight.detach().cpu().numpy()   # (20, 25)
        w_f_in = f_model.coupling.lin.weight.detach().cpu().numpy()   # (20, 31)
        e_in_idx = sorted(np.argsort(-np.abs(w_e_in).sum(axis=0))[:10].tolist())
        f_in_idx = sorted(np.argsort(-np.abs(w_f_in).sum(axis=0))[:10].tolist())

        wf = e_model.liquid.fuse[0].weight.detach().cpu().numpy()     # (20, 60)
        w_e_mid = wf[:, :20] + 0.5 * wf[:, 20:40]                     # (20, 20)
        w_f_mid = f_model.tcn_high[-1].pw.weight.detach().cpu().numpy().squeeze(-1)  # (20, 20)
        e_hid_idx = sorted(np.argsort(-np.abs(w_e_mid).sum(axis=0))[:10].tolist())
        f_hid_idx = sorted(np.argsort(-np.abs(w_f_mid).sum(axis=0))[:10].tolist())

        w_e_sde1 = e_model.state_sde[0].weight.detach().cpu().numpy()  # (20, 20)
        w_e_sde2 = e_model.state_sde[3].weight.detach().cpu().numpy()  # (12, 20)
        w_e_out = (-w_e_sde2[:4].mean(axis=0) + 0.4 * w_e_sde2[8:].mean(axis=0)) @ w_e_sde1  # (20,)
        w_f_out = (
            f_model.surv_head.head_low.weight.detach().cpu().numpy()[:7].mean(axis=0)
            + f_model.surv_head.head_high.weight.detach().cpu().numpy()[:7].mean(axis=0)
        )

        w01 = np.zeros((20, 20), dtype=np.float32)
        w01[:10, :10] = w_e_in[np.ix_(e_hid_idx, e_in_idx)]
        w01[10:, 10:] = w_f_in[np.ix_(f_hid_idx, f_in_idx)]

        w12 = np.zeros((20, 20), dtype=np.float32)
        w12[:10, :10] = w_e_mid[np.ix_(e_hid_idx, e_hid_idx)]
        w12[10:, 10:] = w_f_mid[np.ix_(f_hid_idx, f_hid_idx)]

        w23 = np.zeros((2, 20), dtype=np.float32)
        w23[0, :10] = w_e_out[e_hid_idx]
        w23[1, 10:] = w_f_out[f_hid_idx]

    graph = {
        "layers": [
            {
                "name": "特征输入",
                "units": 20,
                "total_units": 56,
                "unit_indices": e_in_idx + f_in_idx,
                "labels": [ELECTRODE_INPUT_NAMES[i] for i in e_in_idx] + [FEED_INPUT_NAMES[i] for i in f_in_idx],
                "groups": [
                    {"task": "voltage", "label": "Electrode-KAN-SDE v2.0", "start": 0, "units": 10, "total_units": 25},
                    {"task": "feedrate", "label": "Feed-KAN-WaveConformer v2.0", "start": 10, "units": 10, "total_units": 31},
                ],
            },
            {
                "name": "隐藏层 1",
                "units": 20,
                "total_units": 40,
                "unit_indices": e_hid_idx + f_hid_idx,
                "labels": [f"E-KAN{i+1}" for i in e_hid_idx] + [f"F-KAN{i+1}" for i in f_hid_idx],
                "groups": [
                    {"task": "voltage", "label": "Electrode-KAN-SDE v2.0", "start": 0, "units": 10, "total_units": 20},
                    {"task": "feedrate", "label": "Feed-KAN-WaveConformer v2.0", "start": 10, "units": 10, "total_units": 20},
                ],
            },
            {
                "name": "隐藏层 2",
                "units": 20,
                "total_units": 40,
                "unit_indices": e_hid_idx + f_hid_idx,
                "labels": [f"E-Liq{i+1}" for i in e_hid_idx] + [f"F-Conf{i+1}" for i in f_hid_idx],
                "groups": [
                    {"task": "voltage", "label": "Electrode-KAN-SDE v2.0", "start": 0, "units": 10, "total_units": 20},
                    {"task": "feedrate", "label": "Feed-KAN-WaveConformer v2.0", "start": 10, "units": 10, "total_units": 20},
                ],
            },
            {
                "name": "风险输出",
                "units": 2,
                "total_units": 2,
                "unit_indices": [0, 1],
                "labels": ["电极寿命", "送粉异常"],
                "groups": [
                    {"task": "voltage", "label": "Electrode-KAN-SDE v2.0", "start": 0, "units": 1, "total_units": 1},
                    {"task": "feedrate", "label": "Feed-KAN-WaveConformer v2.0", "start": 1, "units": 1, "total_units": 1},
                ],
            },
        ],
        "connections": [
            {"from": 0, "to": 1, "weights": np.round(w01, 5).tolist()},
            {"from": 1, "to": 2, "weights": np.round(w12, 5).tolist()},
            {"from": 2, "to": 3, "weights": np.round(w23, 5).tolist()},
        ],
    }
    return graph, e_in_idx, f_in_idx, e_hid_idx, f_hid_idx


# ==============================================================================
# Causal Feature Extraction (Online Live Stream OR Pre-Extracted Replay Cache)
# ==============================================================================

def _apply_norm(arr: np.ndarray, med: np.ndarray, std: np.ndarray) -> np.ndarray:
    filled = np.where(np.isfinite(arr), arr, med)
    return np.clip((filled - med) / std, -4.5, 4.5).astype(np.float32)


def _extract_online_features(rows: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    n = max(1, len(rows))
    if not rows:
        return np.full((1, 25), np.nan, dtype=np.float32), np.full((1, 31), np.nan, dtype=np.float32)

    def _col(name: str, default: float) -> np.ndarray:
        out = np.empty(n, dtype=np.float64)
        for i, r in enumerate(rows):
            v = r.get(name)
            try:
                fv = float(v) if v is not None else default
                out[i] = fv if math.isfinite(fv) else default
            except (TypeError, ValueError):
                out[i] = default
        return out

    v = _col("Voltage", 54.6)
    cur = np.maximum(_col("Current", 550.0), 1.0)
    pwr = _col("Power", 30.0)
    tin = _col("Cooling_water_inlet_temp.", 20.0)
    tout = _col("Cooling_water_outlet_temp.", 33.4)
    dt = tout - tin
    imp = v / cur

    def _roll_mean(arr: np.ndarray, w: int) -> np.ndarray:
        cs = np.cumsum(np.insert(arr, 0, 0.0))
        idx = np.arange(1, len(arr) + 1)
        lo = np.maximum(0, idx - w)
        return (cs[idx] - cs[lo]) / np.maximum(1, idx - lo)

    def _roll_std(arr: np.ndarray, w: int) -> np.ndarray:
        out = np.zeros(len(arr), dtype=np.float64)
        for i in range(len(arr)):
            sl = arr[max(0, i - w + 1) : i + 1]
            out[i] = float(np.std(sl, ddof=1)) if len(sl) > 1 else 0.22
        return out

    v60 = _roll_mean(v, 6)
    v300 = _roll_mean(v, 30)
    vs60 = _roll_std(v, 6)
    vs300 = _roll_std(v, 30)
    v180 = _roll_mean(v, 180)
    vs180 = _roll_std(v, 180)
    dt180 = _roll_mean(dt, 180)
    v_p90 = np.maximum(np.maximum.accumulate(v), 54.0)
    imp_p90 = np.maximum.accumulate(imp)
    dt_p90 = np.maximum.accumulate(dt)
    vdrop = np.maximum(0.0, v_p90 - v300)
    impdrop = np.maximum(0.0, imp_p90 - _roll_mean(imp, 30))
    dtdrop = np.maximum(0.0, dt_p90 - _roll_mean(dt, 30))
    v_margin = np.maximum(0.0, 52.5 - v)
    v_std_ratio = np.clip(vs300 / np.maximum(np.minimum.accumulate(np.maximum(vs300, 0.15)), 0.12), 0.5, 6.0)
    v_rec2h = np.maximum(0.0, np.maximum.accumulate(v300) - v300)
    vs_slope = vs300 - _roll_mean(vs300, 180)
    et_coh = np.clip(vdrop, 0.0, 4.0) * np.clip(dtdrop, 0.0, 2.0)

    e_mat = np.column_stack([
        v, pwr, imp, dt, v60, v300, vs60, vs300, v60 - v300, v180, vs180, dt180,
        vdrop, impdrop, dtdrop, v_margin, v60, v60 - 0.1, v300, v60 - v300, vdrop,
        v_std_ratio, v_rec2h, vs_slope, et_coh,
    ]).astype(np.float32)

    f1, f2 = _col("Feedrate_1", 0.0), _col("Feedrate_2", 0.0)
    h2 = (f2 > f1).astype(np.float64)
    af = np.where(h2 > 0.5, f2, f1)
    ap = np.where(h2 > 0.5, _col("Press._Hopper_2", 220.0), _col("Press._Hopper_1", 220.0))
    ad = np.where(h2 > 0.5, _col("Disk_2", 28.0), _col("Disk_1", 28.0))
    ac = np.where(h2 > 0.5, _col("Carrier_gas_2", 2.5), _col("Carrier_gas_1", 2.5))
    afac = np.where(h2 > 0.5, _col("Feed_Factor_2", 49.0), _col("Feed_Factor_1", 49.0))
    astir = np.where(h2 > 0.5, _col("Stirrer_2", 60.0), _col("Stirrer_1", 60.0))
    aw = np.where(h2 > 0.5, _col("Weight_Hopper_2", 1.6), _col("Weight_Hopper_1", 1.6))

    dpf = ad / np.maximum(af, 1.0)
    f_r30 = _roll_mean(af, 30)
    f_s30 = _roll_std(af, 30)
    f_r180 = _roll_mean(af, 180)
    f_s180 = _roll_std(af, 180)
    f_mat = np.column_stack([
        af, af - 9.1, 11.1 - af, ap, ad, ac, afac, astir, aw, h2,
        ap / np.maximum(ac, 0.1), dpf, af / np.maximum(afac, 0.1),
        f_r30, f_s30, f_r180, f_s180, _roll_std(ad, 30), _roll_std(ap, 30),
        aw - _roll_mean(aw, 180), aw - _roll_mean(aw, 720),
        ad - _roll_mean(ad, 180), ap - _roll_mean(ap, 180), dpf - _roll_mean(dpf, 720),
        f_r30, f_r30 - f_s30, f_r30 + f_s30, f_s30, f_s180, f_r30 - f_r180, _roll_std(ap, 30),
    ]).astype(np.float32)
    return e_mat, f_mat


# ==============================================================================
# Dashboard Predictor Plugin: PlasmaSurvNetPredictor (v2.0)
# ==============================================================================

class PlasmaSurvNetPredictor:
    """Production-contract DualForecastPredictor powered by PlasmaSurvNet v2.0 PyTorch weights."""

    model_name = "PlasmaSurvNet v2.0"
    electrode_model_name = "Electrode-KAN-SDE v2.0"
    feed_model_name = "Feed-KAN-WaveConformer v2.0"
    electrode_model_id = "electrode_kan_sde_v2.0"
    feed_model_id = "feed_kan_waveconf_v2.0"
    topology_id = "plasmasurvnet_v2_dual_lane"
    prediction_prefix = "plasmasurvnet_v2"
    notif_prefix = "PSN2"
    supports_neural = True

    def __init__(self, weights_dir: str | Path | None = None) -> None:
        self._lock = threading.Lock()
        default_dir = Path(__file__).resolve().parents[2] / "local" / ".runtime" / "models" / "plasmasurvnet_v2"
        wdir = Path(weights_dir or os.getenv("PHASE2_MODEL_WEIGHTS_DIR") or default_dir)
        e_path = wdir / "electrode_kan_sde_v2.0.pt"
        f_path = wdir / "feed_kan_waveconf_v2.0.pt"
        if not e_path.exists() or not f_path.exists():
            raise FileNotFoundError(
                f"PlasmaSurvNet v2.0 weights not found in {wdir} "
                f"(expected electrode_kan_sde_v2.0.pt and feed_kan_waveconf_v2.0.pt)"
            )

        self.device = torch.device("cpu")
        ck_e = torch.load(e_path, map_location="cpu", weights_only=False)
        ck_f = torch.load(f_path, map_location="cpu", weights_only=False)

        self.e_med, self.e_std = ck_e["norms"]["e"]
        self.f_med, self.f_std = ck_f["norms"]["f"]

        self.e_model = ElectrodeKANSDEv2(in_dim=len(self.e_med), edges=ck_e["e_edges"], d_model=20)
        self.e_model.load_state_dict(ck_e["electrode_state"], strict=True)
        self.e_model.eval()

        self.f_model = FeedKANWaveConformerV2(in_dim=len(self.f_med), edges=ck_f["f_edges"], d_model=20)
        self.f_model.load_state_dict(ck_f["feed_state"], strict=True)
        self.f_model.eval()

        self.graph, self.e_in_idx, self.f_in_idx, self.e_hid_idx, self.f_hid_idx = _build_static_dual_graph(
            self.e_model, self.f_model
        )
        self._ring: deque[dict[str, Any]] = deque(maxlen=720)
        self._last_stamp: str | None = None
        self._first_v_alarm: str | None = None
        self._first_f_alarm: str | None = None
        self._replay_cache: dict[str, np.ndarray] | None = None
        self._maybe_load_replay_cache()

    def _maybe_load_replay_cache(self) -> None:
        cache_pt = os.getenv("PHASE2_REPLAY_CACHE_PT", "").strip()
        cycle_name = os.getenv("PHASE2_REPLAY_CYCLE", "").strip()
        if not cache_pt or not cycle_name or not Path(cache_pt).exists():
            return
        all_data = torch.load(cache_pt, map_location="cpu", weights_only=False)
        if cycle_name not in all_data:
            return
        b = all_data[cycle_name]
        e_cols = [
            "Voltage", "Power", "arc_impedance", "outlet_minus_inlet_temp",
            "voltage_mean_60s", "voltage_mean_300s", "voltage_std_60s", "voltage_std_300s",
            "voltage_mean_60s_minus_300s", "v_roll180_mean", "v_roll180_std",
            "v_roll720_mean", "v_roll720_std", "dt_roll180_mean", "dt_roll180_std",
            "v_drop_from_cycle_p90", "imp_drop_from_cycle_p90", "dt_drop_from_cycle_p90",
            "v_std_ratio_to_p20", "v_below_52_5_margin",
            "prod_v_last5_mean", "prod_v_last5_min", "prod_v_last15_mean",
            "prod_v_slope_15", "prod_v_drop_from_p90", "prod_v_std_15", "restart_v_drop",
        ]
        gm_cols = [
            "Voltage", "Power", "arc_impedance", "outlet_minus_inlet_temp",
            "voltage_mean_60s", "voltage_mean_300s", "voltage_std_60s", "voltage_std_300s",
            "voltage_mean_60s_minus_300s", "v_roll180_mean", "v_roll180_std", "dt_roll180_mean",
            "v_drop_from_cycle_p90", "imp_drop_from_cycle_p90", "dt_drop_from_cycle_p90",
            "v_below_52_5_margin", "prod_v_last5_mean", "prod_v_last5_min",
            "prod_v_last15_mean", "prod_v_slope_15", "prod_v_drop_from_p90",
        ]
        gm_idx = [e_cols.index(c) for c in gm_cols]
        e_raw = b["e_raw"]
        v = np.nan_to_num(e_raw[:, e_cols.index("Voltage")], nan=54.6)
        v300 = np.where(np.isfinite(e_raw[:, e_cols.index("voltage_mean_300s")]), e_raw[:, e_cols.index("voltage_mean_300s")], v)
        vs300 = np.where(np.isfinite(e_raw[:, e_cols.index("voltage_std_300s")]), e_raw[:, e_cols.index("voltage_std_300s")], 0.25)
        vratio = np.nan_to_num(e_raw[:, e_cols.index("v_std_ratio_to_p20")], nan=1.0)
        vdrop = np.nan_to_num(e_raw[:, e_cols.index("v_drop_from_cycle_p90")], nan=0.0)
        dtdrop = np.nan_to_num(e_raw[:, e_cols.index("dt_drop_from_cycle_p90")], nan=0.0)
        import pandas as pd

        v_rec_p95 = pd.Series(v300).rolling(720, min_periods=15).quantile(0.95).fillna(pd.Series(v300))
        v_drop_rec2h = np.maximum(0.0, (v_rec_p95 - v300).to_numpy(np.float32))
        vs_slope_30m = (pd.Series(vs300) - pd.Series(vs300).rolling(180, min_periods=10).mean()).fillna(0.0).to_numpy(np.float32)
        et_coh = (np.clip(vdrop, 0.0, 4.0) * np.clip(dtdrop, 0.0, 2.0)).astype(np.float32)

        e_v2 = np.column_stack([e_raw[:, gm_idx], vratio, v_drop_rec2h, vs_slope_30m, et_coh]).astype(np.float32)
        x_e = torch.from_numpy(_apply_norm(e_v2, self.e_med, self.e_std))
        x_f = torch.from_numpy(_apply_norm(b["f_raw"], self.f_med, self.f_std))

        with torch.no_grad():
            eo = self.e_model(x_e)
            fo = self.f_model(x_f)

        self._replay_cache = {
            "cycle_id": cycle_name,
            "n": len(x_e),
            "v_rem": eo["expected_min"].numpy(),
            "v_q25": eo["q25_min"].numpy(),
            "v_q75": eo["q75_min"].numpy(),
            "v_p150": eo["prob_150"].numpy(),
            "f_rem": fo["expected_min"].numpy(),
            "f_p150": fo["prob_150"].numpy(),
            "e_xg": eo["xg"].numpy()[:, self.e_in_idx],
            "e_c": eo["c"].numpy()[:, self.e_hid_idx],
            "e_h": eo["h"].numpy()[:, self.e_hid_idx],
            "f_xg": fo["xg"].numpy()[:, self.f_in_idx],
            "f_c": fo["c"].numpy()[:, self.f_hid_idx],
            "f_h": fo["h"].numpy()[:, self.f_hid_idx],
        }

    def predict(
        self,
        *,
        cycle_id: str,
        as_of: datetime,
        recent_rows: list[dict[str, Any]],
        completed_products: list[dict[str, Any]] | None = None,
    ) -> DualForecastResult:
        t0 = time.perf_counter()
        now_bj = as_of.astimezone(BEIJING_TZ)
        iso = now_bj.isoformat()

        replay_idx = None
        if recent_rows:
            raw_idx = recent_rows[-1].get("_replay_idx")
            if isinstance(raw_idx, int) and self._replay_cache is not None:
                replay_idx = max(0, min(raw_idx, int(self._replay_cache["n"]) - 1))

        with self._lock:
            if replay_idx is not None and self._replay_cache is not None:
                rc = self._replay_cache
                v_rem = float(rc["v_rem"][replay_idx])
                v_q25 = float(rc["v_q25"][replay_idx])
                v_q75 = float(rc["v_q75"][replay_idx])
                v_p150 = float(rc["v_p150"][replay_idx])
                f_rem = float(rc["f_rem"][replay_idx])
                f_p150 = float(rc["f_p150"][replay_idx])
                act_in = np.concatenate([rc["e_xg"][replay_idx], rc["f_xg"][replay_idx]])
                act_h1 = np.concatenate([rc["e_c"][replay_idx], rc["f_c"][replay_idx]])
                act_h2 = np.concatenate([rc["e_h"][replay_idx], rc["f_h"][replay_idx]])
                stamp = f"{rc['cycle_id']}#{replay_idx}"
            else:
                if recent_rows:
                    last = recent_rows[-1]
                    ts_key = str(last.get("timestamp") or iso)
                    if ts_key != self._last_stamp:
                        self._ring.append(last)
                        self._last_stamp = ts_key
                buf = list(self._ring) if len(self._ring) >= 12 else list(recent_rows)
                e_mat, f_mat = _extract_online_features(buf)
                x_e = torch.from_numpy(_apply_norm(e_mat, self.e_med, self.e_std))
                x_f = torch.from_numpy(_apply_norm(f_mat, self.f_med, self.f_std))
                with torch.no_grad():
                    eo = self.e_model(x_e)
                    fo = self.f_model(x_f)
                v_rem = float(eo["expected_min"][-1].item())
                v_q25 = float(eo["q25_min"][-1].item())
                v_q75 = float(eo["q75_min"][-1].item())
                v_p150 = float(eo["prob_150"][-1].item())
                f_rem = float(fo["expected_min"][-1].item())
                f_p150 = float(fo["prob_150"][-1].item())
                act_in = np.concatenate([eo["xg"][-1].numpy()[self.e_in_idx], fo["xg"][-1].numpy()[self.f_in_idx]])
                act_h1 = np.concatenate([eo["c"][-1].numpy()[self.e_hid_idx], fo["c"][-1].numpy()[self.f_hid_idx]])
                act_h2 = np.concatenate([eo["h"][-1].numpy()[self.e_hid_idx], fo["h"][-1].numpy()[self.f_hid_idx]])
                stamp = iso

            v_rem = round(max(0.0, v_rem), 1)
            f_rem = round(max(0.0, f_rem), 1)
            v_alert = v_rem <= DEFAULT_WARNING_WINDOW_MIN or v_p150 >= 0.50
            f_alert = f_rem <= DEFAULT_WARNING_WINDOW_MIN or f_p150 >= 0.50
            if v_alert and self._first_v_alarm is None:
                self._first_v_alarm = iso
            if f_alert and self._first_f_alarm is None:
                self._first_f_alarm = iso

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        neural_payload = {
            "model_type": "neural_network",
            "real_neuron_activations_available": True,
            "recurrent": True,
            "input_parameter_count": 28,
            "input_feature_count": 56,
            "tasks": ["voltage", "feedrate"],
            "topology": self.topology_id,
            "sample_id": stamp,
            "prediction_id": f"{self.prediction_prefix}:{stamp}",
            "graph": self.graph,
            "heads": [
                {
                    "task": "voltage",
                    "label": "电极寿命",
                    "score": round(v_p150, 4),
                    "threshold": 0.50,
                    "alarm": bool(v_alert),
                    "unit": "probability",
                },
                {
                    "task": "feedrate",
                    "label": "送粉速率",
                    "score": round(f_p150, 4),
                    "threshold": 0.50,
                    "alarm": bool(f_alert),
                    "unit": "probability",
                },
            ],
            "activation_layers": [
                {"name": "特征输入", "values": np.round(act_in, 4).tolist()},
                {"name": "隐藏层 1", "values": np.round(act_h1, 4).tolist()},
                {"name": "隐藏层 2", "values": np.round(act_h2, 4).tolist()},
                {"name": "风险输出", "values": [round(v_p150, 4), round(f_p150, 4)]},
            ],
        }

        reasons = []
        if v_alert:
            reasons.append(f"电极寿命预警：{self.electrode_model_name} 预测剩余 {v_rem:.1f} 工作分钟（150m 风险 {v_p150*100:.1f}%）")
        if f_alert:
            reasons.append(f"送粉异常预警：{self.feed_model_name} 预测剩余 {f_rem:.1f} 工作分钟（150m 风险 {f_p150*100:.1f}%）")

        anomaly_type = "正常"
        if v_alert and f_alert:
            anomaly_type = "电压偏低、送料超限"
        elif v_alert:
            anomaly_type = "电压偏低"
        elif f_alert:
            anomaly_type = "送料超限"

        voltage = ChannelForecast(
            prediction_target=VOLTAGE_TARGET,
            predicted_remaining_min=v_rem,
            clock_unit="working_min",
            status="ready",
            processing_eligible=True,
            alarm_triggered=v_alert,
            alarm_latched=v_alert,
            first_alarm_at=self._first_v_alarm if v_alert else None,
            notification_id=f"{self.notif_prefix}-V-{cycle_id}" if v_alert else None,
            published_failures=0,
            model_id=self.electrode_model_id,
            model_version=self.electrode_model_name,
        )
        feed = ChannelForecast(
            prediction_target=FEED_TARGET,
            predicted_remaining_min=f_rem,
            clock_unit="working_min",
            status="ready",
            processing_eligible=True,
            alarm_triggered=f_alert,
            alarm_latched=f_alert,
            first_alarm_at=self._first_f_alarm if f_alert else None,
            notification_id=f"{self.notif_prefix}-F-{cycle_id}" if f_alert else None,
            published_failures=0,
            model_id=self.feed_model_id,
            model_version=self.feed_model_name,
        )
        return DualForecastResult(
            status="ok",
            cycle_id=cycle_id,
            last_processing_at=iso,
            requested_as_of=iso,
            voltage=voltage,
            feed=feed,
            data_mode="real_cycle_replay" if replay_idx is not None else "external_inputs",
            model_status="research_display",
            model_id="booth2_display",
            reason=f"{self.model_name} 实时推理正常",
            neural=neural_payload,
            outputs_extra={
                "rul_interval_hours": [round(max(0.0, v_q25 / 60.0), 2), round(max(0.0, v_q75 / 60.0), 2)],
                "rul_pieces": int(round(v_rem / 1.5)),
                "anomaly_300s_probability": round(max(v_p150, f_p150), 4),
                "risk_by_type": {
                    "voltage": round(v_p150, 4),
                    "feedrate": round(f_p150, 4),
                },
                "alarm_by_type": {
                    "voltage": bool(v_alert),
                    "feedrate": bool(f_alert),
                },
                "alarm_thresholds": {
                    "voltage": 0.50,
                    "feedrate": 0.50,
                },
                "anomaly_type": anomaly_type,
                "warning_reasons": reasons,
                "latency_ms": latency_ms,
            },
        )


# ==============================================================================
# Self-Contained Inference-Only PyTorch Modules (Exact PlasmaSurvNet v1.0)
# ==============================================================================

class CompactMultiScaleSSMBackbone(nn.Module):
    def __init__(self, in_dim: int, d_model: int = 20, rank: int = 10):
        super().__init__()
        self.gate = SparseSensorGate(in_dim)
        self.coupling = LowRankBilinearCoupling(in_dim, d_model=d_model, rank=rank)
        self.ssm_fast = CausalExponentialSSM(d_model, kernel_len=32, max_alpha=0.35)
        self.ssm_med = CausalExponentialSSM(d_model, kernel_len=144, max_alpha=0.12)
        self.ssm_slow = CausalExponentialSSM(d_model, kernel_len=360, max_alpha=0.05)
        self.fuse = nn.Sequential(
            nn.Linear(d_model * 4, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(0.0),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        xg, g = self.gate(x)
        c = self.coupling(xg)
        h = self.fuse(torch.cat([c, self.ssm_fast(c), self.ssm_med(c), self.ssm_slow(c)], dim=-1))
        return h, c, xg, g


class ElectrodeSDEv1(nn.Module):
    """Electrode-SDE v1.0 (3-Scale SSM + 3-Component Analytical Inverse-Gaussian SDE)."""

    def __init__(self, in_dim: int = 25, edges: list[float] = UNCAPPED_EDGES_MIN, d_model: int = 20, n_mix: int = 3):
        super().__init__()
        self.register_buffer("edges", torch.tensor(edges, dtype=torch.float32))
        self.n_mix = n_mix
        self.max_t = float(edges[-1])
        self.backbone = CompactMultiScaleSSMBackbone(in_dim, d_model=d_model, rank=10)
        self.frailty_enc = AgeFreeBirthFrailtyEncoder(d_model=d_model, d_frailty=5)
        self.aux_head = nn.Linear(d_model, 4)
        self.recon_head = nn.Linear(d_model, in_dim)
        self.state_sde = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, n_mix * 3),
        )
        self.frailty_sde = nn.Linear(5, 2, bias=False)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        h, c, xg, g = self.backbone(x)
        z_f = self.frailty_enc(c)
        raw = self.state_sde(h)
        log_mu, log_lam, pi_logits = raw.chunk(3, dim=-1)
        f_shift = torch.cat([torch.zeros((x.shape[0], 1), device=x.device, dtype=x.dtype), self.frailty_sde(z_f)], dim=-1)
        log_mu = log_mu + f_shift
        mu = torch.exp(log_mu.clamp(math.log(5.0), math.log(self.max_t * 1.4)))
        lam = torch.exp(log_lam.clamp(math.log(12.0), math.log(8000.0)))
        pi = torch.softmax(pi_logits, dim=-1)
        t_grid = self.edges[1:].view(1, 1, -1)
        s_comp = _inverse_gaussian_survival(t_grid, mu.unsqueeze(-1), lam.unsqueeze(-1))
        s_pos = (pi.unsqueeze(-1) * s_comp).sum(dim=1).clamp(1e-6, 1.0 - 1e-6)
        ones = torch.ones((x.shape[0], 1), device=x.device, dtype=x.dtype)
        survival = torch.cat([ones, s_pos], dim=-1)
        out = _survival_to_outputs(survival, self.edges, alarm_min=150.0)
        out.update({"xg": xg, "c": c, "h": h, "gate": g})
        return out


class FeedWaveTCNv1(nn.Module):
    """Feed-WaveTCN v1.0 (6-Block Dilated Causal Gated WaveNet-TCN + SE)."""

    def __init__(self, in_dim: int = 31, edges: list[float] = FEED_EDGES_MIN, d_model: int = 20):
        super().__init__()
        self.gate = SparseSensorGate(in_dim)
        self.coupling = LowRankBilinearCoupling(in_dim, d_model=d_model, rank=10)
        self.blocks = nn.ModuleList([GatedDilatedTCNBlock(d_model, kernel_size=5, dilation=d) for d in (1, 2, 4, 8, 16, 32)])
        self.aux_head = nn.Linear(d_model, 4)
        self.recon_head = nn.Linear(d_model, in_dim)
        self.surv_head = CompetingRisksFeedHead(d_model, edges=edges)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        xg, g = self.gate(x)
        c = self.coupling(xg)
        h = c
        for blk in self.blocks:
            h = blk(h)
        out = self.surv_head(h)
        out.update({"xg": xg, "c": c, "h": h, "gate": g})
        return out


def _build_static_dual_graph_v1(e_model: ElectrodeSDEv1, f_model: FeedWaveTCNv1) -> tuple[dict[str, Any], list[int], list[int], list[int], list[int]]:
    with torch.no_grad():
        w_e_in = e_model.backbone.coupling.lin.weight.detach().cpu().numpy()
        w_f_in = f_model.coupling.lin.weight.detach().cpu().numpy()
        e_in_idx = sorted(np.argsort(-np.abs(w_e_in).sum(axis=0))[:10].tolist())
        f_in_idx = sorted(np.argsort(-np.abs(w_f_in).sum(axis=0))[:10].tolist())

        wf = e_model.backbone.fuse[0].weight.detach().cpu().numpy()
        w_e_mid = wf[:, :20] + 0.5 * wf[:, 20:40]
        w_f_mid = f_model.blocks[-1].pw.weight.detach().cpu().numpy().squeeze(-1)
        e_hid_idx = sorted(np.argsort(-np.abs(w_e_mid).sum(axis=0))[:10].tolist())
        f_hid_idx = sorted(np.argsort(-np.abs(w_f_mid).sum(axis=0))[:10].tolist())

        w_e_sde1 = e_model.state_sde[0].weight.detach().cpu().numpy()
        w_e_sde2 = e_model.state_sde[3].weight.detach().cpu().numpy()
        w_e_out = (-w_e_sde2[:3].mean(axis=0) + 0.4 * w_e_sde2[6:].mean(axis=0)) @ w_e_sde1
        w_f_out = (
            f_model.surv_head.head_low.weight.detach().cpu().numpy()[:7].mean(axis=0)
            + f_model.surv_head.head_high.weight.detach().cpu().numpy()[:7].mean(axis=0)
        )

        w01 = np.zeros((20, 20), dtype=np.float32)
        w01[:10, :10] = w_e_in[np.ix_(e_hid_idx, e_in_idx)]
        w01[10:, 10:] = w_f_in[np.ix_(f_hid_idx, f_in_idx)]

        w12 = np.zeros((20, 20), dtype=np.float32)
        w12[:10, :10] = w_e_mid[np.ix_(e_hid_idx, e_hid_idx)]
        w12[10:, 10:] = w_f_mid[np.ix_(f_hid_idx, f_hid_idx)]

        w23 = np.zeros((2, 20), dtype=np.float32)
        w23[0, :10] = w_e_out[e_hid_idx]
        w23[1, 10:] = w_f_out[f_hid_idx]

    graph = {
        "layers": [
            {
                "name": "特征输入",
                "units": 20,
                "total_units": 56,
                "unit_indices": e_in_idx + f_in_idx,
                "labels": [ELECTRODE_INPUT_NAMES[i] for i in e_in_idx] + [FEED_INPUT_NAMES[i] for i in f_in_idx],
                "groups": [
                    {"task": "voltage", "label": "Electrode-SDE v1.0", "start": 0, "units": 10, "total_units": 25},
                    {"task": "feedrate", "label": "Feed-WaveTCN v1.0", "start": 10, "units": 10, "total_units": 31},
                ],
            },
            {
                "name": "隐藏层 1",
                "units": 20,
                "total_units": 40,
                "unit_indices": e_hid_idx + f_hid_idx,
                "labels": [f"E-SSM{i+1}" for i in e_hid_idx] + [f"F-TCN{i+1}" for i in f_hid_idx],
                "groups": [
                    {"task": "voltage", "label": "Electrode-SDE v1.0", "start": 0, "units": 10, "total_units": 20},
                    {"task": "feedrate", "label": "Feed-WaveTCN v1.0", "start": 10, "units": 10, "total_units": 20},
                ],
            },
            {
                "name": "隐藏层 2",
                "units": 20,
                "total_units": 40,
                "unit_indices": e_hid_idx + f_hid_idx,
                "labels": [f"E-SDE{i+1}" for i in e_hid_idx] + [f"F-Wave{i+1}" for i in f_hid_idx],
                "groups": [
                    {"task": "voltage", "label": "Electrode-SDE v1.0", "start": 0, "units": 10, "total_units": 20},
                    {"task": "feedrate", "label": "Feed-WaveTCN v1.0", "start": 10, "units": 10, "total_units": 20},
                ],
            },
            {
                "name": "风险输出",
                "units": 2,
                "total_units": 2,
                "unit_indices": [0, 1],
                "labels": ["电极寿命", "送粉异常"],
                "groups": [
                    {"task": "voltage", "label": "Electrode-SDE v1.0", "start": 0, "units": 1, "total_units": 1},
                    {"task": "feedrate", "label": "Feed-WaveTCN v1.0", "start": 1, "units": 1, "total_units": 1},
                ],
            },
        ],
        "connections": [
            {"from": 0, "to": 1, "weights": np.round(w01, 5).tolist()},
            {"from": 1, "to": 2, "weights": np.round(w12, 5).tolist()},
            {"from": 2, "to": 3, "weights": np.round(w23, 5).tolist()},
        ],
    }
    return graph, e_in_idx, f_in_idx, e_hid_idx, f_hid_idx


class PlasmaSurvNetV1Predictor(PlasmaSurvNetPredictor):
    """Production-contract DualForecastPredictor powered by PlasmaSurvNet v1.0 PyTorch weights."""

    model_name = "PlasmaSurvNet v1.0"
    electrode_model_name = "Electrode-SDE v1.0"
    feed_model_name = "Feed-WaveTCN v1.0"
    electrode_model_id = "electrode_sde_v1.0"
    feed_model_id = "feed_wavetcn_v1.0"
    topology_id = "plasmasurvnet_v1_dual_lane"
    prediction_prefix = "plasmasurvnet_v1"
    notif_prefix = "PSN1"
    supports_neural = True

    def __init__(self, weights_dir: str | Path | None = None) -> None:
        self._lock = threading.Lock()
        default_dir = Path(__file__).resolve().parents[2] / "local" / ".runtime" / "models" / "plasmasurvnet_v1"
        wdir = Path(weights_dir or os.getenv("PHASE2_V1_WEIGHTS_DIR") or default_dir)
        e_path = wdir / "electrode_sde_v1.0.pt"
        f_path = wdir / "feed_wavetcn_v1.0.pt"
        if not e_path.exists() or not f_path.exists():
            raise FileNotFoundError(
                f"PlasmaSurvNet v1.0 weights not found in {wdir} "
                f"(expected electrode_sde_v1.0.pt and feed_wavetcn_v1.0.pt)"
            )

        self.device = torch.device("cpu")
        ck_e = torch.load(e_path, map_location="cpu", weights_only=False)
        ck_f = torch.load(f_path, map_location="cpu", weights_only=False)

        self.e_med, self.e_std = ck_e["norms"]["e"]
        self.f_med, self.f_std = ck_f["norms"]["f"]

        self.e_model = ElectrodeSDEv1(in_dim=len(self.e_med), edges=ck_e["e_edges"], d_model=20)
        self.e_model.load_state_dict(ck_e["electrode_state"], strict=True)
        self.e_model.eval()

        self.f_model = FeedWaveTCNv1(in_dim=len(self.f_med), edges=ck_f["f_edges"], d_model=20)
        self.f_model.load_state_dict(ck_f["feed_state"], strict=True)
        self.f_model.eval()

        self.graph, self.e_in_idx, self.f_in_idx, self.e_hid_idx, self.f_hid_idx = _build_static_dual_graph_v1(
            self.e_model, self.f_model
        )
        self._ring: deque[dict[str, Any]] = deque(maxlen=720)
        self._last_stamp: str | None = None
        self._first_v_alarm: str | None = None
        self._first_f_alarm: str | None = None
        self._replay_cache: dict[str, np.ndarray] | None = None
        self._maybe_load_replay_cache()
