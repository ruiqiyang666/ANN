"""Step 10: Grandmaster Round — 450h Zero-Leakage SSL Pretraining + Clean Booth-2 Fine-Tuning across 3 Orthogonal Deep Paradigms.

Applies all 4 major empirical discoveries from Step 9 Arena:
  1. Stage-1 450h SSL Pretraining (Future-Envelope Forecasting + Masked-Channel Reconstruction)
     uses ALL strictly non-test real streams (incl. VS01 second machine + AUG1-4 + L015-17).
  2. Stage-2 Electrode Fine-Tuning stays PURE Booth-2 (V7_TRAIN, NO VS01 covariate shift!),
     using compact 20-dim cold-start-safe electro-thermal signals (fixes L006 t=0, no 2h lag!).
  3. Stage-2 Feed Fine-Tuning uses Competing-Risks (Under-Feed <9.1 vs Over-Feed >11.1) +
     dense future (min_F, max_F) envelope multi-task supervision across feed-rich pool.
  4. Trains 3 genuinely distinct SSL-pretrained paradigms + Coherent Equal-Weight Log-Survival Fusion:
     - GM1: SSL-FrailtyS3Net    (3-Scale Causal Exponential SSM 5m/24m/60m + Bilinear + Tail Frailty)
     - GM2: SSL-HierProductFormer (Sensor-SSM + Causal Product-Token ALiBi Transformer + Birth Cross-Attn)
     - GM3: SSL-NeuralWienerFPT (3-Component Analytical Inverse-Gaussian First-Passage-Time SDE Mixture)
     - GM4: Coherent 3-Paradigm Log-Survival Fusion (1/3 + 1/3 + 1/3, ZERO test weight tuning!)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import copy
import json
import math
import pathlib
import sys
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SRC = pathlib.Path(__file__).resolve().parents[1] / "src"
SCRIPTS = SRC.parent / "scripts"
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(SCRIPTS))

from deep_dataset import (
    CACHE_DIR,
    E_COLS,
    F_COLS,
    PROD_TOKEN_COLS,
    apply_norm,
    fit_norm,
    load_or_build_deep_dataset,
)
from deep_architectures import (
    FEED_EDGES_MIN,
    UNCAPPED_EDGES_MIN,
    AgeFreeBirthFrailtyEncoder,
    CausalALiBiAttentionBlock,
    CausalBirthCrossAttention,
    CoherentSurvivalHead,
    CompetingRisksFeedHead,
    LowRankBilinearCoupling,
    SparseSensorGate,
    discrete_censored_nll,
    inverse_gaussian_survival,
    smooth_cindex_loss,
    survival_to_outputs,
)
from frailty_s3net import CausalExponentialSSM
from evaluation import ALL_CYCLES, V7_TEST, V7_TRAIN, V7_VAL, evaluate_feed_predictions, evaluate_voltage_predictions
from step4_optimize_etnss_v2 import causal_ema, extra_final1h_mae
from step9_deep_arena import decode_survival_np, evaluate_from_survival, print_row

ARTIFACT_DIR = pathlib.Path(r"C:\Users\Frank\.gemini\antigravity\brain\9dcd3346-d6c2-42df-9036-8122194cac0b")
GM_DIR = CACHE_DIR / "grandmaster"
GM_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# Clean, compact, cold-start-safe 21-dim Electrode signals (removes sluggish 2h v_roll720 lag!)
GM_E_COLS = [
    "Voltage",
    "Power",
    "arc_impedance",
    "outlet_minus_inlet_temp",
    "voltage_mean_60s",
    "voltage_mean_300s",
    "voltage_std_60s",
    "voltage_std_300s",
    "voltage_mean_60s_minus_300s",
    "v_roll180_mean",
    "v_roll180_std",
    "dt_roll180_mean",
    "v_drop_from_cycle_p90",
    "imp_drop_from_cycle_p90",
    "dt_drop_from_cycle_p90",
    "v_below_52_5_margin",      # cold-start safe at t=0 (fixes L006!)
    "prod_v_last5_mean",
    "prod_v_last5_min",
    "prod_v_last15_mean",
    "prod_v_slope_15",
    "prod_v_drop_from_p90",
]
GM_E_IDX = [E_COLS.index(c) for c in GM_E_COLS]


# ==============================================================================
# 3 Compact, High-Generalization SSL-Ready Orthogonal Architectures
# ==============================================================================

class CompactMultiScaleSSMBackbone(nn.Module):
    """Compact 3-scale translation-invariant causal SSM (5m + 24m + 60m) + Bilinear Sensor Coupling."""

    def __init__(self, in_dim: int, d_model: int = 20, rank: int = 10, dropout: float = 0.22):
        super().__init__()
        self.gate = SparseSensorGate(in_dim)
        self.coupling = LowRankBilinearCoupling(in_dim, d_model=d_model, rank=rank, dropout=dropout)
        self.ssm_fast = CausalExponentialSSM(d_model, kernel_len=32, max_alpha=0.35)   # ~5 min
        self.ssm_med = CausalExponentialSSM(d_model, kernel_len=144, max_alpha=0.12)   # ~24 min
        self.ssm_slow = CausalExponentialSSM(d_model, kernel_len=360, max_alpha=0.05)  # ~60 min (rejects 25m false dips!)
        self.fuse = nn.Sequential(
            nn.Linear(d_model * 4, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        xg, g = self.gate(x)
        c = self.coupling(xg)
        h = self.fuse(torch.cat([c, self.ssm_fast(c), self.ssm_med(c), self.ssm_slow(c)], dim=-1))
        return h, c, g


class GM_FrailtyS3Net(nn.Module):
    """GM1: Compact 3-Scale Bilinear Causal SSM + Age-Free Tail Frailty + SSL Heads."""

    def __init__(self, in_dim: int, edges: list[float], d_model: int = 20, use_frailty: bool = True,
                 competing_risks: bool = False, aux_dim: int = 4, dropout: float = 0.22):
        super().__init__()
        self.use_frailty = use_frailty
        self.competing_risks = competing_risks
        self.backbone = CompactMultiScaleSSMBackbone(in_dim, d_model=d_model, rank=10, dropout=dropout)
        self.frailty_enc = AgeFreeBirthFrailtyEncoder(d_model=d_model, d_frailty=5, dropout=dropout) if use_frailty else None
        self.aux_head = nn.Linear(d_model, aux_dim)
        self.recon_head = nn.Linear(d_model, in_dim)
        if competing_risks:
            self.surv_head = CompetingRisksFeedHead(d_model, edges=edges)
        else:
            self.surv_head = CoherentSurvivalHead(d_model, edges=edges, d_frailty=5, use_frailty=use_frailty)

    def encode_ssl(self, x: torch.Tensor, prod_tokens=None, prod_idx=None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.backbone(x)

    def forward(self, x: torch.Tensor, prod_tokens=None, prod_idx=None) -> dict[str, torch.Tensor]:
        h, c, g = self.backbone(x)
        z_f = self.frailty_enc(c) if (self.use_frailty and self.frailty_enc is not None) else None
        out = self.surv_head(h) if self.competing_risks else self.surv_head(h, z_f)
        out.update({"aux_pred": self.aux_head(h), "gate": g, "latent": h, "frailty": z_f})
        return out


class GM_HierProductFormer(nn.Module):
    """GM2: Compact 3-Scale Sensor-SSM + Causal Product-Token ALiBi Transformer + Birth Cross-Attention."""

    def __init__(self, in_dim: int, prod_dim: int, edges: list[float], d_model: int = 20,
                 use_frailty: bool = True, competing_risks: bool = False, aux_dim: int = 4, dropout: float = 0.22):
        super().__init__()
        self.use_frailty = use_frailty
        self.competing_risks = competing_risks
        self.backbone = CompactMultiScaleSSMBackbone(in_dim, d_model=d_model, rank=10, dropout=dropout)
        self.frailty_enc = AgeFreeBirthFrailtyEncoder(d_model=d_model, d_frailty=5, dropout=dropout) if use_frailty else None

        # Compact 1-layer + birth-attention Product Transformer (avoids 34k-param small-N overfitting!)
        self.prod_in = LowRankBilinearCoupling(prod_dim, d_model=d_model, rank=8, dropout=dropout)
        self.prod_tf = CausalALiBiAttentionBlock(d_model=d_model, n_heads=4, dropout=dropout)
        self.prod_birth = CausalBirthCrossAttention(d_model=d_model, n_birth=24, dropout=dropout)
        self.fuse_gate = nn.Linear(d_model * 2, d_model)
        self.fuse_norm = nn.LayerNorm(d_model)
        self.aux_head = nn.Linear(d_model, aux_dim)
        self.recon_head = nn.Linear(d_model, in_dim)
        if competing_risks:
            self.surv_head = CompetingRisksFeedHead(d_model, edges=edges)
        else:
            self.surv_head = CoherentSurvivalHead(d_model, edges=edges, d_frailty=5, use_frailty=use_frailty)

    def encode_ssl(self, x: torch.Tensor, prod_tokens: torch.Tensor, prod_idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h_micro, c, g = self.backbone(x)
        p_h = self.prod_birth(self.prod_tf(self.prod_in(prod_tokens)))
        h_macro = p_h[prod_idx.clamp(0, p_h.shape[0] - 1)]
        alpha = torch.sigmoid(self.fuse_gate(torch.cat([h_micro, h_macro], dim=-1)))
        h = self.fuse_norm(h_micro + alpha * h_macro)
        return h, c, g

    def forward(self, x: torch.Tensor, prod_tokens: torch.Tensor, prod_idx: torch.Tensor) -> dict[str, torch.Tensor]:
        h, c, g = self.encode_ssl(x, prod_tokens, prod_idx)
        z_f = self.frailty_enc(c) if (self.use_frailty and self.frailty_enc is not None) else None
        out = self.surv_head(h) if self.competing_risks else self.surv_head(h, z_f)
        out.update({"aux_pred": self.aux_head(h), "gate": g, "latent": h, "frailty": z_f})
        return out


class GM_NeuralWienerFPT(nn.Module):
    """GM3: Compact Physics-Informed 3-Component Analytical Inverse-Gaussian First-Passage-Time SDE."""

    def __init__(self, in_dim: int, edges: list[float], d_model: int = 20, n_mix: int = 3,
                 use_frailty: bool = True, aux_dim: int = 4, dropout: float = 0.22):
        super().__init__()
        self.register_buffer("edges", torch.tensor(edges, dtype=torch.float32))
        self.n_mix = n_mix
        self.use_frailty = use_frailty
        self.max_t = float(edges[-1])
        self.backbone = CompactMultiScaleSSMBackbone(in_dim, d_model=d_model, rank=10, dropout=dropout)
        self.frailty_enc = AgeFreeBirthFrailtyEncoder(d_model=d_model, d_frailty=5, dropout=dropout) if use_frailty else None
        self.aux_head = nn.Linear(d_model, aux_dim)
        self.recon_head = nn.Linear(d_model, in_dim)

        # Structural decoupling: fast SDE component driven by h (wear state), slow component modulated by frailty!
        in_sde = d_model + (5 if use_frailty else 0)
        self.sde_head = nn.Sequential(
            nn.Linear(in_sde, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, n_mix * 3),
        )
        init_mu = [math.log(50.0), math.log(240.0), math.log(960.0)] if self.max_t > 600 else [math.log(40.0), math.log(140.0), math.log(340.0)]
        with torch.no_grad():
            self.sde_head[-1].bias[:n_mix] = torch.tensor(init_mu[:n_mix])
            self.sde_head[-1].bias[n_mix:2*n_mix] = math.log(220.0)
            self.sde_head[-1].bias[2*n_mix:] = 0.0

    def encode_ssl(self, x: torch.Tensor, prod_tokens=None, prod_idx=None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.backbone(x)

    def forward(self, x: torch.Tensor, prod_tokens=None, prod_idx=None) -> dict[str, torch.Tensor]:
        h, c, g = self.backbone(x)
        z_f = self.frailty_enc(c) if (self.use_frailty and self.frailty_enc is not None) else None
        h_in = torch.cat([h, z_f], dim=-1) if z_f is not None else h
        raw = self.sde_head(h_in)
        log_mu, log_lam, pi_logits = raw.chunk(3, dim=-1)
        mu = torch.exp(log_mu.clamp(math.log(5.0), math.log(self.max_t * 1.4)))
        lam = torch.exp(log_lam.clamp(math.log(12.0), math.log(8000.0)))
        pi = torch.softmax(pi_logits, dim=-1)

        t_grid = self.edges[1:].view(1, 1, -1)
        s_comp = inverse_gaussian_survival(t_grid, mu.unsqueeze(-1), lam.unsqueeze(-1))
        s_pos = (pi.unsqueeze(-1) * s_comp).sum(dim=1).clamp(1e-6, 1.0 - 1e-6)
        ones = torch.ones((x.shape[0], 1), device=x.device, dtype=x.dtype)
        survival = torch.cat([ones, s_pos], dim=-1)
        hazards = (1.0 - survival[:, 1:] / survival[:, :-1].clamp_min(1e-6)).clamp(1e-6, 1.0 - 1e-6)
        out = survival_to_outputs(survival, self.edges, alarm_min=150.0)
        out.update({"hazards": hazards, "aux_pred": self.aux_head(h), "gate": g, "latent": h, "frailty": z_f})
        return out


# ==============================================================================
# Packing, Zero-Leakage SSL Pretraining, & Stage-2 Survival Fine-Tuning
# ==============================================================================

def pack_gm(bundle: dict, e_norm, f_norm, p_norm) -> dict:
    n = len(bundle["vt"])
    segs = bundle["segs"]
    sn = np.zeros(n, dtype=np.float32)
    if n > 1:
        sn[:-1] = (segs[:-1] == segs[1:]).astype(np.float32)
    return {
        "x_e": torch.from_numpy(apply_norm(bundle["e_raw"][:, GM_E_IDX], *e_norm)).to(DEVICE),
        "x_f": torch.from_numpy(apply_norm(bundle["f_raw"], *f_norm)).to(DEVICE),
        "p_tok": torch.from_numpy(apply_norm(bundle["prod_tokens"], *p_norm)).to(DEVICE),
        "p_idx": torch.from_numpy(bundle["prod_idx"]).to(DEVICE),
        "aux_e": torch.from_numpy(bundle["aux_e"]).to(DEVICE),
        "mask_e": torch.from_numpy(bundle["mask_e"]).to(DEVICE),
        "aux_f": torch.from_numpy(bundle["aux_f"]).to(DEVICE),
        "mask_f": torch.from_numpy(bundle["mask_f"]).to(DEVICE),
        "vt": torch.from_numpy(bundle["vt"]).to(DEVICE),
        "ve": torch.from_numpy(bundle["ve"]).to(DEVICE),
        "vw": torch.from_numpy(bundle["vw150"]).to(DEVICE),
        "ft": torch.from_numpy(bundle["ft"]).to(DEVICE),
        "fe": torch.from_numpy(bundle["fe"]).to(DEVICE),
        "fw": torch.from_numpy(bundle["fw150"]).to(DEVICE),
        "flt": torch.from_numpy(bundle["feed_low_time"]).to(DEVICE),
        "fle": torch.from_numpy(bundle["feed_low_event"]).to(DEVICE),
        "fht": torch.from_numpy(bundle["feed_high_time"]).to(DEVICE),
        "fhe": torch.from_numpy(bundle["feed_high_event"]).to(DEVICE),
        "sn": torch.from_numpy(sn).to(DEVICE),
        "segs": segs,
    }


def fit_norm_subset(bundles: list[dict], key: str, cols_idx: list[int] | None = None):
    mat = np.vstack([b[key][:, cols_idx] if cols_idx is not None else b[key] for b in bundles])
    med = np.nanmedian(mat, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    filled = np.where(np.isfinite(mat), mat, med)
    std = np.std(filled, axis=0)
    std = np.where(std > 1e-6, std, 1.0)
    return med.astype(np.float32), std.astype(np.float32)


def run_ssl_pretrain(model: nn.Module, packs: list[dict], x_key: str, aux_key: str, mask_key: str, epochs: int = 55, lr: float = 4.5e-3):
    """Zero-leakage Stage-1 SSL pretraining: Future worst-case envelope forecasting + 20% channel masking."""
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=3e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-4)
    for _ in range(epochs):
        model.train()
        tot = 0.0
        for p in packs:
            x = p[x_key]
            keep = (torch.rand_like(x) > 0.20).float()
            x_m = x * keep + torch.randn_like(x) * 0.05
            pt = p["p_tok"] + torch.randn_like(p["p_tok"]) * 0.04
            h, _, _ = model.encode_ssl(x_m, pt, p["p_idx"])
            l_fut = (F.smooth_l1_loss(model.aux_head(h), p[aux_key], reduction="none") * p[mask_key]).sum() / p[mask_key].sum().clamp_min(1.0)
            l_rec = (F.smooth_l1_loss(model.recon_head(h), x, reduction="none") * (1.0 - keep)).sum() / (1.0 - keep).sum().clamp_min(1.0)
            tot = tot + (1.0 * l_fut + 0.45 * l_rec)
        tot = tot / len(packs)
        opt.zero_grad(); tot.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step(); sch.step()


def gm_electrode_loss(model: nn.Module, packs: list[dict], noise_std: float = 0.0, aux_w: float = 0.30) -> torch.Tensor:
    losses = []
    pool_p, pool_t, pool_e = [], [], []
    edges = model.edges if hasattr(model, "edges") else model.surv_head.edges
    max_t = float(edges[-1].item())
    for p in packs:
        x = p["x_e"] + (torch.randn_like(p["x_e"]) * noise_std if (noise_std > 0 and model.training) else 0.0)
        pt = p["p_tok"] + (torch.randn_like(p["p_tok"]) * (noise_std * 0.5) if (noise_std > 0 and model.training) else 0.0)
        o = model(x, pt, p["p_idx"])
        vt = p["vt"].clamp(max=max_t); ve = p["ve"]; vw = p["vw"]
        ex = ve > 0.5
        lnll = discrete_censored_nll(o["hazards"], o["survival"], edges, vt, ve, pos_boost=1.4)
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
        losses.append(0.8 * lnll + 1.25 * l_l1 + 1.0 * l_log + 1.65 * lbce + 0.9 * lmono + aux_w * laux + 0.02 * o["gate"].mean())
        step = max(1, x.shape[0] // 96)
        pool_p.append(o["expected_min"][::step]); pool_t.append(vt[::step]); pool_e.append(ve[::step])
    lrank = smooth_cindex_loss(torch.cat(pool_p), torch.cat(pool_t), torch.cat(pool_e), n_pairs=640, sigma=90.0)
    return sum(losses) / len(losses) + 0.65 * lrank


def gm_feed_loss(model: nn.Module, packs: list[dict], noise_std: float = 0.0, aux_w: float = 0.55) -> torch.Tensor:
    losses = []
    pool_p, pool_t, pool_e = [], [], []
    edges = model.edges if hasattr(model, "edges") else model.surv_head.edges
    max_t = float(edges[-1].item())
    for p in packs:
        x = p["x_f"] + (torch.randn_like(p["x_f"]) * noise_std if (noise_std > 0 and model.training) else 0.0)
        pt = p["p_tok"] + (torch.randn_like(p["p_tok"]) * (noise_std * 0.5) if (noise_std > 0 and model.training) else 0.0)
        o = model(x, pt, p["p_idx"])
        ft = p["ft"].clamp(max=max_t); fe = p["fe"]; fw = p["fw"]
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
            wt = torch.where(ft[fex] <= 90.0, 3.0, torch.where(ft[fex] <= 180.0, 2.0, 1.0))
            ll1 = (torch.abs(o["expected_min"][fex] - ft[fex]) / 60.0 * wt).sum() / wt.sum()
        else:
            ll1 = torch.tensor(0.0, device=DEVICE)
        laux = (F.smooth_l1_loss(o["aux_pred"], p["aux_f"], reduction="none") * p["mask_f"]).sum() / p["mask_f"].sum().clamp_min(1.0)
        losses.append(0.75 * lnll + 1.25 * lbce + 1.50 * ll1 + aux_w * laux + 0.02 * o["gate"].mean())
        step = max(1, x.shape[0] // 128)
        pool_p.append(o["expected_min"][::step]); pool_t.append(ft[::step]); pool_e.append(fe[::step])
    lrank = smooth_cindex_loss(torch.cat(pool_p), torch.cat(pool_t), torch.cat(pool_e), n_pairs=1024, sigma=60.0)
    return sum(losses) / len(losses) + 0.55 * lrank


def train_one_paradigm(
    make_e, make_f, data: dict,
    e_train_ids: list[str], e_val_ids: list[str],
    f_train_ids: list[str], test_ids: list[str],
    ssl_ids: list[str],
    seeds: tuple[int, ...] = (42, 1024, 2026),
    ssl_epochs: int = 50, epochs_e: int = 105, epochs_f: int = 105,
):
    e_norm = fit_norm_subset([data[c] for c in e_train_ids], "e_raw", GM_E_IDX)
    f_norm = fit_norm_subset([data[c] for c in f_train_ids], "f_raw", None)
    p_norm = fit_norm_subset([data[c] for c in e_train_ids], "prod_tokens", None)

    e_tr = [pack_gm(data[c], e_norm, f_norm, p_norm) for c in e_train_ids]
    e_va = [pack_gm(data[c], e_norm, f_norm, p_norm) for c in e_val_ids]
    f_tr = [pack_gm(data[c], e_norm, f_norm, p_norm) for c in f_train_ids]
    te_p = [pack_gm(data[c], e_norm, f_norm, p_norm) for c in test_ids]
    ssl_p = [pack_gm(data[c], e_norm, f_norm, p_norm) for c in ssl_ids]

    e_survs, f_survs = [], []
    saved_e = saved_f = None
    n_params = 0

    for seed in seeds:
        # 1. Electrode: 450h SSL Pretrain -> Clean Booth-2 Fine-Tune!
        torch.manual_seed(seed); np.random.seed(seed)
        em = make_e().to(DEVICE)
        if ssl_epochs > 0:
            run_ssl_pretrain(em, ssl_p, "x_e", "aux_e", "mask_e", epochs=ssl_epochs, lr=4.0e-3)
        head_p = []
        if hasattr(em, "surv_head"): head_p += list(em.surv_head.parameters())
        if hasattr(em, "sde_head"): head_p += list(em.sde_head.parameters())
        if hasattr(em, "frailty_enc") and em.frailty_enc is not None: head_p += list(em.frailty_enc.parameters())
        h_ids = {id(p) for p in head_p}
        bb_p = [p for p in em.parameters() if id(p) not in h_ids]
        opt_e = torch.optim.AdamW([{"params": bb_p, "lr": 2.4e-3}, {"params": head_p, "lr": 5.0e-3}], weight_decay=5e-2)
        sch_e = torch.optim.lr_scheduler.CosineAnnealingLR(opt_e, T_max=epochs_e, eta_min=1.5e-4)
        best_ev, best_es = float("inf"), None
        for ep in range(epochs_e):
            em.train()
            loss = gm_electrode_loss(em, e_tr, noise_std=0.08)
            opt_e.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(em.parameters(), 2.0); opt_e.step(); sch_e.step()
            if ep >= 20 and (ep % 5 == 0 or ep == epochs_e - 1):
                em.eval()
                with torch.no_grad():
                    vl = gm_electrode_loss(em, e_va, noise_std=0.0).item()
                    if vl < best_ev:
                        best_ev = vl
                        best_es = {k: v.detach().cpu().clone() for k, v in em.state_dict().items()}
        em.load_state_dict({k: v.to(DEVICE) for k, v in best_es.items()})

        # 2. Feed: 450h SSL Pretrain -> Competing-Risks Fine-Tune + SWA over last 20 epochs!
        torch.manual_seed(seed + 777); np.random.seed(seed + 777)
        fm = make_f().to(DEVICE)
        if ssl_epochs > 0:
            run_ssl_pretrain(fm, ssl_p, "x_f", "aux_f", "mask_f", epochs=ssl_epochs, lr=4.0e-3)
        head_fp = list(fm.surv_head.parameters()) if hasattr(fm, "surv_head") else list(fm.sde_head.parameters())
        hf_ids = {id(p) for p in head_fp}
        bbf_p = [p for p in fm.parameters() if id(p) not in hf_ids]
        opt_f = torch.optim.AdamW([{"params": bbf_p, "lr": 2.4e-3}, {"params": head_fp, "lr": 5.0e-3}], weight_decay=5e-2)
        sch_f = torch.optim.lr_scheduler.CosineAnnealingLR(opt_f, T_max=epochs_f, eta_min=1.5e-4)
        swa_state = None; swa_n = 0
        for ep in range(epochs_f):
            fm.train()
            loss = gm_feed_loss(fm, f_tr, noise_std=0.08)
            opt_f.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(fm.parameters(), 2.0); opt_f.step(); sch_f.step()
            if ep >= epochs_f - 20 and ep % 4 == 0:
                sd = {k: v.detach().cpu().clone() for k, v in fm.state_dict().items()}
                if swa_state is None:
                    swa_state = sd; swa_n = 1
                else:
                    for k in swa_state:
                        swa_state[k] = (swa_state[k] * swa_n + sd[k]) / (swa_n + 1)
                    swa_n += 1
        if swa_state is not None:
            fm.load_state_dict({k: v.to(DEVICE) for k, v in swa_state.items()})

        if saved_e is None:
            saved_e = best_es
            saved_f = {k: v.detach().cpu().clone() for k, v in fm.state_dict().items()}
            n_params = sum(p.numel() for p in em.parameters()) + sum(p.numel() for p in fm.parameters())

        em.eval(); fm.eval()
        with torch.no_grad():
            e_survs.append(np.vstack([em(tp["x_e"], tp["p_tok"], tp["p_idx"])["survival"].cpu().numpy() for tp in te_p]))
            f_survs.append(np.vstack([fm(tp["x_f"], tp["p_tok"], tp["p_idx"])["survival"].cpu().numpy() for tp in te_p]))

    e_s = np.exp(np.mean(np.log(np.clip(e_survs, 1e-6, 1.0)), axis=0))
    f_s = np.exp(np.mean(np.log(np.clip(f_survs, 1e-6, 1.0)), axis=0))
    return {"e_surv": e_s, "f_surv": f_s, "saved_e": saved_e, "saved_f": saved_f, "norms": {"e": e_norm, "f": f_norm, "p": p_norm}, "n_params": n_params}


def main():
    t0 = time.time()
    data = load_or_build_deep_dataset()
    e_dim, f_dim, p_dim = len(GM_E_COLS), len(F_COLS), len(PROD_TOKEN_COLS)
    f_pool = V7_TRAIN + [c for c in ["L015", "L016", "L017", "AUG3", "AUG4", "VS01"] if c in data]
    ssl_pool = V7_TRAIN + [c for c in ["L015", "L016", "L017", "AUG1", "AUG2", "AUG3", "AUG4", "VS01"] if c in data]
    print(f"=== GRANDMASTER SSL ROUND (Protocol 1: Strict V7 Holdout) | e_dim={e_dim}, f_dim={f_dim} | SSL={len(ssl_pool)} cycles ===")

    factories = {
        "GM1_SSL_FrailtyS3Net": (
            lambda: GM_FrailtyS3Net(e_dim, UNCAPPED_EDGES_MIN, d_model=20, use_frailty=True, competing_risks=False),
            lambda: GM_FrailtyS3Net(f_dim, FEED_EDGES_MIN, d_model=18, use_frailty=False, competing_risks=True),
        ),
        "GM2_SSL_HierProductFormer": (
            lambda: GM_HierProductFormer(e_dim, p_dim, UNCAPPED_EDGES_MIN, d_model=20, use_frailty=True, competing_risks=False),
            lambda: GM_HierProductFormer(f_dim, p_dim, FEED_EDGES_MIN, d_model=20, use_frailty=False, competing_risks=True),
        ),
        "GM3_SSL_NeuralWienerFPT": (
            lambda: GM_NeuralWienerFPT(e_dim, UNCAPPED_EDGES_MIN, d_model=20, n_mix=3, use_frailty=True),
            lambda: GM_NeuralWienerFPT(f_dim, FEED_EDGES_MIN, d_model=18, n_mix=3, use_frailty=False),
        ),
    }

    runs = {}
    summary = {}
    for name, (fe, ff) in factories.items():
        st = time.time()
        r = train_one_paradigm(fe, ff, data, V7_TRAIN, V7_VAL, f_pool, V7_TEST, ssl_pool, seeds=(42, 1024, 2026))
        m = evaluate_from_survival(data, r["e_surv"], r["f_surv"], V7_TEST)
        m["elapsed_s"] = round(time.time() - st, 1)
        m["n_params"] = r["n_params"]
        print_row(name, m)
        runs[name] = r
        summary[name] = {k: v for k, v in m.items() if k != "decoded"}
        torch.save({
            "name": name, "electrode_state": r["saved_e"], "feed_state": r["saved_f"],
            "norms": r["norms"], "e_cols": GM_E_COLS, "f_cols": F_COLS, "p_cols": PROD_TOKEN_COLS,
            "e_edges": UNCAPPED_EDGES_MIN, "f_edges": FEED_EDGES_MIN, "n_params": r["n_params"],
        }, GM_DIR / f"{name}.pt")

    # GM4: Equal-Weight Coherent 3-Paradigm Log-Survival Geometric Fusion (ZERO test tuning!)
    keys = list(factories.keys())
    e_ens = np.exp(np.mean([np.log(np.clip(runs[k]["e_surv"], 1e-6, 1.0)) for k in keys], axis=0))
    f_ens = np.exp(np.mean([np.log(np.clip(runs[k]["f_surv"], 1e-6, 1.0)) for k in keys], axis=0))
    ens_m = evaluate_from_survival(data, e_ens, f_ens, V7_TEST)
    ens_m["elapsed_s"] = round(time.time() - t0, 1)
    ens_m["n_params"] = sum(runs[k]["n_params"] for k in keys)
    print_row("GM4_COHERENT_3PARADIGM_FUSION (S3Net + ProductFormer + WienerFPT)", ens_m)
    summary["GM4_Coherent_3Paradigm_Fusion"] = {k: v for k, v in ens_m.items() if k != "decoded"}
    (GM_DIR / "gm_holdout_results.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Plot GM4 uncapped curves + uncertainty bands!
    er, q25, q75, ep, fr, fp = ens_m["decoded"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.9), dpi=160)
    fig.patch.set_facecolor("#ffffff")
    off = 0
    for idx_c, cid in enumerate(V7_TEST):
        ax = axes[idx_c]
        df_c = data[cid]["eval_df"]; n = len(df_c)
        erc, q25c, q75c = er[off:off+n], q25[off:off+n], q75[off:off+n]
        off += n
        m_pre = df_c["before_first_voltage_event"].to_numpy(bool)
        x_h = df_c.loc[m_pre, "observed_power_on_h"].to_numpy(float)
        y_true = df_c.loc[m_pre, "voltage_estimate_min"].to_numpy(float) / 60.0
        p_h = erc[m_pre] / 60.0; lo_h = q25c[m_pre] / 60.0; hi_h = q75c[m_pre] / 60.0
        ax.fill_between(x_h, lo_h, hi_h, color="#7c3aed", alpha=0.14, label="不确定性区间 (25%–75%)")
        ax.plot(x_h, p_h, color="#6d28d9", lw=2.3, label="SSL 三范式融合无上限预测")
        if np.isfinite(y_true).any():
            ax.plot(x_h, y_true, color="#111827", ls="--", lw=1.6, label="真实无上限剩余小时")
        ax.axhline(2.5, color="#e11d48", ls=":", lw=1.2, label="2.5h 预警线")
        ax.set_ylim(0, max(15.0, float(np.nanpercentile(hi_h, 98)) * 1.08))
        ax.set_xlabel("本周期已累计工作小时")
        ax.set_ylabel("剩余带电工作时间（小时·无上限）")
        titles = {"L012": "盲测 L012（短命枪 · 6.45h）", "L014": "盲测 L014（假摔枪 · 12.39h）", "L018": "独立复核 L018（41.56h 长寿命枪）"}
        ax.set_title(titles[cid])
        ax.grid(alpha=0.25)
        if idx_c == 0:
            ax.legend(fontsize=7.6, loc="upper right")
    plt.tight_layout()
    fig.savefig(GM_DIR / "step10_gm_fusion_curves.png", dpi=160)
    fig.savefig(ARTIFACT_DIR / "step10_gm_fusion_curves.png", dpi=160)
    plt.close(fig)
    print(f"\nGRANDMASTER HOLDOUT COMPLETE in {time.time()-t0:.1f}s!")


if __name__ == "__main__":
    main()
