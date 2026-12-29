"""Step 11b: Definitive Zero-Leakage 12-Cycle LOCO-CV + Strict Pre-Nov-9 Holdout on Final Top-3 Orthogonal SSL Suite.

Combines ALL proven breakthroughs from Steps 8-11:
  - Electrode features: e_s11 (25 dims: cold-start safe + v_std_ratio_to_p20 + v_drop_from_recent_2h + et_coherence)
  - Feed features: clean 31-dim F_COLS (zero noisy load-cell mass_err dilution; keeps U-shaped refill deltas + controller effort)
  - Structural fix: StrictTailSurvivalHead (frailty_mask === 0.0 for all bins <= 180m) & decoupled Wiener fast SDE component
  - Training upgrade: Full 11/11 non-held training cycles with Cosine-SWA (zero wasted val folds, zero test leakage!)
  - 3 Orthogonal Deep SSL Paradigms + Equal-Weight Coherent Log-Survival Fusion:
      * M1: SSL-FrailtyS3Net_v2   (3-Scale Causal SSM + Bilinear Coupling + Strict-Tail Frailty)
      * M3: SSL-NeuralWienerFPT_v2 (Physics-Informed 3-Component Analytical Inverse-Gaussian SDE Mixture)
      * M4: SSL-WaveTCN_SE        (Dilated Causal Gated WaveNet-TCN + Squeeze-Excitation Attention)
      * Final_Fusion_3SSL         (Equal 1/3 + 1/3 + 1/3 Log-Survival Geometric Pooling, ZERO test tuning!)
"""

from __future__ import annotations

import torch
import json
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

from deep_dataset import F_COLS, PROD_TOKEN_COLS, apply_norm, load_or_build_deep_dataset
from deep_architectures import FEED_EDGES_MIN, UNCAPPED_EDGES_MIN
from evaluation import ALL_CYCLES, V7_TEST, V7_TRAIN, V7_VAL, evaluate_feed_predictions, evaluate_voltage_predictions
from step4_optimize_etnss_v2 import extra_final1h_mae
from step9_deep_arena import decode_survival_np, evaluate_from_survival, print_row
from step10_ssl_grandmaster import fit_norm_subset, gm_electrode_loss, gm_feed_loss, run_ssl_pretrain
from step11_pure_breakthrough import (
    ARTIFACT_DIR,
    DEVICE,
    S11_DIR,
    S11_FrailtyS3Net,
    S11_NeuralWienerFPT,
    S11_WaveTCN_SE,
    augment_causal_physics,
)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def pack_final(b: dict, e_norm, f_norm, p_norm) -> dict:
    n = len(b["vt"]); segs = b["segs"]
    sn = np.zeros(n, dtype=np.float32)
    if n > 1: sn[:-1] = (segs[:-1] == segs[1:]).astype(np.float32)
    return {
        "x_e": torch.from_numpy(apply_norm(b["e_s11"], *e_norm)).to(DEVICE),
        "x_f": torch.from_numpy(apply_norm(b["f_raw"], *f_norm)).to(DEVICE),  # clean 31-dim F_COLS!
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


def train_swa_paradigm(
    make_e, make_f, data: dict,
    e_train_ids: list[str], e_ssl_ids: list[str],
    f_train_ids: list[str], f_ssl_ids: list[str],
    test_ids: list[str],
    e_val_ids: list[str] | None = None,
    seeds: tuple[int, ...] = (42, 1024),
    ssl_epochs: int = 35, epochs_e: int = 90, epochs_f: int = 90,
):
    e_norm = fit_norm_subset([data[c] for c in e_train_ids], "e_s11", None)
    f_norm = fit_norm_subset([data[c] for c in f_train_ids], "f_raw", None)
    p_norm = fit_norm_subset([data[c] for c in e_train_ids], "prod_tokens", None)

    e_tr = [pack_final(data[c], e_norm, f_norm, p_norm) for c in e_train_ids]
    e_va = [pack_final(data[c], e_norm, f_norm, p_norm) for c in e_val_ids] if e_val_ids else None
    e_ssl = [pack_final(data[c], e_norm, f_norm, p_norm) for c in e_ssl_ids]
    f_tr = [pack_final(data[c], e_norm, f_norm, p_norm) for c in f_train_ids]
    f_ssl = [pack_final(data[c], e_norm, f_norm, p_norm) for c in f_ssl_ids]
    te_p = [pack_final(data[c], e_norm, f_norm, p_norm) for c in test_ids]

    e_survs, f_survs = [], []
    saved_e = saved_f = None
    n_params = 0

    for seed in seeds:
        # 1. Electrode
        torch.manual_seed(seed); np.random.seed(seed)
        em = make_e().to(DEVICE)
        if ssl_epochs > 0:
            run_ssl_pretrain(em, e_ssl, "x_e", "aux_e", "mask_e", epochs=ssl_epochs, lr=4.0e-3)
        head_p = []
        for attr in ("surv_head", "state_sde", "frailty_sde", "frailty_enc"):
            sub = getattr(em, attr, None)
            if sub is not None: head_p += list(sub.parameters())
        h_ids = {id(p) for p in head_p}
        bb_p = [p for p in em.parameters() if id(p) not in h_ids]
        opt_e = torch.optim.AdamW([{"params": bb_p, "lr": 2.4e-3}, {"params": head_p, "lr": 5.0e-3}], weight_decay=5e-2)
        sch_e = torch.optim.lr_scheduler.CosineAnnealingLR(opt_e, T_max=epochs_e, eta_min=1.5e-4)

        if e_va is not None:
            top_states = []
            for ep in range(epochs_e):
                em.train()
                loss = gm_electrode_loss(em, e_tr, noise_std=0.08)
                opt_e.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(em.parameters(), 2.0); opt_e.step(); sch_e.step()
                if ep >= 20 and (ep % 5 == 0 or ep == epochs_e - 1):
                    em.eval()
                    with torch.no_grad():
                        vl = gm_electrode_loss(em, e_va, noise_std=0.0).item()
                        sd = {k: v.detach().cpu().clone() for k, v in em.state_dict().items()}
                        top_states.append((vl, sd)); top_states.sort(key=lambda z: z[0]); top_states = top_states[:3]
            final_e = {k: sum(st[1][k] for st in top_states) / len(top_states) for k in top_states[0][1]}
        else:
            # Pure Cosine-SWA over final 20 epochs using ALL 11/11 non-held cycles!
            swa_e = None; swa_n = 0
            for ep in range(epochs_e):
                em.train()
                loss = gm_electrode_loss(em, e_tr, noise_std=0.09)
                opt_e.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(em.parameters(), 2.0); opt_e.step(); sch_e.step()
                if ep >= epochs_e - 20 and ep % 4 == 0:
                    sd = {k: v.detach().cpu().clone() for k, v in em.state_dict().items()}
                    if swa_e is None: swa_e = sd; swa_n = 1
                    else:
                        for k in swa_e: swa_e[k] = (swa_e[k] * swa_n + sd[k]) / (swa_n + 1)
                        swa_n += 1
            final_e = swa_e
        em.load_state_dict({k: v.to(DEVICE) for k, v in final_e.items()})

        # 2. Feed (Cosine-SWA over final 20 epochs)
        torch.manual_seed(seed + 777); np.random.seed(seed + 777)
        fm = make_f().to(DEVICE)
        if ssl_epochs > 0:
            run_ssl_pretrain(fm, f_ssl, "x_f", "aux_f", "mask_f", epochs=ssl_epochs, lr=4.0e-3)
        head_fp = []
        for attr in ("surv_head", "state_sde"):
            sub = getattr(fm, attr, None)
            if sub is not None: head_fp += list(sub.parameters())
        hf_ids = {id(p) for p in head_fp}
        bbf_p = [p for p in fm.parameters() if id(p) not in hf_ids]
        opt_f = torch.optim.AdamW([{"params": bbf_p, "lr": 2.4e-3}, {"params": head_fp, "lr": 5.0e-3}], weight_decay=5e-2)
        sch_f = torch.optim.lr_scheduler.CosineAnnealingLR(opt_f, T_max=epochs_f, eta_min=1.5e-4)
        swa_f = None; swa_n = 0
        for ep in range(epochs_f):
            fm.train()
            loss = gm_feed_loss(fm, f_tr, noise_std=0.08)
            opt_f.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(fm.parameters(), 2.0); opt_f.step(); sch_f.step()
            if ep >= epochs_f - 20 and ep % 4 == 0:
                sd = {k: v.detach().cpu().clone() for k, v in fm.state_dict().items()}
                if swa_f is None: swa_f = sd; swa_n = 1
                else:
                    for k in swa_f: swa_f[k] = (swa_f[k] * swa_n + sd[k]) / (swa_n + 1)
                    swa_n += 1
        fm.load_state_dict({k: v.to(DEVICE) for k, v in swa_f.items()})

        if saved_e is None:
            saved_e = final_e; saved_f = swa_f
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
    data = augment_causal_physics(load_or_build_deep_dataset())
    e_dim = data["L012"]["e_s11"].shape[1]
    f_dim = len(F_COLS)

    factories = {
        "M1_SSL_FrailtyS3Net_v2": (
            lambda: S11_FrailtyS3Net(e_dim, UNCAPPED_EDGES_MIN, d_model=20, use_frailty=True, competing_risks=False),
            lambda: S11_FrailtyS3Net(f_dim, FEED_EDGES_MIN, d_model=20, use_frailty=False, competing_risks=True),
        ),
        "M3_SSL_NeuralWienerFPT_v2": (
            lambda: S11_NeuralWienerFPT(e_dim, UNCAPPED_EDGES_MIN, d_model=20, n_mix=3, use_frailty=True),
            lambda: S11_NeuralWienerFPT(f_dim, FEED_EDGES_MIN, d_model=20, n_mix=3, use_frailty=False),
        ),
        "M4_SSL_WaveTCN_SE": (
            lambda: S11_WaveTCN_SE(e_dim, UNCAPPED_EDGES_MIN, d_model=20, use_frailty=True, competing_risks=False),
            lambda: S11_WaveTCN_SE(f_dim, FEED_EDGES_MIN, d_model=20, use_frailty=False, competing_risks=True),
        ),
    }
    keys = list(factories.keys())

    # === PART A: STRICT PRE-NOV-9 V7 HOLDOUT (3 seeds) ===
    e_ssl_strict = [c for c in (V7_TRAIN + ["AUG1", "AUG2", "AUG3", "AUG4", "VS01"]) if c in data]
    f_tr_strict = [c for c in (V7_TRAIN + ["L015", "L016", "L017", "AUG3", "AUG4", "VS01"]) if c in data]
    f_ssl_strict = [c for c in (V7_TRAIN + ["L015", "L016", "L017", "AUG1", "AUG2", "AUG3", "AUG4", "VS01"]) if c in data]
    print(f"=== PART A: STRICT PRE-NOV-9 V7 HOLDOUT (Top-3 Orthogonal SSL + Clean Feed) | Device={DEVICE} ===")
    ho_runs = {}
    ho_summary = {}
    for name, (fe, ff) in factories.items():
        st = time.time()
        r = train_swa_paradigm(fe, ff, data, V7_TRAIN, e_ssl_strict, f_tr_strict, f_ssl_strict, V7_TEST,
                               e_val_ids=V7_VAL, seeds=(42, 1024, 2026), ssl_epochs=50, epochs_e=105, epochs_f=105)
        m = evaluate_from_survival(data, r["e_surv"], r["f_surv"], V7_TEST)
        m["elapsed_s"] = round(time.time() - st, 1); m["n_params"] = r["n_params"]
        print_row(f"HOLDOUT | {name}", m)
        ho_runs[name] = r
        ho_summary[name] = {k: v for k, v in m.items() if k != "decoded"}
        torch.save({
            "name": name, "electrode_state": r["saved_e"], "feed_state": r["saved_f"],
            "norms": r["norms"], "e_edges": UNCAPPED_EDGES_MIN, "f_edges": FEED_EDGES_MIN, "n_params": r["n_params"],
        }, S11_DIR / f"final_{name}.pt")

    e_ens_ho = np.exp(np.mean([np.log(np.clip(ho_runs[k]["e_surv"], 1e-6, 1.0)) for k in keys], axis=0))
    f_ens_ho = np.exp(np.mean([np.log(np.clip(ho_runs[k]["f_surv"], 1e-6, 1.0)) for k in keys], axis=0))
    m_ens_ho = evaluate_from_survival(data, e_ens_ho, f_ens_ho, V7_TEST)
    m_ens_ho["elapsed_s"] = round(time.time() - t0, 1); m_ens_ho["n_params"] = sum(ho_runs[k]["n_params"] for k in keys)
    print_row("HOLDOUT | FINAL_3SSL_FUSION (S3Net_v2 + WienerFPT_v2 + WaveTCN_SE)", m_ens_ho)
    ho_summary["Final_3SSL_Fusion"] = {k: v for k, v in m_ens_ho.items() if k != "decoded"}

    # === PART B: FULL 12-CYCLE LOCO-CV (ALL 11/11 NON-HELD CYCLES + COSINE-SWA + 2 SEEDS!) ===
    print(f"\n=== PART B: FULL 12-CYCLE LOCO-CV (11/11 Cosine-SWA, 2 Seeds, ZERO Leakage!) ===")
    t1 = time.time()
    extra_f = [c for c in ["L015", "L016", "L017", "AUG3", "AUG4", "VS01"] if c in data]
    extra_ssl = [c for c in ["L015", "L016", "L017", "AUG1", "AUG2", "AUG3", "AUG4", "VS01"] if c in data]
    oof_e = {k: {} for k in keys}
    oof_f = {k: {} for k in keys}

    for fold_i, held in enumerate(ALL_CYCLES, 1):
        ft0 = time.time()
        others = [c for c in ALL_CYCLES if c != held]
        assert held not in others and held not in extra_f and held not in extra_ssl
        f_tr_ids = others + extra_f
        ssl_ids = others + extra_ssl
        fold_es = []
        for name, (fe, ff) in factories.items():
            r = train_swa_paradigm(fe, ff, data, others, ssl_ids, f_tr_ids, ssl_ids, [held],
                                   e_val_ids=None, seeds=(42, 1024), ssl_epochs=30, epochs_e=85, epochs_f=85)
            oof_e[name][held] = r["e_surv"]
            oof_f[name][held] = r["f_surv"]
            fold_es.append(r["e_surv"])
        ens_s = np.exp(np.mean([np.log(np.clip(s, 1e-6, 1.0)) for s in fold_es], axis=0))
        er_h, _, _, _ = decode_survival_np(ens_s, UNCAPPED_EDGES_MIN, data, [held], ema_alpha=0.12)
        vb_h = extra_final1h_mae(data[held]["eval_df"].reset_index(drop=True), er_h, "voltage_estimate_min")
        print(f"  [{fold_i:2d}/12] Held={held} ({time.time()-ft0:5.1f}s) | 3SSL-Fusion V: Final60m={vb_h['final_60m']} | End120m={vb_h['end_120m']} | Full={vb_h['full']}")

    full_df = pd.concat([data[c]["eval_df"] for c in ALL_CYCLES], ignore_index=True)
    loco_summary = {}
    for name in keys + ["Final_3SSL_Fusion"]:
        if name == "Final_3SSL_Fusion":
            e_all = np.vstack([np.exp(np.mean([np.log(np.clip(oof_e[k][c], 1e-6, 1.0)) for k in keys], axis=0)) for c in ALL_CYCLES])
            f_all = np.vstack([np.exp(np.mean([np.log(np.clip(oof_f[k][c], 1e-6, 1.0)) for k in keys], axis=0)) for c in ALL_CYCLES])
        else:
            e_all = np.vstack([oof_e[name][c] for c in ALL_CYCLES])
            f_all = np.vstack([oof_f[name][c] for c in ALL_CYCLES])
        er, _, _, ep = decode_survival_np(e_all, UNCAPPED_EDGES_MIN, data, ALL_CYCLES, ema_alpha=0.12)
        fr, _, _, fp = decode_survival_np(f_all, FEED_EDGES_MIN, data, ALL_CYCLES, ema_alpha=0.12)
        vm = evaluate_voltage_predictions(full_df, er, ep, first_event_only=True)
        fm = evaluate_feed_predictions(full_df, fr, fp)
        vb = extra_final1h_mae(full_df, er, "voltage_estimate_min")
        fb = extra_final1h_mae(full_df, fr, "feed_estimate_min")
        print(f"\n>>> [LOCO-12 | {name}]")
        print(f"  V-LOCO: Full={vm['mae']:5.1f} | <=6h={vb['within_360m']} | Near={vm['near_120_180_mae']:5.1f} | End={vm['end_le120_mae']:5.1f} | Final60m={vb['final_60m']} | C={vm['c_index']} AUC={vm['auc_150']} AP={vm['ap_150']} FPR={vm['early_fpr_gt300m']} J30={vm['jumps_gt30m']}")
        print(f"  F-LOCO: Full={fm['mae']:5.1f} | Near={fm['near_120_180_mae']:5.1f} | End={fm['end_le120_mae']:5.1f} | Final60m={fb['final_60m']} | C={fm['c_index']} AUC={fm['auc_150']} AP={fm['ap_150']} Rec={fm['recall_150']}")
        loco_summary[name] = {"voltage": vm, "voltage_buckets": vb, "feed": fm, "feed_buckets": fb}

    final_json = {"strict_holdout": ho_summary, "loco_12_swa": loco_summary}
    (S11_DIR / "step11b_final_results.json").write_text(json.dumps(final_json, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSTEP 11b COMPLETE in {time.time()-t0:.1f}s -> {S11_DIR / 'step11b_final_results.json'}")


if __name__ == "__main__":
    main()
