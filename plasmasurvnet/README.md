# PlasmaSurvNet Models (`v1.0` & `v2.0`)

Dual-task uncapped working-time survival models for HA plasma-spray predictive maintenance:
- **Electrode remaining working time** (`< 51 V` terminal low-voltage onset, 0–36 h uncapped)
- **Time to feed-rate anomaly** (`< 9.1` or `> 11.1 g/min`, 0–7.5 h)

All models follow a strict zero-leakage protocol (`0.00e+00` future-perturbation causality check, pre-test SSL cutoff, temporal holdout + leave-one-cycle-out CV).

## Directory Layout
- `src/`: causal feature engineering, survival heads, evaluation metrics, and neural building blocks.
- `scripts/`: reproducible training & multi-seed evaluation scripts (`step11_pure_breakthrough.py` for v1.0, `step12_plasmasurvnet_v2.py` for v2.0).
- `checkpoints/plasmasurvnet_v2/`:
  - `electrode_kan_sde_v2.0.pt` (`Electrode-KAN-SDE v2.0`, 17.7K params)
  - `feed_kan_waveconf_v2.0.pt` (`Feed-KAN-WaveConformer v2.0`, 23.3K params)
  - `feed_kan_sde_v2.0.pt` (`Feed-KAN-LiquidSDE v2.0`, 17.7K params)
  - `v2_metrics.json`
- `checkpoints/plasmasurvnet_v1/`:
  - `electrode_sde_v1.0.pt` (`Electrode-SDE v1.0`, 12.4K params)
  - `feed_wavetcn_v1.0.pt` (`Feed-WaveTCN v1.0`, 19.6K params)
  - `metrics_v1.0.json`, `baselines_ref.json`

## Key Benchmarks (Zero-Leakage Protocol)
| Model | Electrode Holdout F60 MAE | Electrode Holdout Full MAE | Electrode CV End2h MAE | Electrode CV C-Index | Feed Holdout Full MAE | Feed CV 150m AUC |
|---|---:|---:|---:|---:|---:|---:|
| **PlasmaSurvNet v2.0** | 14.7 min | 146.8 min | 110.4 min | **0.776** | 154.8 min | 0.625 |
| V2 3-KAN Ensemble | 18.5 min | **145.1 min** | **95.1 min** | 0.753 | 147.0 min | 0.619 |
| PlasmaSurvNet v1.0 | **14.1 min** | 173.1 min | 145.8 min | 0.732 | 165.1 min | 0.616 |
| HistGBDT Baseline | — | 325.0 min | 173.3 min | 0.683 | 216.4 min | 0.441 |
| Ridge Baseline | — | 204.1 min | 178.3 min | 0.697 | 154.1 min | 0.321 |

## Running in the Dashboard
Copy `checkpoints/plasmasurvnet_v2/` and `checkpoints/plasmasurvnet_v1/` into `local/.runtime/models/` and start `local/local_server.py` with:
```powershell
$env:PHASE2_MODEL_ADAPTER = "inference.plasmasurvnet_adapter:PlasmaSurvNetPredictor"
python -B -X utf8 local/local_server.py
```
