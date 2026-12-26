"""Fit one neural family on development cycles and save each seed and training curve."""
import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
import torch

from data import digest, load_role, read_metadata
from models import CONFIGS, SEEDS, fit_network, predict_network


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", "utf-8")


def run(dataset, output, family, threads):
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    output.mkdir(parents=True, exist_ok=True)
    events = read_metadata(dataset)
    data = load_role(dataset, "train", events)
    validation = load_role(dataset, "validation", events)
    for key, config in CONFIGS.items():
        for seed in SEEDS:
            name = f"{family}_{key}_{seed}"
            model_file = output / (name + ".joblib")
            report_file = output / (name + "_curve.csv")
            predictions = output / (name + "_validation.parquet")
            if model_file.exists() and report_file.exists() and predictions.exists():
                continue
            print("Fitting", name, flush=True)
            artifact, curve = fit_network(family, config, seed, data, validation)
            artifact["dataset_split_sha256"] = digest(dataset / "split.json")
            raw = predict_network(artifact, validation)
            frame = validation.y[["cycle_id", "segment_id", "timestamp"]].assign(predicted_minutes_to_event=raw)
            frame.to_parquet(predictions, compression="zstd", index=False)
            pd.DataFrame(curve).to_csv(report_file, index=False)
            joblib.dump(artifact, model_file, compress=3)
            print("Completed", name, "best epoch", artifact["best_epoch"], "params", artifact["parameter_count"],
                  "validation log MAE", curve[artifact["best_epoch"] - 1]["validation_log_mae"], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--family", choices=("gru", "tcn"), required=True)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    run(args.dataset, args.out, args.family, args.threads)
