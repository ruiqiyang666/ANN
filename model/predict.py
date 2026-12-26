"""Run the retained historical GRU using observed inputs only; no y or future event is read."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent


sys.path.insert(0, str(HERE / "src/v6"))

import joblib
import pandas as pd
import torch
from predict import run  # Original module lives in src/v6; this entry executes as __main__.



def load_model():
    metadata = json.loads((HERE / "retained.json").read_text("utf-8"))
    model_path = HERE / "weights/gru_compact.joblib"
    with model_path.open("rb") as handle:
        actual = hashlib.file_digest(handle, "sha256").hexdigest()
    if actual != metadata["weights_sha256"]:
        raise ValueError("Retained weights changed")
    return metadata, joblib.load(model_path)


def default_dataset(metadata):
    raise ValueError("Supply --inputs or --dataset")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, help="Override the frozen dataset root")
    parser.add_argument("--split", choices=("train", "validation", "test", "latest_observation"), default="test")
    parser.add_argument("--inputs", type=Path, help="Custom directory containing X, products and seconds parquet")
    parser.add_argument("--model", type=Path, help="Optional new raw GRU ensemble from train.py; default retains original weights")
    parser.add_argument("--as-of", type=pd.Timestamp, help="Inclusive Beijing local time")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.as_of is not None and args.as_of.tz is not None:
        parser.error("Use a timezone-naive Beijing timestamp")
    if args.out.exists():
        raise FileExistsError(args.out)
    metadata, model = load_model()
    if args.model is not None:
        model = joblib.load(args.model)
        if not isinstance(model, dict) or "members" not in model or not model["members"]:
            raise ValueError("Expected a raw GRU ensemble produced by train.py")
    inputs = args.inputs if args.inputs is not None else (args.dataset or default_dataset(metadata)) / args.split
    torch.set_num_threads(4)
    result = run(inputs, model, args.as_of)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.suffix.lower() == ".csv":
        result.to_csv(args.out, index=False, encoding="utf-8-sig")
    elif args.out.suffix.lower() == ".parquet":
        result.to_parquet(args.out, index=False, compression="zstd")
    else:
        parser.error("Output extension must be .csv or .parquet")
    print(f"gru_compact: {len(result)} causal forecasts saved to {args.out}")


if __name__ == "__main__":
    main()
