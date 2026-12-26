"""Freeze candidates on development cycles, replay and export without test-set tuning."""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
import torch

from data import (HERE, KEYS, LEAD, ROLES, SEQUENCE, VIEWS, WINDOWS, digest, load_role, read_metadata,
                  verify_snapshot)
from evaluation import error_tables, event_table, replay, summary
from fit_candidates import write_json
from models import (CONFIGS, SEEDS, TABULAR, TABULAR_MAIN, fit_network, fit_tabular, predict_network,
                    predict_tabular)

FAMILIES = ("gru", "tcn")
ENSEMBLES = [f"{family}_{key}" for family in FAMILIES for key in CONFIGS]
SINGLES = [f"{name}_{seed}" for name in ENSEMBLES for seed in SEEDS]


def load_artifact(directory, name):
    return joblib.load(directory / "candidates" / f"{name}.joblib")


def forecast(artifact, data):
    """Predict from causal input tables without consulting labels."""
    if "members" in artifact:
        values = np.stack([predict_network(m, data) for m in artifact["members"]])
        return np.median(values, axis=0), None
    if "family" in artifact:
        return predict_network(artifact, data), None
    return predict_tabular(artifact, data)


def fit_tabular_development(dataset, out, events):
    data = load_role(dataset, "train", events, sequences=False)
    out.mkdir(parents=True, exist_ok=True)
    candidates = out / "candidates"
    candidates.mkdir(exist_ok=True)
    for name in TABULAR:
        model = fit_tabular(name, data)
        model["dataset_split_sha256"] = digest(dataset / "split.json")
        joblib.dump(model, candidates / f"{name}.joblib", compress=3)
        print("Fitted", name, model.get("fitted_rows", len(model.get("spans", []))), flush=True)
    data.audit.to_csv(out / "train_data_audit.csv", index=False, encoding="utf-8-sig")


def select(dataset, out, events):
    if (out / "frozen.json").exists():
        raise FileExistsError("Use a new output directory to change the protocol")
    files = verify_snapshot(dataset)
    sig = files["split.json"]
    validation = load_role(dataset, "validation", events, sequences=False)
    base = validation.y
    candidates = out / "candidates"
    results = {}
    metadata = []
    details = []
    summaries = []
    all_band_scores = []
    all_alerts = []
    artifacts = {}
    for name in [*TABULAR, *SINGLES, *ENSEMBLES]:
        if name in ENSEMBLES:
            members = [artifacts[f"{name}_{seed}"] for seed in SEEDS]
            artifact = dict(members=members, dataset_split_sha256=sig)
            raw = np.median([results[f"{name}_{seed}"] for seed in SEEDS], axis=0)
            powered = None
            variability = np.std([t["score"] for t in details if t["candidate"].startswith(name + "_")])
        else:
            artifact = load_artifact(out, name)
            variability = 0.
            if name in SINGLES:
                predictions = pd.read_parquet(candidates / f"{name}_validation.parquet")
                if not base[KEYS].equals(predictions[KEYS]):
                    raise ValueError(f"Saved validation keys differ for {name}")
                raw, powered = predictions.predicted_minutes_to_event.to_numpy(), None
                metadata.append(dict(candidate=name, family=artifact["family"], seed=artifact["seed"],
                                     best_epoch=artifact["best_epoch"], parameter_count=artifact["parameter_count"],
                                     fitted_rows=artifact["fitted_rows"], fitted_exact=artifact["fitted_exact"],
                                     fitted_censored=artifact["fitted_censored"], aft_scale=artifact["aft_scale"],
                                     **artifact["config"]))
            else:
                raw, powered = forecast(artifact, validation)
        if artifact["dataset_split_sha256"] != sig:
            raise ValueError(f"Wrong dataset for {name}")
        results[name] = raw
        artifacts[name] = artifact
        rows = replay(base, raw, powered)
        stats, overall, cycles, alerts = summary(rows, events)
        finalist = name in TABULAR_MAIN or name in ENSEMBLES
        entry = dict(candidate=name, eligible=finalist, seed_score_sd=float(variability),
                     selection_score=stats["score"] + .25 * float(variability), **stats)
        details.append(entry)
        summaries.append(overall.assign(candidate=name))
        all_band_scores.append(cycles.assign(candidate=name))
        all_alerts.append(alerts.assign(candidate=name))
    table = pd.DataFrame(details).sort_values(["selection_score", "candidate"])
    winner = table.loc[table.eligible, "candidate"].iat[0]
    neural = {family: table.loc[table.eligible & table.candidate.str.startswith(family + "_"), "candidate"].iat[0]
              for family in FAMILIES}
    table.to_csv(out / "validation_comparison.csv", index=False, encoding="utf-8-sig")
    pd.concat(summaries).to_csv(out / "validation_bands.csv", index=False, encoding="utf-8-sig")
    pd.concat(all_band_scores).to_csv(out / "validation_cycle_bands.csv", index=False, encoding="utf-8-sig")
    pd.concat(all_alerts).to_csv(out / "validation_alarms.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(metadata).to_csv(out / "neural_checkpoints.csv", index=False, encoding="utf-8-sig")
    validation.audit.to_csv(out / "validation_data_audit.csv", index=False, encoding="utf-8-sig")
    for name in ENSEMBLES:
        joblib.dump(artifacts[name], candidates / f"{name}.joblib", compress=3)
    winner_file = out / "model.joblib"
    joblib.dump(dict(candidate=winner, model=artifacts[winner], feature_views=VIEWS,
                     sequence_fields=SEQUENCE, windows=WINDOWS, lead_minutes=LEAD,
                     dataset=str(dataset.resolve()), target="reviewed_first_start"), winner_file, compress=3)
    code_files = ["data.py", "models.py", "evaluation.py", "fit_candidates.py", "experiment.py", "../v5/features.py"]
    write_json(out / "frozen.json", dict(
        winner=winner, best_neural=neural, eligible_tabular=list(TABULAR_MAIN), models=[*TABULAR, *SINGLES, *ENSEMBLES],
        selection="Equal-cycle and partly duration-balanced log1p(RUL/60) MAE + first-zero and first-alarm timing penalty + .25 * seed score SD (ensembles only)",
        seed_aggregation="median minutes across three independently fitted checkpoints",
        lead_minutes=20, extra_bias_minutes=0, primary_horizon_limit=None,
        alert_window=[20, 30], confirmation_rows=3, max_step_seconds=40,
        split=ROLES, data_files=files, checkpoint_sha256=digest(winner_file),
        code_sha256={f: digest(HERE / f) for f in code_files},
        candidate_sha256={n: digest(candidates / f"{n}.joblib") for n in artifacts},
    ))
    print("Frozen winner", winner, "| finalists", neural, flush=True)
    print(table.loc[table.eligible, ["candidate", "selection_score", "macro_mae_hours", "on_time", "early",
                                    "late", "missed"]].to_string(index=False), flush=True)


def read_freeze(out, dataset, verify_candidates=False):
    protocol = json.loads((out / "frozen.json").read_text("utf-8"))
    if protocol["checkpoint_sha256"] != digest(out / "model.joblib"):
        raise ValueError("Main checkpoint hash mismatch")
    if protocol["data_files"]["split.json"] != digest(dataset / "split.json"):
        raise ValueError("Frozen split changed")
    if verify_snapshot(dataset) != protocol["data_files"]:
        raise ValueError("Frozen dataset manifest changed")
    if any(digest(HERE / name) != value for name, value in protocol["code_sha256"].items()):
        raise ValueError("Frozen experimental code changed")
    if verify_candidates:
        for name, hash_value in protocol["candidate_sha256"].items():
            if digest(out / "candidates" / f"{name}.joblib") != hash_value:
                raise ValueError(f"Frozen candidate changed: {name}")
    return protocol


def fold_check(dataset, out, events, protocol):
    data = load_role(dataset, "train", events)
    ids = np.asarray(ROLES["train"])
    folds = list(GroupKFold(n_splits=3).split(ids, groups=ids))
    result = []
    oof = []
    duration_detail = []
    for no, (tr, va) in enumerate(folds, start=1):
        train, held = data.select(ids[tr]), data.select(ids[va])
        models = {name: fit_tabular(name, train) for name in TABULAR_MAIN}
        for family, key in protocol["best_neural"].items():
            double = load_artifact(out, key)
            epochs = int(np.median([m["best_epoch"] for m in double["members"]]))
            print("Training cycle fold", no, key, "hold", ",".join(ids[va]), "epochs", epochs, flush=True)
            model, _ = fit_network(family, double["members"][0]["config"], 17, train, fixed_epochs=epochs)
            models[key] = model
        for name, model in models.items():
            raw, powered = forecast(model, held)
            rows = replay(held.y, raw, powered)
            stats, overall, _, _ = summary(rows, events)
            result.append(dict(fold=no, train_cycles=",".join(ids[tr]), held_cycles=",".join(ids[va]),
                               candidate=name, **stats))
            duration_detail.append(overall.assign(fold=no, candidate=name))
            oof.append(rows.assign(fold=no, candidate=name))
    pd.DataFrame(result).to_csv(out / "train_cycle_fold_comparison.csv", index=False, encoding="utf-8-sig")
    pd.concat(duration_detail).to_csv(out / "train_cycle_fold_bands.csv", index=False, encoding="utf-8-sig")
    pd.concat(oof).to_parquet(out / "train_cycle_fold_predictions.parquet", index=False, compression="zstd")


def frozen_v5(dataset, test, path):
    v5 = pd.read_parquet(path).sort_values(["cycle_id", "timestamp"]).reset_index(drop=True)
    if (not test.y[KEYS].equals(v5[KEYS]) or
            not np.allclose(test.y.minutes_to_event, v5.minutes_to_event, equal_nan=True)):
        raise ValueError(f"Frozen V5 predictions do not align: {dataset}")
    rows = replay(test.y, v5.predicted_minutes_to_event.to_numpy())
    rows["notification_delta_minutes"] -= 8.
    rows["suggested_notification_at"] -= pd.Timedelta(minutes=8)
    rows["display_countdown_minutes"] = v5.predicted_countdown_minutes
    rows["at_zero"] = v5.predicted_countdown_minutes.eq(0.)
    rows["alarm_triggered"] = v5.alarm_triggered
    rows["alarm_active"] = v5.alarm_active
    return rows


def test(dataset, out, events, protocol, v5_predictions):
    test_set = load_role(dataset, "test", events)
    details, overall, cycle, alert, forecasts = [], [], [], [], []
    for name in [*protocol["models"], "v5_frozen_120min_bias8"]:
        if name == "v5_frozen_120min_bias8":
            rows = frozen_v5(dataset, test_set, v5_predictions)
        else:
            artifact = load_artifact(out, name)
            rows = replay(test_set.y, *forecast(artifact, test_set))
        stats, bands, cycle_bands, alarms = summary(rows, events)
        details.append(dict(candidate=name, selected=name == protocol["winner"], **stats))
        overall.append(bands.assign(candidate=name))
        cycle.append(cycle_bands.assign(candidate=name))
        alert.append(alarms.assign(candidate=name))
        forecasts.append(rows.assign(candidate=name))
        if name == "powered_to_calendar":
            powered_bands, powered_cycle = error_tables(rows, "remaining_observed_power_minutes",
                                                        "predicted_observed_power_minutes")
            powered_bands.to_csv(out / "test_powered_duration_bands.csv", index=False, encoding="utf-8-sig")
            powered_cycle.to_csv(out / "test_powered_duration_cycle_bands.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(details).to_csv(out / "test_comparison.csv", index=False, encoding="utf-8-sig")
    pd.concat(overall).to_csv(out / "test_bands.csv", index=False, encoding="utf-8-sig")
    pd.concat(cycle).to_csv(out / "test_cycle_bands.csv", index=False, encoding="utf-8-sig")
    pd.concat(alert).to_csv(out / "test_alarms.csv", index=False, encoding="utf-8-sig")
    pd.concat(forecasts).to_parquet(out / "test_candidates_predictions.parquet", index=False, compression="zstd")
    selected = joblib.load(out / "model.joblib")
    audits = []
    for role in ROLES:
        inputs = test_set if role == "test" else load_role(dataset, role, events, sequences="members" in selected["model"])
        rows = replay(inputs.y, *forecast(selected["model"], inputs))
        rows.to_parquet(out / f"{role}_predictions.parquet", index=False, compression="zstd")
        if role in ("test", "latest_observation"):
            rows.to_csv(out / f"{role}_predictions.csv", index=False, encoding="utf-8-sig")
        event_table(rows, events).to_csv(out / f"{role}_main_alarm.csv", index=False, encoding="utf-8-sig")
        audits.append(inputs.audit)
    pd.concat(audits, ignore_index=True).to_csv(out / "cycle_data_audit.csv", index=False, encoding="utf-8-sig")
    write_json(out / "replay_sources.json", dict(v5_prediction_file=str(v5_predictions.resolve()),
                                                 v5_prediction_sha256=digest(v5_predictions)))
    print(pd.DataFrame(details).loc[lambda x: x.selected].to_string(index=False), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True, type=Path)
    p.add_argument("--out", type=Path, default=HERE / "results")
    p.add_argument("--stage", required=True, choices=("tabular", "freeze", "folds", "test"))
    p.add_argument("--v5-predictions", type=Path, default=HERE.parent / "v5/results/test_predictions.parquet")
    args = p.parse_args()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    events = read_metadata(args.dataset)
    if args.stage == "tabular":
        if (args.out / "frozen.json").exists():
            raise FileExistsError("Frozen analysis")
        fit_tabular_development(args.dataset, args.out, events)
    elif args.stage == "freeze":
        select(args.dataset, args.out, events)
    else:
        protocol = read_freeze(args.out, args.dataset, verify_candidates=args.stage == "test")
        if args.stage == "folds":
            fold_check(args.dataset, args.out, events, protocol)
        else:
            if not (args.out / "train_cycle_fold_comparison.csv").exists():
                raise FileNotFoundError("Run the training-only cycle robustness stage first")
            test(args.dataset, args.out, events, protocol, args.v5_predictions)


if __name__ == "__main__":
    main()
