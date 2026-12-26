"""原 v6 紧凑 GRU 的训练入口：调用保留的原训练函数，输出到新的实验目录。

只复现旧 7/2/2 数据与配置。--check-data 只检查数据，不训练。
具体优化器、损失、抽样与早停在 src/v6/models.py 的 fit_network。
"""
import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="original frozen 7/2/2 data")
    parser.add_argument("--out", type=Path, help="新的输出目录，必须尚不存在，不能写入保留模型或JJ")
    parser.add_argument("--threads", type=int, default=4, help="CPU线程数，默认4；沿用原CPU训练实现")
    parser.add_argument("--check-data", action="store_true", help="只核验数据与监督数量，不训练、不写权重")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads必须为正整数")
    if not args.check_data and args.out is None:
        parser.error("训练必须指定--out新目录；只看数据可用--check-data")


    sys.path.insert(0, str(HERE / "src/v6"))
    import joblib
    import numpy as np
    import pandas as pd
    import torch

    from data import digest, load_role, read_metadata, verify_snapshot
    from evaluation import replay, summary
    from models import CONFIGS, SEEDS, fit_network, predict_network, subset_supervision

    metadata = json.loads((HERE / "retained.json").read_text("utf-8"))

    dataset = args.dataset.resolve()
    output = args.out.resolve() if args.out is not None else None
    if not args.check_data:
        if output.exists():
            raise FileExistsError(f"输出目录已存在：{output}")
        if output.is_relative_to(HERE) or output.is_relative_to(dataset):
            raise ValueError("请在新的实验目录输出，不能写入保留模型或JJ数据目录")

    # 1. 读取并核验旧冻结数据；保持原事件T和7/2/2，不用测试集选模型。
    events = read_metadata(dataset)
    verify_snapshot(dataset)
    if digest(dataset / "split.json") != metadata["dataset_split_sha256"]:
        raise ValueError("数据分组不是原v6冻结版本；新数据训练应另建实验，不在这里静默替换")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    print("读取训练与验证数据……", flush=True)
    train = load_role(dataset, "train", events)
    validation = load_role(dataset, "validation", events)
    indices, _, _, _ = subset_supervision(train, stride=3)
    counts = dict(train_cycles=sorted(train.y.cycle_id.unique()),
                  validation_cycles=sorted(validation.y.cycle_id.unique()),
                  train_exact=int(train.y.status.eq(1).sum()),
                  train_lower_bound=int(train.y.status.eq(2).sum()),
                  fitted_rows_per_seed=len(indices),
                  validation_exact=int(validation.y.status.eq(1).sum()))
    print(json.dumps(counts, ensure_ascii=False, indent=2), flush=True)
    if args.check_data:
        print("数据检查通过；没有训练或写入权重。", flush=True)
        return

    output.mkdir(parents=True, exist_ok=False)
    config = dict(CONFIGS["compact"])
    protocol = dict(purpose="reproduce historical v6 compact GRU, not a new full-pool experiment",
                    target=metadata["target"], lead_minutes=20, split="7/2/2",
                    dataset=str(dataset), dataset_split_sha256=digest(dataset / "split.json"),
                    family="gru", config=config, seeds=list(SEEDS), device="cpu", counts=counts,
                    original_training_source_sha256=digest(HERE / "src/v6/models.py"))
    (output / "training_protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2), "utf-8")

    # 2. 调用原fit_network：三个种子各训练一次，只使用train与validation。
    members, predictions, checkpoints = [], [], []
    for seed in SEEDS:
        print(f"开始训练 gru_compact，seed={seed}", flush=True)
        model, curve = fit_network("gru", config, seed, train, validation)
        model["dataset_split_sha256"] = protocol["dataset_split_sha256"]
        joblib.dump(model, output / f"gru_compact_{seed}.joblib", compress=3)
        pd.DataFrame(curve).to_csv(output / f"seed_{seed}_curve.csv", index=False, encoding="utf-8-sig")
        members.append(model)
        predictions.append(predict_network(model, validation))
        checkpoints.append({k: model[k] for k in ("seed", "best_epoch", "parameter_count", "fitted_rows")})
        print(f"完成 seed={seed}，best_epoch={model['best_epoch']}，参数={model['parameter_count']}", flush=True)

    # 3. 与原模型一样，将三份分钟预测取中位数；新结果不覆盖原权重或原成绩。
    ensemble = dict(members=members, dataset_split_sha256=protocol["dataset_split_sha256"])
    joblib.dump(ensemble, output / "model.joblib", compress=3)
    rows = replay(validation.y, np.median(np.stack(predictions), axis=0))
    metrics, bands, cycle_bands, alarms = summary(rows, events)
    rows.to_parquet(output / "validation_predictions.parquet", index=False, compression="zstd")
    for name, table in (("validation_bands", bands), ("validation_cycle_bands", cycle_bands),
                        ("validation_alarms", alarms), ("checkpoints", pd.DataFrame(checkpoints))):
        table.to_csv(output / f"{name}.csv", index=False, encoding="utf-8-sig")
    (output / "validation_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2), "utf-8")
    print(f"训练完成，融合权重：{output / 'model.joblib'}；未读取测试集作评分。", flush=True)


if __name__ == "__main__":
    main()
