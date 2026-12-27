# V6 compact GRU

[查看 V7、V7.2、V7.3 对比及回放方法（含 V7.1）](V7对比.md)

历史电压基线，三种子预测取中位数。保留原始 gru_compact.joblib 和权重校验值。目标是到复核连续低压首件开工的剩余自然分钟，提前 20 分钟通知。旧训练划分为 7/2/2。它没有训练本仓库的双目标工作寿命，不能作为送粉模型使用，也不能将本次回放视为新的盲测。

## 回放

使用可信来源的权重。joblib 反序列化可能执行代码。安装 requirements.txt 中依赖，在仓库根目录执行以下命令。输出文件需要尚不存在。

```sh
python -B model/predict.py --inputs dataset/L014 --out replay.csv
```

可附加 --as-of "2026-11-20 12:00:00" 限制到指定时间。推理只读取 X、因果可见的产品历史与秒级状态，不读取 y。预测列 predicted_minutes_to_event 为自然分钟。原始 X.parquet、products.parquet、seconds.parquet 接口仍可使用。为了适配仓库副本，入口改为显式路径，增加对 X_10s.parquet 与 state_1s.parquet 的读取。原始测试集 4,585 行回放与保留版完全一致。

train.py 用于核验或复现历史训练，需要另行提供旧 7/2/2 冻结目录，保留原分组与哈希保护。本仓库 dataset 使用新标签与分组，不能传给历史训练入口。
