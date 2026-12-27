"""Per-application artifact access, inference selection and cached state."""

import torch
import json
import threading
from pathlib import Path
from functools import lru_cache
from dataclasses import dataclass
from typing import Any, Callable
import pandas as pd
import pyarrow.parquet as pq
from fastapi import HTTPException
from inference.baseline import load_model, predict_window


@dataclass(frozen=True)
class DashboardRuntime:
    """Shared dependencies for route groups; mutable stream state stays in state."""

    out: Path
    neural: Any
    predict: Callable[..., Any]
    state: dict[str, Any]
    read: Callable[..., Any]
    manifest: Callable[..., Any]
    model: Callable[..., Any]
    gun_frame: Callable[..., Any]
    gun_history: Callable[..., Any]
    evaluations: Callable[..., Any]
    readiness: Callable[..., Any]


def create_runtime(output) -> DashboardRuntime:

    out = Path(output).resolve()
    from inference.neural import NeuralPredictor
    from inference.history import history_features

    neural = NeuralPredictor(out)
    torch.set_num_threads(4)

    def predict(frame, model_id="active", trace=False):
        if model_id not in ["active", "baseline"]:
            raise HTTPException(422, "未知模型")
        if model_id == "active" and neural.ready():
            return neural.predict(frame, model(), trace=trace)
        return predict_window(model(), frame)

    state = {
        "model": None,
        "job": None,
        "lock": threading.Lock(),
        "live": None,
        "history": None,
        "history_complete": False,
    }

    def read(name):
        p = out / name
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None

    def manifest():
        m = read("数据清单.json")
        if m is None:
            raise HTTPException(503, "数据尚未生成")
        return m

    def model():
        if state["model"] is None:
            if not (out / "模型.joblib").exists():
                raise HTTPException(503, "模型尚未就绪")
            state["model"] = load_model(out)
        return state["model"]

    @lru_cache(maxsize=2)
    def gun_frame(gun):
        g = next((g for g in manifest()["guns"] if g["gun_id"] == gun), None)
        if not g:
            raise HTTPException(404, "喷枪周期不存在")
        return pq.ParquetFile(out / "模拟数据.parquet").read_row_group(g["row_group"]).to_pandas()

    @lru_cache(maxsize=2)
    def gun_history(gun):
        return history_features(gun_frame(gun))

    @lru_cache(maxsize=1)
    def evaluations():
        return pd.read_parquet(out / "评估预测.parquet")

    def readiness():
        required = ["模拟数据.parquet", "数据清单.json", "模型.joblib", "评估报告.json"]
        missing = [name for name in required if not (out / name).is_file()]
        return {"ready": not missing, "missing_artifacts": missing}

    return DashboardRuntime(
        out=out,
        neural=neural,
        predict=predict,
        state=state,
        read=read,
        manifest=manifest,
        model=model,
        gun_frame=gun_frame,
        gun_history=gun_history,
        evaluations=evaluations,
        readiness=readiness,
    )
