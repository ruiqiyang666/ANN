"""Overview, replay, evaluation, import and download endpoints."""

import torch  # noqa: F401 -- initialize native libraries before NumPy/PyArrow
import io
import json
import os
import numpy as np
import pandas as pd
from fastapi import HTTPException, Request
from fastapi.responses import FileResponse, Response
from domain.contract import FIELDS, NUMERIC, STATES, FAULT_NAMES
from inference.model_interface import environment_meta


def records(frame):
    return json.loads(frame.to_json(orient="records", date_format="iso"))


def register_data_routes(app, runtime):

    out, neural, predict, read, manifest, _model, gun_frame, gun_history, evaluations, readiness = (
        runtime.out,
        runtime.neural,
        runtime.predict,
        runtime.read,
        runtime.manifest,
        runtime.model,
        runtime.gun_frame,
        runtime.gun_history,
        runtime.evaluations,
        runtime.readiness,
    )

    @app.get("/api/health")
    def health():
        auth_enabled = os.environ.get("PHASE2_AUTH_ENABLED") == "1"
        data = app.state.real_data.status() if hasattr(app.state, "real_data") else {"ready": False, "state": "idle"}
        if getattr(app.state, "local_mock", None) is not None:
            mock = app.state.local_mock
            meta = mock.identity()
            return dict(
                status="ok",
                local_only=True,
                mode="local_mock",
                company_connected=False,
                auth_enabled=auth_enabled,
                contract_version="dual_working_min_v1",
                training=False,
                simulation_ready=True,
                ready=True,
                model_ready=mock.model_ready,
                data_index=data,
                collector_connected=False,
                inference_status="ok" if mock.model_ready else "model_unavailable",
                missing_artifacts=[],
                progress=None,
                neural_training=None,
                **meta,
                subsystems=dict(
                    collector={"mode": "mock", "connected": False, "healthy": True},
                    data_index={"ready": bool(data.get("ready")), "state": data.get("state"), "storage": data.get("storage")},
                    model=meta["model"],
                    auth={"enabled": auth_enabled},
                ),
            )
        if getattr(app.state, 'field_observer', None) is not None:
            current = app.state.field_observer.snapshot()
            loaded = app.state.real28 is not None
            booth2 = getattr(app.state.field_observer, "booth2", None)
            booth2_enabled = bool(getattr(booth2, "enabled", False))
            model_loaded = loaded or booth2_enabled
            adapter = getattr(booth2, "adapter", None)
            adapter_name = getattr(adapter, "model_name", None) or ("booth2_live" if booth2_enabled else "real28")
            adapter_diag = booth2.adapter_runner.diagnostics() if getattr(booth2, "adapter_runner", None) is not None else None
            meta = environment_meta("company", model_ready=model_loaded, model_name=adapter_name)
            return dict(
                status='ok', local_only=True, mode='company_live', company_connected=True,
                auth_enabled=auth_enabled, contract_version="dual_working_min_v1",
                training=False, simulation_ready=False,
                ready=bool(model_loaded and data['ready'] and current.get('observer', {}).get('healthy')
                           and current.get('inference', {}).get('status') not in ('error', 'stalled')),
                model_ready=model_loaded, data_index=data, observer=current.get('observer'),
                collector_connected=current['connected'],
                inference_status=current.get('inference', {}).get('status'),
                missing_artifacts=[], progress=None, neural_training=None,
                **meta,
                subsystems=dict(
                    collector={"mode": "company_live", "connected": bool(current['connected']), "healthy": bool(current.get('observer', {}).get('healthy'))},
                    data_index={"ready": bool(data.get("ready")), "state": data.get("state"), "storage": data.get("storage")},
                    model={**meta["model"], **({"runner": adapter_diag} if adapter_diag else {})},
                    auth={"enabled": auth_enabled},
                ),
            )
        ready_info = readiness()
        meta = environment_meta("local_replay", model_ready=bool(ready_info.get("ready")), model_name="local_replay")
        return {
            "status": "ok",
            "local_only": True,
            "mode": getattr(app.state, "runtime_mode", "local_replay"),
            "company_connected": False,
            "auth_enabled": auth_enabled,
            "contract_version": "dual_working_min_v1",
            "progress": read("进度.json"),
            "training": False,
            "simulation_ready": True,
            **ready_info,
            **meta,
            "data_index": data,
            "neural_training": read("neural/progress.json"),
            "subsystems": {
                "collector": {"mode": "replay", "connected": False, "healthy": True},
                "data_index": {"ready": bool(data.get("ready")), "state": data.get("state")},
                "model": meta["model"],
                "auth": {"enabled": auth_enabled},
            },
        }

    @app.get("/api/overview")
    def overview():
        return {
            "manifest": manifest(),
            "report": read("评估报告.json"),
            "validation": read("验证结果.json"),
            "fields": FIELDS,
            "states": STATES,
            "fault_names": FAULT_NAMES,
            "progress": read("进度.json"),
            "neural": neural.summary(),
            "lifetime": read("neural/lifetime_summary.json"),
            "tank": read("neural/tank_summary.json"),
        }

    @app.get("/api/series")
    def series(gun: int = 1, start: int = 0, seconds: int = 3600, points: int = 1000):
        if start < 0 or not 1 <= seconds <= 200000 or not 20 <= points <= 5000:
            raise HTTPException(422, "查询窗口超出范围")
        frame = gun_frame(gun)
        sub = frame.iloc[start : start + seconds]
        if len(sub) == 0:
            raise HTTPException(422, "起点超出当前周期")
        stride = max(1, int(np.ceil(len(sub) / points)))
        selected = np.unique(np.r_[np.arange(0, len(sub), stride), len(sub) - 1])
        cols = [
            "seq",
            "timestamp",
            "operation_state",
            "machine_message",
            "workpiece_id",
            "y_rul_hours",
            "y_gun_health",
            "y_tank_health",
            "y_anomaly",
        ] + NUMERIC
        return {
            "rows": records(sub.iloc[selected][cols]),
            "source_rows": len(sub),
            "display_stride_seconds": stride,
            "total_rows": len(frame),
        }

    @app.get("/api/snapshot")
    def snapshot(
        gun: int = 1, index: int = 100, model_id: str = "active", with_trace: bool = False
    ):
        frame = gun_frame(gun)
        if index < 0 or index >= len(frame):
            raise HTTPException(422, "回放位置超出范围")
        window = frame.iloc[max(0, index - 700) : index + 1]
        window = window.copy(deep=False)
        window.attrs["lifetime_history"] = gun_history(gun)[index]
        prediction = predict(window, model_id, with_trace)
        current = frame.iloc[index]
        truecols = [
            "y_rul_hours",
            "y_rul_pieces",
            "y_gun_health",
            "y_tank_health",
            "y_anomaly",
            "y_pressure_60s",
            "y_rul_valid",
            "is_censored",
            "completed_pieces",
            "workpiece_id",
            "tank_service",
        ]
        prediction["truth"] = records(frame.iloc[[index]][truecols])[0]
        prediction["inputs"] = records(frame.iloc[[index]][[x["key"] for x in FIELDS]])[0]
        prediction["index"] = index
        prediction["total_rows"] = len(frame)
        prediction["timestamp"] = current.timestamp.isoformat()
        prediction["trace"] = records(
            window.iloc[-120:][
                [
                    "seq",
                    "gun_voltage",
                    "powder_tank_pressure",
                    "powder_feed_rate",
                    "operation_state",
                ]
            ]
        )
        return prediction

    @app.get("/api/evaluation")
    def evaluation(gun: int = 9):
        frame = evaluations()
        selected_rows = frame[frame.gun_id == gun]
        if len(selected_rows) > 1500:
            selected_rows = selected_rows.iloc[:: int(np.ceil(len(selected_rows) / 1500))]
        return {"rows": records(selected_rows), "report": read("评估报告.json")}

    @app.get("/api/download/{kind}")
    def download(kind: str, gun: int = 1, start: int = 0, seconds: int = 3600):
        files = {
            "data": "模拟数据.parquet",
            "report": "运行报告.md",
            "evaluation": "评估预测.parquet",
            "validation": "验证结果.json",
        }
        if kind in files:
            return FileResponse(out / files[kind], filename=files[kind])
        if kind == "sample":
            if start < 0 or not 1 <= seconds <= 100000:
                raise HTTPException(422, "最多导出100000行")
            frame = gun_frame(gun).iloc[start : start + seconds]
            return Response(
                frame.to_csv(index=False).encode("utf-8-sig"),
                media_type="text/csv",
                headers={"Content-Disposition": 'attachment; filename="phase2-sample.csv"'},
            )
        raise HTTPException(404)

    @app.post("/api/import")
    async def import_preview(request: Request):
        raw = await request.body()
        if len(raw) > 20_000_000:
            raise HTTPException(413, "文件上限20MB")
        try:
            frame = pd.read_csv(io.StringIO(raw.decode("utf-8-sig")))
            aliases = {x["excel_header"]: x["key"] for x in FIELDS}
            frame = frame.rename(columns=aliases)
            required = [x["key"] for x in FIELDS] + ["timestamp", "gun_id", "seq"]
            missing = [x for x in required if x not in frame]
            if missing:
                return {
                    "valid": False,
                    "missing_columns": missing,
                    "message": "使用导出的CSV结构，必须包含21项、timestamp、gun_id、seq。",
                }
            if len(frame) > 100000:
                raise ValueError("最多100000行")
            frame["timestamp"] = pd.to_datetime(frame.timestamp, utc=True)
            numeric_values = frame[NUMERIC].apply(pd.to_numeric, errors="coerce")
            frame[NUMERIC] = numeric_values
            validrows = (
                np.isfinite(numeric_values.to_numpy()).all(1)
                & (numeric_values.to_numpy() >= 0).all(1)
                & frame.operation_state.isin(STATES).to_numpy()
            )
            timeok = frame.timestamp.diff().iloc[1:].dt.total_seconds().eq(1).all()
            orderok = np.all(np.diff(frame.seq) == 1)
            ok = bool(validrows.all() and timeok and orderok)
            return {
                "valid": ok,
                "rows": len(frame),
                "invalid_rows": int((~validrows).sum()),
                "time_order_ok": bool(timeok and orderok),
                "preview": records(frame.head(8)[required]),
                "stats": records(
                    numeric_values.describe().T.reset_index().rename(columns={"index": "key"})
                ),
                "correlation": json.loads(numeric_values.corr().to_json(orient="values")),
                "prediction": predict(frame.iloc[-701:]) if ok and len(frame) else None,
                "message": "仅在内存中核对和试推理，不覆盖主数据集。",
            }
        except (ValueError, TypeError, KeyError) as e:
            raise HTTPException(422, str(e))

    return overview, snapshot
