"""Adapters for the original ANN-Zhang unified portal. All data stays local."""

import sys

sys.dont_write_bytecode = True
import numpy as np
import pandas as pd
from functools import lru_cache
from fastapi import HTTPException
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from domain.contract import ROOT, FIELDS, NUMERIC, STATES, REG_TARGETS
from domain.features import feature_rows
from domain.portal_assets import PortalAssets


def records(f):
    return __import__("json").loads(f.to_json(orient="records", date_format="iso"))


def register_portal(app, out, gun_frame, model, manifest, read, snapshot):
    assets = PortalAssets(ROOT, watch_mtime=True)
    paths = {
        "/portal/": "portal.html",
        "/workbench/": "training.html",
        "/workbench/realtime-ann": "realtime.html",
        "/data/": "real-data.html",
        "/chat/": "chat.html",
    }

    def make_page(filename):
        def serve():
            doc = (ROOT / "static" / filename).read_text(encoding="utf-8")
            return HTMLResponse(assets.stamp_urls(doc), headers={"Cache-Control": "no-store"})

        return serve

    for url, file in paths.items():
        app.add_api_route(url, make_page(file), methods=["GET"], include_in_schema=False)

    def legacy_page(target):
        def redirect():
            return RedirectResponse(target, status_code=307)

        return redirect

    for url, target in {
        "/workbench/dashboard": "/data/?view=trends",
        "/analysis/dashboard": "/workbench/realtime-ann",
    }.items():
        app.add_api_route(url, legacy_page(target), methods=["GET"], include_in_schema=False)

    @app.get("/api/portal-health/{module}")
    def portal_health(module: str):
        ready = (out / "模拟数据.parquet").exists() and (out / "模型.joblib").exists()
        if not ready:
            raise HTTPException(503, "本地数据/模型未就绪")
        return {"status": "ok", "module": module, "scope": "local"}

    @app.get("/workbench/api/training/realtime-ann/models")
    def legacy_models():
        m = model()
        r = read("评估报告.json")
        return {
            "default": m["version"],
            "models": [
                {
                    "name": m["version"],
                    "display_name": "Phase2 · 21参数多输出基线",
                    "model_type": "ExtraTrees",
                    "family": "phase2",
                    "mae": r["metrics"]["y_rul_hours"]["mae"],
                }
            ],
        }

    @app.get("/workbench/api/training/realtime-ann/readiness")
    def readiness(gun: int = 9, index: int = 1000):
        s = snapshot(gun=gun, index=index, model_id="baseline")
        o = s["outputs"] or {}
        g = next(x for x in manifest()["guns"] if x["gun_id"] == gun)
        hist = evaluation_frame((out / "评估预测.parquet").stat().st_mtime_ns)
        hist = hist[
            (hist.gun_id == gun) & hist.y_rul_valid & (hist.seq <= g["start_seq"] + index)
        ].tail(40)
        return {
            "ready": bool(o),
            "model": model()["version"],
            "predicted_rul_hours": o.get("rul_hours"),
            "true_rul_hours": s["truth"]["y_rul_hours"] if s["truth"]["y_rul_valid"] else None,
            "latency_ms": o.get("latency_ms"),
            "warning_level": o.get("warning_level"),
            "gun": gun,
            "index": index,
            "history": hist.pred_rul_hours.tolist(),
            "history_step_seconds": 60,
            "timestamp": s["timestamp"],
        }

    @app.get("/api/detail")
    def detail(gun: int = 9, index: int = 1000, tree: int = 0, model_id: str = "active"):
        if tree < 0 or tree >= 48:
            raise HTTPException(422, "树编号范围0—47")
        s = snapshot(gun=gun, index=index, model_id=model_id, with_trace=True)
        f = gun_frame(gun)
        window = f.iloc[max(0, index - 700) : index + 1]
        s["window"] = records(window.iloc[-60:][["seq", "timestamp"] + [x["key"] for x in FIELDS]])
        if len(window) < 60 or s["outputs"] is None:
            return s
        b = model()
        X = feature_rows(window, [len(window) - 1])
        state = STATES.index(f.operation_state.iloc[index])
        s["features"] = [
            {
                "key": key,
                "current": float(X[0, j]),
                "mean": float(X[0, 19 + j]),
                "std": float(X[0, 38 + j]),
                "slope": float(X[0, 57 + j]),
                "baseline": float(b["normal_mean"][state, j]),
                "baseline_std": float(b["normal_std"][state, j]),
                "z": float((X[0, j] - b["normal_mean"][state, j]) / b["normal_std"][state, j]),
            }
            for j, key in enumerate(NUMERIC)
        ]
        if s.get("neural"):
            s["structure"] = {
                "kind": s["outputs"]["model_name"],
                "feature_count": 88,
                "truth_in_features": False,
                "note": s["neural"]["note"],
            }
            return s
        names = (
            [
                f["name"] + suffix
                for suffix in [" 当前", " 60秒均值", " 60秒标准差", " 每秒斜率"]
                for f in FIELDS[:19]
            ]
            + ["状态 " + x for x in STATES]
            + ["状态持续秒数", "中性消息标记"]
        )
        overview = []
        labels = {
            "reg": "寿命 / 件数 / 双健康 / 压力",
            "clf": "当前异常分类",
            "forecast": "未来5分钟异常",
            "eta": "异常发生时间",
        }
        for key in ["reg", "clf", "forecast", "eta"]:
            est = b[key].estimators_[tree % len(b[key].estimators_)]
            t = est.tree_
            path = est.decision_path(X).indices
            nodes = []
            for node in path:
                feature = int(t.feature[node])
                leaf = feature < 0
                nodes.append(
                    {
                        "node": int(node),
                        "leaf": leaf,
                        "feature_index": feature,
                        "feature": names[feature] if not leaf else "叶节点",
                        "value": None if leaf else float(X[0, feature]),
                        "threshold": None if leaf else float(t.threshold[node]),
                        "branch": None
                        if leaf
                        else "<="
                        if X[0, feature] <= t.threshold[node]
                        else ">",
                        "samples": int(t.n_node_samples[node]),
                        "leaf_value": t.value[node].ravel().tolist() if leaf else None,
                    }
                )
            overview.append(
                {
                    "key": key,
                    "name": labels[key],
                    "trees": len(b[key].estimators_),
                    "selected_tree": tree % len(b[key].estimators_),
                    "max_depth": int(t.max_depth),
                    "nodes_total": int(t.node_count),
                    "path": nodes,
                }
            )
        s["structure"] = {
            "kind": "ExtraTrees",
            "feature_count": X.shape[1],
            "learners": overview,
            "truth_in_features": False,
            "note": "实际已训练树的决策路径；当前基线不是神经网络，因此不显示虚构神经元激活。",
        }
        return s

    @lru_cache(maxsize=1)
    def evaluation_frame(stamp):
        return pd.read_parquet(out / "评估预测.parquet")

    @app.get("/api/model-report")
    def model_report(target: str = "rul_hours", gun: int = 0, model_id: str = "baseline"):
        targets = [x[2:] for x in REG_TARGETS]
        if target not in targets:
            raise HTTPException(422, "未知输出")
        if model_id not in ["baseline", "patch", "lifetime"]:
            raise HTTPException(422, "未知报告模型")
        if model_id == "baseline":
            allf = evaluation_frame((out / "评估预测.parquet").stat().st_mtime_ns)
        else:
            allf = pd.read_parquet(out / "neural/evaluation.parquet")
            if model_id == "lifetime" and target == "tank_health":
                tf = pd.read_parquet(out / "neural/tank_evaluation.parquet")
                allf = allf.drop(columns=["pred_tank_health"]).merge(
                    tf, on=["gun_id", "seq"], validate="one_to_one"
                )
            if model_id == "lifetime" and target in ["rul_hours", "rul_pieces", "gun_health"]:
                lf = pd.read_parquet(out / "neural/lifetime_evaluation.parquet")
                allf = allf.drop(columns=["pred_" + target]).merge(
                    lf[["gun_id", "seq", "pred_" + target]],
                    on=["gun_id", "seq"],
                    how="inner",
                    validate="one_to_one",
                )
        f = allf[allf.gun_id == gun] if gun else allf
        cols = ["y_" + target, "pred_" + target]
        if target in ["rul_hours", "rul_pieces"]:
            f = f[f.y_rul_valid.astype(bool)]
        f = f.dropna(subset=cols)
        if len(f) == 0:
            raise HTTPException(422, "该周期没有测试集预测")
        y, p = f[cols[0]].to_numpy(), f[cols[1]].to_numpy()
        error = p - y
        histogram, edges = np.histogram(error, bins=32)
        bins = []
        for low, high in [(0, 4), (4, 12), (12, 24), (24, 99)]:
            mask = f.y_rul_hours.ge(low) & f.y_rul_hours.lt(high)
            bins.append(
                {
                    "label": f"{low}—{high if high < 99 else '末端'} h",
                    "rows": int(mask.sum()),
                    "mae": float(np.abs(error[mask]).mean()) if mask.any() else None,
                }
            )
        step = max(1, int(np.ceil(len(f) / 1200)))
        imp = model()["reg"].feature_importances_
        group = imp[:76].reshape(4, 19).sum(0)
        near = f.y_rul_hours.le(4)
        return {
            "target": target,
            "rows": len(f),
            "mae": float(np.abs(error).mean()),
            "rmse": float(np.sqrt((error**2).mean())),
            "near_mae": float(np.abs(error[near]).mean()) if near.any() else None,
            "samples": records(f.iloc[::step]),
            "segments": bins,
            "residual": {
                "x": ((edges[:-1] + edges[1:]) / 2).tolist(),
                "counts": histogram.tolist(),
            },
            "importance": (
                [{"key": NUMERIC[j], "value": float(group[j])} for j in np.argsort(-group)]
                if model_id == "baseline"
                else []
            ),
            "report": read("评估报告.json"),
        }

    @app.get("/api/gun-analysis")
    def gun_analysis(
        gun: int = 9, parameter: str = "gun_voltage", scope: str = "all", bucket: int = 3600
    ):
        if parameter not in NUMERIC:
            raise HTTPException(422, "未知数值参数")
        if scope not in ["all", "running_normal"] or bucket not in [60, 600, 3600, 86400]:
            raise HTTPException(422, "未知范围或聚合粒度")
        f = gun_frame(gun)
        scoped = f if scope == "all" else f[(f.operation_state == "spraying") & (f.y_anomaly == 0)]
        a = scoped[NUMERIC]
        counts, edges = np.histogram(scoped[parameter].to_numpy(), bins=40)
        g = next(x for x in manifest()["guns"] if x["gun_id"] == gun)
        sec = np.flatnonzero(f.tank_service.to_numpy())
        terminal = g["terminal_seq"]
        bins = (
            f.groupby(np.arange(len(f)) // bucket)[parameter]
            .agg(["size", "mean", "std", "min", "max"])
            .reset_index()
            .rename(columns={"index": "bucket"})
        )
        bins["start_seconds"] = bins.bucket * bucket
        return {
            "gun": g,
            "scope": scope,
            "scoped_rows": len(scoped),
            "bucket_seconds": bucket,
            "windows": records(bins),
            "states": {str(k): int(v) for k, v in f.operation_state.value_counts().items()},
            "anomalies": {str(k): int(v) for k, v in f.y_anomaly.value_counts().items()},
            "missing": {k: int(f[k].isna().sum()) for k in [x["key"] for x in FIELDS]},
            "stats": [
                {
                    "key": k,
                    "min": float(a[k].min()),
                    "max": float(a[k].max()),
                    "mean": float(a[k].mean()),
                    "median": float(a[k].median()),
                    "std": float(a[k].std()),
                    "valid": int(a[k].count()),
                }
                for k in NUMERIC
            ],
            "distribution": {
                "key": parameter,
                "x": ((edges[:-1] + edges[1:]) / 2).tolist(),
                "counts": counts.tolist(),
            },
            "correlation": a.corr().to_numpy().tolist(),
            "tank_services": sec.tolist(),
            "actual_terminal_index": terminal - g["start_seq"] if terminal is not None else None,
        }
