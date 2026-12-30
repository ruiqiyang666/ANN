"""Local historical instrument browsing, independent of trained model artifacts."""

import io
import os
from typing import Literal

import pandas as pd
from fastapi import HTTPException, Query
from fastapi.responses import Response

from domain.real_contract import REAL_KEYS
from domain.real_data import RealDataStore, iso
from domain.real_monitor import RealMonitor


def register_real_routes(app, output, source=None):
    store = RealDataStore(source, output / "real_data")
    if getattr(app.state, "history", None) is not None:
        from domain.site_data import SiteDataStore
        store = SiteDataStore(store, app.state.history[0], output / "site_analytical", os.environ.get("PHASE2_DISPLAY_TZ", "Asia/Shanghai"))
        app.router.add_event_handler("shutdown", store.close)
    app.state.real_data = store
    monitor = RealMonitor(store)
    app.state.real_monitor = monitor

    @app.get("/api/real/sources")
    def sources():
        return monitor.sources()

    @app.get("/api/real/monitor")
    def monitor_snapshot(source: str = None, time: str = None):
        return monitor.snapshot(source, time)

    @app.on_event("startup")
    def start_index():
        store.start()

    def ready():
        if not store.status()["ready"]:
            raise HTTPException(503, store.status()["message"])

    def window(start, end):
        ready()
        try:
            a = pd.Timestamp(start or store.manifest["start"])
            b = pd.Timestamp(end or store.manifest["end"])
            if pd.isna(a) or pd.isna(b) or a.tzinfo is not None or b.tzinfo is not None or a > b:
                raise ValueError
            return iso(a), iso(b)
        except (ValueError, TypeError, OverflowError):
            raise HTTPException(422, "请输入有效的仪器本地时间范围，起点不得晚于终点")

    def keys(fields, maximum=6):
        selected = list(dict.fromkeys(fields.split(",")))
        if not 1 <= len(selected) <= maximum or any(k not in REAL_KEYS for k in selected):
            raise HTTPException(422, f"请选择 1–{maximum} 个仪器参数")
        return tuple(selected)

    @app.get("/api/real/status")
    def status():
        return store.status()

    @app.get("/api/real/overview")
    def overview():
        ready()
        return store.overview()

    @app.get("/api/real/series")
    def series(
        fields: str = "Voltage,Current",
        start: str = None,
        end: str = None,
        scope: Literal["all", "energized", "feeder1", "feeder2"] = "all",
        points: int = Query(2400, ge=100, le=6000),
    ):
        a, b = window(start, end)
        return store.series(a, b, keys(fields), scope, points)

    @app.get("/api/real/analysis")
    def analysis(
        fields: str = "Voltage,Current",
        start: str = None,
        end: str = None,
        scope: Literal["all", "energized", "feeder1", "feeder2"] = "all",
    ):
        a, b = window(start, end)
        return store.analysis(a, b, keys(fields), scope)

    @app.get("/api/real/anomalies")
    def anomalies(
        start: str = None,
        end: str = None,
        scope: Literal["all", "energized", "feeder1", "feeder2"] = "all",
    ):
        a, b = window(start, end)
        return store.anomaly_summary(a, b, scope)

    @app.get("/api/real/highlights")
    def highlights(limit: int = Query(3, ge=1, le=10)):
        ready()
        return dict(rows=store.highlights(limit))

    @app.get("/api/real/events")
    def events(
        start: str = None,
        end: str = None,
        kind: Literal["all", "gap", "quality", "threshold"] = "all",
        field: str = "all",
        offset: int = Query(0, ge=0),
        limit: int = Query(50, ge=1, le=200),
    ):
        a, b = window(start, end)
        if field not in ["all", "timestamp", "multiple"] + REAL_KEYS:
            raise HTTPException(422, "未知参数")
        return store.event_page(a, b, kind, field, offset, limit)

    @app.get("/api/real/data-quality")
    def data_quality(
        start: str = None,
        end: str = None,
        category: Literal["all", "invalid", "zero", "gap"] = "all",
        offset: int = Query(0, ge=0),
        limit: int = Query(20, ge=1, le=100),
    ):
        a, b = window(start, end)
        return store.data_quality(a, b, category, offset, limit)

    @app.get("/api/real/annotation-rules")
    def annotation_rules():
        ready()
        return dict(source="标注.xlsx", rules=store.annotations,
                    scope_note="带电暂用 Current > 100 A；活动送料暂用带电且对应 Feedrate > 1 g/min。")

    @app.get("/api/real/annotated-events")
    def annotated_events(
        start: str = None, end: str = None, field: str = "all",
        direction: Literal["all", "low", "high"] = "all",
        offset: int = Query(0, ge=0), limit: int = Query(20, ge=1, le=100),
    ):
        a, b = window(start, end)
        if field != "all" and field not in [rule["field"] for rule in store.annotations]:
            raise HTTPException(422, "该参数没有可读取的数值标注规则")
        return store.annotated_event_page(a, b, field, direction, offset, limit)

    @app.get("/api/real/files")
    def files(
        start: str = None,
        end: str = None,
        offset: int = Query(0, ge=0),
        limit: int = Query(50, ge=1, le=200),
        empty_only: bool = False,
    ):
        a, b = window(start, end)
        rows = [
            f
            for f in store.manifest["files"]
            if (f["empty"] if empty_only else f["empty"] or (f["end"] >= a and f["start"] <= b))
        ]
        return dict(
            total=len(rows),
            rows=[
                {k: v for k, v in f.items() if k not in ("stats", "rules")}
                for f in rows[offset : offset + limit]
            ],
        )

    @app.get("/api/real/sample")
    def sample(time: str, file: str = None):
        a, b = window(time, time)
        ids = None
        if file is not None:
            ids = [entry["id"] for entry in store.manifest["files"] if entry["name"] == file]
            if not ids:
                raise HTTPException(422, "未知来源文件")
        f = store.frame(a, b, REAL_KEYS, file_ids=ids)
        if f.empty:
            raise HTTPException(404, "该时间点没有原始记录")
        if len(f) != 1:
            raise HTTPException(409, "该时间点有多个来源，请点击对应来源的曲线采样点")
        info = f.iloc[0]
        if str(info.source_file).startswith("kepware/"):
            return dict(row=__import__("json").loads(f.head(1).to_json(orient="records",date_format="iso"))[0],
                        raw=None, derived=True, note="现场通知的因果保持值；原始通知见 /api/site/events")
        path = store.source / info.source_file
        # Source paths come exclusively from the indexed manifest, never requests.
        source = pd.read_csv(
            path,
            sep=";",
            dtype=str,
            keep_default_na=False,
            skipinitialspace=True,
            skiprows=range(1, int(info.source_row) - 1),
            nrows=1,
        )
        return dict(
            row=__import__("json").loads(f.head(1).to_json(orient="records", date_format="iso"))[0],
            raw=source.iloc[0].to_dict(),
        )

    @app.get("/api/real/export")
    def export(
        fields: str = "Voltage,Current",
        start: str = None,
        end: str = None,
        scope: Literal["all", "energized", "feeder1", "feeder2"] = "all",
    ):
        a, b = window(start, end)
        selected = keys(fields, 28)
        # Bound before reading; export is original-resolution data, never chart samples.
        estimated = sum(f["rows"] for f in store._files(a, b))
        if estimated > 120000 and (pd.Timestamp(b) - pd.Timestamp(a)).total_seconds() > 100000:
            raise HTTPException(422, "逐秒导出最多 100,000 行，请缩短到约一天内")
        f = store.frame(a, b, list(selected), scope)
        if len(f) > 100000:
            raise HTTPException(422, "逐秒导出最多 100,000 行，请缩短时间范围")
        if f.empty:
            raise HTTPException(404, "所选范围没有记录")
        out = io.StringIO()
        f[["timestamp", *selected, "source_file", "source_row", "invalid", "zero_bundle"]].to_csv(
            out, index=False
        )
        return Response(
            out.getvalue().encode("utf-8-sig"),
            media_type="text/csv",
            headers={
                "Content-Disposition": 'attachment; filename="instrument-window.csv"',
                "Cache-Control": "no-store",
            },
        )

    from domain.gun_cycles import GunCycleService

    history_pair = getattr(app.state, "history", None)
    gun_cycles = GunCycleService(
        history_index=history_pair[0] if history_pair else None,
        real_store=store,
    )
    app.state.gun_cycles = gun_cycles

    @app.get("/api/real/gun-cycles")
    def list_gun_cycles():
        return gun_cycles.catalog()

    @app.get("/api/real/gun-cycles/{cycle_id}/series")
    def gun_cycle_series(
        cycle_id: str,
        clock: Literal["energized", "calendar"] = "energized",
        points: int = Query(420, ge=60, le=800),
    ):
        try:
            return gun_cycles.series(cycle_id, clock=clock, points=points)
        except KeyError:
            raise HTTPException(404, f"未找到喷枪周期 {cycle_id}")

    return store
