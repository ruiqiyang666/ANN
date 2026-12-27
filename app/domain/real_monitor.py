"""28-channel instrument snapshots, isolated by indexed source directory."""

import json
from pathlib import PurePosixPath

import pandas as pd
from fastapi import HTTPException

from domain.real_contract import REAL_FIELDS, REAL_KEYS, NOTES
from domain.real_data import iso


def source_key(filename):
    return str(PurePosixPath(filename).parent)


class RealMonitor:
    def __init__(self, store):
        self.store = store

    def ready(self):
        if not self.store.status()["ready"]:
            raise HTTPException(503, self.store.status()["message"])

    def sources(self):
        self.ready()
        grouped = {}
        for file in self.store.manifest["files"]:
            if not file["rows"]:
                continue
            key = source_key(file["name"])
            row = grouped.setdefault(
                key,
                dict(
                    id=key,
                    name=key if key != "." else "数据目录",
                    files=0,
                    rows=0,
                    start=file["start"],
                    end=file["end"],
                ),
            )
            row["files"] += 1
            row["rows"] += file["rows"]
            row["start"] = min(row["start"], file["start"])
            row["end"] = max(row["end"], file["end"])
        rows = sorted(grouped.values(), key=lambda row: (row["end"], row["id"]), reverse=True)
        return dict(
            sources=rows,
            default=rows[0]["id"] if rows else None,
            fields=REAL_FIELDS,
            sample_seconds=1,
            source_kind="indexed_directory",
            device_identity="unconfirmed",
        )

    def snapshot(self, source=None, time=None):
        catalog = self.sources()
        source = source if source is not None else catalog["default"]
        selected = next((row for row in catalog["sources"] if row["id"] == source), None)
        if selected is None:
            raise HTTPException(422, "请选择已索引的数据来源")
        try:
            end = pd.Timestamp(time or selected["end"])
            if pd.isna(end) or end.tzinfo is not None or end != end.floor("s"):
                raise ValueError
        except (ValueError, TypeError, OverflowError):
            raise HTTPException(422, "请输入秒精度的仪器本地时间，不附加时区")
        start = end - pd.Timedelta(seconds=59)
        files = [
            file["id"]
            for file in self.store.manifest["files"]
            if file["rows"]
            and source_key(file["name"]) == source
            and file["end"] >= iso(start)
            and file["start"] <= iso(end)
        ]
        frame = self.store.frame(iso(start), iso(end), REAL_KEYS, file_ids=files)
        current = frame[frame.timestamp == end]
        if current.empty:
            raise HTTPException(404, "该来源在所选秒没有记录，请调整时间或查看最新样本")
        if len(current) != 1 or frame.timestamp.duplicated().any():
            raise HTTPException(409, "该来源的时间窗口内有重复时间记录，请先核查来源文件")
        rows = json.loads(frame.to_json(orient="records", date_format="iso"))
        row = rows[-1]
        checks = []
        for rule in self.store.rules:
            value = row[rule["field"]]
            eligible = bool(row[rule["scope"]]) and value is not None
            outside = eligible and (
                value < rule["low"] or (rule["high"] is not None and value > rule["high"])
            )
            checks.append(dict(**rule, value=value, eligible=eligible, exceeded=outside))
        deltas = frame.timestamp.diff().dt.total_seconds().dropna()
        continuous = len(frame) == 60 and bool(deltas.eq(1).all())
        return dict(
            data_source="real",
            source=selected,
            timestamp=row["timestamp"],
            fields=REAL_FIELDS,
            parameter_count=len(REAL_FIELDS),
            sample_seconds=1,
            inputs={key: row[key] for key in REAL_KEYS},
            row=row,
            window=dict(
                start=iso(start), end=iso(end), rows=rows, count=len(rows), continuous=continuous
            ),
            checks=checks,
            exceedance_count=sum(check["exceeded"] for check in checks),
            invalid_fields=[key for key in REAL_KEYS if row[key] is None],
            model=dict(
                ready=False,
                parameter_count=28,
                outputs=None,
                reason="尚未配置经验证的 28 参数实测模型",
            ),
            rules_configured=bool(self.store.rules),
            notes=NOTES
            + [
                "数据来源按目录区分，不代表已确认的设备编号。",
                "此处为本地历史实测样本，不代表已连接 PLC 或现场实时流。",
            ],
        )
