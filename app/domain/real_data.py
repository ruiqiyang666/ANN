"""Read-only CSV ingestion and bounded queries over a local Parquet index."""

import hashlib
import json
import math
import os
import re
import shutil
import threading
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from domain.real_contract import (
    ACTIVE_FEEDRATE,
    ENERGIZED_CURRENT,
    NOTES,
    REAL_FIELDS,
    REAL_KEYS,
    load_local_rules,
)
from domain.real_annotations import annotation_catalog, sample_episodes

INDEX_VERSION = 1
MONTHS = dict(zip("Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split(), range(1, 13)))


def iso(value):
    return pd.Timestamp(value).isoformat(timespec="seconds")


def discover_source(explicit=None):
    if explicit:
        return Path(explicit).expanduser().resolve()
    for parent in Path(__file__).resolve().parents:
        candidate = parent / "Real-time Data"
        if candidate.is_dir():
            return candidate
    return None


def file_order(path):
    match = re.fullmatch(r"(\d{2})_([A-Za-z]{3})_(\d{4})H(\d{2})\.csv", path.name)
    if match and match[2] in MONTHS:
        return f"{match[3]}-{MONTHS[match[2]]:02}-{match[1]}T{match[4]}"
    return path.name


def runs(mask):
    values = np.asarray(mask, dtype=bool)
    edges = np.diff(np.r_[False, values, False].astype(np.int8))
    return zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1) - 1)


def daily_table(frame, field):
    """Per-day count/mean/min/max/std (population) of one parameter, indexed by ISO date."""
    values = frame[field]
    frame = frame[values.notna() & np.isfinite(values)]
    grouped = frame[field].groupby(frame.timestamp.dt.normalize())
    table = pd.DataFrame(
        dict(
            count=grouped.count(),
            mean=grouped.mean(),
            min=grouped.min(),
            max=grouped.max(),
            std=grouped.std(ddof=0),
        )
    )
    table.index = table.index.strftime("%Y-%m-%d")
    return table


class RealDataStore:
    def __init__(self, source, cache):
        self.source = discover_source(source)
        self.rules = []
        self.annotations = []
        self.cache_root = Path(cache)
        self._lock = threading.Lock()
        self._status = dict(
            state="unconfigured", completed=0, total=0, message="未找到真实数据目录"
        )
        self.manifest = None
        self.events = None
        self.max_cache_mb = max(
            64.0, float(os.getenv("PHASE2_INDEX_MAX_MB", "2048"))
        )

    def storage_info(self):
        total_bytes = 0
        file_count = 0
        if self.cache_root.exists():
            for p in self.cache_root.rglob("*"):
                if p.is_file():
                    try:
                        total_bytes += p.stat().st_size
                        file_count += 1
                    except OSError:
                        pass
        usage_mb = round(total_bytes / (1024 * 1024), 2)
        over_budget = usage_mb > self.max_cache_mb
        warning = over_budget or usage_mb >= self.max_cache_mb * 0.85
        return {
            "usage_mb": usage_mb,
            "limit_mb": self.max_cache_mb,
            "files": file_count,
            "over_budget": over_budget,
            "warning": warning,
        }

    def prune_stale_cache(self, keep_digest: str):
        """Remove superseded index fingerprint directories to bound 7x24 disk growth."""
        if not self.cache_root.is_dir():
            return 0
        removed = 0
        for child in self.cache_root.iterdir():
            if child.is_dir() and child.name != keep_digest:
                shutil.rmtree(child, ignore_errors=True)
                removed += 1
        return removed

    def status(self):
        with self._lock:
            base = dict(self._status, ready=self._status["state"] == "ready")
        base["storage"] = self.storage_info()
        return base

    def start(self):
        with self._lock:
            if self._status["state"] in ("indexing", "ready"):
                return
            if not self.source or not self.source.is_dir():
                return
            self._status.update(state="indexing", message="正在建立本地只读索引")
        threading.Thread(target=self._build_safe, name="real-data-index", daemon=True).start()

    def _build_safe(self):
        try:
            self._build()
            with self._lock:
                self._status.update(state="ready", message="真实数据已就绪")
        except Exception as exc:
            with self._lock:
                self._status.update(state="error", message=f"索引失败：{type(exc).__name__}")
            # Keep local diagnostic detail out of API responses.
            import logging

            logging.getLogger(__name__).exception("Real-data indexing failed", exc_info=exc)

    def _build(self):
        self.rules = load_local_rules(self.source)
        self.annotations = annotation_catalog(self.source, self.rules)
        expected_header = ";".join(["Date-Time", "Time_s"] + REAL_KEYS)

        def _is_instrument_csv(p: Path) -> bool:
            try:
                with p.open("r", encoding="utf-8-sig", errors="replace") as fh:
                    first_line = fh.readline().strip()
                cols = [c.strip() for c in first_line.split(";")]
                return cols == ["Date-Time", "Time_s"] + REAL_KEYS
            except OSError:
                return False

        paths = [
            p for p in sorted(self.source.rglob("*.csv"), key=lambda p: (file_order(p), str(p)))
            if _is_instrument_csv(p)
        ]
        if not paths:
            raise ValueError("No instrument CSV files")
        signature = [
            (p.relative_to(self.source).as_posix(), p.stat().st_size, p.stat().st_mtime_ns)
            for p in paths
        ]
        digest = hashlib.sha256(
            json.dumps([INDEX_VERSION, str(self.source), signature, self.rules]).encode()
        ).hexdigest()[:24]
        self.cache = self.cache_root / digest
        self.cache.mkdir(parents=True, exist_ok=True)
        self.prune_stale_cache(digest)
        self._status.update(total=len(paths))
        saved = self.cache / "manifest.json"
        if saved.exists() and (self.cache / "events.parquet").exists():
            self.manifest = json.loads(saved.read_text(encoding="utf-8"))
            self.events = pd.read_parquet(self.cache / "events.parquet")
            self._ensure_dataset()
            self._status.update(completed=len(paths))
            return
        files, events = [], []
        totals = defaultdict(int)
        previous = None
        for i, path in enumerate(paths):
            raw = pd.read_csv(
                path, sep=";", dtype=str, keep_default_na=False, skipinitialspace=True
            )
            relative = path.relative_to(self.source).as_posix()
            info = dict(
                id=i, name=relative, bytes=path.stat().st_size, rows=len(raw), empty=len(raw) == 0
            )
            if list(raw.columns) != ["Date-Time", "Time_s"] + REAL_KEYS:
                raise ValueError(f"Unexpected instrument header: {path.name}")
            if raw.empty:
                files.append(info)
                totals["empty_files"] += 1
                self._status.update(completed=i + 1)
                continue
            timestamps = pd.to_datetime(
                raw["Date-Time"], format="%d %m %Y %H:%M:%S", errors="raise"
            )
            totals["backwards"] += int((timestamps.diff().dt.total_seconds() < 0).sum())
            f = raw[REAL_KEYS].apply(pd.to_numeric, errors="coerce")
            bad = ~np.isfinite(f.to_numpy(dtype=float))
            empty = raw[REAL_KEYS].eq("").to_numpy()
            bad_rows, bad_cols = np.where(bad)
            totals["invalid_cells"] += len(bad_rows)
            totals["empty_cells"] += int(empty.sum())
            totals["invalid_rows"] += int(bad.any(axis=1).sum())
            for row, col in zip(bad_rows, bad_cols):
                events.append(
                    dict(
                        kind="quality",
                        field=REAL_KEYS[col],
                        start=iso(timestamps.iloc[row]),
                        end=iso(timestamps.iloc[row]),
                        count=1,
                        missing=0,
                        detail=f"数值不可解析：{raw.iloc[row][REAL_KEYS[col]]}",
                        file=relative,
                    )
                )
            f = f.where(np.isfinite(f), np.nan)
            f.insert(0, "timestamp", timestamps)
            f["source_row"] = np.arange(len(f), dtype=np.int32) + 2
            f["invalid"] = bad.any(axis=1)
            f["energized"] = f.Current > ENERGIZED_CURRENT
            for feeder in (1, 2):
                f[f"feeder{feeder}"] = f.energized & (f[f"Feedrate_{feeder}"] > ACTIVE_FEEDRATE)
            zero_keys = [
                "Current",
                "Power",
                "Voltage",
                "Cooling_water_flow",
                "Cooling_water_inlet_temp.",
                "Cooling_water_outlet_temp.",
                "O2_Sensor",
            ]
            f["zero_bundle"] = f[zero_keys].eq(0).all(axis=1)
            totals["zero_bundle_rows"] += int(f.zero_bundle.sum())
            inversion = f.energized & (
                f["Cooling_water_outlet_temp."] < f["Cooling_water_inlet_temp."]
            )
            totals["temperature_inversion_rows"] += int(inversion.sum())
            totals["energized_rows"] += int(f.energized.sum())
            for mask, detail, field in [
                (f.zero_bundle, "电流/功率/电压/水流/双水温/氧气同步归零（待核实）", "multiple"),
                (inversion, "带电期间出口水温低于入口水温（待核实）", "Cooling_water_outlet_temp."),
            ]:
                self._append_runs(events, f, mask, "quality", field, detail, relative)
            info["rules"] = {}
            for rule in self.rules:
                values = f[rule["field"]]
                eligible = f[rule["scope"]] & values.notna()
                outside = values < rule["low"]
                if rule["high"] is not None:
                    outside |= values > rule["high"]
                mask = eligible & outside
                info["rules"][rule["field"]] = dict(
                    count=int(mask.sum()), eligible=int(eligible.sum())
                )
                self._append_runs(
                    events, f, mask, "threshold", rule["field"], rule["label"], relative
                )
            info["quality"] = dict(
                invalid_cells=int(bad.sum()),
                invalid_rows=int(bad.any(axis=1).sum()),
                zero_bundle_rows=int(f.zero_bundle.sum()),
                inversion_rows=int(inversion.sum()),
            )
            numeric_time = (timestamps.astype("int64") // 1_000_000_000).to_numpy()
            prior = np.r_[
                previous if previous is not None else numeric_time[0] - 1, numeric_time[:-1]
            ]
            delta = numeric_time - prior
            totals["duplicates"] += int((delta == 0).sum())
            for row in np.flatnonzero(delta > 1):
                missing = int(delta[row] - 1)
                events.append(
                    dict(
                        kind="gap",
                        field="timestamp",
                        start=iso(pd.Timestamp(int(prior[row]), unit="s")),
                        end=iso(timestamps.iloc[row]),
                        count=1,
                        missing=missing,
                        detail=f"相邻记录间隔 {missing + 1:,} 秒，缺少 {missing:,} 个秒级时间点；原因待核实",
                        file=relative,
                    )
                )
                totals["gap_count"] += 1
                totals["missing_seconds"] += missing
            previous = int(numeric_time[-1])
            info.update(
                start=iso(timestamps.min()),
                end=iso(timestamps.max()),
                energized_rows=int(f.energized.sum()),
            )
            info["stats"] = {key: self._stats(f[key]) for key in REAL_KEYS}
            f.to_parquet(self.cache / f"{i}.parquet", index=False, compression="zstd")
            files.append(info)
            totals["rows"] += len(f)
            self._status.update(completed=i + 1)
        if signature != [
            (p.relative_to(self.source).as_posix(), p.stat().st_size, p.stat().st_mtime_ns)
            for p in paths
        ]:
            raise ValueError("Source changed while indexing")
        frame = pd.DataFrame(
            events, columns=["kind", "field", "start", "end", "count", "missing", "detail", "file"]
        )
        frame = self._merge_events(frame)
        frame.to_parquet(self.cache / "events.parquet", index=False)
        populated = [f for f in files if f["rows"]]
        first, last = min(f["start"] for f in populated), max(f["end"] for f in populated)
        expected = int((pd.Timestamp(last) - pd.Timestamp(first)).total_seconds()) + 1
        self.manifest = dict(
            version=INDEX_VERSION,
            fingerprint=digest,
            source="company_instrument",
            files=files,
            totals=dict(totals),
            file_count=len(files),
            bytes=sum(f["bytes"] for f in files),
            start=first,
            end=last,
            expected_seconds=expected,
            fields=REAL_FIELDS,
            rules=self.rules,
            rule_source="local_annotation" if self.rules else "unconfigured",
            notes=NOTES,
        )
        temporary = saved.with_suffix(".partial")
        temporary.write_text(
            json.dumps(self.manifest, ensure_ascii=False, allow_nan=False), encoding="utf-8"
        )
        temporary.replace(saved)
        self.events = frame
        self._ensure_dataset()

    def _ensure_dataset(self):
        """One file with hourly row groups avoids thousands of opens per query."""
        destination = self.cache / "samples.parquet"
        if destination.exists():
            return
        temporary = destination.with_suffix(".partial")
        writer = None
        try:
            for info in self.manifest["files"]:
                if not info["rows"]:
                    continue
                table = pq.read_table(self.cache / f"{info['id']}.parquet")
                table = table.append_column(
                    "file_id", pa.array(np.full(len(table), info["id"], dtype=np.int32))
                )
                schema = pa.schema(
                    [
                        pa.field(
                            field.name, pa.float64() if field.name in REAL_KEYS else field.type
                        )
                        for field in table.schema
                    ]
                )
                table = table.cast(schema)
                if writer is None:
                    writer = pq.ParquetWriter(temporary, table.schema, compression="zstd")
                writer.write_table(table)
        finally:
            if writer is not None:
                writer.close()
        temporary.replace(destination)

    @staticmethod
    def _stats(series):
        values = series.dropna().to_numpy(dtype=float)
        if not len(values):
            return dict(count=0, min=None, max=None, mean=None, std=None, negative=0)
        return dict(
            count=len(values),
            min=float(values.min()),
            max=float(values.max()),
            mean=float(values.mean()),
            std=float(values.std()),
            negative=int((values < 0).sum()),
        )

    @staticmethod
    def _append_runs(events, frame, mask, kind, field, detail, file):
        # Split on missing timestamps even if the row flags are adjacent.
        indexes = np.flatnonzero(mask.to_numpy())
        if not len(indexes):
            return
        times = frame.timestamp.astype("int64").to_numpy()
        breaks = np.r_[True, (np.diff(indexes) != 1) | (np.diff(times[indexes]) != 1_000_000_000)]
        starts = np.flatnonzero(breaks)
        ends = np.r_[starts[1:] - 1, len(indexes) - 1]
        for a, b in zip(starts, ends):
            events.append(
                dict(
                    kind=kind,
                    field=field,
                    start=iso(frame.timestamp.iloc[indexes[a]]),
                    end=iso(frame.timestamp.iloc[indexes[b]]),
                    count=int(b - a + 1),
                    missing=0,
                    detail=detail,
                    file=file,
                )
            )

    @staticmethod
    def _merge_events(frame):
        output = []
        for _, group in frame.groupby(["kind", "field", "detail"], sort=False):
            current = None
            for event in group.sort_values("start").to_dict("records"):
                if (
                    current
                    and event["kind"] != "gap"
                    and pd.Timestamp(event["start"]) - pd.Timestamp(current["end"])
                    == pd.Timedelta(seconds=1)
                ):
                    current["end"] = event["end"]
                    current["count"] += event["count"]
                else:
                    if current:
                        output.append(current)
                    current = event
            if current:
                output.append(current)
        if not output:
            return frame
        return pd.DataFrame(output).sort_values(["start", "kind", "field"]).reset_index(drop=True)

    def _files(self, start, end):
        return [
            f
            for f in self.manifest["files"]
            if f["rows"] and f["end"] >= start and f["start"] <= end
        ]

    def frame(self, start, end, fields, scope="all", file_ids=None):
        columns = list(
            dict.fromkeys(
                [
                    "timestamp",
                    "source_row",
                    "invalid",
                    "zero_bundle",
                    "energized",
                    "feeder1",
                    "feeder2",
                ]
                + list(fields)
            )
        )
        predicate = (ds.field("timestamp") >= pd.Timestamp(start)) & (
            ds.field("timestamp") <= pd.Timestamp(end)
        )
        if scope != "all":
            predicate &= ds.field(scope) == True  # noqa: E712 -- Arrow expression
        if file_ids is not None:
            predicate &= ds.field("file_id").isin(file_ids)
        table = ds.dataset(self.cache / "samples.parquet", format="parquet").to_table(
            columns=columns + ["file_id"], filter=predicate
        )
        f = table.to_pandas()
        file_names = {info["id"]: info["name"] for info in self.manifest["files"]}
        f["source_file"] = f.pop("file_id").map(file_names)
        return f.sort_values("timestamp", kind="stable").reset_index(drop=True)

    def _columns(self, columns, scope):
        """Only the named columns of the whole index, optionally in one state."""
        predicate = None if scope == "all" else ds.field(scope) == True  # noqa: E712
        return (
            ds.dataset(self.cache / "samples.parquet", format="parquet")
            .to_table(columns=columns, filter=predicate)
            .to_pandas()
        )

    @lru_cache(maxsize=32)
    def daily_stats(self, field, scope="all"):
        """Whole-index daily statistics; cached, so long-range questions stay cheap."""
        return daily_table(self._columns(["timestamp", field], scope), field)

    @lru_cache(maxsize=4)
    def times(self, scope="all"):
        """Sorted sample times (int64 ns) of one state across the whole index."""
        stamps = self._columns(["timestamp"], scope).timestamp
        return np.sort(stamps.to_numpy(dtype="datetime64[ns]").astype("int64"))

    def overview(self):
        m = self.manifest
        days = defaultdict(
            lambda: dict(rows=0, files=0, energized=0, invalid_cells=0, threshold_samples=0)
        )
        hours = []
        for f in m["files"]:
            if not f["rows"]:
                continue
            day = days[f["start"][:10]]
            day["rows"] += f["rows"]
            day["files"] += 1
            day["energized"] += f["energized_rows"]
            day["invalid_cells"] += f["quality"]["invalid_cells"]
            day["threshold_samples"] += sum(v["count"] for v in f["rules"].values())
            hours.append(
                dict(
                    start=f["start"],
                    end=f["end"],
                    rows=f["rows"],
                    energized=f["energized_rows"],
                    feeder1_peak=f["stats"]["Feedrate_1"]["max"],
                    invalid=f["quality"]["invalid_cells"],
                    exceedances=sum(v["count"] for v in f["rules"].values()),
                    file=f["name"],
                )
            )
        return {k: v for k, v in m.items() if k != "files"} | dict(
            days=[dict(date=k, **v) for k, v in sorted(days.items())],
            hours=hours,
            empty_files=[f["name"] for f in m["files"] if f["empty"]],
            event_counts=self.events.kind.value_counts().to_dict(),
        )

    @lru_cache(maxsize=8)
    def analysis(self, start, end, fields, scope):
        f = self.frame(start, end, list(fields), scope)
        stats = [
            dict(field=key, invalid=int(f[key].isna().sum()), **self._stats(f[key]))
            for key in fields
        ]
        if f.empty:
            correlation = [[None for _ in fields] for _ in fields]
        else:
            c = f[list(fields)].corr().to_numpy()
            correlation = [[float(v) if np.isfinite(v) else None for v in row] for row in c]
        histograms = {}
        for key in fields:
            values = f[key].dropna().to_numpy(dtype=float)
            if len(values):
                counts, edges = np.histogram(
                    values, bins=min(50, max(1, int(math.sqrt(len(values)))))
                )
                histograms[key] = dict(counts=counts.tolist(), edges=edges.tolist())
        return dict(rows=len(f), stats=stats, correlation=correlation, histograms=histograms)

    def series(self, start, end, fields, scope, points):
        f = self.frame(start, end, fields, scope)
        if f.empty:
            return dict(rows=[], source_rows=0, display_rows=0, mode="empty", gaps=[])
        # A time-bin envelope retains per-field extrema; selected rows stay chronological.
        selected = {0, len(f) - 1}
        gap_render_threshold_seconds = 1
        if len(f) <= points:
            selected.update(range(len(f)))
        else:
            bins = max(1, points // (2 * len(fields) + 2))
            gap_render_threshold_seconds = min(
                60, max(1, (pd.Timestamp(end) - pd.Timestamp(start)).total_seconds() / bins)
            )
            times = f.timestamp.astype("int64").to_numpy()
            groups = np.minimum(
                bins - 1, ((times - times[0]) / max(1, times[-1] - times[0]) * bins).astype(int)
            )
            f["_bin"] = groups
            grouped = f.groupby("_bin", sort=False)
            for _, group in grouped:
                selected.update([int(group.index[0]), int(group.index[-1])])
                for key in fields:
                    valid = group[key].dropna()
                    if len(valid):
                        selected.update([int(valid.idxmin()), int(valid.idxmax())])
            # Keep a null at malformed input positions instead of joining across it.
            for key in fields:
                for a, b in runs(f[key].isna()):
                    selected.update([a, b])
        indexes = sorted(selected)
        rows = json.loads(
            f.loc[
                indexes,
                [
                    "timestamp",
                    "source_row",
                    "source_file",
                    "invalid",
                    "zero_bundle",
                    "energized",
                    "feeder1",
                    "feeder2",
                ]
                + list(fields),
            ].to_json(orient="records", date_format="iso")
        )
        all_times = f.timestamp.astype("int64").to_numpy()
        # Break plotted lines across omitted recording/filtered-state intervals.
        deltas = np.flatnonzero(np.diff(all_times) > 1_000_000_000)
        gaps = [
            dict(start=iso(f.timestamp.iloc[i]), end=iso(f.timestamp.iloc[i + 1])) for i in deltas
        ]
        return dict(
            rows=rows,
            source_rows=len(f),
            display_rows=len(rows),
            mode="raw" if len(f) <= points else "minmax_envelope",
            gaps=gaps,
            gap_render_threshold_seconds=gap_render_threshold_seconds,
        )

    @lru_cache(maxsize=8)
    def anomaly_summary(self, start, end, scope):
        fields = tuple(dict.fromkeys([r["field"] for r in self.rules]))
        f = self.frame(start, end, list(fields), scope)
        results = []
        any_outside = np.zeros(len(f), dtype=bool)
        for rule in self.rules:
            values = f[rule["field"]]
            eligible = f[rule["scope"]] & values.notna()
            outside = values < rule["low"]
            if rule["high"] is not None:
                outside |= values > rule["high"]
            mask = eligible & outside
            any_outside |= mask.to_numpy(dtype=bool)
            # Count episodes with the same continuity rule used by the event index.
            indices = np.flatnonzero(mask.to_numpy())
            times = f.timestamp.astype("int64").to_numpy()
            episodes = (
                0
                if not len(indices)
                else 1
                + int(((np.diff(indices) != 1) | (np.diff(times[indices]) != 1_000_000_000)).sum())
            )
            results.append(
                dict(
                    **rule, samples=int(mask.sum()), eligible=int(eligible.sum()), episodes=episodes
                )
            )
        return dict(
            rows=len(f),
            affected_rows=int(any_outside.sum()),
            rules=results,
            invalid_rows=int(f.invalid.sum()),
            zero_bundle_rows=int(f.zero_bundle.sum()),
        )

    def highlights(self, limit=3):
        """Longest sample-exceedance episodes per local rule, for quick navigation."""
        e = self.events[self.events.kind == "threshold"]
        order = {rule["field"]: i for i, rule in enumerate(self.rules)}
        top = (
            e.assign(_rule=e.field.map(order))
            .sort_values(["_rule", "count", "start"], ascending=[True, False, True])
            .groupby("field", sort=False)
            .head(limit)
        )
        rows = json.loads(
            top[["field", "start", "end", "count", "detail", "file"]].to_json(orient="records")
        )
        scopes = {rule["field"]: rule["scope"] for rule in self.rules}
        return [dict(row, scope=scopes.get(row["field"])) for row in rows]

    @lru_cache(maxsize=4)
    def annotated_episodes(self, start, end):
        if not self.annotations:
            return []
        fields = [rule["field"] for rule in self.annotations]
        return sample_episodes(self.frame(start, end, fields), self.annotations)

    def annotated_event_page(self, start, end, field="all", direction="all", offset=0, limit=50):
        rows = [row for row in self.annotated_episodes(start, end)
                if (field == "all" or row["field"] == field)
                and (direction == "all" or row["direction"] == direction)]
        return dict(total=len(rows), rows=rows[offset:offset + limit],
                    source="标注.xlsx", product_result=None)

    def _window_events(self, start, end, kind="all", field="all"):
        e = self.events
        e = e[(e.end >= start) & (e.start <= end)]
        if kind == "data_quality":
            e = e[e.kind.isin(["gap", "quality"])]
        elif kind != "all":
            e = e[e.kind == kind]
        if field != "all":
            e = e[e.field == field]
        clipped = e.copy()
        # Count only the selected part of continuous episodes; gaps retain their
        # original endpoints and explicitly report the missing portion in range.
        for index, row in clipped.iterrows():
            if row.kind == "gap":
                a = max(pd.Timestamp(start), pd.Timestamp(row.start) + pd.Timedelta(seconds=1))
                b = min(pd.Timestamp(end), pd.Timestamp(row.end) - pd.Timedelta(seconds=1))
                clipped.loc[index, "missing_in_range"] = max(0, int((b - a).total_seconds()) + 1)
            else:
                a, b = max(start, row.start), min(end, row.end)
                clipped.loc[index, "count"] = (
                    int((pd.Timestamp(b) - pd.Timestamp(a)).total_seconds()) + 1
                )
                clipped.loc[index, "start"], clipped.loc[index, "end"] = a, b
        if "missing_in_range" in clipped:
            clipped = clipped[~(clipped.kind.eq("gap") & clipped.missing_in_range.eq(0))]
        return clipped

    def event_page(self, start, end, kind="all", field="all", offset=0, limit=50):
        clipped = self._window_events(start, end, kind, field)
        return dict(
            total=len(clipped),
            rows=json.loads(clipped.iloc[offset : offset + limit].to_json(orient="records")),
        )

    @lru_cache(maxsize=24)
    def data_quality(self, start, end, category="all", offset=0, limit=20):
        events = self._window_events(start, end, "data_quality")
        # Existing indexes distinguish parse failures, zero bundles and gaps.
        # Temperature inversion and operating thresholds are separate checks.
        events = events.copy()
        events["category"] = ""
        events.loc[events.kind.eq("gap"), "category"] = "gap"
        quality = events.kind.eq("quality")
        events.loc[quality & events.field.eq("multiple"), "category"] = "zero"
        events.loc[
            quality & events.detail.str.startswith("数值不可解析：", na=False), "category"
        ] = "invalid"
        events = events[events.category.ne("")]
        recorded = self.frame(start, end, [], "all")
        summary = dict(
            recorded_rows=len(recorded),
            invalid_values=int(events.loc[events.category.eq("invalid"), "count"].sum()),
            zero_rows=int(events.loc[events.category.eq("zero"), "count"].sum()),
            gap_count=int(events.category.eq("gap").sum()),
        )
        if category != "all":
            events = events[events.category.eq(category)]
        events = events.sort_values(["start", "category", "field", "file"], kind="stable")
        rows = json.loads(events.iloc[offset : offset + limit].to_json(orient="records"))
        for row in rows:
            if row["category"] == "gap":
                row["focus_start"] = iso(max(pd.Timestamp(start), pd.Timestamp(row["start"]) + pd.Timedelta(seconds=1)))
                row["focus_end"] = iso(min(pd.Timestamp(end), pd.Timestamp(row["end"]) - pd.Timedelta(seconds=1)))
            else:
                row["focus_start"], row["focus_end"] = row["start"], row["end"]
        return dict(start=start, end=end, summary=summary, total=len(events), rows=rows)
