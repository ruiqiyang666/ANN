"""Gun-cycle (Gun_ID) degradation service for Data Center.

Supports both:
1. Live company SQLite history index (`plasma2.sqlite3` via HistoryIndex)
2. Local offline Parquet exports (`Real-time Data/company-plc-*/aligned_1hz_*.parquet` + `metadata.json`)

Every query is read-only and returns downsampled, envelope-preserving degradation series
indexed either by cumulative energized working hours (`clock="energized"`) or wall-clock
Beijing time (`clock="calendar"`).
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np

BEIJING_TZ = ZoneInfo("Asia/Shanghai")
LOW_VOLTAGE_V = 51.0
FEED_LOW = 9.1
FEED_HIGH = 11.1


def _discover_local_parquet_dir(real_source: Path | None = None) -> Path | None:
    """Locate the newest local `company-plc-*` Parquet export containing `metadata.json`."""
    candidates: list[Path] = []
    env_dir = os.environ.get("PHASE2_GUN_CYCLES_DIR", "").strip()
    if env_dir:
        candidates.append(Path(env_dir))

    roots: list[Path] = []
    if real_source is not None:
        src = Path(real_source)
        roots.extend([src, src.parent])
    # Walk up from app/domain/gun_cycles.py to find sibling `Real-time Data`
    here = Path(__file__).resolve()
    for parent in here.parents[:5]:
        rt = parent / "Real-time Data"
        if rt.is_dir():
            roots.append(rt)

    seen: set[Path] = set()
    for root in roots:
        if not root.is_dir():
            continue
        for child in sorted(root.glob("company-plc-*"), reverse=True):
            resolved = child.resolve()
            if resolved in seen or not child.is_dir():
                continue
            seen.add(resolved)
            candidates.append(child)

    for folder in candidates:
        meta = folder / "metadata.json"
        if meta.is_file() and any(folder.glob("aligned_1hz_*.parquet")):
            return folder
    return None


def _downsample_cycle_arrays(
    ts_sec: np.ndarray,
    voltage: np.ndarray,
    feedrate: np.ndarray,
    current: np.ndarray,
    power: np.ndarray,
    pressure: np.ndarray,
    energized: np.ndarray,
    processing: np.ndarray,
    *,
    clock: str = "energized",
    points: int = 420,
) -> dict[str, Any]:
    """Build an envelope-preserving downsampled degradation curve for one gun cycle."""
    n = len(ts_sec)
    if n == 0:
        return {"rows": [], "summary": {}}

    cum_en_h = np.cumsum(energized.astype(np.float64)) / 3600.0
    total_en_h = float(cum_en_h[-1]) if n else 0.0

    # For degradation analysis we plot active processing seconds (or energized seconds if processing is empty)
    mask = processing if np.any(processing) else energized
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return {"rows": [], "summary": {"energized_hours": round(total_en_h, 2)}}

    n_bins = max(40, min(int(points), 800, len(idx)))
    if clock == "calendar":
        x_all = ts_sec[idx].astype(np.float64)
        edges = np.linspace(x_all[0], x_all[-1] + 1e-6, n_bins + 1)
        bin_ids = np.searchsorted(edges, x_all, side="right") - 1
        bin_ids = np.clip(bin_ids, 0, n_bins - 1)
    else:
        # Evenly spaced across cumulative energized working hours
        x_all = cum_en_h[idx]
        if x_all[-1] > x_all[0]:
            edges = np.linspace(x_all[0], x_all[-1] + 1e-9, n_bins + 1)
            bin_ids = np.searchsorted(edges, x_all, side="right") - 1
            bin_ids = np.clip(bin_ids, 0, n_bins - 1)
        else:
            bin_ids = np.linspace(0, n_bins - 1, len(idx), dtype=np.int64)

    rows: list[dict[str, Any]] = []
    # Group indices by bin in O(N) using unique split points
    change = np.flatnonzero(np.diff(bin_ids)) + 1
    starts = np.concatenate(([0], change))
    ends = np.concatenate((change, [len(idx)]))

    def _safe(val: float, digits: int = 2) -> float | None:
        return round(float(val), digits) if math.isfinite(val) else None

    for s_i, e_i in zip(starts, ends):
        sub = idx[s_i:e_i]
        if len(sub) == 0:
            continue
        mid = sub[len(sub) // 2]
        v_sub = voltage[sub]
        v_ok = v_sub[np.isfinite(v_sub)]
        f_sub = feedrate[sub]
        f_ok = f_sub[np.isfinite(f_sub)]
        c_sub = current[sub]
        c_ok = c_sub[np.isfinite(c_sub)]
        p_sub = power[sub]
        p_ok = p_sub[np.isfinite(p_sub)]
        pr_sub = pressure[sub]
        pr_ok = pr_sub[np.isfinite(pr_sub)]

        v_med = float(np.median(v_ok)) if len(v_ok) else math.nan
        v_min = float(np.min(v_ok)) if len(v_ok) else math.nan
        fr_med = float(np.median(f_ok)) if len(f_ok) else math.nan
        fr_min = float(np.min(f_ok)) if len(f_ok) else math.nan
        fr_max = float(np.max(f_ok)) if len(f_ok) else math.nan
        low_v_cnt = int(np.sum(v_ok < LOW_VOLTAGE_V)) if len(v_ok) else 0
        bad_fr_cnt = int(np.sum((f_ok < FEED_LOW) | (f_ok > FEED_HIGH))) if len(f_ok) else 0

        ts_iso = datetime.fromtimestamp(int(ts_sec[mid]), tz=timezone.utc).astimezone(BEIJING_TZ).strftime("%Y-%m-%d %H:%M:%S")
        rows.append(
            {
                "x": round(float(cum_en_h[mid]), 3),
                "epoch_s": int(ts_sec[mid]),
                "ts": ts_iso,
                "v_med": _safe(v_med, 2),
                "v_min": _safe(v_min, 2),
                "fr_med": _safe(fr_med, 2),
                "fr_min": _safe(fr_min, 2),
                "fr_max": _safe(fr_max, 2),
                "current": _safe(float(np.median(c_ok)) if len(c_ok) else math.nan, 1),
                "power": _safe(float(np.median(p_ok)) if len(p_ok) else math.nan, 2),
                "pressure": _safe(float(np.median(pr_ok)) if len(pr_ok) else math.nan, 1),
                "low_v_sec": low_v_cnt,
                "bad_fr_sec": bad_fr_cnt,
                "n": int(len(sub)),
            }
        )

    v_valid_rows = [r["v_med"] for r in rows if r["v_med"] is not None]
    head_n = max(3, min(15, len(v_valid_rows) // 8 or 1))
    v_start = round(float(np.median(v_valid_rows[:head_n])), 2) if v_valid_rows else None
    v_end = round(float(np.median(v_valid_rows[-head_n:])), 2) if v_valid_rows else None
    v_drop = round(v_start - v_end, 2) if (v_start is not None and v_end is not None) else None

    return {
        "rows": rows,
        "summary": {
            "total_energized_hours": round(total_en_h, 2),
            "voltage_start_v": v_start,
            "voltage_end_v": v_end,
            "voltage_drop_v": v_drop,
            "bins": len(rows),
        },
    }


class GunCycleService:
    """Read-only Gun_ID cycle catalog and per-cycle degradation series loader."""

    def __init__(self, *, history_index=None, real_store=None):
        self.history_index = history_index
        self.real_store = real_store
        self._series_cache: dict[tuple[Any, ...], dict[str, Any]] = {}
        self._site_catalog_cache: tuple[int, list[dict[str, Any]]] | None = None

    def _real_range(self) -> tuple[str | None, str | None]:
        if self.real_store is None:
            return None, None
        manifest = getattr(self.real_store, "manifest", None)
        if not isinstance(manifest, dict):
            return None, None
        return manifest.get("start"), manifest.get("end")

    def _in_real_range(self, start_str: str, end_str: str) -> bool:
        r_start, r_end = self._real_range()
        if not r_start or not r_end:
            return False
        s_norm = start_str.replace(" ", "T")[:19]
        e_norm = end_str.replace(" ", "T")[:19]
        return not (e_norm < r_start[:19] or s_norm > r_end[:19])

    # ---- Source A: Local Parquet export ----
    def _local_dir(self) -> Path | None:
        src = getattr(self.real_store, "source", None) if self.real_store is not None else None
        return _discover_local_parquet_dir(src)

    def _load_local_catalog(self) -> tuple[Path, list[dict[str, Any]]] | None:
        folder = self._local_dir()
        if folder is None:
            return None
        meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
        cycles = []
        for item in meta.get("cycles") or []:
            cid = f"C{item['index']}"
            start_s = str(item.get("start") or "")
            end_s = str(item.get("end") or "")
            cycles.append(
                {
                    "id": cid,
                    "index": int(item["index"]),
                    "gun_id": str(item.get("gun_id") or ""),
                    "start": start_s,
                    "end": end_s,
                    "calendar_hours": item.get("calendar_hours"),
                    "energized_hours": item.get("energized_hours"),
                    "processing_hours": item.get("processing_hours"),
                    "gap_hours": item.get("gap_hours", 0.0),
                    "low_voltage_lt51_sec": int(item.get("low_voltage_lt51_sec") or 0),
                    "feed_outside_sec": int(item.get("feed_outside_sec") or 0),
                    "voltage_p05": item.get("voltage_p05"),
                    "voltage_p50": item.get("voltage_p50"),
                    "gun_hours_start": item.get("gun_hours_start"),
                    "gun_hours_end": item.get("gun_hours_end"),
                    "ignitions_start": item.get("ignitions_start"),
                    "ignitions_end": item.get("ignitions_end"),
                    "in_real_range": self._in_real_range(start_s, end_s),
                }
            )
        return folder, cycles

    def _local_series(self, folder: Path, cycle: dict[str, Any], *, clock: str, points: int) -> dict[str, Any]:
        import pyarrow.parquet as pq

        pq_files = sorted(folder.glob("aligned_1hz_*.parquet"))
        if not pq_files:
            raise FileNotFoundError("aligned_1hz parquet missing")
        pq_path = pq_files[0]
        start_s = int(datetime.strptime(cycle["start"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=BEIJING_TZ).timestamp())
        end_s = int(datetime.strptime(cycle["end"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=BEIJING_TZ).timestamp())

        cols = [
            "epoch_s",
            "Current",
            "Power",
            "Voltage",
            "Feedrate_1",
            "Feedrate_2",
            "Station_1",
            "Station_2",
            "Press._Hopper_1",
            "Press._Hopper_2",
        ]
        tbl = pq.read_table(
            pq_path,
            columns=cols,
            filters=[("epoch_s", ">=", start_s), ("epoch_s", "<=", end_s)],
        )
        ts_sec = tbl["epoch_s"].to_numpy()
        cur_a = tbl["Current"].to_numpy()
        pow_a = tbl["Power"].to_numpy()
        vol_a = tbl["Voltage"].to_numpy()
        fr1 = tbl["Feedrate_1"].to_numpy()
        fr2 = tbl["Feedrate_2"].to_numpy()
        st1 = tbl["Station_1"].to_numpy()
        st2 = tbl["Station_2"].to_numpy()
        p1 = tbl["Press._Hopper_1"].to_numpy()
        p2 = tbl["Press._Hopper_2"].to_numpy()

        energized = (cur_a > 100) & (pow_a > 5)
        processing = energized & ((st1 > 50) ^ (st2 > 50)) & ((fr1 > 0) ^ (fr2 > 0))
        active_fr = np.where(fr1 > 0, fr1, np.where(fr2 > 0, fr2, np.nan))
        active_pr = np.where(fr1 > 0, p1, np.where(fr2 > 0, p2, np.nan))

        data = _downsample_cycle_arrays(
            ts_sec, vol_a, active_fr, cur_a, pow_a, active_pr, energized, processing, clock=clock, points=points
        )
        return {
            "cycle": cycle,
            "clock": clock,
            "thresholds": {"voltage_low": LOW_VOLTAGE_V, "feed_low": FEED_LOW, "feed_high": FEED_HIGH},
            **data,
        }

    # ---- Source B: Live company SQLite HistoryIndex ----
    def _load_site_catalog(self) -> list[dict[str, Any]]:
        index = self.history_index
        if index is None:
            return []
        summary = index.summary()
        watermark = int(summary.get("committed_history_id") or 0)
        if self._site_catalog_cache is not None and self._site_catalog_cache[0] == watermark:
            return self._site_catalog_cache[1]

        with index.connect() as db:
            tags = {r["name"]: r["tag_id"] for r in db.execute("SELECT name, tag_id FROM tags")}
            if "Gun_ID.DATA" not in tags:
                return []
            gid_tid = tags["Gun_ID.DATA"]
            last_ms = summary.get("last_ms")
            if last_ms is None:
                return []

            rows = db.execute(
                "SELECT received_ms, value_json FROM raw_events INDEXED BY idx_raw_tag_received "
                "WHERE tag_id=? AND archive_key=? AND quality='good' ORDER BY received_ms, history_id",
                (gid_tid, index.archive_key),
            ).fetchall()

            trans: list[tuple[int, str]] = []
            for r in rows:
                try:
                    val = json.loads(r["value_json"])
                except Exception:
                    continue
                if isinstance(val, str) and val.strip():
                    gv = val.strip()
                    if not trans or trans[-1][1] != gv:
                        trans.append((int(r["received_ms"]), gv))

            gh_tid = tags.get("Gun_Hours")
            ig_tid = tags.get("Ingitions")
            v_tid = tags.get("Voltage")
            cur_tid = tags.get("Current")
            f1_tid = tags.get("Feedrate_1")
            f2_tid = tags.get("Feedrate_2")

            def _edge_val(tid: int | None, a_ms: int, b_ms: int, first: bool) -> float | None:
                if tid is None:
                    return None
                order = "ASC" if first else "DESC"
                row = db.execute(
                    f"SELECT numeric_value FROM raw_events INDEXED BY idx_raw_tag_received "
                    f"WHERE tag_id=? AND archive_key=? AND quality='good' AND received_ms>=? AND received_ms<? "
                    f"AND numeric_value IS NOT NULL ORDER BY received_ms {order} LIMIT 1",
                    (tid, index.archive_key, a_ms, b_ms),
                ).fetchone()
                return float(row[0]) if row and row[0] is not None else None

            cycles: list[dict[str, Any]] = []
            for i, (a_ms, gv) in enumerate(trans):
                b_ms = trans[i + 1][0] if i + 1 < len(trans) else int(last_ms) + 1000
                start_str = datetime.fromtimestamp(a_ms / 1000, tz=timezone.utc).astimezone(BEIJING_TZ).strftime("%Y-%m-%d %H:%M:%S")
                end_str = datetime.fromtimestamp((b_ms - 1000) / 1000, tz=timezone.utc).astimezone(BEIJING_TZ).strftime("%Y-%m-%d %H:%M:%S")

                # Fast metric_bucket aggregation if available, else edge counter approximation
                en_h = None
                if cur_tid is not None:
                    mb = db.execute(
                        "SELECT COUNT(*) FROM metric_bucket WHERE archive_key=? AND tag_id=? "
                        "AND bucket_ms>=? AND bucket_ms<? AND max_value>100",
                        (index.archive_key, cur_tid, a_ms - 60_000, b_ms),
                    ).fetchone()
                    if mb and mb[0] is not None:
                        en_h = round(mb[0] / 60.0, 2)

                gh_s = _edge_val(gh_tid, a_ms, b_ms, True)
                gh_e = _edge_val(gh_tid, a_ms, b_ms, False)
                ig_s = _edge_val(ig_tid, a_ms, b_ms, True)
                ig_e = _edge_val(ig_tid, a_ms, b_ms, False)

                low_v_min = 0
                if v_tid is not None:
                    lv = db.execute(
                        "SELECT COUNT(*) FROM metric_bucket WHERE archive_key=? AND tag_id=? "
                        "AND bucket_ms>=? AND bucket_ms<? AND min_value>20 AND min_value<?",
                        (index.archive_key, v_tid, a_ms, b_ms, LOW_VOLTAGE_V),
                    ).fetchone()
                    low_v_min = int(lv[0] or 0) if lv else 0

                bad_f_min = 0
                for ft in (f1_tid, f2_tid):
                    if ft is None:
                        continue
                    bf = db.execute(
                        "SELECT COUNT(*) FROM metric_bucket WHERE archive_key=? AND tag_id=? "
                        "AND bucket_ms>=? AND bucket_ms<? AND max_value>1 AND (min_value<? OR max_value>?)",
                        (index.archive_key, ft, a_ms, b_ms, FEED_LOW, FEED_HIGH),
                    ).fetchone()
                    bad_f_min += int(bf[0] or 0) if bf else 0

                cycles.append(
                    {
                        "id": f"C{i + 1}",
                        "index": i + 1,
                        "gun_id": gv,
                        "start": start_str,
                        "end": end_str,
                        "start_ms": a_ms,
                        "end_ms": b_ms,
                        "calendar_hours": round((b_ms - a_ms) / 3_600_000, 2),
                        "energized_hours": en_h,
                        "processing_hours": None,
                        "low_voltage_lt51_sec": low_v_min * 60,
                        "feed_outside_sec": bad_f_min * 60,
                        "voltage_p05": None,
                        "voltage_p50": None,
                        "gun_hours_start": round(gh_s, 2) if gh_s is not None else None,
                        "gun_hours_end": round(gh_e, 2) if gh_e is not None else None,
                        "ignitions_start": int(ig_s) if ig_s is not None else None,
                        "ignitions_end": int(ig_e) if ig_e is not None else None,
                        "in_real_range": True,
                    }
                )

        self._site_catalog_cache = (watermark, cycles)
        return cycles

    def _site_series(self, cycle: dict[str, Any], *, clock: str, points: int) -> dict[str, Any]:
        """Build per-cycle degradation series from company SQLite `metric_bucket` (1-min buckets, instant)."""
        index = self.history_index
        a_ms = int(cycle["start_ms"])
        b_ms = int(cycle["end_ms"])
        need = ["Current", "Power", "Voltage", "Feedrate_1", "Feedrate_2", "Station_1", "Station_2", "Press_Hopper_1", "Press_Hopper_2"]
        with index.connect() as db:
            tags = {r["name"]: r["tag_id"] for r in db.execute("SELECT name, tag_id FROM tags")}
            tids = [tags[k] for k in need if k in tags]
            if not tids:
                return {"cycle": cycle, "clock": clock, "rows": [], "summary": {}}
            placeholders = ",".join("?" for _ in tids)
            rows = db.execute(
                f"SELECT bucket_ms, tag_id, min_value, max_value, last_value "
                f"FROM metric_bucket WHERE archive_key=? AND tag_id IN ({placeholders}) "
                f"AND bucket_ms>=? AND bucket_ms<? ORDER BY bucket_ms",
                (index.archive_key, *tids, a_ms, b_ms),
            ).fetchall()

        if not rows:
            return {"cycle": cycle, "clock": clock, "rows": [], "summary": {}}

        tid_to_name = {v: k for k, v in tags.items() if k in need}
        b_min = a_ms // 60_000
        b_max = max(b_min, (b_ms - 1) // 60_000)
        n_m = b_max - b_min + 1
        col_i = {k: i for i, k in enumerate(need)}
        last_g = np.full((n_m, len(need)), np.nan, dtype=np.float32)
        min_v = np.full(n_m, np.nan, dtype=np.float32)

        for r in rows:
            bi = int(r["bucket_ms"] // 60_000 - b_min)
            if 0 <= bi < n_m:
                name = tid_to_name.get(r["tag_id"])
                if name is not None and r["last_value"] is not None:
                    last_g[bi, col_i[name]] = float(r["last_value"])
                if name == "Voltage" and r["min_value"] is not None:
                    min_v[bi] = float(r["min_value"])

        # Forward-fill OPC UA held values across minutes (up to 30 min gap)
        for ci in range(len(need)):
            col = last_g[:, ci]
            valid = ~np.isnan(col)
            if np.any(valid):
                idx_a = np.where(valid, np.arange(n_m), 0)
                np.maximum.accumulate(idx_a, out=idx_a)
                last_g[:, ci] = col[idx_a]

        ts_sec = (np.arange(b_min, b_max + 1, dtype=np.int64)) * 60
        cur_a = last_g[:, col_i["Current"]]
        pow_a = last_g[:, col_i["Power"]]
        vol_a = last_g[:, col_i["Voltage"]]
        fr1 = last_g[:, col_i["Feedrate_1"]]
        fr2 = last_g[:, col_i["Feedrate_2"]]
        st1 = last_g[:, col_i["Station_1"]]
        st2 = last_g[:, col_i["Station_2"]]
        p1 = last_g[:, col_i["Press_Hopper_1"]]
        p2 = last_g[:, col_i["Press_Hopper_2"]]

        energized = (cur_a > 100) & (pow_a > 5)
        processing = energized & ((st1 > 50) ^ (st2 > 50)) & ((fr1 > 0) ^ (fr2 > 0))
        active_fr = np.where(fr1 > 0, fr1, np.where(fr2 > 0, fr2, np.nan))
        active_pr = np.where(fr1 > 0, p1, np.where(fr2 > 0, p2, np.nan))

        # Scale energized hours by 60 because each step is 1 minute instead of 1 second
        data = _downsample_cycle_arrays(
            ts_sec, vol_a, active_fr, cur_a, pow_a, active_pr, energized, processing, clock=clock, points=points
        )
        for row in data["rows"]:
            row["x"] = round(row["x"] * 60.0, 2)
            row["low_v_sec"] = int(row["low_v_sec"] * 60)
            row["bad_fr_sec"] = int(row["bad_fr_sec"] * 60)
        if "total_energized_hours" in data.get("summary", {}):
            data["summary"]["total_energized_hours"] = round(data["summary"]["total_energized_hours"] * 60.0, 2)

        return {
            "cycle": cycle,
            "clock": clock,
            "thresholds": {"voltage_low": LOW_VOLTAGE_V, "feed_low": FEED_LOW, "feed_high": FEED_HIGH},
            **data,
        }

    # ---- Unified public API ----
    def catalog(self) -> dict[str, Any]:
        if self.history_index is not None:
            cycles = self._load_site_catalog()
            return {
                "available": bool(cycles),
                "source": "site_history",
                "count": len(cycles),
                "cycles": list(reversed(cycles)),  # newest cycle first
            }
        loaded = self._load_local_catalog()
        if loaded is not None:
            folder, cycles = loaded
            return {
                "available": bool(cycles),
                "source": "local_parquet",
                "folder": folder.name,
                "count": len(cycles),
                "cycles": list(reversed(cycles)),  # newest cycle first
            }
        return {"available": False, "source": "none", "count": 0, "cycles": []}

    def series(self, cycle_id: str, *, clock: str = "energized", points: int = 420) -> dict[str, Any]:
        clock = "calendar" if clock == "calendar" else "energized"
        points = max(60, min(int(points), 800))
        cat = self.catalog()
        target = next((c for c in cat["cycles"] if c["id"] == cycle_id), None)
        if target is None:
            raise KeyError(f"Unknown gun cycle: {cycle_id}")

        if cat["source"] == "site_history":
            wm = int(self.history_index.summary().get("committed_history_id") or 0)
            key = ("site", wm, cycle_id, clock, points)
            if key not in self._series_cache:
                self._series_cache[key] = self._site_series(target, clock=clock, points=points)
            return self._series_cache[key]

        folder = self._local_dir()
        assert folder is not None
        key = ("local", str(folder), cycle_id, clock, points)
        if key not in self._series_cache:
            self._series_cache[key] = self._local_series(folder, target, clock=clock, points=points)
        return self._series_cache[key]
