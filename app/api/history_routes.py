"""Data-centre API over the local index of the plant history (see domain/history_index.py).

Everything here reads the index on the dashboard host; nothing in a request reaches the plant.
Times in responses are UTC milliseconds; the page shows them in `zone`. A request may give a
time with an offset, or without one in the display time zone. Windows are half-open [start, end).
"""

from __future__ import annotations

import csv
import io
import json
import os
from datetime import datetime, timezone

from fastapi import HTTPException, Query
from fastapi.responses import Response

from domain.history_index import HOUR, MINUTE, iso_ms, local_ms, now_ms

MAX_TAGS = 8
CARRY_MS = 6 * HOUR  # a value is carried forward at most this long, and never across a silence of the collector
MAX_SPAN = 62 * 24 * HOUR
EXPORT_ROWS = 200_000
STALE_MS = 5 * MINUTE  # a tag that changed nothing for this long is listed, not judged: silence may be a steady value


def register_history_routes(app, index, sync, observer=None):
    zone = os.environ.get("PHASE2_DISPLAY_TZ", "Asia/Shanghai")

    def moment(text, name):
        try:
            return local_ms(text, zone)
        except (ValueError, TypeError, AttributeError):
            raise HTTPException(422, f"{name}: 无法识别的时间") from None

    def window(start, end, default_ms=HOUR):
        summary = index.summary()
        last = summary["last_ms"]
        if last is None:
            raise HTTPException(409, "历史索引为空：尚未同步到任何记录")
        b = moment(end, "end") if end else last + 1
        a = moment(start, "start") if start else b - default_ms
        if not a < b:
            raise HTTPException(422, "起点必须早于终点")
        if b - a > MAX_SPAN:
            raise HTTPException(422, "时间范围最长 62 天")
        return a, b

    def tag_ids(text, maximum=MAX_TAGS):
        known = index.tag_ids()
        try:
            ids = list(dict.fromkeys(int(v) for v in text.split(",") if v != ""))
        except ValueError:
            raise HTTPException(422, "tags: 需要测点编号") from None
        if not 1 <= len(ids) <= maximum or any(i not in known for i in ids):
            raise HTTPException(422, f"请选择 1–{maximum} 个已登记的测点")
        return ids

    def state():
        """Sync state, index watermark and what the two live sides say, each with its own clock."""
        s, live = index.summary(), dict(sync.state)
        live['poll_seconds'] = getattr(sync, 'interval', 5.0)
        now = now_ms()
        collector = None
        if observer is not None:
            snapshot = observer.snapshot()
            collector = dict(connected=bool(snapshot.get("connected")), inference=(snapshot.get("inference") or {}).get("status"))
        source_max = live.get("source_max_id") if live.get("source_max_id") is not None else s["source_max_id"]
        return dict(
            backend="history", zone=zone, now_ms=now, sync=live,
            index=dict(first_ms=s["first_ms"], last_ms=s["last_ms"], events=s["events"], not_good=s["not_good"], tags=s["tags"],
                       committed_history_id=s["committed_history_id"], source_max_id=source_max,
                       behind=None if source_max is None else max(0, source_max - s["committed_history_id"]),
                       last_success_ms=s["last_success_ms"], aliases=s["aliases"], open_issues=s["open_issues"],
                       map_version=s["map_version"], rules_version=s["rules_version"], archive_key=s["archive_key"]),
            freshness_ms=None if s["last_ms"] is None else now - s["last_ms"], collector=collector)

    @app.get("/api/site/status")
    def status():
        return state()

    @app.get('/api/site/gun-records')
    def gun_history(start: str = None, end: str = None, limit: int = Query(20, ge=1, le=100)):
        from domain.gun_records import gun_records
        a = moment(start,'start') if start else None
        b = moment(end,'end') if end else None
        if a is not None and b is not None and a >= b:
            raise HTTPException(422, '起点必须早于终点')
        return gun_records(index,a,b,limit,zone)

    @app.get("/api/site/overview")
    def overview():
        tags = index.tags()
        now = now_ms()
        for tag in tags:
            tag["quiet_ms"] = None if tag["last_ms"] is None else now - tag["last_ms"]
        current = state()
        last = current["index"]["last_ms"]
        activity = [] if last is None else index.hours(last - 7 * 24 * HOUR, last + 1)
        return dict(current, tags=tags, days=index.days(zone), activity=activity, delays=index.delays())

    @app.get("/api/site/series")
    def series(tags: str, start: str = None, end: str = None, points: int = Query(1200, ge=200, le=4000)):
        a, b = window(start, end)
        ids = tag_ids(tags)
        # Silences are looked for from before the window, so one that began earlier is seen at the left edge.
        silent = [g for g in index.gaps(a - CARRY_MS, b, limit=400)["rows"] if g["end_ms"] > a]
        return dict(start_ms=a, end_ms=b, zone=zone, carry_ms=CARRY_MS, last_ms=index.summary()["last_ms"],
                    series=index.series(ids, a, b, points), silent=silent)

    @app.get("/api/site/events")
    def events(tags: str, start: str = None, end: str = None, quality: str = Query(None, pattern="^(good|uncertain|bad|unknown)$"),
               after: str = Query(None, pattern=r"^\d{1,16}:\d{1,16}$"), limit: int = Query(100, ge=1, le=1000)):
        a, b = window(start, end)
        ids = tag_ids(tags)
        key = None
        if after:
            ms, history_id = (int(v) for v in after.split(":"))
            key = (ms, index.archive_key, history_id)
        page = index.events(ids, a, b, quality, key, limit)
        return dict(start_ms=a, end_ms=b, zone=zone, total=index.count_events(ids, a, b) if quality is None else None, rows=page["rows"],
                    next=None if page["next"] is None else f"{page['next'][0]}:{page['next'][2]}")

    @app.get("/api/site/quality")
    def quality(start: str = None, end: str = None):
        a, b = window(start, end, default_ms=24 * HOUR)
        counts, now = index.tag_counts(a, b), now_ms()
        tags = []
        for tag in index.tags():
            seen = counts.get(tag["tag_id"], dict(events=0, not_good=0))
            quiet = None if tag["last_ms"] is None else now - tag["last_ms"]
            tags.append(dict(tag_id=tag["tag_id"], key=tag["key"], display_name=tag["display_name"], name=tag["name"], unit=tag["unit"],
                             unit_confirmed=tag["unit_confirmed"], events=seen["events"], not_good=seen["not_good"], last_ms=tag["last_ms"],
                             last_quality=tag["last_quality"], quiet_ms=quiet, quiet=quiet is not None and quiet > STALE_MS))
        return dict(start_ms=a, end_ms=b, zone=zone, tags=tags, gaps=index.gaps(a, b), issues=index.issues(), delays=index.delays(now=now),
                    stale_after_ms=STALE_MS)

    @app.get("/api/site/sources")
    def sources():
        s = index.summary()
        return dict(zone=zone, sources=index.sources(), rounds=s["rounds"], archive_key=s["archive_key"], source_epoch=s["source_epoch"],
                    map_version=s["map_version"], rules_version=s["rules_version"], aliases=s["aliases"], export_rows=EXPORT_ROWS,
                    tags=[dict(tag_id=t["tag_id"], key=t["key"], name=t["name"], path=t["path"], node_id=t["node_id"], display_name=t["display_name"],
                               unit=t["unit"], unit_confirmed=t["unit_confirmed"], group=t["group"], events=t["events"], first_ms=t["first_ms"],
                               last_ms=t["last_ms"], last_kind=t["last_kind"]) for t in index.tags()])

    @app.get("/api/site/export")
    def export(tags: str, start: str, end: str):
        a, b = moment(start, "start"), moment(end, "end")
        if not a < b or b - a > MAX_SPAN:
            raise HTTPException(422, "时间范围无效或超过 62 天")
        ids = tag_ids(tags, maximum=40)
        total = index.count_events(ids, a, b)
        if total > EXPORT_ROWS:
            raise HTTPException(422, f"所选范围有 {total:,} 条记录，单次导出上限 {EXPORT_ROWS:,} 条；请缩短时间或减少测点")
        if total == 0:
            raise HTTPException(404, "所选范围没有记录")
        catalogue = {t["tag_id"]: t for t in index.tags()}
        s = index.summary()
        out = io.StringIO()
        # What was asked and how to read the rows travels with the file.
        for line in (f"# Booth2 Plasma2 history export · generated {iso_ms(now_ms())}",
                     f"# window [{iso_ms(a)}, {iso_ms(b)}) on received_at (UTC); display time zone {zone}",
                     f"# tags: {', '.join(catalogue[i]['name'] for i in ids)}",
                     f"# rows: {total}; one row per OPC UA notification as stored; nothing interpolated",
                     f"# index watermark: history id {s['committed_history_id']} of {s['source_max_id']}; mapping {s['map_version']}",
                     "# quality: good / uncertain / bad from the OPC UA status code; `status` is the original text",
                     "# unit_confirmed=0: the unit shown is the dashboard's label, not yet confirmed on site"):
            out.write(line + "\n")
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["history_id", "tag", "field_key", "received_at_utc", "received_at_local", "value", "value_kind", "unit", "unit_confirmed",
                         "quality", "status", "source_timestamp_utc", "ingested_at_utc", "source_id", "source_seq"])
        tz = __import__("zoneinfo").ZoneInfo(zone)
        after = None
        while True:
            page = index.events(ids, a, b, None, after, 5000)
            for r in page["rows"]:
                tag = catalogue[r["tag_id"]]
                local = datetime.fromtimestamp(r["received_ms"] / 1000, timezone.utc).astimezone(tz).isoformat(timespec="milliseconds")
                value = r["value"] if isinstance(r["value"], (int, float, str)) or r["value"] is None else json.dumps(r["value"], ensure_ascii=False)
                writer.writerow([r["history_id"], tag["name"], tag["key"] or "", iso_ms(r["received_ms"]), local, "" if value is None else value,
                                 r["kind"], tag["unit"] or "", int(tag["unit_confirmed"]), r["quality"], r["status"], iso_ms(r["source_ms"]) or "",
                                 iso_ms(r["ingested_ms"]) or "", r["source_id"], r["source_seq"]])
            after = page["next"]
            if after is None:
                break
        name = f"plasma2-history-{iso_ms(a)[:19].replace(':', '')}-{iso_ms(b)[:19].replace(':', '')}.csv"
        return Response(out.getvalue().encode("utf-8-sig"), media_type="text/csv",
                        headers={"Content-Disposition": f'attachment; filename="{name}"', "Cache-Control": "no-store"})
