"""Build the research model's chronological inputs from the read-only company index."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys
import tempfile

import numpy as np
import pandas as pd


def observed_cycle(db, archive, gun, cutoff):
    """Pair the current PLC registration with a subsequent observed hours reset."""
    tags = dict(db.execute("SELECT name,tag_id FROM tags"))
    if not {"Gun_ID.DATA", "Gun_Hours"} <= tags.keys():
        return None
    query = ("SELECT history_id,received_ms,value_json,quality FROM raw_events "
             "WHERE tag_id=? AND archive_key=? AND received_ms<=? ORDER BY received_ms,history_id")
    previous = change = None
    for event, stamp, value, quality in db.execute(query, (tags["Gun_ID.DATA"], archive, cutoff)):
        value = json.loads(value)
        if quality != "good" or not isinstance(value, str) or not value.strip():
            continue
        value = value.strip()
        if previous is not None and value != previous:
            change = (event, stamp)
        previous = value
    if not change or previous != gun:
        return None
    before = db.execute("SELECT numeric_value,quality FROM raw_events WHERE tag_id=? AND archive_key=? "
                        "AND received_ms<? ORDER BY received_ms DESC,history_id DESC LIMIT 1",
                        (tags["Gun_Hours"], archive, change[1])).fetchone()
    last = before[0] if before and before[1] == "good" else None
    reset = None
    for event, stamp, value, quality in db.execute(
        "SELECT history_id,received_ms,numeric_value,quality FROM raw_events WHERE tag_id=? AND archive_key=? "
        "AND received_ms BETWEEN ? AND ? ORDER BY received_ms,history_id",
        (tags["Gun_Hours"], archive, change[1], cutoff)
    ):
        if quality != "good" or value is None:
            last = None
            continue
        if last is not None and last > value and 0 <= value <= 1e-6:
            if reset or stamp-change[1] > 4*3600_000:
                return None
            reset = (event, stamp)
        last = value
    return reset


class ReceiptGrid:
    """Emit each whole second only after its receipt-time watermark has closed."""
    def __init__(self, fields, tag_map, start):
        self.fields = fields
        self.mapping = {tag:fields.index(key) for tag,key in tag_map.items() if key in fields}
        self.event = start[0]-1
        self.next_ms = (start[1]+999)//1000*1000
        self.last_ms = None
        self.segment = 0
        self.held = np.full(len(fields), np.nan, dtype="float32")
        self.parts = []
        self.revision = 0
        self.stream = None

    def append(self, events, cutoff):
        rows, times, segments = [], [], []
        for event, stamp, tag, value, quality, source, epoch in events:
            if stamp > cutoff:
                break
            self.event = event
            stream = (source, epoch)
            if self.last_ms is not None and stamp < self.last_ms:
                # Invalidate the overlapping part of the old clock. Rebuild product caches.
                boundary = (stamp+999)//1000*1000
                self.parts = [part[part.index < boundary] for part in self.parts if part.index[0] < boundary]
                while times and times[-1] >= boundary:
                    times.pop(); rows.pop(); segments.pop()
                self.next_ms = (self.last_ms//1000+1)*1000
                self.segment += 1
                self.held[:] = np.nan
                self.revision += 1
                continue
            if self.last_ms is not None:
                while self.next_ms < stamp and self.next_ms-self.last_ms <= 5000:
                    times.append(self.next_ms)
                    segments.append(self.segment)
                    rows.append(self.held.copy())
                    self.next_ms += 1000
            if self.last_ms is None or stamp-self.last_ms > 5000 or stream != self.stream:
                self.segment += 1
                self.next_ms = max(self.next_ms, (stamp+999)//1000*1000)
                self.held[:] = np.nan
            self.last_ms, self.stream = stamp, stream
            if tag in self.mapping:
                self.held[self.mapping[tag]] = value if quality == "good" and value is not None else np.nan
        if rows:
            part = pd.DataFrame(np.stack(rows), columns=self.fields, index=np.array(times,dtype="int64"))
            part["segment_id"] = np.asarray(segments,dtype="int32")
            self.parts.append(part)

    def frame(self, cycle):
        if not self.parts:
            return pd.DataFrame()
        frame = pd.concat(self.parts)
        if len(self.parts) > 160:
            self.parts = [frame]
        frame = frame.copy(deep=False)
        frame["timestamp"] = pd.to_datetime(frame.index, unit="ms", utc=True).tz_convert("Asia/Shanghai").tz_localize(None).astype("datetime64[ns]")
        frame["cycle_id"], frame["source"] = cycle, "plc"
        return frame.reset_index(drop=True)


class PreparedHistory:
    def __init__(self, package, pool):
        refs = package/"integration_reference"
        sys.path[:0] = [str(path) for path in (package, refs/"历史CSV标注", refs/"联合数据构建", refs/"工况特征", refs)]
        from board_model import BoardModel
        from prepare_dataset import decision_features
        from prepare_features import cycle_features
        from new_products import reconstruct
        self.anchors, self.features, self.reconstruct = decision_features, cycle_features, reconstruct
        self.rules = json.loads((refs/"历史CSV标注/config.json").read_text("utf-8-sig"))
        self.schema = json.loads((package/"input_schema.json").read_bytes())["files"]
        self.fields = list(self.schema["context/seconds.parquet"]["columns"])[4:]
        self.pool = pool
        for name in ("replay","context"):
            (pool/name).mkdir(exist_ok=True, parents=True)
        self.model = BoardModel(pool=pool)
        self.completed = {}

    def product_block(self, seconds, stamps, left, right):
        # Fully valid products last at most 85 s. Include their boundaries and turnaround samples.
        margin = self.rules["standard_duration_max"] + self.rules["turnaround_max_seconds"] + 8
        a,b = stamps.searchsorted([left-margin,right+margin], side="left")
        s = seconds.iloc[a:b].copy()
        if s.empty or not (s.Station_1.abs().gt(50)|s.Station_2.abs().gt(50)).any():
            return None
        s["stream_ok"] = True
        try:
            products = self.reconstruct(s,self.rules)
        except ValueError as exc:
            if str(exc) == "No PLC product candidates found":
                return None
            raise
        products = products[products.label_valid.eq(1)].copy()
        products["effective_available_at"] = pd.concat([products.label_available_at,products.end + pd.Timedelta(seconds=5)],axis=1).max(axis=1)
        pub = products.effective_available_at.to_numpy(dtype="datetime64[s]").astype("int64")
        products = products[(pub>=left)&(pub<right)].copy()
        segment = s.set_index("timestamp").segment_id
        known = segment.reindex(products.effective_available_at).to_numpy()
        products["history_eligible"] = known==products.segment_id.to_numpy()
        products["product_id"] = products.start.dt.strftime("%Y%m%d%H%M%S")+"-S"+products.station.astype(str)
        products["split"] = "field"
        return products

    def products(self, seconds):
        stamps = seconds.timestamp.to_numpy(dtype="datetime64[s]").astype("int64")
        step = 900
        parts = []
        for bucket in np.unique(stamps//step):
            if bucket in self.completed:
                product = self.completed[bucket]
            else:
                lo,hi = int(bucket)*step,(int(bucket)+1)*step
                product = self.product_block(seconds,stamps,lo,hi)
                if hi+5 <= stamps[-1]:
                    self.completed[bucket] = product
            if product is not None and len(product):
                parts.append(product)
        columns = self.schema["context/products.parquet"]["columns"]
        products = pd.concat(parts,ignore_index=True) if parts else pd.DataFrame(columns=columns)
        return products.reindex(columns=columns).astype(columns)

    def predict(self, seconds, cycle, cutoff):
        ix,base = self.anchors(seconds,self.fields)
        if not len(ix):
            return {"status":"idle"}
        raw = self.features(seconds,base)
        raw["cycle_id"] = cycle
        tables = {"replay/X_all_10s.parquet":raw,"context/seconds.parquet":seconds,
                  "context/products.parquet":self.products(seconds)}
        for name,frame in tables.items():
            columns = self.schema[name]["columns"]
            frame.loc[:,list(columns)].astype(columns).to_parquet(self.pool/name,index=False)
        board = self.model.predict(cycle=cycle,as_of=cutoff)
        return {"status":"paused_stale" if board["stale"] else "ok","booth2":board,
                "timestamp":board["last_processing_at"]}


class SiteForecast:
    def __init__(self, package):
        self.scratch = tempfile.TemporaryDirectory(prefix="booth2-live-")
        self.prepared = PreparedHistory(package,Path(self.scratch.name))
        self.identity = self.grid = None

    def run(self, database, archive, gun, cutoff):
        with closing(sqlite3.connect(Path(database).resolve().as_uri()+"?mode=ro",uri=True,timeout=5)) as db:
            db.execute("PRAGMA query_only=ON")
            db.execute("BEGIN")
            limits = db.execute("SELECT committed_history_id FROM ingest_cursor WHERE archive_key=?",(archive,)).fetchone()
            if not limits or not limits[0]:
                return {"status":"waiting_history"}
            last = db.execute("SELECT received_ms FROM raw_events WHERE archive_key=? AND history_id<=? ORDER BY history_id DESC LIMIT 1",
                              (archive,limits[0])).fetchone()
            if not last or cutoff-last[0]>30000:
                return {"status":"history_delayed"}
            start = observed_cycle(db,archive,gun,cutoff)
            if start is None:
                return {"status":"waiting_cycle"}
            identity = (archive,gun,*start)
            if identity!=self.identity or self.grid.event>limits[0]:
                tags = dict(db.execute("SELECT tag_id,canonical_key FROM tags WHERE canonical_key IS NOT NULL"))
                self.grid = ReceiptGrid(self.prepared.fields,tags,start)
                self.prepared.completed.clear()
                self.identity = identity
            revision = self.grid.revision
            events = db.execute("SELECT history_id,received_ms,tag_id,numeric_value,quality,source_id,source_epoch FROM raw_events "
                               "WHERE archive_key=? AND history_id>? AND history_id<=? ORDER BY history_id",
                               (archive,self.grid.event,limits[0]))
            while batch:=events.fetchmany(32768):
                self.grid.append(batch,cutoff)
                if self.grid.event < batch[-1][0]:
                    break
            if self.grid.revision != revision:
                self.prepared.completed.clear()
        cycle = f"PLC-{gun}-{start[0]}"
        s = self.grid.frame(cycle)
        if s.empty:
            return {"status":"waiting_history"}
        asof = pd.to_datetime(cutoff,unit="ms",utc=True).tz_convert("Asia/Shanghai")
        answer = self.prepared.predict(s,cycle,asof)
        answer["cycle_origin"] = "plc_registration_and_hours_reset"
        return answer


_site = None


def predict_field(package, database, archive, gun, cutoff):
    global _site
    import torch  # Load the native torch runtime before the delivery imports.
    if _site is None:
        _site = SiteForecast(Path(package))
    return _site.run(database,archive,gun,cutoff)
