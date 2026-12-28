"""School server replay entrypoint for the unified Phase2 Dashboard.

Mounts the immutable historical PLC snapshot (/assets/snapshot), pre-indexed
instrument archive (/assets/archive + /assets/instrument) so the Data Center
serves complete real data immediately, preserves RBAC accounts (/accounts),
and connects Vega AI to the local Ollama service.
"""

import bisect
from contextlib import closing, contextmanager
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import sqlite3
import sys
import time

os.umask(0o077)
os.environ.setdefault("PHASE2_FIELD_LIVE", "1")
os.environ.setdefault("PHASE2_MODE", "company")
os.environ.setdefault("PHASE2_DISPLAY_TZ", "Asia/Shanghai")
os.environ.setdefault("PHASE2_MODEL_ADAPTER", "mock")

APP = Path(__file__).resolve().parent.parent / "app"
if not APP.is_dir():
    APP = Path("/app/app")
sys.path.insert(0, str(APP))

DATA = Path(os.environ.get("PHASE2_INSTRUMENT_DIR", "/assets/instrument"))
DB = Path(os.environ.get("PHASE2_SNAPSHOT_DB", "/assets/snapshot/plasma2-history-index.sqlite3"))
OLD_INDEX = Path(os.environ.get("PHASE2_ARCHIVE_DIR", "/assets/archive"))
STATE = Path(os.environ.get("PHASE2_STATE_DIR", "/state"))
STATE.mkdir(parents=True, exist_ok=True)

from fastapi.responses import HTMLResponse
import pandas as pd
import uvicorn

from api import field_inference, field_live
from api.agent import routes as agent_routes, site_answers
from api.agent.tools import AgentTools
from api.application import create_app
from api.field_window import FieldWindow
from domain import history_sync
from domain.history_index import HistoryIndex, iso_ms
from domain.real_annotations import annotation_catalog
from domain.real_contract import load_local_rules
from inference.model_interface import environment_meta


class SnapshotIndex(HistoryIndex):
    def __init__(self):
        self.path = DB
        self.archive_key = "plasma2-a"
        self.source_epoch = "1"
        self.equipment_key = "booth2-plasma2"

    @contextmanager
    def connect(self, write=False):
        if write:
            raise RuntimeError("This is an immutable company snapshot")
        with closing(
            sqlite3.connect(
                DB.as_uri() + "?mode=ro&immutable=1",
                uri=True,
                isolation_level=None,
            )
        ) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA query_only=ON")
            yield db


class FrozenSync:
    interval = 1
    state = dict(
        status="学校历史快照",
        detail="固定截止 2026-11-26 16:07:55.200（北京时间）",
        source_max_id=4480136,
    )

    def start(self):
        pass

    def close(self):
        pass


class Recording:
    """Rolling 30-minute real energized spray clip plus causal lookback."""

    start = int(datetime.fromisoformat("2026-11-26T15:38:00+08:00").timestamp())
    end = int(datetime.fromisoformat("2026-11-26T16:07:55+08:00").timestamp())
    warm = 150

    def __init__(self, index):
        self.tags = []
        begin = (self.start - self.warm) * 1000
        with index.connect() as db:
            for tag in db.execute("SELECT tag_id,path FROM tags ORDER BY tag_id"):
                cols = (
                    "SELECT received_ms,history_id,value_json,status_raw "
                    "FROM raw_events INDEXED BY idx_raw_tag_received "
                )
                prior = db.execute(
                    cols + "WHERE tag_id=? AND received_ms<? ORDER BY received_ms DESC,history_id DESC LIMIT 1",
                    (tag["tag_id"], begin),
                ).fetchone()
                rows = list(
                    db.execute(
                        cols + "WHERE tag_id=? AND received_ms>=? AND received_ms<=? ORDER BY received_ms,history_id",
                        (tag["tag_id"], begin, self.end * 1000),
                    )
                )
                if prior:
                    rows.insert(0, prior)
                changes = [
                    (
                        r[0],
                        dict(
                            path=tag["path"],
                            received_at=iso_ms(r[0]),
                            value=json.loads(r[2]),
                            status=r[3],
                        ),
                    )
                    for r in rows
                ]
                self.tags.append(([t for t, _ in changes], [v for _, v in changes]))

    def sample(self, second):
        tags = []
        for times, values in self.tags:
            i = bisect.bisect_right(times, second * 1000) - 1
            if i >= 0:
                tags.append(values[i])
        clock = datetime.fromtimestamp(second, timezone.utc)
        result = field_live.snapshot(
            dict(tags=tags, connection="connected", generated_at=clock.isoformat()),
            clock,
        )
        result.update(source="school_kepware_replay", preview=True)
        return result


class ReplayObserver(field_inference.FieldObserver):
    def start(self):
        self.worker.start()

    def close(self):
        self.stop.set()
        self.worker.join(5)
        self.booth2.close()

    def poll(self):
        try:
            self.run_replay()
        except Exception:
            logging.exception("Replay stopped")
            self.current = dict(
                connected=False,
                source="school_kepware_replay",
                values=[],
                inference=field_inference.waiting("offline", "历史回放已停止"),
            )

    def run_replay(self):
        while not self.stop.is_set():
            self.inference.reset()
            self.inference.gun = None
            self.display_window = FieldWindow()
            if self.models:
                self.models.gun = None
            for second in range(recording.start - recording.warm, recording.end + 1):
                if self.stop.is_set():
                    return
                began = time.monotonic()
                sample = recording.sample(second)
                sample["window"] = self.display_window.observe(sample, second)
                sample["inference"] = self.inference.consume(sample, second)
                if self.models and self.inference.times:
                    frame = pd.DataFrame(self.inference.rows[-61:], columns=self.inference.fields)
                    frame.insert(
                        0,
                        "timestamp",
                        pd.to_datetime(self.inference.times[-61:], unit="s", utc=True),
                    )
                    sample["models"] = self.models.consume(frame, sample["gun_id"])
                if second >= recording.start:
                    self.current = sample
                    self.last_update_monotonic = time.monotonic()
                    self.stop.wait(max(0, 1 - (time.monotonic() - began)))

    def snapshot(self, model: str = "active"):
        result = super().snapshot(model)
        # Ensure dual working-time booth2 outputs are exposed cleanly in school replay mode
        if self.booth2.enabled:
            b2 = self.booth2.current(result, result.get("observer", {}).get("healthy", True))
            if model == "booth2_display":
                result["inference"] = b2
            elif isinstance(result.get("inference"), dict) and b2.get("booth2"):
                result["inference"] = dict(result["inference"], booth2=b2["booth2"])
        adapter_name = getattr(getattr(self.booth2, "_adapter", None), "model_name", "school_replay")
        is_mock = "mock" in str(adapter_name).lower()
        result.update(
            environment_meta(
                "local_replay",
                model_ready=True,
                model_name=adapter_name,
                is_mock_model=is_mock,
            )
        )
        return result


# Deployment adapter: the school instance is a frozen recording + real Data Center, never a live plant.
_live_tool = AgentTools.tool_get_live_status


def replay_status(self, context, model="active"):
    result = _live_tool(self, context, model)
    result.update(
        replay=True,
        source_mode="school_history_replay",
        note="这是学校测试版历史回放帧及实验模型估计，不是公司当前现场。" + result.get("note", ""),
    )
    return result


AgentTools.tool_get_live_status = replay_status
_system = agent_routes._system_prompt


def replay_prompt(app, context, language):
    prompt, facts = _system(app, context, language)
    prompt += (
        "\n此实例为学校测试版（完整真实历史数据中心 + 11月26日历史回放），未连接公司实时产线。"
        "历史统计与数据中心查询均为真实历史实测数据；涉及当前回放画面时请注明为学校测试回放。"
    )
    return prompt, facts


agent_routes._system_prompt = replay_prompt
_answer = site_answers.site_answer


def replay_answer(question, ledger, english=False):
    answer = _answer(question, ledger, english)
    if answer and any(e["data"].get("replay") for e in ledger.records.values() if not e["error"]):
        prefix = (
            "These readings belong to the school historical replay, not the live plant.\n"
            if english
            else "以下为学校测试版历史回放画面的读数和预测，不代表公司当前现场。\n"
        )
        answer = prefix + answer
    return answer


site_answers.site_answer = replay_answer


index = SnapshotIndex()
recording = Recording(index)
history_sync.from_environment = lambda _: (index, FrozenSync())
field_inference.FieldObserver = ReplayObserver

optional_dir = lambda p: Path(p) if Path(p).is_dir() else None
app = create_app(
    Path("/assets/results"),
    DATA,
    suite=True,
    index_output=STATE,
    real28=optional_dir("/assets/real28"),
    electrode=optional_dir("/assets/electrode"),
    life=optional_dir("/assets/life"),
    survival=optional_dir("/assets/survival"),
    research=optional_dir("/assets/research"),
)
app.state.runtime_mode = "local_replay"

# Reuse pre-built historical Parquet archive so Data Center is ready instantaneously.
if (OLD_INDEX / "manifest.json").is_file() and (OLD_INDEX / "events.parquet").is_file():
    archive = app.state.real_data.archive
    archive.cache = OLD_INDEX
    archive.manifest = json.loads((OLD_INDEX / "manifest.json").read_text(encoding="utf-8"))
    archive.events = pd.read_parquet(OLD_INDEX / "events.parquet")
    archive.rules = load_local_rules(DATA)
    archive.annotations = annotation_catalog(DATA, archive.rules)
    archive._status.update(state="ready", message="学校历史实测数据索引就绪")

LABEL = """<script>document.addEventListener('DOMContentLoaded',()=>{
if(self!==top)return;
const n=document.createElement('aside');n.id='local-replay-label';
const css=document.createElement('style');
css.textContent='#local-replay-label{position:fixed;left:50%;bottom:3px;transform:translateX(-50%);z-index:2147483647;pointer-events:none;max-width:calc(100vw - 24px);width:max-content;padding:2px 9px;border-radius:5px;background:var(--ds-inverse-surface,#2f1849);color:var(--ds-inverse-on-surface,#fff);font:400 12px/1.4 system-ui,sans-serif;text-align:center}';
document.head.appendChild(css);
function update(){
  n.hidden=false;
  const en=document.documentElement.lang.startsWith('en');
  const page=document.body.dataset.view||document.documentElement.dataset.page;
  if(page==='data'||page==='real-data'||page==='site-data'){n.hidden=true;return;}
  n.textContent=en?'School test · Real Data Center + Nov 26 replay':'学校测试版 · 真实数据中心 + 11月26日历史回放';
}
update();new MutationObserver(update).observe(document.documentElement,{attributes:true,attributeFilter:['lang']});
new MutationObserver(update).observe(document.body,{attributes:true,attributeFilter:['data-view']});
document.body.appendChild(n);});</script>"""


@app.middleware("http")
async def label_local_preview(request, call_next):
    response = await call_next(request)
    if response.headers.get("content-type", "").startswith("text/html") and response.status_code == 200:
        raw = b"".join([part async for part in response.body_iterator])
        headers = dict(response.headers)
        headers.pop("content-length", None)
        return HTMLResponse(raw.replace(b"</head>", LABEL.encode() + b"</head>", 1), headers=headers)
    return response


if __name__ == "__main__":
    uvicorn.run(
        app,
        host="127.0.0.1",
        port=int(os.environ.get("PHASE2_PORT", "18893")),
        log_level="info",
        access_log=False,
    )
