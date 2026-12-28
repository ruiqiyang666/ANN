"""Background alert-diagnosis pre-warming and short-TTL cache for instant Vega drawer open."""

import os
import threading
import time

from api.chat import status as model_status
from api.agent import loop
from api.agent.prompts import build_system_prompt, default_diagnose_prompt


def alert_signature(live: dict) -> tuple[str, int, int]:
    """Quantize dual-forecast alert state into a stable cache key (0.4 h buckets)."""
    e = live.get("electrode") or {}
    f = live.get("feed") or {}
    ea = bool(e.get("alert_active"))
    fa = bool(f.get("alert_active"))
    state = "both" if (ea and fa) else "voltage" if ea else "feed" if fa else "normal"
    eh = int(round((e.get("remaining_hours") or 0.0) * 2.5))
    fh = int(round((f.get("remaining_hours") or 0.0) * 2.5))
    return (state, eh, fh)


class AlertDiagnosisCache:
    """Thread-safe TTL cache with a lightweight daemon that pre-warms active alert diagnoses."""

    def __init__(self, app, tools, queue, preferred_model: str, ttl_seconds: float = 180.0):
        self._app = app
        self._tools = tools
        self._queue = queue
        self._preferred = preferred_model
        self._ttl = ttl_seconds
        self._lock = threading.Lock()
        self._entries: dict[tuple, dict] = {}
        self._stop = threading.Event()

    def get(self, key: tuple) -> dict | None:
        with self._lock:
            hit = self._entries.get(key)
            if hit and (time.monotonic() - hit["ts"] < self._ttl):
                return dict(hit)
            return None

    def put(self, key: tuple, *, text: str, visuals: list, tools: list, model: str) -> None:
        if not text:
            return
        with self._lock:
            if len(self._entries) >= 8:
                self._entries.clear()
            self._entries[key] = dict(
                ts=time.monotonic(),
                text=text,
                visuals=list(visuals),
                tools=list(tools),
                model=model,
            )

    def start(self) -> None:
        if os.environ.get("PHASE2_DISABLE_PREWARM") == "1":
            return
        threading.Thread(target=self._worker, name="vega-alert-prewarm", daemon=True).start()

    def stop(self) -> None:
        self._stop.set()

    def _worker(self) -> None:
        self._stop.wait(4.0)
        while not self._stop.is_set():
            try:
                live = self._tools.tool_get_dual_forecast_status({"language": "zh"})
                sig = alert_signature(live)
                if sig[0] != "normal":
                    st = model_status()
                    capable = (
                        [m for m in st["models"] if "tools" in loop.capabilities(m)]
                        if st["connected"]
                        else []
                    )
                    if capable and self._queue.status().get("active", 0) == 0:
                        routing = loop.select_models(capable, self._preferred)
                        model = routing["fast_model"]
                        key = (sig, "zh", model)
                        if self.get(key) is None:
                            prompt = default_diagnose_prompt("zh")
                            ctx = {"page": "overview", "language": "zh", "question": prompt}
                            sys_prompt, facts = build_system_prompt(self._app, ctx, "zh")
                            pre = [
                                dict(name="get_dual_forecast_status", arguments={}),
                                dict(name="get_system_health_and_diagnostics", arguments={}),
                                dict(name="draft_inspection_checklist", arguments={"channel": sig[0]}),
                            ]
                            chunks, visuals, tool_evs = [], [], []
                            for ev in loop.run(
                                model,
                                sys_prompt,
                                [{"role": "user", "content": prompt}],
                                self._tools,
                                ctx,
                                think=False,
                                facts=facts,
                                initial_queries=pre,
                            ):
                                if ev.get("type") == "token":
                                    chunks.append(ev.get("text", ""))
                                elif ev.get("type") == "visual":
                                    visuals.append(ev["visual"])
                                elif ev.get("type") == "tool":
                                    tool_evs.append(ev)
                            txt = "".join(chunks).strip()
                            if txt:
                                self.put(key, text=txt, visuals=visuals, tools=tool_evs, model=model)
            except Exception:
                pass
            self._stop.wait(25.0)
