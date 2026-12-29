"""High-level Vega AgentService wiring provider, SQLite sessions, tools, runtime, prewarm, and briefing."""

from __future__ import annotations

import json
import os
import pathlib
import re
import secrets
import threading
import time
from typing import Any

import anyio
from fastapi import HTTPException, Request
from fastapi.responses import StreamingResponse
from starlette.concurrency import run_in_threadpool

from agent.memory import SessionStore
from agent.provider import LLMProvider, configured_provider
from agent.registry import ToolRegistry
from agent.runtime import AgentRunner
from api.agent.control import Interrupted, configured_queue, events
from api.agent.conversation import QueryMemory, followup_tool, instruction, resolve_followup, scope_tool
from api.agent.evidence import causal_claims
from api.agent.intent_router import route_initial_query
from api.agent.prewarm import alert_signature
from api.agent.prompts import DEVICES, build_system_prompt, default_diagnose_prompt
from api.agent.tools import FIELDS
from api.agent import grounding
from domain.briefing import briefing as compute_briefing

NOTE_PROMPT_ZH = (
    "你是 Vega，等离子喷涂产线看板的数据助手。下面是程序从实测数据统计出的最新一天简报（JSON）。"
    "用 2–3 句简洁中文给班组长写一段提示：先说这一天总体情况（带电时长与近几日对比），再点出最值得关注的一两个问题。"
    "只能使用 JSON 里的数字和日期，不要编造原因，不要提剩余寿命或预测，不要使用列表、标题或表情符号。"
)
NOTE_PROMPT_EN = (
    "You are Vega, the data assistant of a plasma-spray line dashboard. Below is a program-computed "
    "briefing of the latest instrument day (JSON). Write 2–3 concise sentences for the shift lead: "
    "overall picture first (energized hours vs recent days), then the one or two issues most worth attention. "
    "Use only numbers and dates from the JSON; do not invent causes or predictions; no lists, headings or emoji."
)


def _encode(event: dict[str, Any]) -> str:
    return json.dumps(event, ensure_ascii=False, default=str) + "\n"


def _clean_history(messages):
    if not isinstance(messages, list) or not 1 <= len(messages) <= 24:
        raise HTTPException(422, "每次对话最多24条消息。")
    clean = []
    for m in messages:
        if (
            not isinstance(m, dict)
            or m.get("role") not in ("user", "assistant")
            or not isinstance(m.get("content"), str)
            or len(m["content"]) > 6000
        ):
            raise HTTPException(422, "消息格式不正确。")
        clean.append({"role": m["role"], "content": m["content"]})
    if clean[-1]["role"] != "user":
        raise HTTPException(422, "最后一条消息必须是问题。")
    return clean


def _clean_context(raw):
    raw = raw if isinstance(raw, dict) else {}

    def text(value, limit=40):
        return value if isinstance(value, str) and len(value) <= limit else None

    context = {"scope": "equipment" if raw.get("device_id") in DEVICES else "real"}
    if context["scope"] == "equipment":
        context["device_id"] = raw["device_id"]
        session = raw.get("session_id")
        context["session_id"] = (
            session if isinstance(session, str) and re.fullmatch(r"[a-f0-9]{32}", session) else None
        )
        context["simulation_model"] = (
            raw.get("simulation_model") if raw.get("simulation_model") in ("active", "baseline") else "active"
        )
        plans = raw.get("maintenance_plans")
        context["maintenance_plans"] = plans if isinstance(plans, list) and len(plans) <= 20 else []
    context["source"] = text(raw.get("source"), 120)
    context["time"] = text(raw.get("time"), 19)
    view = raw.get("data_view") if isinstance(raw.get("data_view"), dict) else {}
    fields = view.get("fields") if isinstance(view.get("fields"), list) else []
    context["data_view"] = {
        "start": text(view.get("start"), 19),
        "end": text(view.get("end"), 19),
        "fields": [f for f in fields if f in FIELDS][:6],
    }
    context["page"] = text(raw.get("page"), 20)
    return context


def _resolve_session_db_path(app) -> pathlib.Path | None:
    explicit = os.environ.get("PHASE2_AGENT_SESSION_DB", "").strip()
    if explicit:
        return pathlib.Path(explicit)
    cache_dir = getattr(app.state.real_data, "cache_dir", None)
    if cache_dir:
        return pathlib.Path(cache_dir).parent / "vega_sessions.sqlite3"
    return None


class AgentService:
    """Unified Vega Agent service managing provider, multi-turn SQLite memory, tools, and prewarm."""

    def __init__(self, app, provider: LLMProvider | None = None):
        self.app = app
        self.provider = provider or configured_provider()
        self.registry = ToolRegistry(app)
        self.runner = AgentRunner(self.provider, self.registry, app=app)
        self.queue = configured_queue()
        self.query_memory = QueryMemory()
        self.sessions = SessionStore(_resolve_session_db_path(app))
        self.preferred = self.provider.preferred_model or "qwen3.5:9b"

        # Pre-warm diagnosis cache
        self._diag_lock = threading.Lock()
        self._diag_cache: dict[tuple, dict[str, Any]] = {}
        self._diag_ttl = 180.0
        self._prewarm_stop = threading.Event()
        self._briefing_notes: dict[tuple, dict[str, Any]] = {}

    def _owner_id(self, request: Request) -> str:
        auth = getattr(request.state, "auth", None)
        if auth and isinstance(auth.get("user"), dict) and auth["user"].get("id"):
            return str(auth["user"]["id"])
        return "local-anonymous"

    def _capable_models(self) -> tuple[dict[str, Any], list[str], dict[str, Any]]:
        state = self.provider.status()
        capable = (
            [m for m in state["models"] if "tools" in self.provider.capabilities(m)]
            if state["connected"]
            else []
        )
        routing = self.provider.select_models(capable, self.preferred)
        return state, capable, routing

    def _get_diag_cache(self, key: tuple) -> dict[str, Any] | None:
        with self._diag_lock:
            hit = self._diag_cache.get(key)
            if hit and (time.monotonic() - hit["ts"] < self._diag_ttl):
                return dict(hit)
            return None

    def _put_diag_cache(self, key: tuple, *, text: str, visuals: list, tools: list, model: str) -> None:
        if not text:
            return
        with self._diag_lock:
            if len(self._diag_cache) >= 8:
                self._diag_cache.clear()
            self._diag_cache[key] = {
                "ts": time.monotonic(),
                "text": text,
                "visuals": list(visuals),
                "tools": list(tools),
                "model": model,
            }

    def start_prewarm(self) -> None:
        if os.environ.get("PHASE2_DISABLE_PREWARM") == "1":
            return
        threading.Thread(target=self._prewarm_worker, name="vega-agent-prewarm", daemon=True).start()

    def stop_prewarm(self) -> None:
        self._prewarm_stop.set()

    def _prewarm_worker(self) -> None:
        self._prewarm_stop.wait(4.0)
        while not self._prewarm_stop.is_set():
            try:
                live = self.registry.backend.tool_get_dual_forecast_status({"language": "zh"})
                sig = alert_signature(live)
                if sig[0] != "normal":
                    _, capable, routing = self._capable_models()
                    if capable and self.queue.status().get("active", 0) == 0:
                        model = routing["fast_model"]
                        key = (sig, "zh", model)
                        if self._get_diag_cache(key) is None:
                            prompt = default_diagnose_prompt("zh")
                            ctx = {"page": "overview", "language": "zh", "question": prompt}
                            sys_prompt, facts = build_system_prompt(self.app, ctx, "zh")
                            pre = [
                                {"name": "get_dual_forecast_status", "arguments": {}},
                                {"name": "get_system_health_and_diagnostics", "arguments": {}},
                                {"name": "draft_inspection_checklist", "arguments": {"channel": sig[0]}},
                            ]
                            chunks, vis_list, tool_evs = [], [], []
                            for ev in self.runner.run(
                                model=model,
                                system_prompt=sys_prompt,
                                history=[{"role": "user", "content": prompt}],
                                context=ctx,
                                think=False,
                                facts=facts,
                                initial_queries=pre,
                            ):
                                if ev.get("type") == "token":
                                    chunks.append(ev.get("text", ""))
                                elif ev.get("type") == "visual":
                                    vis_list.append(ev["visual"])
                                elif ev.get("type") == "tool":
                                    tool_evs.append(ev)
                            self._put_diag_cache(
                                key,
                                text="".join(chunks).strip(),
                                visuals=vis_list,
                                tools=tool_evs,
                                model=model,
                            )
            except Exception:
                pass
            self._prewarm_stop.wait(25.0)

    def register_routes(self) -> None:
        app = self.app
        app.state.agent_service = self
        app.router.add_event_handler("startup", self.start_prewarm)
        app.router.add_event_handler("shutdown", self.stop_prewarm)

        @app.get("/api/agent/status")
        async def agent_status():
            from domain.knowledge_base import list_catalog

            state, capable, routing = await run_in_threadpool(self._capable_models)
            default = routing["fast_model"] or (capable[0] if capable else None)
            store = app.state.real_data
            data = None
            if store.status()["ready"]:
                manifest = store.manifest
                data = dict(
                    start=manifest["start"],
                    end=manifest["end"],
                    files=manifest["file_count"],
                    hours=round(manifest["totals"]["rows"] / 3600, 1),
                )
            return dict(
                connected=bool(capable),
                provider=self.provider.kind,
                mode="company_live"
                if getattr(app.state, "field_observer", None) is not None
                else getattr(app.state, "runtime_mode", "historical"),
                service_running=state["service_running"],
                models=capable,
                default_model=default,
                fast_model=routing["fast_model"],
                deep_model=routing["deep_model"],
                model_profiles=routing["profiles"],
                kb_count=len(list_catalog()),
                endpoint=state["endpoint"],
                message=state["message"]
                if capable or not state["connected"]
                else "已连接，但没有支持工具调用的模型",
                tools=[s["function"]["name"] for s in self.registry.specs({"scope": "equipment"})],
                tool_domains=self.registry.catalog({"scope": "equipment"}),
                data=data,
                queue=self.queue.status(),
                version=os.environ.get("PHASE2_VERSION", "development"),
            )

        @app.get("/api/agent/kb")
        async def agent_kb(q: str = "", category: str = "all", language: str = "zh"):
            from domain.knowledge_base import list_catalog, search_knowledge

            lang = "en" if language == "en" else "zh"
            entries = (
                search_knowledge(q, category=category, limit=7, language=lang)
                if q.strip()
                else list_catalog(language=lang)
            )
            return dict(offline=True, count=len(entries), entries=entries)

        @app.get("/api/agent/readiness")
        async def agent_readiness(request: Request):
            state, capable, routing = await run_in_threadpool(self._capable_models)
            data = app.state.real_data.status()
            return dict(
                app=True,
                ready=bool(capable and data["ready"]),
                data_index=data,
                model_service=state["service_running"],
                model=routing["fast_model"] or self.preferred,
                provider=self.provider.kind,
                model_tools=bool(capable),
                queue=self.queue.status(),
                version=os.environ.get("PHASE2_VERSION", "development"),
                port=request.url.port,
            )

        # ---- Persistent multi-turn session endpoints ----
        @app.get("/api/agent/sessions")
        async def list_sessions(request: Request, limit: int = 20):
            owner = self._owner_id(request)
            items = await run_in_threadpool(self.sessions.list_sessions, owner, limit)
            return dict(sessions=items)

        @app.get("/api/agent/sessions/{session_id}")
        async def get_session(session_id: str, request: Request):
            owner = self._owner_id(request)
            data = await run_in_threadpool(self.sessions.get_session, session_id, owner)
            if not data:
                raise HTTPException(404, "会话不存在。")
            return data

        @app.delete("/api/agent/sessions/{session_id}")
        async def delete_session(session_id: str, request: Request):
            owner = self._owner_id(request)
            ok = await run_in_threadpool(self.sessions.delete_session, session_id, owner)
            return dict(deleted=ok)

        @app.post("/api/agent/cancel")
        async def cancel_chat(request: Request):
            body = await request.json()
            key = body.get("request_id") if isinstance(body, dict) else None
            if not isinstance(key, str) or not re.fullmatch(r"[a-f0-9]{32}", key):
                raise HTTPException(422, "请求编号无效。")
            job = self.queue.jobs.get(key)
            auth = getattr(request.state, "auth", None)
            if job and auth and getattr(job, "auth_owner", None) != auth["user"]["id"]:
                raise HTTPException(403, "permission_denied")
            if job:
                job.stop()
            return dict(cancelled=bool(job))

        @app.post("/api/agent/chat")
        async def agent_chat(request: Request):
            body = await request.json()
            if not isinstance(body, dict):
                raise HTTPException(422, "请求必须为 JSON 对象")
            history = _clean_history(body.get("messages"))
            context = _clean_context(body.get("context"))
            owner = self._owner_id(request)
            auth = getattr(request.state, "auth", None)
            if auth:
                context["auth_user"] = auth["user"]["id"]
            context["question"] = history[-1]["content"]
            context["language"] = "en" if body.get("language") == "en" else "zh"

            session_id = body.get("session_id")
            if not isinstance(session_id, str) or not (8 <= len(session_id) <= 64):
                session_id = None

            key = body.get("request_id") or secrets.token_hex(16)
            if not isinstance(key, str) or not re.fullmatch(r"[a-f0-9]{32}", key):
                raise HTTPException(422, "请求编号无效。")

            state, capable, routing = await run_in_threadpool(self._capable_models)
            think_flag = body.get("think") is True
            requested_model = body.get("model")
            if requested_model in (None, "", "auto"):
                model = routing["deep_model"] if think_flag else routing["fast_model"]
            else:
                model = requested_model
            if not state["connected"] or model not in state["models"]:
                raise HTTPException(503 if not state["connected"] else 422, "请选择已连接的本地模型。")
            if model not in capable:
                raise HTTPException(422, "该模型不支持工具调用，请换一个模型。")

            system_prompt, facts = await run_in_threadpool(
                build_system_prompt, app, context, body.get("language")
            )

            # Inject persistent multi-turn SQLite session context + short-term follow-up memory
            mem_hint = await run_in_threadpool(self.sessions.format_memory_hint, session_id, owner)
            if mem_hint:
                system_prompt += mem_hint

            fingerprint = (app.state.real_data.manifest or {}).get("fingerprint")
            prior = self.query_memory.get(body.get("continuation"), context, fingerprint)
            resolved = resolve_followup(history[-1]["content"], prior)
            if resolved:
                system_prompt += instruction(resolved)
            initial_query = followup_tool(history[-1]["content"], resolved) or scope_tool(
                history[-1]["content"]
            )
            initial_query = route_initial_query(app, history[-1]["content"]) or initial_query
            initial_queries = [initial_query] if initial_query else []

            try:
                job = self.queue.reserve(key)
                if auth:
                    job.auth_owner = auth["user"]["id"]
            except ValueError as exc:
                raise HTTPException(
                    409 if str(exc) == "duplicate" else 429,
                    "请求已存在。" if str(exc) == "duplicate" else "AI 请求队列已满，请稍后重试。",
                )

            def produce():
                return self.runner.run(
                    model=model,
                    system_prompt=system_prompt,
                    history=history,
                    context=context,
                    think=think_flag,
                    facts=facts,
                    job=job,
                    initial_queries=initial_queries,
                )

            async def stream():
                bridge = None
                seen_tokens: list[str] = []
                seen_visuals: list[dict[str, Any]] = []
                try:
                    yield _encode(dict(type="queued", request_id=key, **self.queue.status()))
                    await self.queue.acquire(job)
                    yield _encode(dict(type="running", timeout_seconds=job.timeout, model=model))
                    bridge = events(job, produce)
                    async for event in bridge:
                        if auth and not await run_in_threadpool(
                            app.state.accounts.session,
                            request.cookies.get(os.environ.get("PHASE2_AUTH_COOKIE", "phase2_session_18893")),
                        ):
                            job.stop("cancelled")
                            raise Interrupted("cancelled")
                        if event.get("type") == "token":
                            seen_tokens.append(event.get("text", ""))
                        elif event.get("type") == "visual":
                            seen_visuals.append(event["visual"])
                        elif event.get("type") == "done":
                            if context.get("last_query"):
                                event["continuation"] = self.query_memory.put(
                                    context, fingerprint, context["last_query"]
                                )
                            # Persist turn to SQLite session store
                            reply_txt = "".join(seen_tokens).strip()
                            if reply_txt:
                                saved_sid = await run_in_threadpool(
                                    lambda: self.sessions.append_turn(
                                        session_id or secrets.token_hex(12),
                                        owner,
                                        user_text=history[-1]["content"],
                                        assistant_text=reply_txt,
                                        visuals=seen_visuals,
                                        model=model,
                                        tool_context=context.get("session_tool_context"),
                                    )
                                )
                                event["session_id"] = saved_sid
                        yield _encode(event)
                except Interrupted as exc:
                    reason = str(exc)
                    message = {
                        "timeout": "本次查询已超时，请缩小时间段后重试。",
                        "queue_timeout": "等待模型超时，请稍后重试。",
                        "cancelled": "已停止生成。",
                    }.get(reason, "请求已结束。")
                    yield _encode(dict(type="error", message=message, reason=reason))
                finally:
                    job.stop()
                    with anyio.CancelScope(shield=True):
                        if bridge:
                            await bridge.aclose()
                        self.queue.release(job)

            return StreamingResponse(
                stream(),
                media_type="application/x-ndjson",
                headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
            )

        @app.post("/api/agent/diagnose")
        async def agent_diagnose(request: Request):
            body = await request.json()
            if not isinstance(body, dict):
                raise HTTPException(422, "请求必须为 JSON 对象")
            lang = "en" if body.get("language") == "en" else "zh"
            channel = str(body.get("channel") or "auto").lower()
            if channel not in ("auto", "voltage", "feed", "both"):
                channel = "auto"
            context = _clean_context(body.get("context"))
            context["language"] = lang
            auth = getattr(request.state, "auth", None)
            if auth:
                context["auth_user"] = auth["user"]["id"]
            custom_prompt = str(body.get("prompt") or "").strip()[:1500] or default_diagnose_prompt(lang)
            context["question"] = custom_prompt
            pre_queries = [
                {"name": "get_dual_forecast_status", "arguments": {}},
                {"name": "get_system_health_and_diagnostics", "arguments": {}},
                {"name": "draft_inspection_checklist", "arguments": {"channel": channel}},
            ]
            _, capable, routing = await run_in_threadpool(self._capable_models)

            # Graceful deterministic offline fallback when local LLM is offline
            if not capable:
                results = await run_in_threadpool(self.registry.execute_batch, pre_queries, context)
                by_name = {r.name: r for r in results}
                live = by_name["get_dual_forecast_status"].result
                health = by_name["get_system_health_and_diagnostics"].result
                draft = by_name["draft_inspection_checklist"].result

                async def offline_stream():
                    seen_vis_kinds = set()
                    for tr in results:
                        yield _encode(dict(type="tool", name=tr.name, arguments=tr.arguments, ok=tr.ok, seconds=tr.elapsed))
                        if tr.visual and tr.visual.get("kind") not in seen_vis_kinds:
                            seen_vis_kinds.add(tr.visual["kind"])
                            yield _encode(dict(type="visual", visual=tr.visual))
                    elec = live.get("electrode") or {}
                    feed = live.get("feed") or {}
                    m_tag = f"（{live['model_name']}）" if live.get("model_name") else ""
                    e_iv = elec.get("interval_25_75_hours")
                    e_iv_zh = f"，25%–75% 区间 {e_iv[0]}–{e_iv[1]} 小时" if isinstance(e_iv, list) and len(e_iv) == 2 else ""
                    e_iv_en = f", IQR {e_iv[0]}–{e_iv[1]} h" if isinstance(e_iv, list) and len(e_iv) == 2 else ""
                    e_rk = f"，150m 风险 {elec['risk_150m_pct']}%" if elec.get("risk_150m_pct") is not None else ""
                    f_rk = f"，150m 风险 {feed['risk_150m_pct']}%" if feed.get("risk_150m_pct") is not None else ""
                    if lang == "en":
                        lines = [
                            f"- Electrode working life ({live.get('model_name') or 'active'}): {elec.get('remaining_hours') if elec.get('remaining_hours') is not None else '—'} h{e_iv_en} ({'Alert' if elec.get('alert_active') else 'Normal'})",
                            f"- Time to feed anomaly: {feed.get('remaining_hours') if feed.get('remaining_hours') is not None else '—'} h ({'Alert' if feed.get('alert_active') else 'Normal'})",
                            f"- System: collector={'ok' if health['collector']['connected'] else 'offline'}, data center={'ready' if health['data_index']['ready'] else 'pending'}",
                            "",
                            "**On-site checks:**",
                        ]
                    else:
                        lines = [
                            f"- 电极剩余带电时间{m_tag}：{elec.get('remaining_hours') if elec.get('remaining_hours') is not None else '—'} 小时{e_iv_zh}{e_rk}（{'预警' if elec.get('alert_active') else '正常'}）",
                            f"- 距送粉异常时间：{feed.get('remaining_hours') if feed.get('remaining_hours') is not None else '—'} 小时{f_rk}（{'预警' if feed.get('alert_active') else '正常'}）",
                            f"- 系统状态：采集{'正常' if health['collector']['connected'] else '未连接'}，数据中心{'就绪' if health['data_index']['ready'] else '未就绪'}",
                            "",
                            "**现场优先检查：**",
                        ]
                    for g in draft.get("checklists") or []:
                        for item in (g.get("checklist") or [])[:2]:
                            lines.append(f"- {item}")
                    yield _encode(dict(type="token", text="\n".join(lines)))
                    yield _encode(dict(type="done", model="offline_rules", tool_calls=len(results), revised=False, seconds=0.05, response_mode="offline_checklist"))

                return StreamingResponse(
                    offline_stream(),
                    media_type="application/x-ndjson",
                    headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
                )

            think_flag = body.get("think") is True
            req_model = body.get("model")
            model = (
                req_model
                if req_model in capable
                else (routing["deep_model"] if think_flag else routing["fast_model"])
            )

            cache_key = None
            if not think_flag and not str(body.get("prompt") or "").strip():
                live_now = await run_in_threadpool(self.registry.backend.tool_get_dual_forecast_status, context)
                cache_key = (alert_signature(live_now), lang, model)
                cached_entry = self._get_diag_cache(cache_key)
                if cached_entry is not None:
                    async def cached_stream():
                        for tv in cached_entry["tools"]:
                            yield _encode(tv)
                        for vv in cached_entry["visuals"]:
                            yield _encode(dict(type="visual", visual=vv))
                        yield _encode(dict(type="token", text=cached_entry["text"]))
                        yield _encode(
                            dict(
                                type="done",
                                model=cached_entry["model"],
                                tool_calls=len(cached_entry["tools"]),
                                revised=False,
                                seconds=0.02,
                                cached=True,
                            )
                        )

                    return StreamingResponse(
                        cached_stream(),
                        media_type="application/x-ndjson",
                        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
                    )

            system_prompt, facts = await run_in_threadpool(build_system_prompt, app, context, lang)
            key = body.get("request_id") or secrets.token_hex(16)
            if not isinstance(key, str) or not re.fullmatch(r"[a-f0-9]{32}", key):
                key = secrets.token_hex(16)
            try:
                job = self.queue.reserve(key)
                if auth:
                    job.auth_owner = auth["user"]["id"]
            except ValueError as exc:
                raise HTTPException(429, "AI 请求队列已满，请稍后重试。") from exc

            def produce():
                return self.runner.run(
                    model=model,
                    system_prompt=system_prompt,
                    history=[{"role": "user", "content": custom_prompt}],
                    context=context,
                    think=think_flag,
                    facts=facts,
                    job=job,
                    initial_queries=pre_queries,
                )

            async def live_stream():
                bridge = None
                seen_chunks, seen_vis, seen_tools = [], [], []
                try:
                    yield _encode(dict(type="queued", request_id=key, **self.queue.status()))
                    await self.queue.acquire(job)
                    yield _encode(dict(type="running", timeout_seconds=job.timeout, model=model))
                    bridge = events(job, produce)
                    async for event in bridge:
                        if event.get("type") == "token":
                            seen_chunks.append(event.get("text", ""))
                        elif event.get("type") == "visual":
                            seen_vis.append(event["visual"])
                        elif event.get("type") == "tool":
                            seen_tools.append(event)
                        elif event.get("type") == "done" and cache_key is not None and seen_chunks:
                            self._put_diag_cache(
                                cache_key,
                                text="".join(seen_chunks).strip(),
                                visuals=seen_vis,
                                tools=seen_tools,
                                model=model,
                            )
                        yield _encode(event)
                except Interrupted as exc:
                    yield _encode(dict(type="error", message="诊断请求已中断。", reason=str(exc)))
                finally:
                    job.stop()
                    with anyio.CancelScope(shield=True):
                        if bridge:
                            await bridge.aclose()
                        self.queue.release(job)

            return StreamingResponse(
                live_stream(),
                media_type="application/x-ndjson",
                headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
            )

        # ---- Unified Overview Daily Briefing endpoints (now powered by unified provider!) ----
        @app.get("/api/agent/briefing")
        async def get_briefing():
            store = app.state.real_data
            st = store.status()
            if not st["ready"]:
                return {
                    "ready": False,
                    "available": False,
                    "state": st.get("state", "indexing"),
                    "message": st.get("message", "实测数据尚未就绪"),
                    "gun_changes": [],
                    "latest": None,
                }
            data = await run_in_threadpool(compute_briefing, store)
            return {"ready": True, "available": True, **data}

        @app.post("/api/agent/briefing/note")
        async def briefing_note(body: dict | None = None):
            body = body if isinstance(body, dict) else {}
            state, capable, routing = await run_in_threadpool(self._capable_models)
            req_model = body.get("model")
            model = (
                req_model
                if req_model in state["models"]
                else (routing["fast_model"] or (state["models"][0] if state["models"] else None))
            )
            if not state["connected"] or not model:
                raise HTTPException(503, "本地模型未连接")
            store = app.state.real_data
            if not store.status()["ready"]:
                raise HTTPException(503, "实测数据尚未就绪")
            english = body.get("language") == "en"
            key = (store.manifest["fingerprint"], english, model)
            if key in self._briefing_notes:
                return self._briefing_notes[key]
            data = await run_in_threadpool(compute_briefing, store)
            latest = data["latest"]
            facts_obj = dict(
                date=latest["date"],
                energized_hours=latest["energized_hours"],
                energized_baseline_hours_previous_days=data["energized_baseline_hours"],
                baseline_days=data["baseline_days"],
                recorded_hours=latest["recorded_hours"],
                samples_outside_thresholds=latest["threshold_samples"],
                rules=latest["rules"],
                invalid_values=latest["invalid_values"],
                all_zero_rows=latest["zero_rows"],
                acquisition_gaps=latest["gaps"],
                possible_gun_change_on_this_day=[
                    c for c in data["gun_changes"] if c["date"] == latest["date"]
                ],
            )
            facts = json.dumps(facts_obj, ensure_ascii=False)
            msgs = [
                {"role": "system", "content": NOTE_PROMPT_EN if english else NOTE_PROMPT_ZH},
                {"role": "user", "content": facts},
            ]
            try:
                job = self.queue.reserve(secrets.token_hex(16))
            except ValueError:
                raise HTTPException(429, "AI 请求队列已满，请稍后重试。")
            try:
                await self.queue.acquire(job)
                text = await run_in_threadpool(
                    lambda: self.provider.chat_once(model, msgs, max_tokens=320, job=job)
                )
                verification = grounding.verify(text, [facts])
                verification["causal"] = causal_claims(text)
                if verification["unverified"] or verification["causal"]:
                    msgs.append({"role": "assistant", "content": text})
                    msgs.append(
                        {
                            "role": "user",
                            "content": "请重写：只使用给定 JSON 中的数字和日期，不要断言原因，简短 2–3 句。",
                        }
                    )
                    job.check()
                    text = await run_in_threadpool(
                        lambda: self.provider.chat_once(model, msgs, max_tokens=320, job=job)
                    )
                    verification = grounding.verify(text, [facts])
                    verification["causal"] = causal_claims(text)
            except Interrupted:
                raise HTTPException(503, "AI 正忙，请稍后重试。")
            except (OSError, ValueError, KeyError):
                raise HTTPException(503, "本地模型未返回结果")
            finally:
                job.stop()
                self.queue.release(job)
            result = dict(
                text=None if verification["unverified"] or verification["causal"] else text,
                model=model,
                verification=verification,
            )
            if len(self._briefing_notes) >= 16:
                self._briefing_notes.clear()
            self._briefing_notes[key] = result
            return result
