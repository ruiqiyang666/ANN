"""Agent HTTP endpoints: status, offline KB, streamed chat, and one-click alert diagnosis."""

import json
import os
import re
import secrets

import anyio
from fastapi import HTTPException, Request
from fastapi.responses import StreamingResponse
from starlette.concurrency import run_in_threadpool

from api.chat import status as model_status
from api.agent import loop
from api.agent.briefing import register_briefing
from api.agent.control import Interrupted, configured_queue, events
from api.agent.conversation import (
    QueryMemory,
    followup_tool,
    instruction,
    resolve_followup,
    scope_tool,
)
from api.agent.intent_router import route_initial_query
from api.agent.prewarm import AlertDiagnosisCache, alert_signature
from api.agent.prompts import (
    BASE_PROMPT,
    DEVICES,
    FIELD_TABLE,
    build_system_prompt,
    default_diagnose_prompt,
)
from api.agent.tools import AgentTools, FIELDS

# Backwards-compatible aliases
_system_prompt = build_system_prompt
_site_initial_query = route_initial_query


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
    """Page context is a hint for defaults; tools still validate every value."""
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
            raw.get("simulation_model")
            if raw.get("simulation_model") in ("active", "baseline")
            else "active"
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


def _encode(event: dict) -> str:
    return json.dumps(event, ensure_ascii=False, default=str) + "\n"


def register_agent(app):
    tools = AgentTools(app)
    queue = configured_queue()
    memory = QueryMemory()
    preferred = os.environ.get("PHASE2_AGENT_MODEL", "").strip() or "qwen3.5:9b"
    register_briefing(app, preferred, queue)

    diag_cache = AlertDiagnosisCache(app, tools, queue, preferred)
    app.router.add_event_handler("startup", diag_cache.start)
    app.router.add_event_handler("shutdown", diag_cache.stop)

    @app.get("/api/agent/status")
    async def agent_status():
        from domain.knowledge_base import list_catalog

        state = await run_in_threadpool(model_status)
        capable = [
            m for m in state["models"] if "tools" in await run_in_threadpool(loop.capabilities, m)
        ]
        routing = await run_in_threadpool(loop.select_models, capable, preferred)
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
            tools=[s["function"]["name"] for s in tools.specs({"scope": "equipment"})],
            data=data,
            queue=queue.status(),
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
        state = await run_in_threadpool(model_status)
        supported = (
            state["connected"]
            and preferred in state["models"]
            and "tools" in await run_in_threadpool(loop.capabilities, preferred)
        )
        data = app.state.real_data.status()
        return dict(
            app=True,
            ready=bool(supported and data["ready"]),
            data_index=data,
            model_service=state["service_running"],
            model=preferred,
            model_tools=bool(supported),
            queue=queue.status(),
            version=os.environ.get("PHASE2_VERSION", "development"),
            port=request.url.port,
        )

    @app.post("/api/agent/cancel")
    async def cancel_chat(request: Request):
        body = await request.json()
        key = body.get("request_id") if isinstance(body, dict) else None
        if not isinstance(key, str) or not re.fullmatch(r"[a-f0-9]{32}", key):
            raise HTTPException(422, "请求编号无效。")
        job = queue.jobs.get(key)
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
        auth = getattr(request.state, "auth", None)
        if auth:
            context["auth_user"] = auth["user"]["id"]
        context["question"] = history[-1]["content"]
        context["language"] = "en" if body.get("language") == "en" else "zh"
        key = body.get("request_id") or secrets.token_hex(16)
        if not isinstance(key, str) or not re.fullmatch(r"[a-f0-9]{32}", key):
            raise HTTPException(422, "请求编号无效。")
        state = await run_in_threadpool(model_status)
        think_flag = body.get("think") is True
        requested_model = body.get("model")
        if requested_model in (None, "", "auto"):
            capable = [
                m for m in state["models"] if "tools" in await run_in_threadpool(loop.capabilities, m)
            ]
            routing = await run_in_threadpool(loop.select_models, capable, preferred)
            model = routing["deep_model"] if think_flag else routing["fast_model"]
        else:
            model = requested_model
        if not state["connected"] or model not in state["models"]:
            raise HTTPException(503 if not state["connected"] else 422, "请选择已连接的本地模型。")
        if "tools" not in await run_in_threadpool(loop.capabilities, model):
            raise HTTPException(422, "该模型不支持工具调用，请换一个模型。")
        system_prompt, facts = await run_in_threadpool(
            build_system_prompt, app, context, body.get("language")
        )

        fingerprint = (app.state.real_data.manifest or {}).get("fingerprint")
        prior = memory.get(body.get("continuation"), context, fingerprint)
        resolved = resolve_followup(history[-1]["content"], prior)
        if resolved:
            system_prompt += instruction(resolved)
        initial_query = followup_tool(history[-1]["content"], resolved) or scope_tool(
            history[-1]["content"]
        )
        initial_query = route_initial_query(app, history[-1]["content"]) or initial_query
        try:
            job = queue.reserve(key)
            if auth:
                job.auth_owner = auth["user"]["id"]
        except ValueError as exc:
            raise HTTPException(
                409 if str(exc) == "duplicate" else 429,
                "请求已存在。" if str(exc) == "duplicate" else "AI 请求队列已满，请稍后重试。",
            )

        def produce():
            return loop.run(
                model,
                system_prompt,
                history,
                tools,
                context,
                think=think_flag,
                facts=facts,
                job=job,
                initial_query=initial_query,
            )

        async def stream():
            bridge = None
            try:
                yield _encode(dict(type="queued", request_id=key, **queue.status()))
                await queue.acquire(job)
                yield _encode(dict(type="running", timeout_seconds=job.timeout))
                bridge = events(job, produce)
                async for event in bridge:
                    if auth and not await run_in_threadpool(
                        app.state.accounts.session,
                        request.cookies.get(os.environ.get("PHASE2_AUTH_COOKIE", "phase2_session_18893")),
                    ):
                        job.stop("cancelled")
                        raise Interrupted("cancelled")
                    if event["type"] == "done" and context.get("last_query"):
                        event["continuation"] = memory.put(context, fingerprint, context["last_query"])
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
                    queue.release(job)

        return StreamingResponse(
            stream(),
            media_type="application/x-ndjson",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )

    @app.post("/api/agent/diagnose")
    async def agent_diagnose(request: Request):
        """One-click structured AI alert/status diagnosis with parallel pre-fetch & offline fallback."""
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
            dict(name="get_dual_forecast_status", arguments={}),
            dict(name="get_system_health_and_diagnostics", arguments={}),
            dict(name="draft_inspection_checklist", arguments={"channel": channel}),
        ]
        state = await run_in_threadpool(model_status)
        capable = (
            [m for m in state["models"] if "tools" in await run_in_threadpool(loop.capabilities, m)]
            if state["connected"]
            else []
        )

        # Graceful deterministic offline fallback when local Ollama is not connected
        if not capable:
            from api.agent.visuals import extract_visual

            live = await run_in_threadpool(tools.tool_get_dual_forecast_status, context)
            health = await run_in_threadpool(tools.tool_get_system_health_and_diagnostics, context)
            draft = await run_in_threadpool(tools.tool_draft_inspection_checklist, context, channel)

            async def offline_stream():
                yield _encode(dict(type="tool", name="get_dual_forecast_status", arguments={}, ok=True, seconds=0.01))
                vis = extract_visual("get_dual_forecast_status", live)
                if vis:
                    yield _encode(dict(type="visual", visual=vis))
                yield _encode(dict(type="tool", name="get_system_health_and_diagnostics", arguments={}, ok=True, seconds=0.01))
                yield _encode(dict(type="tool", name="draft_inspection_checklist", arguments={"channel": channel}, ok=True, seconds=0.01))
                elec = live.get("electrode") or {}
                feed = live.get("feed") or {}
                if lang == "en":
                    lines = [
                        f"- Electrode working life: {elec.get('remaining_hours') if elec.get('remaining_hours') is not None else '—'} h ({'Alert' if elec.get('alert_active') else 'Normal'})",
                        f"- Time to feed anomaly: {feed.get('remaining_hours') if feed.get('remaining_hours') is not None else '—'} h ({'Alert' if feed.get('alert_active') else 'Normal'})",
                        f"- System: collector={'ok' if health['collector']['connected'] else 'offline'}, data center={'ready' if health['data_index']['ready'] else 'pending'}",
                        "",
                        "**On-site checks:**",
                    ]
                else:
                    lines = [
                        f"- 电极剩余带电时间：{elec.get('remaining_hours') if elec.get('remaining_hours') is not None else '—'} 小时（{'预警' if elec.get('alert_active') else '正常'}）",
                        f"- 距送粉异常时间：{feed.get('remaining_hours') if feed.get('remaining_hours') is not None else '—'} 小时（{'预警' if feed.get('alert_active') else '正常'}）",
                        f"- 系统状态：采集{'正常' if health['collector']['connected'] else '未连接'}，数据中心{'就绪' if health['data_index']['ready'] else '未就绪'}",
                        "",
                        "**现场优先检查：**",
                    ]
                for g in draft.get("checklists") or []:
                    for item in (g.get("checklist") or [])[:2]:
                        lines.append(f"- {item}")
                yield _encode(dict(type="token", text="\n".join(lines)))
                yield _encode(dict(type="done", model="offline_rules", tool_calls=3, revised=False, seconds=0.05, response_mode="offline_checklist"))

            return StreamingResponse(
                offline_stream(),
                media_type="application/x-ndjson",
                headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
            )

        think_flag = body.get("think") is True
        routing = await run_in_threadpool(loop.select_models, capable, preferred)
        req_model = body.get("model")
        model = (
            req_model
            if req_model in capable
            else (routing["deep_model"] if think_flag else routing["fast_model"])
        )

        # Instant 0s cache hit when default alert diagnosis was pre-warmed
        cache_key = None
        if not think_flag and not str(body.get("prompt") or "").strip():
            live_now = await run_in_threadpool(tools.tool_get_dual_forecast_status, context)
            cache_key = (alert_signature(live_now), lang, model)
            cached_entry = diag_cache.get(cache_key)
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
            job = queue.reserve(key)
            if auth:
                job.auth_owner = auth["user"]["id"]
        except ValueError as exc:
            raise HTTPException(429, "AI 请求队列已满，请稍后重试。") from exc

        def produce():
            return loop.run(
                model,
                system_prompt,
                [{"role": "user", "content": custom_prompt}],
                tools,
                context,
                think=think_flag,
                facts=facts,
                job=job,
                initial_queries=pre_queries,
            )

        async def live_stream():
            bridge = None
            seen_chunks, seen_vis, seen_tools = [], [], []
            try:
                yield _encode(dict(type="queued", request_id=key, **queue.status()))
                await queue.acquire(job)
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
                        diag_cache.put(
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
                    queue.release(job)

        return StreamingResponse(
            live_stream(),
            media_type="application/x-ndjson",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
        )
