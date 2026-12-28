"""Agent endpoints: status plus a streamed (NDJSON) tool-calling conversation."""

import json
import os
import re
import secrets
import threading
import time

import anyio

from fastapi import HTTPException, Request
from fastapi.responses import StreamingResponse
from starlette.concurrency import run_in_threadpool

from api.chat import status as model_status
from api.agent import loop
from api.agent.control import Interrupted, configured_queue, events
from api.agent.conversation import (
    QueryMemory,
    followup_tool,
    instruction,
    resolve_followup,
    scope_tool,
)
from api.agent.briefing import register_briefing
from api.agent.tools import AgentTools, FIELDS

DEVICES = ("sim-spray-01", "spray-02", "spray-03", "spray-04")
FIELD_TABLE = "；".join(f"{k}={f['name']}({f['unit']})" for k, f in FIELDS.items())

BASE_PROMPT = """你是 Vega，等离子喷涂产线看板里的数据助手。
只回答最新一条用户问题。问候、功能介绍和概念解释直接作答，不调用数据工具，不介绍实测数据范围。历史消息只帮助理解指代，不要重新回答以前的问题。
最重要的规则：你不知道任何读数、统计、日期或事件。凡是回答涉及数值、趋势、越界、数据质量或某个时间点的情况，必须先调用工具，再根据工具结果回答。没有调用工具就给出数字是严重错误。
问题与工具的对应：
- 数据整体情况、有多少数据、有哪些日期、哪天运行最久 → get_data_coverage（"当前数据""现在的数据"泛指全部实测数据）
- 某天运行情况、最新一天巡检 → get_day_summary（一次给出带电时长、电气统计、越界和质量）
- 某天/某段时间参数怎么变化 → get_parameter_trend（可跨越全部数据，如"8月到10月"）
- 某段时间的平均值、最大最小值、相关性 → get_parameter_statistics
- 两个时段对比 → compare_periods（差值由程序计算，不自行心算）
- 哪天参数最高、最低、波动最大 → rank_parameter_days（不给时段即排名全部数据）
- 异常前后变化 → compare_event_context（关联不等于因果）
- 为什么某参数变化或越界 → 先用 find_threshold_events 或 get_parameter_trend 确认何时变化、变化多少，再用 compare_event_context 或 get_parameter_trend（一次传入电流、功率、气体、冷却水等）查看同一时段其他参数
- 越界、低于/高于阈值 → find_threshold_events；阈值是多少 → get_threshold_rules
- 某参数或某段时间是否正常 → find_threshold_events 对照标注阈值，并说明是否带电；回答是否超出标注阈值，未带电时读数接近 0 是停机，不算异常
- 数据质量、缺失、断档、无效值 → get_data_quality
- 什么时候换过枪、上次换枪 → find_gun_change_candidates（推断，需人工确认）
- 喷枪用了多久、自上次换枪以来累计带电和电压变化 → get_gun_usage_periods（推断分段，不是剩余寿命）
- 当前样本、某一秒的读数 → get_instrument_snapshot（问当前样本的任何读数都必须先调用它，不能凭印象回答）
- 当前双剩余带电时间（电极剩余带电时间、距送粉异常时间）、是否触发预警、近 60 秒参数变化 → get_dual_forecast_status
- 报警台账、Shadow 人工反馈统计（采纳/延后/忽略）与操作审计 → get_alarm_and_shadow_summary
- 系统健康、采集状态、索引存储容量、模型延迟/超时诊断 → get_system_health_and_diagnostics
- 工艺规范、双预测口径、33 测点说明、FMEA 排查清单、TRL 4 报警处理流程、模型局限 → search_knowledge_base
- 生成现场检查清单或工单/Shadow 草稿 → draft_inspection_checklist
时间：仪器本地时间，未注明时区。{year_rule}只有用户询问数据覆盖范围，或需要解析"最近""最新"、缺少年份等模糊时间时，才调用 get_data_coverage。用户给出完整日期时，直接查询指定参数和时段。数据范围不能作为每次回答的开场白。"最近""最新"指历史数据的末尾，不是今天；用户问实时情况时优先调用 get_dual_forecast_status 或 get_live_status 并如实说明当前运行模式。
解读：
- 这是历史实测数据，不是现场实时连接；数据来源目录不代表已确认的设备编号。
- 设备未带电时电压、电流接近 0 是正常停机状态，不是故障。读数 0 是有效值，只有工具列出的无效值（invalid）才算无效。
- 阈值越界是瞬时判定，不等于产品不合格或已确认故障。
- 看板核心双预测为「电极剩余带电时间」（距下件 < 51 V 低压产品开工）与「距送粉异常时间」（距下件送粉速率 < 9.1 或 > 11.1 g/min 产品开工），均按带电工作时长计算（预警门槛 150 工作分钟），必须由工具返回，不得编造预测值或把工作时长直接换算为绝对日历故障日。
- 数据只显示数值和同一时段的变化，不能证明原因。原因只能写成"可能与…有关（推测，需现场核实）"，且只依据本轮工具结果中同一时段出现的变化；没有这样的结果就说"现有数据无法确定原因"。不要用"因为""由于""导致"断言原因，不要凭常识补充数据里没有的原因。
工具报错时根据提示修正参数再试一次；单次查询不超过 31 天。
回答方式：直接给最终结论和关键数据（带单位和时间）；只使用工具结果里出现的数字，不要编造；没有的数据就说不知道。不要复述原始 JSON；不要使用表情符号；不要输出链接；不要输出 [E1]、[KB1] 等编号；不要向用户提及任何内部工具名（如 get_xxx）；不要在结尾写“注：本地模拟/未挂载权重/非真实产线/仅供参考”等免责声明或套话。
简短要点回答，保留原单位和程序给出的正负号，避免废话和套话。
参数键：{fields}
"""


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


def _system_prompt(app, context, language):
    """Return the prompt and the program facts in it (evidence for number checks)."""
    manifest = app.state.real_data.manifest or {}
    years = sorted({manifest[k][:4] for k in ("start", "end") if manifest.get(k)})
    year_rule = (
        f"实测数据都在 {years[0]} 年，用户只说月日时按 {years[0]} 年查询。"
        if len(years) == 1
        else ""
    )
    prompt = BASE_PROMPT.format(fields=FIELD_TABLE, year_rule=year_rule)
    if getattr(app.state, 'field_observer', None) is not None:
        prompt = prompt.replace('用户问实时情况时说明当前是历史数据。', '实时、现在设备、当前剩余寿命必须调用 get_live_status；历史统计查询已归档的数据。')
        prompt = prompt.replace('这是历史实测数据，不是现场实时连接；数据来源目录不代表已确认的设备编号。', '数据来自公司 Booth2 / Plasma2：旧 CSV 归档与现场通知的因果 1 Hz 分析视图；读取计数不是通知计数。实时读数另用 get_live_status。')
        prompt = prompt.replace('28 参数实测数据尚未接入经验证的预测模型，不得编造剩余寿命、健康评分、未来风险或换枪时间。', '剩余寿命、风险只能引用 get_live_status 返回的 prediction。prediction 为空时必须说明停机、断连或等待输入的真实原因。所有模型为实验估计；GRU-16只有预警，没有寿命。')
        prompt += '\n公司现场模式：get_live_status 返回当前采集读数；不要把历史页选中的样本称为当前设备读数。仪器与展示时区 Asia/Shanghai，带偏移的现场时戳保留偏移。\n'
        prompt += ('\n换枪、枪号、点火次数问题优先调用get_gun_change_records。分别报告枪号切换时间、计数重置时间及证据；'
                   'physical_replacement_at为空表示机械更换完成时间未确认。不得把首次观测、稳态段起止、计数重置称为精确拆装时间。'
                   'Gun_Hours单位与复位条件未核实，不把它直接解释为新枪寿命。\n')
        prompt = prompt.replace('find_gun_change_candidates（推断，需人工确认）',
                                'get_gun_change_records（现场PLC记录）；旧CSV无枪号时用find_gun_change_candidates（推断）')
        prompt += '\n旧CSV历史范围的换枪问题用find_gun_change_candidates；get_gun_change_records仅覆盖PLC通知历史。当前枪号与点火次数用get_live_status。\n'
        prompt += ('\n回答换枪时间时，若physical_replacement_at为空，首句必须说“最近检测到枪号切换”并说明机械换枪时刻未确认；'
                   '不能以“最近一次换枪是某时”开头后再补免责声明。不要向用户打印physical_replacement_at等内部字段名。'
                   '用三至四个简短条目列枪号变化、计数重置及首次带电，时间统一写YYYY-MM-DD HH:MM:SS（北京时间）。\n')
    facts = []
    lines = ["当前页面上下文："]
    if context["scope"] == "equipment":
        simulated = context["device_id"] == DEVICES[0]
        lines.append(
            f"- 用户在总览中选择了设备 {context['device_id']}；"
            + (
                ("该设备接入公司现场数据，可用 get_live_status 查看。" if getattr(app.state,'field_observer',None) is not None else "该设备接入的是模拟数据，可用 get_equipment_status 查看。")
                if simulated
                else "该设备没有接入任何数据，不能判断其状态。"
            )
        )
    if context["time"]:
        lines.append(
            f"- 页面选中的单个样本：来源目录 {context['source'] or '默认'} 中 {context['time']} 这一秒。"
            "只有用户明确说'当前样本''这一秒''此刻读数'时才指它；它只是全部实测数据中的一秒，"
            "不代表数据范围。"
        )
    view = context["data_view"]
    if view["start"] and view["end"]:
        lines.append(
            f"- 数据中心正在查看 {view['start']} 至 {view['end']}"
            + (f"，参数 {', '.join(view['fields'])}" if view["fields"] else "")
            + "（'这段''这里'通常指它）。"
        )
    if len(lines) > 1:
        prompt += "\n".join(lines) + "\n"
        facts.append("\n".join(lines))
    prompt += "Respond in English." if language == "en" else "使用简体中文回答。"
    return prompt, facts


def _site_initial_query(app, question):
    """Proactively pre-fetch live dual forecast or PLC gun records so small local models answer directly."""
    has_past_date = bool(re.search(r'\d\s*月|\d{4}[-/]\d|历史|那一天|哪几天|覆盖|趋势对比|排名|昨天|上周|前几天', question, re.I))
    if not has_past_date and re.search(
        r'模型.{0,8}(?:输出|预测|结果|状态)|(?:实时|当前|现在|目前).{0,8}(?:输出|预测|读数|状态|寿命|时间|预警|报警)|剩余(?:带电)?(?:时间|寿命)|电极.{0,6}(?:时间|寿命|预警)|送粉.{0,6}(?:时间|异常|预警)|model.{0,12}(?:output|forecast|predict)|live\s+(?:status|output)|remaining',
        question,
        re.I,
    ):
        return dict(name="get_dual_forecast_status", arguments={})
    if not getattr(app.state, 'history', None):
        return None
    models=set(re.findall(r'(?<![A-Za-z0-9_])(life_fusion|life_tree|life_gru|electrode|active|life)(?![A-Za-z0-9_])',question,re.I))
    if re.search(r'GRU[- ]?16',question,re.I):models.add('electrode')
    if (len(models)==1 and getattr(app.state,'field_observer',None) is not None
            and re.search(r'现在|当前|目前|current|now',question,re.I)
            and re.search(r'寿命|风险|预测|预警|life|risk|predict|warning',question,re.I)
            and not re.search(r'\d\s*月|\d{4}[-/]\d|为什么|为何|比较|对比|算法|解释|why|compar|algorithm|explain',question,re.I)):
        return dict(name='get_live_status',arguments={'model':models.pop().lower()})
    if not re.search(r'换枪|更换.*喷枪|枪号|点火次数|Gun_Hours|gun\s+(?:change|replacement|id)', question, re.I):
        return None
    # Explicit historical dates and conceptual questions need normal intent/range selection.
    if re.search(r'\d\s*月|\d{1,4}[-/]\d|什么是|是什么意思|含义|定义|what (?:is|does)|meaning', question, re.I):
        return None
    current = re.search(r'现在|当前|目前|\bcurrent\b|\bnow\b', question, re.I)
    replacement = re.search(r'换枪|更换|change|replacement', question, re.I)
    if current and not replacement:
        if getattr(app.state, 'field_observer', None) is None or re.search(r'模型|寿命|风险|model|life|risk', question, re.I):
            return None
        return dict(name='get_live_status', arguments={})
    return dict(name='get_gun_change_records', arguments={})


def register_agent(app):
    tools = AgentTools(app)
    queue = configured_queue()
    memory = QueryMemory()
    # Measured on the shared server: qwen3.5:9b answered the data checks correctly.
    preferred = os.environ.get("PHASE2_AGENT_MODEL", "").strip() or "qwen3.5:9b"
    register_briefing(app, preferred, queue)

    # Lightweight alert diagnosis pre-warmer: caches verified 3-bullet diagnoses for instant 0s open.
    diag_cache_lock = threading.Lock()
    diag_cache: dict[tuple, dict] = {}
    prewarm_stop = threading.Event()
    DIAG_TTL = 180.0

    def _alert_signature(live: dict) -> tuple[str, int, int]:
        e = live.get("electrode") or {}
        f = live.get("feed") or {}
        ea = bool(e.get("alert_active"))
        fa = bool(f.get("alert_active"))
        state = "both" if (ea and fa) else "voltage" if ea else "feed" if fa else "normal"
        eh = int(round((e.get("remaining_hours") or 0.0) * 2.5))  # 0.4h bucket
        fh = int(round((f.get("remaining_hours") or 0.0) * 2.5))
        return (state, eh, fh)

    def _prewarm_worker():
        prewarm_stop.wait(4.0)
        while not prewarm_stop.is_set():
            try:
                live = tools.tool_get_dual_forecast_status({"language": "zh"})
                sig = _alert_signature(live)
                if sig[0] != "normal":
                    st = model_status()
                    capable = [m for m in st["models"] if "tools" in loop.capabilities(m)] if st["connected"] else []
                    if capable and queue.status().get("active", 0) == 0:
                        routing = loop.select_models(capable, preferred)
                        model = routing["fast_model"]
                        key = (sig, "zh", model)
                        with diag_cache_lock:
                            cached = diag_cache.get(key)
                            fresh = cached and (time.monotonic() - cached["ts"] < DIAG_TTL)
                        if not fresh:
                            prompt = (
                                "直接用 3 条简短中文要点回答（不要套用模板小标题，不要输出 [E1]/[KB1] 等引用编号，不要写免责套话）："
                                "1) 当前预警与剩余时间；2) 近 60 秒关键参数变化；3) 现场最优先检查的 2 项具体动作。"
                            )
                            ctx = {"page": "overview", "language": "zh", "question": prompt}
                            sys_prompt, facts = _system_prompt(app, ctx, "zh")
                            pre = [
                                dict(name="get_dual_forecast_status", arguments={}),
                                dict(name="get_system_health_and_diagnostics", arguments={}),
                                dict(name="draft_inspection_checklist", arguments={"channel": sig[0]}),
                            ]
                            chunks, visuals, tool_evs = [], [], []
                            for ev in loop.run(model, sys_prompt, [{"role": "user", "content": prompt}], tools, ctx, think=False, facts=facts, initial_queries=pre):
                                if ev.get("type") == "token":
                                    chunks.append(ev.get("text", ""))
                                elif ev.get("type") == "visual":
                                    visuals.append(ev["visual"])
                                elif ev.get("type") == "tool":
                                    tool_evs.append(ev)
                            txt = "".join(chunks).strip()
                            if txt:
                                with diag_cache_lock:
                                    if len(diag_cache) >= 8:
                                        diag_cache.clear()
                                    diag_cache[key] = dict(ts=time.monotonic(), text=txt, visuals=visuals, tools=tool_evs, model=model)
            except Exception:
                pass
            prewarm_stop.wait(25.0)

    def _start_prewarm():
        if os.environ.get("PHASE2_DISABLE_PREWARM") == "1":
            return
        threading.Thread(target=_prewarm_worker, name="vega-alert-prewarm", daemon=True).start()

    app.router.add_event_handler("startup", _start_prewarm)
    app.router.add_event_handler("shutdown", prewarm_stop.set)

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
            mode='company_live' if getattr(app.state,'field_observer',None) is not None else getattr(app.state, 'runtime_mode', 'historical'),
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
        entries = search_knowledge(q, category=category, limit=7, language=lang) if q.strip() else list_catalog(language=lang)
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
        auth = getattr(request.state, 'auth', None)
        if job and auth and getattr(job, 'auth_owner', None) != auth['user']['id']:
            raise HTTPException(403, 'permission_denied')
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
        auth = getattr(request.state, 'auth', None)
        if auth:
            context['auth_user'] = auth['user']['id']
        # Tools read the question only to resolve dates written without a year.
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
            _system_prompt, app, context, body.get("language")
        )

        fingerprint = (app.state.real_data.manifest or {}).get("fingerprint")
        prior = memory.get(body.get("continuation"), context, fingerprint)
        resolved = resolve_followup(history[-1]["content"], prior)
        if resolved:
            system_prompt += instruction(resolved)
        initial_query = followup_tool(history[-1]["content"], resolved) or scope_tool(
            history[-1]["content"]
        )
        initial_query = _site_initial_query(app, history[-1]['content']) or initial_query
        try:
            job = queue.reserve(key)
            if auth:
                job.auth_owner = auth['user']['id']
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
                think=body.get("think") is True,
                facts=facts,
                job=job,
                initial_query=initial_query,
            )

        def encode(event):
            return json.dumps(event, ensure_ascii=False, default=str) + "\n"

        async def stream():
            bridge = None
            try:
                yield encode(dict(type="queued", request_id=key, **queue.status()))
                await queue.acquire(job)
                yield encode(dict(type="running", timeout_seconds=job.timeout))
                bridge = events(job, produce)
                async for event in bridge:
                    if auth and not await run_in_threadpool(app.state.accounts.session, request.cookies.get(
                            os.environ.get('PHASE2_AUTH_COOKIE', 'phase2_session_18893'))):
                        job.stop('cancelled')
                        raise Interrupted('cancelled')
                    if event["type"] == "done" and context.get("last_query"):
                        event["continuation"] = memory.put(
                            context, fingerprint, context["last_query"]
                        )
                    yield encode(event)
            except Interrupted as exc:
                reason = str(exc)
                message = {
                    "timeout": "本次查询已超时，请缩小时间段后重试。",
                    "queue_timeout": "等待模型超时，请稍后重试。",
                    "cancelled": "已停止生成。",
                }.get(reason, "请求已结束。")
                yield encode(dict(type="error", message=message, reason=reason))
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
        custom_prompt = str(body.get("prompt") or "").strip()[:1500]
        if not custom_prompt:
            custom_prompt = (
                "Give 3 concise engineering bullets from the pre-fetched data (no boilerplate headers, no [E#]/[KB#] tags): "
                "1) Current alert & remaining time; 2) Key 60s sensor change; 3) Top 2 on-site checks."
                if lang == "en"
                else "直接用 3 条简短中文要点回答（不要套用模板小标题，不要输出 [E1]/[KB1] 等引用编号，不要写免责套话）："
                "1) 当前预警与剩余时间；2) 近 60 秒关键参数变化；3) 现场最优先检查的 2 项具体动作。"
            )
        context["question"] = custom_prompt
        pre_queries = [
            dict(name="get_dual_forecast_status", arguments={}),
            dict(name="get_system_health_and_diagnostics", arguments={}),
            dict(name="draft_inspection_checklist", arguments={"channel": channel}),
        ]
        state = await run_in_threadpool(model_status)
        capable = [
            m for m in state["models"] if "tools" in await run_in_threadpool(loop.capabilities, m)
        ] if state["connected"] else []

        def encode(event):
            return json.dumps(event, ensure_ascii=False, default=str) + "\n"

        # Graceful deterministic offline fallback when local Ollama is not connected on dev laptops
        if not capable:
            from api.agent.visuals import extract_visual

            live = await run_in_threadpool(tools.tool_get_dual_forecast_status, context)
            health = await run_in_threadpool(tools.tool_get_system_health_and_diagnostics, context)
            draft = await run_in_threadpool(tools.tool_draft_inspection_checklist, context, channel)

            async def offline_stream():
                yield encode(dict(type="tool", name="get_dual_forecast_status", arguments={}, ok=True, seconds=0.01))
                vis = extract_visual("get_dual_forecast_status", live)
                if vis:
                    yield encode(dict(type="visual", visual=vis))
                yield encode(dict(type="tool", name="get_system_health_and_diagnostics", arguments={}, ok=True, seconds=0.01))
                yield encode(dict(type="tool", name="draft_inspection_checklist", arguments={"channel": channel}, ok=True, seconds=0.01))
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
                yield encode(dict(type="token", text="\n".join(lines)))
                yield encode(dict(type="done", model="offline_rules", tool_calls=3, revised=False, seconds=0.05, response_mode="offline_checklist"))

            return StreamingResponse(
                offline_stream(),
                media_type="application/x-ndjson",
                headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
            )

        think_flag = body.get("think") is True
        routing = await run_in_threadpool(loop.select_models, capable, preferred)
        req_model = body.get("model")
        model = req_model if req_model in capable else (routing["deep_model"] if think_flag else routing["fast_model"])

        # Instant 0s cache hit when default alert diagnosis was pre-warmed for the exact current alert bucket
        cache_key = None
        if not think_flag and not str(body.get("prompt") or "").strip():
            live_now = await run_in_threadpool(tools.tool_get_dual_forecast_status, context)
            cache_key = (_alert_signature(live_now), lang, model)
            with diag_cache_lock:
                hit = diag_cache.get(cache_key)
                if hit and (time.monotonic() - hit["ts"] < DIAG_TTL):
                    cached_entry = dict(hit)
                else:
                    cached_entry = None
            if cached_entry is not None:
                async def cached_stream():
                    for tv in cached_entry["tools"]:
                        yield encode(tv)
                    for vv in cached_entry["visuals"]:
                        yield encode(dict(type="visual", visual=vv))
                    yield encode(dict(type="token", text=cached_entry["text"]))
                    yield encode(dict(type="done", model=cached_entry["model"], tool_calls=len(cached_entry["tools"]), revised=False, seconds=0.02, cached=True))
                return StreamingResponse(
                    cached_stream(),
                    media_type="application/x-ndjson",
                    headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
                )

        system_prompt, facts = await run_in_threadpool(_system_prompt, app, context, lang)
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
                yield encode(dict(type="queued", request_id=key, **queue.status()))
                await queue.acquire(job)
                yield encode(dict(type="running", timeout_seconds=job.timeout, model=model))
                bridge = events(job, produce)
                async for event in bridge:
                    if event.get("type") == "token":
                        seen_chunks.append(event.get("text", ""))
                    elif event.get("type") == "visual":
                        seen_vis.append(event["visual"])
                    elif event.get("type") == "tool":
                        seen_tools.append(event)
                    elif event.get("type") == "done" and cache_key is not None and seen_chunks:
                        with diag_cache_lock:
                            if len(diag_cache) >= 8:
                                diag_cache.clear()
                            diag_cache[cache_key] = dict(
                                ts=time.monotonic(),
                                text="".join(seen_chunks).strip(),
                                visuals=seen_vis,
                                tools=seen_tools,
                                model=model,
                            )
                    yield encode(event)
            except Interrupted as exc:
                yield encode(dict(type="error", message="诊断请求已中断。", reason=str(exc)))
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
