"""Streaming tool-calling loop against the operator's Ollama service.

Speed choices: thinking is off by default (reasoning models otherwise spend most
of the time on hidden text), tokens stream as they are generated, and the model
stays loaded between questions.
"""

import json
import http.client
import os
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from urllib.parse import urlsplit

import pandas as pd

from api.agent.evidence import FIELDS, HEDGE, Ledger, compact
from api.agent.visuals import extract_visual
from api.chat import NoRedirect, ollama_endpoint

MAX_ROUNDS = 8
MAX_CALLS = 12
RESULT_CHARS = 7000
NUM_CTX = int(os.environ.get("PHASE2_AGENT_NUM_CTX", "16384"))
KEEP_ALIVE = os.environ.get("PHASE2_AGENT_KEEP_ALIVE", "30m")
# Answers quote tool figures. Model defaults tuned for free writing (qwen3.5 ships
# presence_penalty 1.5) penalise repeating tokens already in the context, and measured
# answers then dropped figures from the tool result.
SAMPLING = {
    "temperature": float(os.environ.get("PHASE2_AGENT_TEMPERATURE", "0.1")),
    "presence_penalty": float(os.environ.get("PHASE2_AGENT_PRESENCE_PENALTY", "0")),
}
# A "why" answer that lists facts without a word on causes reads as if they explained it.
WHY = re.compile(r"为什么|为何|什么原因|怎么回事|\bwhy\b|what caused|\bcause[sd]?\b", re.I)
CAUSE_LIMIT = (
    "现有数据只显示上述数值与变化，不能确定原因，需结合现场记录核实。",
    "The data show the values and changes above; they cannot establish the cause, which needs checking on site.",
)


def _open(path, payload, timeout):
    request = urllib.request.Request(
        ollama_endpoint() + path,
        data=json.dumps(payload, ensure_ascii=False).encode(),
        headers={"Content-Type": "application/json"},
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    return opener.open(request, timeout=timeout)


_capabilities = {}
_profiles = {}


def model_profile(model):
    """Fetch & cache model capabilities, parameter size, and quantization from local Ollama."""
    if model not in _profiles:
        try:
            with _open("/api/show", {"model": model}, 5) as response:
                data = json.load(response)
            caps = data.get("capabilities") or []
            details = data.get("details") or {}
            model_info = data.get("model_info") or {}
            param_size = details.get("parameter_size") or ""
            param_b = 0.0
            m = re.search(r"(\d+(?:\.\d+)?)\s*B", str(param_size), re.I)
            if m:
                param_b = float(m.group(1))
            elif model_info.get("general.parameter_count"):
                param_b = round(float(model_info["general.parameter_count"]) / 1e9, 1)
            prof = {
                "name": model,
                "capabilities": caps,
                "tools": "tools" in caps,
                "thinking": "thinking" in caps,
                "vision": "vision" in caps,
                "family": details.get("family") or "",
                "parameter_size": param_size or (f"{param_b:.1f}B" if param_b else ""),
                "parameter_b": param_b,
                "quantization": details.get("quantization_level") or "",
            }
            _profiles[model] = prof
            _capabilities[model] = caps
        except (OSError, ValueError, urllib.error.URLError):
            return {
                "name": model,
                "capabilities": [],
                "tools": False,
                "thinking": False,
                "vision": False,
                "family": "",
                "parameter_size": "",
                "parameter_b": 0.0,
                "quantization": "",
            }
    return _profiles[model]


def capabilities(model):
    if model not in _capabilities:
        return model_profile(model)["capabilities"]
    return _capabilities[model]


def select_models(capable_models, preferred=""):
    """Pick optimal local fast & deep models from installed Ollama models (100% offline)."""
    if not capable_models:
        return {"fast_model": None, "deep_model": None, "profiles": []}
    profiles = [model_profile(m) for m in capable_models]
    env_fast = os.environ.get("PHASE2_AGENT_FAST_MODEL", "").strip()
    env_deep = os.environ.get("PHASE2_AGENT_DEEP_MODEL", "").strip()

    def rank_deep(p):
        name = p["name"].lower()
        quant = (p.get("quantization") or "").upper()
        gen = 40 if "qwen4" in name else 36 if "qwen3.6" in name or "qwen3.8" in name else 35 if "qwen3.5" in name or "bonsai" in name else 30 if "qwen3" in name else 20
        # Prefer 4-bit+ quantization over 2-bit (Q2_0) to avoid Chinese character degradation
        good_quant = 0 if quant.startswith("Q2") or "IQ2" in quant else 1
        return (good_quant, gen if good_quant else 0, 1 if p["thinking"] else 0, p["parameter_b"])

    def rank_fast(p):
        name = p["name"].lower()
        # Prefer snappy 7B–14B or MoE (a3b) models for fast everyday turns
        is_moe = 1 if ("a3b" in name or "moe" in name) else 0
        ideal = 1 if (6.0 <= p["parameter_b"] <= 15.0 or is_moe) else 0
        gen = 40 if "qwen4" in name else 36 if "qwen3.6" in name else 35 if "qwen3.5" in name else 30 if "qwen3" in name else 20
        return (ideal, is_moe, gen, -abs(p["parameter_b"] - 9.0))

    fast = env_fast if env_fast in capable_models else (
        preferred if preferred in capable_models else max(profiles, key=rank_fast)["name"]
    )
    deep = env_deep if env_deep in capable_models else max(profiles, key=rank_deep)["name"]
    return {"fast_model": fast, "deep_model": deep, "profiles": profiles}


def _compact(result):
    return compact(result, RESULT_CHARS)


@contextmanager
def _chat_open(payload, job):
    if job is None:
        with _open("/api/chat", payload, 120) as response:
            yield response
        return
    job.check()
    endpoint = urlsplit(ollama_endpoint())
    cls = http.client.HTTPSConnection if endpoint.scheme == "https" else http.client.HTTPConnection
    connection = cls(endpoint.hostname, endpoint.port, timeout=5)
    try:
        connection.connect()
        job.bind(connection.sock)
        connection.sock.settimeout(max(1, job.deadline - time.monotonic()))
        connection.request(
            "POST",
            endpoint.path.rstrip("/") + "/api/chat",
            json.dumps(payload, ensure_ascii=False).encode(),
            {"Content-Type": "application/json"},
        )
        response = connection.getresponse()
        if response.status != 200:
            raise OSError("upstream status")
        with response:
            yield response
    finally:
        connection.close()
        with job.lock:
            job.socket = None


def _revision_note(unverified, causal=()):
    # Existing John briefing still uses its original verification contract.
    parts = []
    if unverified:
        parts.append(
            "你的回答中这些数字或时间在工具结果里找不到："
            + "、".join(unverified)
            + "。不要使用没有查询到的数字：需要数据就先调用工具；无法查询就删掉这些数字并说明不知道。"
        )
    if causal:
        parts.append(
            "这些内容把原因或故障判断写成了事实："
            + "；".join(f"「{c}」" for c in causal)
            + "。数据不能证明原因，只陈述数字、日期和变化。"
        )
    return "（系统核对）" + "".join(parts) + "请直接给出修改后的完整回答，不要提及这次核对。"


def _chat_revision_note(unverified, causal=()):
    parts = []
    if unverified:
        parts.append(
            "以下数字或时间在本轮工具结果中找不到："
            + "、".join(unverified)
            + "。不要使用没有查询到的数字：需要数据就先调用工具；无法查询就删掉这些数字并说明不知道。差值保留工具给出的正负号，不要输出 [E1]/[KB1] 编号。"
        )
    if causal:
        parts.append(
            "以下内容把原因或故障判断写成了确定事实："
            + "；".join(f"「{c}」" for c in causal)
            + "。实测数据只显示同一时段的数值和变化，不能证明原因。"
            + CAUSAL_RULE
        )
    return "（系统核对）" + "".join(parts) + "请直接给出修改后的完整回答，不要提及这次核对。"


# Data show values and co-occurring changes; why they happened is for people on site.
CAUSAL_RULE = (
    "原因只能写成'可能与…有关（推测，需现场核实）'，并且只依据本轮工具结果中同一时段出现的变化；"
    "没有这样的结果就写'现有数据无法确定原因'。不要写'正常''非故障'之类的结论"
    "（未带电时读数接近 0 属于正常停机、是否超出标注阈值除外）。"
)


def _gap(question, answer, unverified, evidence):
    """Parameters the question or the flagged lines name, with no figures this turn."""
    from api.agent.conversation import mentioned_fields

    flagged = [
        line for line in answer.split("\n") if any(u in line.replace(" ", "") for u in unverified)
    ]
    named = mentioned_fields(question) or mentioned_fields("\n".join(flagged))
    have = evidence.fields()
    return [k for k in named if k not in have][:6]


def _planned_queries(question, tools):
    """What the question names, for when the model cannot produce a valid tool call."""
    from api.agent.conversation import mentioned_fields

    fields = mentioned_fields(question)[:6]
    try:
        trend = tools.gap_query(question, fields) if fields else None
    except Exception:
        trend = None
    if trend is None:
        return [dict(name="get_data_coverage", arguments={})]
    queries = [trend]
    span = trend["arguments"]
    if (
        trend["name"] == "get_parameter_trend"
        and re.search(r"越界|阈值|超限|正常|异常|threshold|normal", question, re.I)
        and pd.Timestamp(span["end"]) - pd.Timestamp(span["start"]) <= pd.Timedelta(days=31)
    ):
        threshold = {k: span[k] for k in ("start", "end")}
        if len(fields) == 1:
            threshold["field"] = fields[0]
        queries.append(dict(name="find_threshold_events", arguments=threshold))
    return queries


def run(
    model,
    system_prompt,
    history,
    tools,
    context,
    think=False,
    facts=(),
    job=None,
    initial_query=None,
    initial_queries=None,
):
    """Yield UI events: tool, token, retract, revise, thinking, link, done or error."""
    # Keep conversational meaning. The ledger still accepts only tool results
    # produced in this request, never figures from prior assistant prose.
    messages = [{"role": "system", "content": system_prompt}] + [dict(m) for m in history]
    question = history[-1]["content"]
    evidence = Ledger(facts)
    started = time.time()
    generated = 0
    generation_seconds = 0.0
    first_token = None
    calls = 0
    seen = set()
    emitted_visual_kinds = set()
    revised = False

    def execute_batch(queries):
        """Run 1+ queries (in parallel when multiple) and append deterministic evidence cards."""
        nonlocal calls
        to_run = []
        for q in queries:
            if not q or calls + len(to_run) >= MAX_CALLS:
                break
            sig = json.dumps([q["name"], q["arguments"]], sort_keys=True, ensure_ascii=False)
            if sig in seen:
                continue
            seen.add(sig)
            to_run.append(q)
        if not to_run:
            return
        if job:
            job.check()
        if len(to_run) == 1:
            q = to_run[0]
            began = time.time()
            res_list = [(q, tools.call(q["name"], q["arguments"], context), time.time() - began)]
        else:
            def _one(q):
                t0 = time.time()
                return q, tools.call(q["name"], q["arguments"], context), time.time() - t0
            with ThreadPoolExecutor(max_workers=min(4, len(to_run))) as pool:
                res_list = list(pool.map(_one, to_run))
        tool_call_msgs = []
        tool_resp_msgs = []
        for q, result, elapsed in res_list:
            calls += 1
            yield dict(
                type="tool",
                name=q["name"],
                arguments=q["arguments"] if isinstance(q["arguments"], dict) else {},
                ok="error" not in result,
                error=result.get("error"),
                seconds=round(elapsed, 2),
            )
            for link in result.get("links", []):
                yield dict(type="link", **link)
            vis = extract_visual(q["name"], result)
            if vis and vis.get("kind") not in emitted_visual_kinds:
                emitted_visual_kinds.add(vis.get("kind"))
                yield dict(type="visual", visual=vis)
            text, card = evidence.add(q["name"], result)
            if card:
                yield card
            tool_call_msgs.append({"function": q})
            tool_resp_msgs.append(dict(role="tool", tool_name=q["name"], content=text))
        messages.append(dict(role="assistant", content="", tool_calls=tool_call_msgs))
        messages.extend(tool_resp_msgs)

    def execute(query):
        yield from execute_batch([query])

    if initial_queries:
        yield from execute_batch(list(initial_queries))
    elif initial_query:
        yield from execute(initial_query)
    resample = resampled = planned = answer_only = False
    for round_index in range(MAX_ROUNDS):
        if job:
            job.check()
        from api.agent.site_answers import site_answer, site_greeting
        direct=site_answer(question,evidence,'Respond in English.' in system_prompt)
        if direct is None and not evidence.records and '公司现场模式' in system_prompt:
            direct=site_greeting(question,'Respond in English.' in system_prompt)
        if direct is not None:
            yield dict(type='token',text=direct)
            yield dict(type='done',model=model,tool_calls=calls,revised=revised,
                       seconds=round(time.time()-started,1),first_token_seconds=round(time.time()-started,1),
                       tokens=generated,tokens_per_second=None,response_mode='verified_site_facts',verification=evidence.verify(direct,question))
            return
        final = round_index == MAX_ROUNDS - 1 or calls >= MAX_CALLS
        options = {"num_ctx": NUM_CTX, "num_predict": 2200 if think else 1600, **SAMPLING}
        if resample:
            options["temperature"] = max(0.7, options["temperature"])
        payload = {
            "model": model,
            "messages": messages,
            "tools": tools.specs(context),
            "stream": True,
            "think": bool(think),
            "keep_alive": KEEP_ALIVE,
            "options": options,
        }
        if final or answer_only:
            payload.pop("tools")
        if final:
            payload["messages"] = messages + [
                {
                    "role": "user",
                    "content": "（系统）查询次数已用完，请只根据已有工具结果直接回答。",
                }
            ]
        content, tool_calls = [], []
        completed = False
        emitted_any = False
        stream_buf = ""
        in_think = False
        emitted_think = False
        ref_tag_re = re.compile(r"[ \t]*\[(?:E|KB)\d+(?:\s*[,，、]\s*(?:E|KB)?\d+)*\](?!\()", flags=re.I)

        def _drain_stream(flush: bool = False):
            nonlocal stream_buf, in_think, emitted_think, emitted_any
            out_chunks = []
            while stream_buf:
                if in_think:
                    end_idx = stream_buf.lower().find("</think>")
                    if end_idx == -1:
                        # Keep only trailing partial "</think>" prefix
                        stream_buf = stream_buf[-8:] if len(stream_buf) > 8 else stream_buf
                        break
                    stream_buf = stream_buf[end_idx + 8 :]
                    in_think = False
                    continue
                low = stream_buf.lower()
                t_idx = low.find("<think>")
                if t_idx != -1:
                    before = stream_buf[:t_idx]
                    stream_buf = stream_buf[t_idx + 7 :]
                    in_think = True
                    if not emitted_think:
                        emitted_think = True
                        out_chunks.append(dict(type="thinking"))
                    if before:
                        cleaned = ref_tag_re.sub("", before)
                        if cleaned:
                            emitted_any = True
                            out_chunks.append(dict(type="token", text=cleaned))
                    continue
                if not flush:
                    # Hold trailing partial "<think" or "[E..." tag across chunk boundaries
                    hold = len(stream_buf)
                    lt = stream_buf.rfind("<")
                    if lt != -1 and len(stream_buf) - lt < 8 and "<think>".startswith(low[lt:]):
                        hold = min(hold, lt)
                    lb = stream_buf.rfind("[")
                    if lb != -1 and "]" not in stream_buf[lb:] and len(stream_buf) - lb < 20:
                        hold = min(hold, lb)
                    if hold == 0:
                        break
                    piece = stream_buf[:hold]
                    stream_buf = stream_buf[hold:]
                else:
                    piece = stream_buf
                    stream_buf = ""
                cleaned = ref_tag_re.sub("", piece)
                if cleaned:
                    emitted_any = True
                    out_chunks.append(dict(type="token", text=cleaned))
            return out_chunks

        try:
            with _chat_open(payload, job) as response:
                for raw in response:
                    if job:
                        job.check()
                    if not raw.strip():
                        continue
                    chunk = json.loads(raw)
                    if chunk.get("error"):
                        raise OSError("upstream stream error")
                    message = chunk.get("message") or {}
                    if message.get("thinking") and not emitted_think:
                        emitted_think = True
                        yield dict(type="thinking")
                    if message.get("content"):
                        if first_token is None:
                            first_token = time.time() - started
                        piece = message["content"]
                        content.append(piece)
                        if not tool_calls:
                            stream_buf += piece
                            for ev in _drain_stream(flush=False):
                                yield ev
                    if message.get("tool_calls"):
                        tool_calls.extend((message.get("tool_calls") or [])[:MAX_CALLS])
                        tool_calls = tool_calls[:MAX_CALLS]
                    if chunk.get("done"):
                        completed = True
                        generated += chunk.get("eval_count", 0)
                        generation_seconds += chunk.get("eval_duration", 0) / 1e9
                        break
                if not completed:
                    raise OSError("upstream stream ended before completion")
        except (OSError, ValueError, http.client.HTTPException, urllib.error.URLError):
            if job:
                job.check()
            if emitted_any:
                yield dict(type="retract")
                emitted_any = False
            if not content and not resampled and not final:
                # Ollama 0.40 answers a malformed qwen3.5 tool call with HTTP 500 ("expected
                # element type <function>"); a low temperature repeats it, so the round is
                # sampled once more at a higher one.
                resample = resampled = True
                continue
            if not content and not planned and not final and hasattr(tools, "gap_query"):
                # Still no valid call: query what the question names on the server and
                # let the model answer from those results without tools.
                planned = answer_only = True
                for query in _planned_queries(question, tools):
                    yield from execute(query)
                messages.append(
                    {
                        "role": "user",
                        "content": "（系统）上一步没有生成有效的工具调用，系统已按问题查询了上面的数据。"
                        "请只根据本轮工具结果直接给出最终回答：" + question,
                    }
                )
                continue
            yield dict(type="error", message="本地模型未完整返回结果，请检查连接后重试。")
            return
        resample = False
        answer = re.sub(r"<think>[\s\S]*?(?:</think>|$)", "", "".join(content), flags=re.I)
        if final and tool_calls and not answer.strip():
            if emitted_any:
                yield dict(type="retract")
            yield dict(type="error", message="查询步骤过多，已停止。请把问题拆小后重试。")
            return
        if not tool_calls or final:
            verification = evidence.verify(answer, question)
            # Verify figures silently against this turn's tool outputs without requiring inline [E#]/[KB#] tags.
            unverified = list(dict.fromkeys(verification["unverified"]))
            causal = verification["causal"]
            # Silently recover in the backend if the model forgot to call tools or fabricated a number.
            if (unverified or causal) and not revised and not final:
                if emitted_any:
                    yield dict(type="revise")
                revised = True
                rule = CAUSAL_RULE if causal else ""
                gap = _gap(question, answer, unverified, evidence) if unverified else []
                query = None
                if not evidence.results and unverified:
                    # Model answered from memory without querying any tool: fetch the right grounding tool silently.
                    if re.search(r'实时|当前|现在|模型|输出|预测|预警|报警|剩余|live|forecast|model', question, re.I):
                        query = dict(name="get_dual_forecast_status", arguments={})
                    else:
                        query = dict(name="get_data_coverage", arguments={})
                elif gap and hasattr(tools, "gap_query"):
                    try:
                        query = tools.gap_query(question, gap)
                    except Exception:
                        query = None
                if query:
                    yield from execute(query)
                    messages.append(
                        {
                            "role": "user",
                            "content": "（系统）上面是系统已为你查好的最新数据；"
                            + rule
                            + "请只根据本轮工具结果直接给出最终回答，不要输出内部编号或免责套话：" + question,
                        }
                    )
                else:
                    messages += [
                        {"role": "assistant", "content": answer},
                        {"role": "user", "content": _chat_revision_note(unverified, causal)},
                    ]
                continue
            if unverified and not evidence.results:
                if emitted_any:
                    yield dict(type="retract")
                yield dict(type="error", message="本轮未取得可核对的数据，请明确参数和时段后重试。")
                return
            # Flush remaining tail buffer from live stream
            for ev in _drain_stream(flush=True):
                yield ev
            clean_answer = ref_tag_re.sub("", answer).strip()
            if not emitted_any and clean_answer:
                yield dict(type="token", text=clean_answer)
            if (
                evidence.results
                and WHY.search(question)
                and not re.search(r"原因|\bcause", clean_answer, re.I)
                and not HEDGE.search(clean_answer)
            ):
                yield dict(type="token", text="\n\n" + CAUSE_LIMIT[question.isascii()])
            yield dict(
                type="done",
                model=model,
                tool_calls=calls,
                revised=revised,
                seconds=round(time.time() - started, 1),
                first_token_seconds=None if first_token is None else round(first_token, 2),
                tokens=generated,
                tokens_per_second=round(generated / generation_seconds, 1)
                if generation_seconds > 0 and generated > 0
                else None,
                verification=verification,
            )
            return
        # Pre-tool narration was never meant as the final answer; retract if streamed.
        if emitted_any:
            yield dict(type="retract")
        messages.append({"role": "assistant", "content": answer, "tool_calls": tool_calls})
        pending_exec = []
        dup_names = []
        for call in tool_calls:
            if job:
                job.check()
            if calls + len(pending_exec) >= MAX_CALLS:
                break
            function = call.get("function") or {}
            name = function.get("name", "")
            arguments = function.get("arguments") or {}
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except ValueError:
                    arguments = None
            signature = json.dumps([name, arguments], sort_keys=True, ensure_ascii=False)
            if signature in seen:
                dup_names.append(name)
                continue
            seen.add(signature)
            pending_exec.append((name, arguments))
        for dup_name in dup_names:
            messages.append(
                {
                    "role": "tool",
                    "tool_name": dup_name,
                    "content": "这个查询刚才已执行过，结果见上文。请直接根据已有结果回答，或换一个查询。",
                }
            )
        if len(pending_exec) == 1:
            n0, a0 = pending_exec[0]
            began = time.time()
            batch_results = [(n0, a0, tools.call(n0, a0, context), time.time() - began)]
        elif len(pending_exec) > 1:
            def _run_call(pair):
                nm, ag = pair
                t0 = time.time()
                return nm, ag, tools.call(nm, ag, context), time.time() - t0
            with ThreadPoolExecutor(max_workers=min(4, len(pending_exec))) as pool:
                batch_results = list(pool.map(_run_call, pending_exec))
        else:
            batch_results = []
        for name, arguments, result, elapsed in batch_results:
            calls += 1
            yield dict(
                type="tool",
                name=name,
                arguments=arguments if isinstance(arguments, dict) else {},
                ok="error" not in result,
                error=result.get("error"),
                seconds=round(elapsed, 2),
            )
            for link in result.get("links", []):
                yield dict(type="link", **link)
            vis = extract_visual(name, result)
            if vis and vis.get("kind") not in emitted_visual_kinds:
                emitted_visual_kinds.add(vis.get("kind"))
                yield dict(type="visual", visual=vis)
            text, card = evidence.add(name, result)
            if card:
                yield card
            messages.append({"role": "tool", "tool_name": name, "content": text})
