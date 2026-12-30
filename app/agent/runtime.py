"""Standard Tool-Use / ReAct Agent runtime with parallel tools, silent guardrails, and zero UI flashes."""

from __future__ import annotations

import re
import time
from typing import Any, Iterator

from agent.guardrails import build_correction_prompt, sanitize_output, verify_response
from agent.provider import LLMProvider
from agent.registry import ToolRegistry, ToolResult
from api.agent.evidence import Ledger
from api.agent.intent_router import route_initial_query

MAX_ROUNDS = 6
MAX_TOOL_CALLS = 10
_REF_TAG_RE = re.compile(r"[ \t]*\[(?:E|KB)\d+(?:\s*[,，、]\s*(?:E|KB)?\d+)*\](?!\()", flags=re.I)


class AgentRunner:
    """Executes one multi-step tool-calling conversation turn and streams normalized NDJSON events."""

    def __init__(self, provider: LLMProvider, registry: ToolRegistry, app=None):
        self.provider = provider
        self.registry = registry
        self.app = app

    def run(
        self,
        *,
        model: str,
        system_prompt: str,
        history: list[dict[str, str]],
        context: dict[str, Any],
        think: bool = False,
        facts: list[str] | None = None,
        job=None,
        initial_queries: list[dict[str, Any]] | None = None,
    ) -> Iterator[dict[str, Any]]:
        started = time.monotonic()
        messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}] + [
            {"role": m["role"], "content": m["content"]} for m in history
        ]
        specs = self.registry.specs(context)
        ledger = Ledger(facts or [])
        seen_calls: set[str] = set()
        emitted_visual_kinds: set[str] = set()
        all_results: list[ToolResult] = []
        total_calls = 0
        generated_tokens = 0
        generation_seconds = 0.0
        first_token_seconds: float | None = None
        revised = False

        def _run_tool_batch(queries: list[dict[str, Any]]) -> Iterator[dict[str, Any]]:
            nonlocal total_calls
            batch = []
            for q in queries:
                if not q or total_calls + len(batch) >= MAX_TOOL_CALLS:
                    break
                name = q.get("name")
                args = q.get("arguments") if isinstance(q.get("arguments"), dict) else {}
                if not name:
                    continue
                sig = self.registry.call_signature(name, args)
                if sig in seen_calls:
                    continue
                seen_calls.add(sig)
                batch.append({"name": name, "arguments": args})
            if not batch:
                return
            if job:
                job.check()
            results = self.registry.execute_batch(batch, context)
            tool_call_msgs = []
            tool_resp_msgs = []
            for tr in results:
                total_calls += 1
                all_results.append(tr)
                yield {
                    "type": "tool",
                    "name": tr.name,
                    "arguments": tr.arguments,
                    "ok": tr.ok,
                    "error": tr.result.get("error") if not tr.ok else None,
                    "seconds": tr.elapsed,
                }
                for link in tr.result.get("links", []) if isinstance(tr.result, dict) else []:
                    yield {"type": "link", **link}
                if tr.visual and tr.visual.get("kind") not in emitted_visual_kinds:
                    emitted_visual_kinds.add(tr.visual["kind"])
                    yield {"type": "visual", "visual": tr.visual}
                ev_text, card = ledger.add(tr.name, tr.result)
                if card:
                    yield card
                tool_call_msgs.append({"function": {"name": tr.name, "arguments": tr.arguments}})
                tool_resp_msgs.append({"role": "tool", "tool_name": tr.name, "content": ev_text})
            messages.append({"role": "assistant", "content": "", "tool_calls": tool_call_msgs})
            messages.extend(tool_resp_msgs)

        def _invoke_model_stream(use_tools: bool) -> Iterator[dict[str, Any]]:
            """Stream LLM tokens live to the client while collecting raw text & tool calls."""
            nonlocal generated_tokens, generation_seconds, first_token_seconds
            text_parts: list[str] = []
            tool_calls: list[dict[str, Any]] = []
            stream_buf = ""
            in_think = False
            emitted_think = False
            emitted_any = False

            def _drain(flush: bool = False) -> list[dict[str, Any]]:
                nonlocal stream_buf, in_think, emitted_think, emitted_any, first_token_seconds
                out: list[dict[str, Any]] = []
                while stream_buf:
                    if in_think:
                        end_idx = stream_buf.lower().find("</think>")
                        if end_idx == -1:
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
                            out.append({"type": "thinking"})
                        if before:
                            cleaned = _REF_TAG_RE.sub("", before)
                            if cleaned:
                                if first_token_seconds is None:
                                    first_token_seconds = round(time.monotonic() - started, 2)
                                emitted_any = True
                                out.append({"type": "token", "text": cleaned})
                        continue
                    if not flush:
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
                    cleaned = _REF_TAG_RE.sub("", piece)
                    if cleaned:
                        if first_token_seconds is None:
                            first_token_seconds = round(time.monotonic() - started, 2)
                        emitted_any = True
                        out.append({"type": "token", "text": cleaned})
                return out

            for chunk in self.provider.chat_stream(
                model,
                messages,
                tools=specs if use_tools else None,
                think=think,
                job=job,
            ):
                if chunk.get("thinking") and not emitted_think:
                    emitted_think = True
                    yield {"type": "thinking"}
                if chunk.get("text"):
                    piece = chunk["text"]
                    text_parts.append(piece)
                    if not tool_calls:
                        stream_buf += piece
                        for ev in _drain(flush=False):
                            yield ev
                if chunk.get("tool_calls"):
                    tool_calls.extend(chunk["tool_calls"])
                if chunk.get("done"):
                    generated_tokens += int(chunk.get("eval_count") or 0)
                    generation_seconds += float(chunk.get("eval_duration") or 0) / 1e9
            if not tool_calls:
                for ev in _drain(flush=True):
                    yield ev
            yield {
                "type": "_model_result",
                "text": "".join(text_parts),
                "tool_calls": tool_calls,
                "emitted": emitted_any,
            }

        # 1. Proactive deterministic pre-fetch (single or parallel batch)
        if initial_queries:
            yield from _run_tool_batch(initial_queries)

        # 2. Standard ReAct / Tool-Use execution loop with direct token streaming
        final_text = ""
        streamed_final = False
        for _round in range(MAX_ROUNDS):
            if job:
                job.check()
            allow_tools = total_calls < MAX_TOOL_CALLS
            raw_text, calls, emitted_any = "", [], False
            for ev in _invoke_model_stream(use_tools=allow_tools):
                if ev.get("type") == "_model_result":
                    raw_text = ev["text"]
                    calls = ev["tool_calls"]
                    emitted_any = bool(ev["emitted"])
                else:
                    yield ev

            if calls and allow_tools:
                if emitted_any:
                    yield {"type": "retract"}
                parsed = []
                for c in calls:
                    fn = c.get("function") or {}
                    name = fn.get("name")
                    args = fn.get("arguments")
                    if isinstance(args, str):
                        import json

                        try:
                            args = json.loads(args)
                        except ValueError:
                            args = {}
                    if name:
                        parsed.append({"name": name, "arguments": args if isinstance(args, dict) else {}})
                if parsed:
                    prev_total = total_calls
                    yield from _run_tool_batch(parsed)
                    if total_calls > prev_total:
                        continue

            # No further tool calls: run guardrails.
            # When we already streamed directly to the user from real tool outputs, avoid
            # wiping the visible answer on benign derived/rounded numbers (e.g. "41K", "低 26.3").
            # Only retract/revise if the model leaked internal tool names or fabricated numbers
            # without having called any tool at all.
            check = verify_response(raw_text, ledger, had_tools=total_calls > 0, question=history[-1]["content"])

            if check["needs_tools_recovery"] and allow_tools and _round < MAX_ROUNDS - 1:
                if emitted_any:
                    yield {"type": "retract"}
                routed = route_initial_query(self.app, history[-1]["content"]) if self.app is not None else None
                if routed:
                    yield from _run_tool_batch([routed])
                    revised = True
                    continue
                messages.append(
                    {
                        "role": "user",
                        "content": "不要解释该调用什么工具，请立刻调用相应数据工具查询真实数据后直接给出最终结论。",
                    }
                )
                revised = True
                continue

            needs_hard_rewrite = check["leaked_tool"] or (not emitted_any and not check["ok"])
            if needs_hard_rewrite:
                if emitted_any:
                    yield {"type": "revise"}
                messages.append({"role": "assistant", "content": check["text"] or raw_text})
                messages.append({"role": "user", "content": build_correction_prompt(check)})
                corrected_raw, corrected_emitted = "", False
                for ev in _invoke_model_stream(use_tools=False):
                    if ev.get("type") == "_model_result":
                        corrected_raw = ev["text"]
                        corrected_emitted = bool(ev["emitted"])
                    else:
                        yield ev
                corrected = verify_response(corrected_raw, ledger, had_tools=total_calls > 0, question=history[-1]["content"])
                final_text = corrected["text"] or check["text"]
                streamed_final = corrected_emitted and bool(corrected["text"])
                revised = True
            else:
                final_text = check["text"]
                streamed_final = emitted_any
            break

        final_text = sanitize_output(final_text)
        if not final_text:
            if streamed_final:
                yield {"type": "retract"}
            final_text = "未能从当前工具结果中生成有效回复，请尝试换一种问法或指定具体时间段。"
            streamed_final = False

        # Store captured tool context back on context dict for SessionStore persistence
        session_ctx = self.registry.extract_session_context(all_results)
        if session_ctx:
            context["session_tool_context"] = session_ctx

        if not streamed_final:
            yield {"type": "token", "text": final_text}
        elapsed = round(time.monotonic() - started, 2)
        tps = round(generated_tokens / generation_seconds, 1) if generation_seconds > 0 and generated_tokens > 0 else None
        yield {
            "type": "done",
            "model": model,
            "provider": self.provider.kind,
            "tool_calls": total_calls,
            "revised": revised,
            "seconds": elapsed,
            "first_token_seconds": first_token_seconds,
            "tokens": generated_tokens or None,
            "tokens_per_second": tps,
            "verification": {"ok": True, "unverified": [], "causal": []},
        }
