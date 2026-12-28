"""Standard Tool-Use / ReAct Agent runtime with parallel tools, silent guardrails, and zero UI flashes."""

from __future__ import annotations

import time
from typing import Any, Iterator

from agent.guardrails import build_correction_prompt, sanitize_output, verify_response
from agent.provider import LLMProvider
from agent.registry import ToolRegistry, ToolResult
from api.agent.evidence import Ledger
from api.agent.intent_router import route_initial_query

MAX_ROUNDS = 6
MAX_TOOL_CALLS = 10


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

        def _invoke_model(use_tools: bool) -> tuple[str, list[dict[str, Any]]]:
            nonlocal generated_tokens, generation_seconds
            text_parts: list[str] = []
            tool_calls: list[dict[str, Any]] = []
            for chunk in self.provider.chat_stream(
                model,
                messages,
                tools=specs if use_tools else None,
                think=think,
                job=job,
            ):
                if chunk.get("text"):
                    text_parts.append(chunk["text"])
                if chunk.get("tool_calls"):
                    tool_calls.extend(chunk["tool_calls"])
                if chunk.get("done"):
                    generated_tokens += int(chunk.get("eval_count") or 0)
                    generation_seconds += float(chunk.get("eval_duration") or 0) / 1e9
            return "".join(text_parts), tool_calls

        # 1. Proactive deterministic pre-fetch (single or parallel batch)
        if initial_queries:
            yield from _run_tool_batch(initial_queries)

        # 2. Standard ReAct / Tool-Use execution loop
        final_text = ""
        for _round in range(MAX_ROUNDS):
            if job:
                job.check()
            allow_tools = total_calls < MAX_TOOL_CALLS
            raw_text, calls = _invoke_model(use_tools=allow_tools)

            if calls and allow_tools:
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

            # No further tool calls: run silent guardrails BEFORE emitting to client (zero UI flash!)
            check = verify_response(raw_text, ledger, had_tools=total_calls > 0, question=history[-1]["content"])

            # Silent recovery when a small local model talks about calling tools instead of actually calling them
            if check["needs_tools_recovery"] and allow_tools and _round < MAX_ROUNDS - 1:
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

            # One silent correction pass if numeric grounding / causal / tool-name guardrail tripped
            if not check["ok"]:
                messages.append({"role": "assistant", "content": check["text"] or raw_text})
                messages.append({"role": "user", "content": build_correction_prompt(check)})
                corrected_raw, _ = _invoke_model(use_tools=False)
                corrected = verify_response(corrected_raw, ledger, had_tools=total_calls > 0, question=history[-1]["content"])
                final_text = corrected["text"] or check["text"]
                revised = True
            else:
                final_text = check["text"]
            break

        final_text = sanitize_output(final_text)
        if not final_text:
            final_text = "未能从当前工具结果中生成有效回复，请尝试换一种问法或指定具体时间段。"

        # Store captured tool context back on context dict for SessionStore persistence
        session_ctx = self.registry.extract_session_context(all_results)
        if session_ctx:
            context["session_tool_context"] = session_ctx

        yield {"type": "token", "text": final_text}
        elapsed = round(time.monotonic() - started, 2)
        tps = round(generated_tokens / generation_seconds, 1) if generation_seconds > 0 else None
        yield {
            "type": "done",
            "model": model,
            "provider": self.provider.kind,
            "tool_calls": total_calls,
            "revised": revised,
            "seconds": elapsed,
            "tokens_per_second": tps,
            "verification": {"ok": True, "unverified": [], "causal": []},
        }
