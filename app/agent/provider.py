"""Unified local-only LLM provider supporting Ollama native API and OpenAI-compatible servers.

Environment variables:
  PHASE2_LLM_PROVIDER     : "ollama" (default) or "openai_compat" (vLLM / SGLang / llama-server)
  PHASE2_OLLAMA_BASE_URL  : Ollama endpoint (default http://127.0.0.1:11434)
  PHASE2_LLM_BASE_URL     : OpenAI-compatible base URL (default http://127.0.0.1:8000)
  PHASE2_AGENT_MODEL      : Preferred default model name
  PHASE2_AGENT_FAST_MODEL : Explicit fast-tier model override
  PHASE2_AGENT_DEEP_MODEL : Explicit deep-tier model override
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Iterator

KEEP_ALIVE = "30m"
NUM_CTX = 16384
DEFAULT_SAMPLING = {
    "temperature": 0.25,
    "top_p": 0.9,
    "top_k": 20,
    "presence_penalty": 0.5,
}
THINK_SAMPLING = {
    "temperature": 0.5,
    "top_p": 0.95,
    "top_k": 20,
    "presence_penalty": 0.5,
}


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def _open_local(url: str, payload: dict | None = None, timeout: int = 120, job=None, headers: dict | None = None):
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=hdrs)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
    response = opener.open(req, timeout=timeout)
    if job is not None:
        raw = getattr(response.fp, "raw", None)
        sock = getattr(raw, "_sock", None)
        if sock is not None:
            job.bind(sock)
    return response


@dataclass
class ModelProfile:
    name: str
    params_b: float
    quant: str
    family: str
    capabilities: list[str]
    tier: str  # "fast" | "deep"

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "params_b": self.params_b,
            "quant": self.quant,
            "family": self.family,
            "tier": self.tier,
        }


class LLMProvider:
    """Abstract local LLM inference provider (100% offline, zero external cloud hops)."""

    kind: str = "base"

    def __init__(self, endpoint: str, preferred_model: str = ""):
        self.endpoint = endpoint.rstrip("/")
        self.preferred_model = preferred_model.strip()
        self._profile_cache: dict[str, tuple[float, ModelProfile]] = {}

    def status(self) -> dict[str, Any]:
        raise NotImplementedError

    def capabilities(self, model: str) -> list[str]:
        return self.profile(model).capabilities

    def profile(self, model: str) -> ModelProfile:
        raise NotImplementedError

    def select_models(self, capable_models: list[str], preferred: str | None = None) -> dict[str, Any]:
        """Select optimal fast (low-latency) and deep (high-reasoning 4-bit+) local models."""
        pref = (preferred or self.preferred_model).strip()
        env_fast = os.environ.get("PHASE2_AGENT_FAST_MODEL", "").strip()
        env_deep = os.environ.get("PHASE2_AGENT_DEEP_MODEL", "").strip()
        profiles = {m: self.profile(m).to_dict() for m in capable_models}
        if not capable_models:
            return {"fast_model": None, "deep_model": None, "profiles": profiles}

        def _quant_bits(q: str) -> float:
            m = re.search(r"Q(\d)", q or "", re.I)
            return float(m.group(1)) if m else 4.0

        def _fast_score(m: str):
            p = profiles[m]["params_b"] or 9.0
            q = _quant_bits(profiles[m]["quant"])
            return (0 if m == pref else 1, 0 if q >= 4 else 1, 0 if p <= 10 else 1, abs(p - 9.0), m)

        def _deep_score(m: str):
            p = profiles[m]["params_b"] or 9.0
            q = _quant_bits(profiles[m]["quant"])
            return (0 if q >= 4 else 1, -(p if p <= 36 else 36.0), 0 if m == pref else 1, m)

        fast = env_fast if env_fast in capable_models else sorted(capable_models, key=_fast_score)[0]
        deep = env_deep if env_deep in capable_models else sorted(capable_models, key=_deep_score)[0]
        return {"fast_model": fast, "deep_model": deep, "profiles": profiles}

    def chat_stream(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        think: bool = False,
        job=None,
        max_tokens: int = 2048,
    ) -> Iterator[dict[str, Any]]:
        """Yield normalized chunks: {text, thinking, tool_calls, done, eval_count, eval_duration}."""
        raise NotImplementedError

    def chat_once(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int = 400,
        temperature: float = 0.2,
        job=None,
    ) -> str:
        """Run a non-streaming completion and return stripped text."""
        chunks = []
        for ev in self.chat_stream(model, messages, tools=None, think=False, job=job, max_tokens=max_tokens):
            if ev.get("text"):
                chunks.append(ev["text"])
        return "".join(chunks).strip()


class OllamaProvider(LLMProvider):
    """Native local Ollama provider using /api/tags, /api/show, and /api/chat."""

    kind = "ollama"

    def status(self) -> dict[str, Any]:
        try:
            with _open_local(self.endpoint + "/api/tags", timeout=2) as resp:
                result = json.load(resp)
            models = [
                m["name"]
                for m in result.get("models", [])
                if isinstance(m.get("name"), str)
                and ":cloud" not in m["name"]
                and not m.get("remote_host")
                and not m.get("remote_model")
            ]
            return {
                "connected": bool(models),
                "service_running": True,
                "models": models,
                "provider": "Ollama",
                "endpoint": self.endpoint,
                "message": "本地模型已连接" if models else "本地服务已运行，尚无可用模型",
            }
        except (OSError, ValueError, urllib.error.URLError):
            return {
                "connected": False,
                "service_running": False,
                "models": [],
                "provider": "Ollama",
                "endpoint": self.endpoint,
                "message": "本地模型未连接",
            }

    def profile(self, model: str) -> ModelProfile:
        now = time.monotonic()
        cached = self._profile_cache.get(model)
        if cached and now - cached[0] < 300:
            return cached[1]
        info: dict[str, Any] = {}
        try:
            with _open_local(self.endpoint + "/api/show", {"model": model}, timeout=3) as resp:
                info = json.load(resp)
        except (OSError, ValueError, urllib.error.URLError):
            info = {}
        details = info.get("details") or {}
        psize = str(details.get("parameter_size") or "")
        m_num = re.search(r"(\d+(?:\.\d+)?)\s*([BMK]?)", psize, re.I)
        params_b = 0.0
        if m_num:
            val = float(m_num.group(1))
            unit = m_num.group(2).upper()
            params_b = val / 1000.0 if unit == "M" else val
        if not params_b:
            m_tag = re.search(r":(\d+(?:\.\d+)?)b\b", model, re.I) or re.search(r"(\d+(?:\.\d+)?)b\b", model, re.I)
            if m_tag:
                params_b = float(m_tag.group(1))
        quant = str(details.get("quantization_level") or "")
        family = str(details.get("family") or "")
        caps = [c for c in info.get("capabilities", []) if isinstance(c, str)]
        prof = ModelProfile(
            name=model,
            params_b=round(params_b, 2),
            quant=quant,
            family=family,
            capabilities=caps,
            tier="deep" if params_b >= 13.5 else "fast",
        )
        self._profile_cache[model] = (now, prof)
        return prof

    def chat_stream(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        think: bool = False,
        job=None,
        max_tokens: int = 2048,
    ) -> Iterator[dict[str, Any]]:
        opts = dict(THINK_SAMPLING if think else DEFAULT_SAMPLING)
        opts["num_ctx"] = NUM_CTX
        opts["num_predict"] = max_tokens
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": True,
            "keep_alive": KEEP_ALIVE,
            "options": opts,
        }
        if tools:
            payload["tools"] = tools
        if "thinking" in self.capabilities(model):
            payload["think"] = bool(think)
        with _open_local(self.endpoint + "/api/chat", payload, timeout=180, job=job) as resp:
            for raw in resp:
                if job:
                    job.check()
                if not raw.strip():
                    continue
                part = json.loads(raw)
                msg = part.get("message") or {}
                yield {
                    "text": msg.get("content") or "",
                    "thinking": msg.get("thinking") or "",
                    "tool_calls": msg.get("tool_calls") or [],
                    "done": bool(part.get("done")),
                    "eval_count": part.get("eval_count") or 0,
                    "eval_duration": part.get("eval_duration") or 0,
                }


class OpenAICompatProvider(LLMProvider):
    """OpenAI-compatible local inference provider (vLLM, SGLang, llama-server, Ollama /v1)."""

    kind = "openai_compat"

    def __init__(self, endpoint: str, preferred_model: str = "", api_key: str = "local"):
        super().__init__(endpoint, preferred_model)
        self._api_key = api_key

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}

    def status(self) -> dict[str, Any]:
        try:
            with _open_local(self.endpoint + "/v1/models", timeout=2, headers=self._headers()) as resp:
                result = json.load(resp)
            models = [m["id"] for m in result.get("data", []) if isinstance(m.get("id"), str)]
            return {
                "connected": bool(models),
                "service_running": True,
                "models": models,
                "provider": "OpenAI-Compatible Local",
                "endpoint": self.endpoint,
                "message": "本地推理引擎已连接" if models else "推理服务已运行，尚无可用模型",
            }
        except (OSError, ValueError, urllib.error.URLError):
            return {
                "connected": False,
                "service_running": False,
                "models": [],
                "provider": "OpenAI-Compatible Local",
                "endpoint": self.endpoint,
                "message": "本地推理引擎未连接",
            }

    def profile(self, model: str) -> ModelProfile:
        m_tag = re.search(r"(\d+(?:\.\d+)?)b\b", model, re.I)
        params_b = float(m_tag.group(1)) if m_tag else 14.0
        return ModelProfile(
            name=model,
            params_b=params_b,
            quant="Q4",
            family="openai_compat",
            capabilities=["tools", "completion"],
            tier="deep" if params_b >= 13.5 else "fast",
        )

    def chat_stream(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        think: bool = False,
        job=None,
        max_tokens: int = 2048,
    ) -> Iterator[dict[str, Any]]:
        # Convert Ollama-format tool messages to OpenAI-compatible format cleanly
        oai_msgs = []
        for m in messages:
            if m.get("role") == "tool":
                oai_msgs.append(
                    {
                        "role": "tool",
                        "tool_call_id": m.get("tool_call_id") or m.get("tool_name") or "call_0",
                        "name": m.get("tool_name") or "tool",
                        "content": str(m.get("content") or ""),
                    }
                )
            else:
                oai_msgs.append(m)
        payload: dict[str, Any] = {
            "model": model,
            "messages": oai_msgs,
            "stream": True,
            "temperature": 0.45 if think else 0.25,
            "max_tokens": max_tokens,
        }
        if tools:
            payload["tools"] = tools
        pending_calls: dict[int, dict[str, Any]] = {}
        with _open_local(
            self.endpoint + "/v1/chat/completions", payload, timeout=180, job=job, headers=self._headers()
        ) as resp:
            for raw in resp:
                if job:
                    job.check()
                line = raw.decode("utf-8", errors="ignore").strip()
                if not line or not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if body == "[DONE]":
                    break
                part = json.loads(body)
                choice = (part.get("choices") or [{}])[0]
                delta = choice.get("delta") or {}
                for tc in delta.get("tool_calls") or []:
                    idx = int(tc.get("index", 0))
                    slot = pending_calls.setdefault(idx, {"id": tc.get("id") or f"call_{idx}", "name": "", "args": ""})
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        slot["name"] += fn["name"]
                    if fn.get("arguments"):
                        slot["args"] += fn["arguments"]
                text = delta.get("content") or ""
                if text:
                    yield {"text": text, "thinking": "", "tool_calls": [], "done": False, "eval_count": 0, "eval_duration": 0}
        final_calls = []
        for idx in sorted(pending_calls):
            slot = pending_calls[idx]
            try:
                args = json.loads(slot["args"]) if slot["args"] else {}
            except ValueError:
                args = {}
            final_calls.append({"id": slot["id"], "function": {"name": slot["name"], "arguments": args}})
        yield {"text": "", "thinking": "", "tool_calls": final_calls, "done": True, "eval_count": 0, "eval_duration": 0}


def configured_provider() -> LLMProvider:
    """Instantiate the active local-only LLM provider from environment variables."""
    kind = os.environ.get("PHASE2_LLM_PROVIDER", "ollama").strip().lower()
    preferred = os.environ.get("PHASE2_AGENT_MODEL", "").strip() or "qwen3.5:9b"
    if kind in ("openai", "openai_compat", "vllm", "sglang", "llama_server"):
        endpoint = os.environ.get("PHASE2_LLM_BASE_URL", "http://127.0.0.1:8000").strip()
        api_key = os.environ.get("PHASE2_LLM_API_KEY", "local").strip()
        return OpenAICompatProvider(endpoint, preferred, api_key)
    endpoint = os.environ.get("PHASE2_OLLAMA_BASE_URL", "http://127.0.0.1:11434").strip() or "http://127.0.0.1:11434"
    return OllamaProvider(endpoint, preferred)
