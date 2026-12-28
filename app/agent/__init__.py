"""Vega Offline Agent Engine — zero-dependency modular runtime for industrial dashboards.

Architecture:
  provider.py   - Unified local LLM inference adapter (Ollama native + OpenAI-compatible vLLM/llama.cpp)
  memory.py     - SQLite-backed multi-turn session store & structured tool context memory
  registry.py   - Domain-grouped tool registry, parallel execution & visual card extraction
  guardrails.py - Industrial numeric grounding, causal-claim checks & output sanitization
  runtime.py    - Standard ReAct / Tool-Use execution loop with silent verification & offline fallback
  service.py    - FastAPI route wiring, pre-warm cache & unified briefing integration
"""

from agent.provider import LLMProvider, configured_provider
from agent.memory import SessionStore
from agent.registry import ToolRegistry
from agent.runtime import AgentRunner

__all__ = [
    "AgentRunner",
    "LLMProvider",
    "SessionStore",
    "ToolRegistry",
    "configured_provider",
]
