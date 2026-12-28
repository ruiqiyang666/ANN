"""Thin FastAPI adapter mounting the modular Vega AgentService onto the dashboard app."""

from agent.service import AgentService
from api.agent.intent_router import route_initial_query
from api.agent.prompts import BASE_PROMPT, DEVICES, FIELD_TABLE, build_system_prompt

# Backwards-compatible aliases
_system_prompt = build_system_prompt
_site_initial_query = route_initial_query


def register_agent(app):
    """Mount all /api/agent/* endpoints (chat, diagnose, sessions, kb, briefing, status)."""
    service = AgentService(app)
    service.register_routes()
    return service
