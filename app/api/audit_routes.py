"""Structured audit log & TRL 4 field Shadow feedback REST endpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from fastapi import HTTPException, Query, Request
from fastapi.responses import Response
from pydantic import BaseModel, ConfigDict, Field

from domain.audit_log import AuditStore


class ShadowFeedbackRequest(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    channel: Literal["voltage", "feed", "general"] = "feed"
    decision: Literal["accepted", "deferred", "dismissed"]
    cycle_id: str = Field(default="unknown", max_length=64)
    predicted_hours: float | None = None
    model_version: str = Field(default="unconfigured", max_length=64)
    note: str = Field(default="", max_length=500)


def _actor_from_request(request: Request) -> tuple[str, str]:
    auth = getattr(request.state, "auth", None)
    user = auth.get("user") if isinstance(auth, dict) else getattr(request.state, "user", None)
    if isinstance(user, dict):
        return str(user.get("username") or user.get("name") or "operator"), str(user.get("role") or "worker")
    return "local_operator", "worker"


def register_audit_routes(app, db_path: Path) -> AuditStore:
    store = AuditStore(db_path)
    app.state.audit = store
    store.record_event(
        category="lifecycle",
        action="app.started",
        actor="system",
        role="system",
        detail={"runtime_mode": getattr(app.state, "runtime_mode", "unknown")},
    )

    @app.get("/api/audit/summary")
    def audit_summary():
        return store.summary()

    @app.get("/api/audit/events")
    def audit_events(
        limit: int = Query(50, ge=1, le=500),
        category: str | None = Query(default=None, max_length=40),
    ):
        return {"rows": store.list_events(limit=limit, category=category)}

    @app.get("/api/audit/shadow")
    def shadow_list(
        limit: int = Query(50, ge=1, le=500),
        channel: str | None = Query(default=None, max_length=20),
    ):
        return {"rows": store.list_shadow(limit=limit, channel=channel), "summary": store.summary()}

    @app.post("/api/audit/shadow")
    def shadow_record(body: ShadowFeedbackRequest, request: Request):
        actor, role = _actor_from_request(request)
        try:
            entry = store.record_shadow(
                channel=body.channel,
                decision=body.decision,
                cycle_id=body.cycle_id,
                predicted_hours=body.predicted_hours,
                model_version=body.model_version,
                actor=actor,
                role=role,
                note=body.note,
            )
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        return {"entry": entry, "summary": store.summary()}

    @app.get("/api/audit/export")
    def audit_export(
        kind: Literal["shadow", "events"] = "shadow",
        format: Literal["jsonl", "csv"] = "jsonl",
        limit: int = Query(500, ge=1, le=500),
    ):
        if format == "csv":
            payload = store.export_csv(kind, limit=limit)
            return Response(
                payload,
                media_type="text/csv; charset=utf-8",
                headers={"Content-Disposition": f'attachment; filename="phase2-{kind}.csv"'},
            )
        payload = store.export_jsonl(kind, limit=limit)
        return Response(
            payload,
            media_type="application/x-ndjson; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="phase2-{kind}.jsonl"'},
        )

    return store
