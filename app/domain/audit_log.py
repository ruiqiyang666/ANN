"""Structured JSON audit log and TRL 4 field Shadow-mode feedback store.

Strictly advisory & read-only with respect to plant OT/PLC systems: records
operator dispositions (accepted / deferred / dismissed) and system lifecycle
events in a local SQLite database with JSONL and CSV export for technical audits.
"""

from __future__ import annotations

from contextlib import closing
import csv
from datetime import datetime, timezone, timedelta
import io
import json
from pathlib import Path
import sqlite3
import threading
from typing import Any

BEIJING_TZ = timezone(timedelta(hours=8))

VALID_CHANNELS = ("voltage", "feed", "general")
VALID_DECISIONS = ("accepted", "deferred", "dismissed")


def _now_iso() -> str:
    return datetime.now(BEIJING_TZ).replace(microsecond=0).isoformat()


class AuditStore:
    """Thread-safe SQLite store for structured audit logs and Shadow feedback."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.path), timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    def _init_schema(self) -> None:
        with self._lock, closing(self._connect()) as db:
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS audit_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    recorded_at TEXT NOT NULL,
                    category TEXT NOT NULL,
                    action TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    role TEXT NOT NULL,
                    channel TEXT,
                    model_version TEXT,
                    detail_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_audit_events_time ON audit_events(recorded_at DESC);
                CREATE INDEX IF NOT EXISTS idx_audit_events_cat ON audit_events(category);

                CREATE TABLE IF NOT EXISTS shadow_feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    recorded_at TEXT NOT NULL,
                    cycle_id TEXT NOT NULL,
                    channel TEXT NOT NULL,
                    decision TEXT NOT NULL,
                    predicted_hours REAL,
                    model_version TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    role TEXT NOT NULL,
                    note TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_shadow_time ON shadow_feedback(recorded_at DESC);
                CREATE INDEX IF NOT EXISTS idx_shadow_channel ON shadow_feedback(channel);
                """
            )
            db.commit()

    def record_event(
        self,
        *,
        category: str,
        action: str,
        actor: str = "system",
        role: str = "system",
        channel: str | None = None,
        model_version: str | None = None,
        detail: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        ts = _now_iso()
        payload = json.dumps(detail or {}, ensure_ascii=False, sort_keys=True)
        with self._lock, closing(self._connect()) as db:
            cur = db.execute(
                """
                INSERT INTO audit_events (recorded_at, category, action, actor, role, channel, model_version, detail_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (ts, category[:40], action[:64], actor[:64], role[:32], channel, model_version, payload),
            )
            row_id = cur.lastrowid
            db.commit()
        return {
            "id": row_id,
            "recorded_at": ts,
            "category": category[:40],
            "action": action[:64],
            "actor": actor[:64],
            "role": role[:32],
            "channel": channel,
            "model_version": model_version,
            "detail": detail or {},
        }

    def record_shadow(
        self,
        *,
        channel: str,
        decision: str,
        cycle_id: str = "unknown",
        predicted_hours: float | None = None,
        model_version: str = "unconfigured",
        actor: str = "operator",
        role: str = "worker",
        note: str = "",
    ) -> dict[str, Any]:
        if channel not in VALID_CHANNELS:
            raise ValueError(f"Unsupported channel: {channel}")
        if decision not in VALID_DECISIONS:
            raise ValueError(f"Unsupported decision: {decision}")
        clean_note = (note or "").strip()[:500]
        ts = _now_iso()
        with self._lock, closing(self._connect()) as db:
            cur = db.execute(
                """
                INSERT INTO shadow_feedback
                    (recorded_at, cycle_id, channel, decision, predicted_hours, model_version, actor, role, note)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ts,
                    (cycle_id or "unknown")[:64],
                    channel,
                    decision,
                    predicted_hours,
                    (model_version or "unconfigured")[:64],
                    (actor or "operator")[:64],
                    (role or "worker")[:32],
                    clean_note,
                ),
            )
            row_id = cur.lastrowid
            db.commit()

        entry = {
            "id": row_id,
            "recorded_at": ts,
            "cycle_id": (cycle_id or "unknown")[:64],
            "channel": channel,
            "decision": decision,
            "predicted_hours": predicted_hours,
            "model_version": (model_version or "unconfigured")[:64],
            "actor": (actor or "operator")[:64],
            "role": (role or "worker")[:32],
            "note": clean_note,
        }
        self.record_event(
            category="shadow_feedback",
            action=f"feedback.{decision}",
            actor=entry["actor"],
            role=entry["role"],
            channel=channel,
            model_version=entry["model_version"],
            detail={
                "feedback_id": row_id,
                "cycle_id": entry["cycle_id"],
                "predicted_hours": predicted_hours,
                "note": clean_note,
            },
        )
        return entry

    def list_events(self, *, limit: int = 50, category: str | None = None) -> list[dict[str, Any]]:
        limit = max(1, min(500, int(limit)))
        with self._lock, closing(self._connect()) as db:
            if category:
                rows = db.execute(
                    "SELECT * FROM audit_events WHERE category = ? ORDER BY id DESC LIMIT ?",
                    (category, limit),
                ).fetchall()
            else:
                rows = db.execute(
                    "SELECT * FROM audit_events ORDER BY id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        out = []
        for r in rows:
            item = dict(r)
            try:
                item["detail"] = json.loads(item.pop("detail_json") or "{}")
            except json.JSONDecodeError:
                item["detail"] = {}
            out.append(item)
        return out

    def list_shadow(self, *, limit: int = 50, channel: str | None = None) -> list[dict[str, Any]]:
        limit = max(1, min(500, int(limit)))
        with self._lock, closing(self._connect()) as db:
            if channel and channel in VALID_CHANNELS:
                rows = db.execute(
                    "SELECT * FROM shadow_feedback WHERE channel = ? ORDER BY id DESC LIMIT ?",
                    (channel, limit),
                ).fetchall()
            else:
                rows = db.execute(
                    "SELECT * FROM shadow_feedback ORDER BY id DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [dict(r) for r in rows]

    def summary(self) -> dict[str, Any]:
        with self._lock, closing(self._connect()) as db:
            total_events = db.execute("SELECT COUNT(*) FROM audit_events").fetchone()[0]
            counts = {k: 0 for k in VALID_DECISIONS}
            for row in db.execute("SELECT decision, COUNT(*) AS c FROM shadow_feedback GROUP BY decision"):
                if row["decision"] in counts:
                    counts[row["decision"]] = row["c"]
            latest_shadow = db.execute(
                "SELECT id, recorded_at, channel, decision, predicted_hours, actor FROM shadow_feedback ORDER BY id DESC LIMIT 1"
            ).fetchone()
        return {
            "audit_events_total": total_events,
            "shadow_total": sum(counts.values()),
            "shadow_by_decision": counts,
            "latest_shadow": dict(latest_shadow) if latest_shadow else None,
        }

    def export_jsonl(self, kind: str = "shadow", *, limit: int = 500) -> str:
        rows = self.list_shadow(limit=limit) if kind == "shadow" else self.list_events(limit=limit)
        return "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + ("\n" if rows else "")

    def export_csv(self, kind: str = "shadow", *, limit: int = 500) -> str:
        rows = self.list_shadow(limit=limit) if kind == "shadow" else self.list_events(limit=limit)
        buf = io.StringIO()
        if kind == "shadow":
            fields = [
                "id", "recorded_at", "cycle_id", "channel", "decision",
                "predicted_hours", "model_version", "actor", "role", "note",
            ]
        else:
            fields = [
                "id", "recorded_at", "category", "action", "actor",
                "role", "channel", "model_version", "detail",
            ]
        writer = csv.DictWriter(buf, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            row = dict(r)
            if "detail" in row and isinstance(row["detail"], dict):
                row["detail"] = json.dumps(row["detail"], ensure_ascii=False)
            writer.writerow(row)
        return buf.getvalue()
