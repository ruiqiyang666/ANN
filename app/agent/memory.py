"""SQLite-backed multi-turn conversation store & structured tool context memory."""

from __future__ import annotations

import json
import pathlib
import secrets
import sqlite3
import threading
import time
from typing import Any


class SessionStore:
    """Persistent multi-turn session store with per-owner isolation and tool-state memory."""

    def __init__(self, db_path: str | pathlib.Path | None = None, max_sessions_per_owner: int = 40):
        self._lock = threading.Lock()
        self._max_sessions = max_sessions_per_owner
        self._db_path = str(db_path) if db_path else ":memory:"
        self._conn = self._open_conn(self._db_path)
        self._init_schema()

    def _open_conn(self, path: str) -> sqlite3.Connection:
        try:
            if path != ":memory:":
                pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(path, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA foreign_keys=ON")
            return conn
        except sqlite3.Error:
            conn = sqlite3.connect(":memory:", check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys=ON")
            return conn

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    owner_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    tool_context_json TEXT NOT NULL DEFAULT '{}'
                );
                CREATE INDEX IF NOT EXISTS idx_sessions_owner_updated
                    ON sessions(owner_id, updated_at DESC);

                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    visuals_json TEXT NOT NULL DEFAULT '[]',
                    model TEXT NOT NULL DEFAULT '',
                    created_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_messages_session
                    ON messages(session_id, id ASC);
                """
            )
            self._conn.commit()

    def ensure_session(self, session_id: str | None, owner_id: str, title: str = "新对话") -> str:
        sid = session_id if (isinstance(session_id, str) and 8 <= len(session_id) <= 64) else secrets.token_hex(12)
        now = time.time()
        clean_title = (title or "新对话").strip().replace("\n", " ")[:48] or "新对话"
        with self._lock:
            row = self._conn.execute("SELECT id, owner_id FROM sessions WHERE id = ?", (sid,)).fetchone()
            if row is not None:
                if row["owner_id"] != owner_id:
                    sid = secrets.token_hex(12)
                else:
                    return sid
            self._conn.execute(
                "INSERT INTO sessions(id, owner_id, title, created_at, updated_at, tool_context_json) VALUES (?, ?, ?, ?, ?, '{}')",
                (sid, owner_id, clean_title, now, now),
            )
            # Prune oldest sessions beyond cap for this owner
            old_ids = [
                r["id"]
                for r in self._conn.execute(
                    "SELECT id FROM sessions WHERE owner_id = ? ORDER BY updated_at DESC LIMIT -1 OFFSET ?",
                    (owner_id, self._max_sessions),
                ).fetchall()
            ]
            for oid in old_ids:
                self._conn.execute("DELETE FROM sessions WHERE id = ?", (oid,))
            self._conn.commit()
        return sid

    def append_turn(
        self,
        session_id: str,
        owner_id: str,
        *,
        user_text: str,
        assistant_text: str,
        visuals: list[dict[str, Any]] | None = None,
        model: str = "",
        tool_context: dict[str, Any] | None = None,
    ) -> str:
        sid = self.ensure_session(session_id, owner_id, title=user_text)
        now = time.time()
        with self._lock:
            self._conn.execute(
                "INSERT INTO messages(session_id, role, content, visuals_json, model, created_at) VALUES (?, 'user', ?, '[]', '', ?)",
                (sid, user_text, now),
            )
            self._conn.execute(
                "INSERT INTO messages(session_id, role, content, visuals_json, model, created_at) VALUES (?, 'assistant', ?, ?, ?, ?)",
                (sid, assistant_text, json.dumps(visuals or [], ensure_ascii=False), model, now + 0.001),
            )
            if tool_context:
                existing_row = self._conn.execute(
                    "SELECT tool_context_json FROM sessions WHERE id = ?", (sid,)
                ).fetchone()
                merged = {}
                if existing_row:
                    try:
                        merged = json.loads(existing_row["tool_context_json"] or "{}")
                    except ValueError:
                        merged = {}
                merged.update({k: v for k, v in tool_context.items() if v is not None})
                self._conn.execute(
                    "UPDATE sessions SET updated_at = ?, tool_context_json = ? WHERE id = ?",
                    (now, json.dumps(merged, ensure_ascii=False, default=str), sid),
                )
            else:
                self._conn.execute("UPDATE sessions SET updated_at = ? WHERE id = ?", (now, sid))
            self._conn.commit()
        return sid

    def get_tool_context(self, session_id: str | None, owner_id: str) -> dict[str, Any]:
        if not session_id:
            return {}
        with self._lock:
            row = self._conn.execute(
                "SELECT tool_context_json FROM sessions WHERE id = ? AND owner_id = ?",
                (session_id, owner_id),
            ).fetchone()
            if not row:
                return {}
            try:
                return json.loads(row["tool_context_json"] or "{}")
            except ValueError:
                return {}

    def list_sessions(self, owner_id: str, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT s.id, s.title, s.created_at, s.updated_at,
                       (SELECT COUNT(*) FROM messages m WHERE m.session_id = s.id) AS message_count
                FROM sessions s
                WHERE s.owner_id = ?
                ORDER BY s.updated_at DESC
                LIMIT ?
                """,
                (owner_id, max(1, min(limit, 50))),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_session(self, session_id: str, owner_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT id, title, created_at, updated_at, tool_context_json FROM sessions WHERE id = ? AND owner_id = ?",
                (session_id, owner_id),
            ).fetchone()
            if not row:
                return None
            msgs = self._conn.execute(
                "SELECT role, content, visuals_json, model, created_at FROM messages WHERE session_id = ? ORDER BY id ASC",
                (session_id,),
            ).fetchall()
        out_msgs = []
        for m in msgs:
            try:
                vis = json.loads(m["visuals_json"] or "[]")
            except ValueError:
                vis = []
            out_msgs.append(
                {
                    "role": m["role"],
                    "content": m["content"],
                    "visuals": vis,
                    "model": m["model"],
                    "created_at": m["created_at"],
                }
            )
        return {
            "id": row["id"],
            "title": row["title"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "messages": out_msgs,
        }

    def delete_session(self, session_id: str, owner_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM sessions WHERE id = ? AND owner_id = ?",
                (session_id, owner_id),
            )
            self._conn.commit()
            return cur.rowcount > 0

    def format_memory_hint(self, session_id: str | None, owner_id: str) -> str:
        """Build a concise structured system hint from the session's prior tool queries for multi-turn continuity."""
        ctx = self.get_tool_context(session_id, owner_id)
        if not ctx:
            return ""
        parts = []
        if ctx.get("last_start") and ctx.get("last_end"):
            parts.append(f"上一轮查询时段：{ctx['last_start']} 至 {ctx['last_end']}")
        if ctx.get("last_fields"):
            parts.append(f"上一轮关注参数：{', '.join(ctx['last_fields'])}")
        if ctx.get("last_tool"):
            parts.append(f"上一轮主要工具：{ctx['last_tool']}")
        if ctx.get("last_alert_channel") and ctx["last_alert_channel"] != "normal":
            parts.append(f"上一轮预警通道：{ctx['last_alert_channel']}")
        if not parts:
            return ""
        return (
            "\n多轮会话上下文（仅在用户本轮使用“这段/刚才/那电流呢/换成某天/再查下”等指代追问时沿用）：\n- "
            + "\n- ".join(parts)
            + "\n"
        )
