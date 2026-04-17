"""
blog_db.py
----------
SQLite persistence for blog sessions and draft versions.

Schema
------
blog_sessions(
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    thread_id   TEXT    NOT NULL UNIQUE,   -- LangGraph thread id (uuid)
    topic       TEXT    NOT NULL,          -- raw user input topic
    blog_title  TEXT    NOT NULL DEFAULT '',  -- generated blog title from Plan
    mode        TEXT    NOT NULL DEFAULT 'closed_book',
    persona_id  INTEGER,                   -- FK → personas.id (nullable)
    created_at  TEXT    NOT NULL
)

blog_drafts(
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id      INTEGER NOT NULL,      -- FK → blog_sessions.id
    version         INTEGER NOT NULL,      -- 1-based, increments per session
    final_md        TEXT    NOT NULL,      -- assembled Markdown
    plan_json       TEXT    NOT NULL,      -- Plan.model_dump() as JSON string
    section_edits   TEXT    NOT NULL DEFAULT '{}',  -- JSON: {section_id: content}
    created_at      TEXT    NOT NULL,
    UNIQUE (session_id, version)
)

Design notes
------------
- Same stdlib sqlite3 pattern as persona_db.py — zero extra deps.
- DB file defaults to "blog.db"; override with BLOG_DB_PATH env var.
- Sessions and drafts are separate so you can have multiple draft versions
  under one session (topic) without duplicating metadata.
- section_edits stores the per-section chat overrides as a JSON blob so
  the UI can restore exactly what the user had after a page refresh.
- persona_id is nullable — blogs generated without a persona still persist.
- Adding user_id later: one column on blog_sessions + filter every query.
"""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import List, Optional

# ── Config ────────────────────────────────────────────────────────────────────

DB_PATH: str = os.getenv("BLOG_DB_PATH", "blog.db")


# ── Dataclasses ───────────────────────────────────────────────────────────────

@dataclass
class BlogSession:
    id:         int
    thread_id:  str
    topic:      str
    blog_title: str
    mode:       str
    persona_id: Optional[int]
    created_at: str


@dataclass
class BlogDraft:
    id:            int
    session_id:    int
    version:       int
    final_md:      str
    plan:          dict                      # deserialised from plan_json
    section_edits: dict = field(default_factory=dict)  # {section_id: content}
    created_at:    str  = ""


# ── Internal helpers ──────────────────────────────────────────────────────────

@contextmanager
def _conn():
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    try:
        yield con
        con.commit()
    except Exception:
        con.rollback()
        raise
    finally:
        con.close()


def _row_to_session(row: sqlite3.Row) -> BlogSession:
    return BlogSession(
        id=row["id"],
        thread_id=row["thread_id"],
        topic=row["topic"],
        blog_title=row["blog_title"] or "",
        mode=row["mode"],
        persona_id=row["persona_id"],
        created_at=row["created_at"],
    )


def _row_to_draft(row: sqlite3.Row) -> BlogDraft:
    raw_edits = json.loads(row["section_edits"] or "{}")
    # Normalise keys to int so they match session_state.section_contents keys
    section_edits = {int(k): v for k, v in raw_edits.items()}
    return BlogDraft(
        id=row["id"],
        session_id=row["session_id"],
        version=row["version"],
        final_md=row["final_md"],
        plan=json.loads(row["plan_json"]),
        section_edits=section_edits,
        created_at=row["created_at"],
    )


# ── Schema init ───────────────────────────────────────────────────────────────

def init_db() -> None:
    """Create tables if they don't exist. Safe to call on every startup."""
    with _conn() as con:
        con.execute("""
            CREATE TABLE IF NOT EXISTS blog_sessions (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                thread_id   TEXT    NOT NULL UNIQUE,
                topic       TEXT    NOT NULL,
                blog_title  TEXT    NOT NULL DEFAULT \'\',
                mode        TEXT    NOT NULL DEFAULT \'closed_book\',
                persona_id  INTEGER,
                created_at  TEXT    NOT NULL
            )
        """)
        # Migration: add blog_title column if it doesn't exist yet
        try:
            con.execute("ALTER TABLE blog_sessions ADD COLUMN blog_title TEXT NOT NULL DEFAULT \'\'")
        except Exception:
            pass  # column already exists
        con.execute("""
            CREATE TABLE IF NOT EXISTS blog_drafts (
                id            INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id    INTEGER NOT NULL REFERENCES blog_sessions(id) ON DELETE CASCADE,
                version       INTEGER NOT NULL,
                final_md      TEXT    NOT NULL,
                plan_json     TEXT    NOT NULL,
                section_edits TEXT    NOT NULL DEFAULT '{}',
                created_at    TEXT    NOT NULL,
                UNIQUE (session_id, version)
            )
        """)
        # Index so listing drafts by session is fast
        con.execute("""
            CREATE INDEX IF NOT EXISTS idx_drafts_session
            ON blog_drafts (session_id)
        """)


# ── Session API ───────────────────────────────────────────────────────────────

def save_session(
    thread_id:  str,
    topic:      str,
    blog_title: str = "",
    mode:       str = "closed_book",
    persona_id: Optional[int] = None,
) -> BlogSession:
    """
    Create a new session row for a blog thread.
    If thread_id already exists, updates blog_title if it was previously empty
    (handles the case where plan is generated before the title is known).
    """
    now = datetime.now(timezone.utc).isoformat()
    with _conn() as con:
        con.execute("""
            INSERT INTO blog_sessions (thread_id, topic, blog_title, mode, persona_id, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(thread_id) DO UPDATE SET
                blog_title = CASE
                    WHEN excluded.blog_title != \'\' THEN excluded.blog_title
                    ELSE blog_sessions.blog_title
                END
        """, (thread_id, topic.strip(), blog_title.strip(), mode, persona_id, now))

        row = con.execute(
            "SELECT * FROM blog_sessions WHERE thread_id = ?", (thread_id,)
        ).fetchone()

    return _row_to_session(row)


def get_session(thread_id: str) -> Optional[BlogSession]:
    with _conn() as con:
        row = con.execute(
            "SELECT * FROM blog_sessions WHERE thread_id = ?", (thread_id,)
        ).fetchone()
    return _row_to_session(row) if row else None


def list_sessions(limit: int = 50) -> List[BlogSession]:
    """Return recent sessions, newest first."""
    with _conn() as con:
        rows = con.execute(
            "SELECT * FROM blog_sessions ORDER BY created_at DESC LIMIT ?", (limit,)
        ).fetchall()
    return [_row_to_session(r) for r in rows]


def delete_session(session_id: int) -> bool:
    """Delete a session and all its drafts (CASCADE). Returns True if deleted."""
    with _conn() as con:
        cur = con.execute("DELETE FROM blog_sessions WHERE id = ?", (session_id,))
    return cur.rowcount > 0


# ── Draft API ─────────────────────────────────────────────────────────────────

def save_draft(
    thread_id:     str,
    final_md:      str,
    plan:          dict,
    section_edits: dict | None = None,
) -> BlogDraft:
    """
    Save a new draft version under the given thread_id's session.

    Version number is auto-incremented per session — first draft is v1,
    second is v2, etc. The session must already exist (call save_session first).
    """
    session = get_session(thread_id)
    if session is None:
        raise ValueError(f"No session found for thread_id '{thread_id}'. Call save_session first.")

    now = datetime.now(timezone.utc).isoformat()

    with _conn() as con:
        # Next version = max existing + 1, or 1 if no drafts yet
        row = con.execute(
            "SELECT COALESCE(MAX(version), 0) AS max_v FROM blog_drafts WHERE session_id = ?",
            (session.id,),
        ).fetchone()
        next_version = row["max_v"] + 1

        con.execute("""
            INSERT INTO blog_drafts (session_id, version, final_md, plan_json, section_edits, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            session.id,
            next_version,
            final_md,
            json.dumps(plan),
            json.dumps(section_edits or {}),
            now,
        ))

        draft_row = con.execute(
            "SELECT * FROM blog_drafts WHERE session_id = ? AND version = ?",
            (session.id, next_version),
        ).fetchone()

    return _row_to_draft(draft_row)


def list_drafts(thread_id: str) -> List[BlogDraft]:
    """Return all draft versions for a session, newest first."""
    session = get_session(thread_id)
    if session is None:
        return []
    with _conn() as con:
        rows = con.execute(
            "SELECT * FROM blog_drafts WHERE session_id = ? ORDER BY version DESC",
            (session.id,),
        ).fetchall()
    return [_row_to_draft(r) for r in rows]


def get_draft(draft_id: int) -> Optional[BlogDraft]:
    """Fetch one specific draft by its primary key."""
    with _conn() as con:
        row = con.execute(
            "SELECT * FROM blog_drafts WHERE id = ?", (draft_id,)
        ).fetchone()
    return _row_to_draft(row) if row else None


def update_draft_edits(draft_id: int, section_edits: dict) -> bool:
    """
    Persist updated section_edits for an existing draft.
    Called whenever the user makes a section chat edit — keeps the
    DB in sync with what's in Streamlit session state.
    Returns True if the row was found and updated.
    """
    with _conn() as con:
        cur = con.execute(
            "UPDATE blog_drafts SET section_edits = ? WHERE id = ?",
            (json.dumps(section_edits), draft_id),
        )
    return cur.rowcount > 0


def delete_draft(draft_id: int) -> bool:
    """Delete one draft version. Returns True if deleted."""
    with _conn() as con:
        cur = con.execute("DELETE FROM blog_drafts WHERE id = ?", (draft_id,))
    return cur.rowcount > 0