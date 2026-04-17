"""
persona_db.py
-------------
Thin SQLite persistence layer for writing personas.

Schema
------
personas(
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT    NOT NULL UNIQUE,
    description TEXT    NOT NULL,
    profile     TEXT    NOT NULL,   -- compiled style blueprint (final_system_prompt)
    created_at  TEXT    NOT NULL    -- ISO-8601 UTC timestamp
)

Design notes
------------
- Uses stdlib sqlite3 only — zero extra dependencies.
- DB file lives next to the app by default; override with DB_PATH env var.
- All public functions are module-level so callers never touch sqlite3 directly.
- `name` is UNIQUE so saving with an existing name overwrites (upsert) — this
  lets the user re-extract and update a persona without deleting it first.
- Adding a `user_id` column later is the only change needed for multi-user support.
"""

from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from dataclasses import dataclass
from typing import List, Optional

# ── Config ────────────────────────────────────────────────────────────────────

DB_PATH: str = os.getenv("DB_PATH", "personas.db")


# ── Data class ────────────────────────────────────────────────────────────────

@dataclass
class Persona:
    id: int
    name: str
    description: str
    profile: str          # full compiled blueprint text
    created_at: str       # ISO-8601


# ── Internal helpers ──────────────────────────────────────────────────────────

@contextmanager
def _conn():
    """Yield a connection with row_factory set, auto-commit or rollback."""
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    try:
        yield con
        con.commit()
    except Exception:
        con.rollback()
        raise
    finally:
        con.close()


def _row_to_persona(row: sqlite3.Row) -> Persona:
    return Persona(
        id=row["id"],
        name=row["name"],
        description=row["description"],
        profile=row["profile"],
        created_at=row["created_at"],
    )


# ── Public API ────────────────────────────────────────────────────────────────

def init_db() -> None:
    """Create the personas table if it doesn't exist. Call once at app startup."""
    with _conn() as con:
        con.execute("""
            CREATE TABLE IF NOT EXISTS personas (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                name        TEXT    NOT NULL UNIQUE,
                description TEXT    NOT NULL,
                profile     TEXT    NOT NULL,
                created_at  TEXT    NOT NULL
            )
        """)


def save_persona(name: str, description: str, profile: str) -> Persona:
    """
    Insert or replace a persona by name.

    If a persona with `name` already exists it is fully overwritten —
    useful when re-extracting style from new writing samples.

    Returns the saved Persona (with its db-assigned id and timestamp).
    """
    name        = name.strip()
    description = description.strip()

    if not name:
        raise ValueError("Persona name cannot be empty.")
    if not profile:
        raise ValueError("Profile cannot be empty.")

    now = datetime.now(timezone.utc).isoformat()

    with _conn() as con:
        con.execute("""
            INSERT INTO personas (name, description, profile, created_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(name) DO UPDATE SET
                description = excluded.description,
                profile     = excluded.profile,
                created_at  = excluded.created_at
        """, (name, description, profile, now))

        row = con.execute(
            "SELECT * FROM personas WHERE name = ?", (name,)
        ).fetchone()

    return _row_to_persona(row)


def list_personas() -> List[Persona]:
    """Return all personas ordered newest-first."""
    with _conn() as con:
        rows = con.execute(
            "SELECT * FROM personas ORDER BY created_at DESC"
        ).fetchall()
    return [_row_to_persona(r) for r in rows]


def get_persona(persona_id: int) -> Optional[Persona]:
    """Fetch a single persona by id. Returns None if not found."""
    with _conn() as con:
        row = con.execute(
            "SELECT * FROM personas WHERE id = ?", (persona_id,)
        ).fetchone()
    return _row_to_persona(row) if row else None


def get_persona_by_name(name: str) -> Optional[Persona]:
    """Fetch a single persona by name. Returns None if not found."""
    with _conn() as con:
        row = con.execute(
            "SELECT * FROM personas WHERE name = ?", (name.strip(),)
        ).fetchone()
    return _row_to_persona(row) if row else None


def delete_persona(persona_id: int) -> bool:
    """
    Delete a persona by id.
    Returns True if a row was deleted, False if id didn't exist.
    """
    with _conn() as con:
        cur = con.execute("DELETE FROM personas WHERE id = ?", (persona_id,))
    return cur.rowcount > 0