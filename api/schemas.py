"""
api/schemas.py
--------------
Pydantic models for FastAPI request bodies and response shapes.
Kept separate from graph models so the API contract is explicit
and doesn't leak internal graph implementation details.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


# ── Shared ────────────────────────────────────────────────────────────────────

class LLMConfig(BaseModel):
    """Carried on every request that triggers an LLM call."""
    llm_provider:    str = "openai"
    llm_model:       str = "gpt-4o-mini"
    api_key:         str = ""       # empty string is valid for Ollama
    ollama_base_url: str = "http://localhost:11434/v1"


# ── Blog endpoints ────────────────────────────────────────────────────────────

class PlanRequest(BaseModel):
    topic:         str
    as_of:         Optional[str] = None   # ISO date; defaults to today in router
    voice_profile: str = ""
    llm:           LLMConfig
    tavily_key:    Optional[str] = None   # set as env var server-side if provided


class PlanResponse(BaseModel):
    thread_id:  str
    plan:       Dict[str, Any]   # Plan.model_dump() — editable by UI
    mode:       str              # closed_book / hybrid / open_book
    evidence_count: int = 0


class WriteRequest(BaseModel):
    thread_id:   str
    edited_plan: Dict[str, Any]  # user-edited Plan dict, passed to Command(resume=...)
    llm:         LLMConfig


class WriteResponse(BaseModel):
    thread_id:  str
    final:      str              # assembled Markdown
    plan:       Dict[str, Any]   # final Plan (after edits)
    topic:      str = ""         # echoed back for the DB save


# ── Style endpoints ───────────────────────────────────────────────────────────

class StyleExtractRequest(BaseModel):
    raw_notes: str
    llm:       LLMConfig


class StyleExtractResponse(BaseModel):
    final_system_prompt: str
    errors:              List[str] = []


# ── Persona endpoints ─────────────────────────────────────────────────────────

class PersonaSaveRequest(BaseModel):
    name:        str
    description: str
    profile:     str


class PersonaResponse(BaseModel):
    id:          int
    name:        str
    description: str
    profile:     str
    created_at:  str


# ── Error ─────────────────────────────────────────────────────────────────────

class ErrorResponse(BaseModel):
    detail: str