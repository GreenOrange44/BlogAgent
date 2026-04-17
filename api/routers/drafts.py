"""
api/routers/drafts.py
---------------------
GET    /drafts/sessions              — list all blog sessions
GET    /drafts/sessions/{thread_id}  — get one session + its drafts
DELETE /drafts/sessions/{session_id} — delete session + all drafts

POST   /drafts                       — save a new draft version
GET    /drafts/{draft_id}            — fetch one draft
PATCH  /drafts/{draft_id}/edits      — update section_edits on an existing draft
DELETE /drafts/{draft_id}            — delete one draft version
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from blog_db import (
    BlogDraft, BlogSession,
    delete_draft, delete_session, get_draft,
    get_session, list_drafts, list_sessions,
    save_draft, save_session, update_draft_edits,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/drafts", tags=["drafts"])


# ── Schemas ───────────────────────────────────────────────────────────────────

class SessionResponse(BaseModel):
    id:         int
    thread_id:  str
    topic:      str
    blog_title: str
    mode:       str
    persona_id: Optional[int]
    created_at: str


class DraftResponse(BaseModel):
    id:            int
    session_id:    int
    version:       int
    final_md:      str
    plan:          Dict[str, Any]
    section_edits: Dict[str, Any]
    created_at:    str


class SessionWithDrafts(BaseModel):
    session: SessionResponse
    drafts:  List[DraftResponse]


class SaveDraftRequest(BaseModel):
    thread_id:     str
    topic:         str
    blog_title:    str = ""
    mode:          str = "closed_book"
    persona_id:    Optional[int] = None
    final_md:      str
    plan:          Dict[str, Any]
    section_edits: Dict[str, Any] = {}


class UpdateEditsRequest(BaseModel):
    section_edits: Dict[str, Any]   # keys are str (JSON requirement)


# ── Converters ────────────────────────────────────────────────────────────────

def _s(s: BlogSession) -> SessionResponse:
    return SessionResponse(
        id=s.id, thread_id=s.thread_id, topic=s.topic,
        blog_title=s.blog_title, mode=s.mode,
        persona_id=s.persona_id, created_at=s.created_at,
    )


def _d(d: BlogDraft) -> DraftResponse:
    return DraftResponse(
        id=d.id, session_id=d.session_id, version=d.version,
        final_md=d.final_md, plan=d.plan,
        section_edits=d.section_edits, created_at=d.created_at,
    )


# ── Session endpoints ─────────────────────────────────────────────────────────

@router.get("/sessions", response_model=List[SessionResponse])
async def get_sessions(limit: int = 50) -> List[SessionResponse]:
    """List all blog sessions newest-first."""
    return [_s(s) for s in list_sessions(limit=limit)]


@router.get("/sessions/{thread_id}", response_model=SessionWithDrafts)
async def get_session_with_drafts(thread_id: str) -> SessionWithDrafts:
    """Fetch a session and all its draft versions."""
    session = get_session(thread_id)
    if not session:
        raise HTTPException(status_code=404, detail=f"Session '{thread_id}' not found.")
    drafts = list_drafts(thread_id)
    return SessionWithDrafts(session=_s(session), drafts=[_d(d) for d in drafts])


@router.delete("/sessions/{session_id}", status_code=204)
async def remove_session(session_id: int) -> None:
    """Delete a session and all its drafts."""
    if not delete_session(session_id):
        raise HTTPException(status_code=404, detail=f"Session {session_id} not found.")


# ── Draft endpoints ───────────────────────────────────────────────────────────

@router.post("", response_model=DraftResponse, status_code=201)
async def create_draft(req: SaveDraftRequest) -> DraftResponse:
    """
    Save a new draft version.
    Creates the session row if it doesn't exist yet, then appends a draft.
    """
    try:
        # Ensure session exists (upserts blog_title if now known)
        save_session(
            thread_id=req.thread_id,
            topic=req.topic,
            blog_title=req.blog_title,
            mode=req.mode,
            persona_id=req.persona_id,
        )
        draft = save_draft(
            thread_id=req.thread_id,
            final_md=req.final_md,
            plan=req.plan,
            section_edits=req.section_edits,
        )
    except Exception as e:
        logger.exception("Failed to save draft for thread %s", req.thread_id)
        raise HTTPException(status_code=500, detail=str(e))

    return _d(draft)


@router.get("/{draft_id}", response_model=DraftResponse)
async def get_one_draft(draft_id: int) -> DraftResponse:
    draft = get_draft(draft_id)
    if not draft:
        raise HTTPException(status_code=404, detail=f"Draft {draft_id} not found.")
    return _d(draft)


@router.patch("/{draft_id}/edits", response_model=DraftResponse)
async def patch_draft_edits(draft_id: int, req: UpdateEditsRequest) -> DraftResponse:
    """
    Persist updated section_edits for an existing draft.
    Called after each section chat turn so edits survive page refreshes.
    """
    updated = update_draft_edits(draft_id, req.section_edits)
    if not updated:
        raise HTTPException(status_code=404, detail=f"Draft {draft_id} not found.")
    draft = get_draft(draft_id)
    return _d(draft)


@router.delete("/{draft_id}", status_code=204)
async def remove_draft(draft_id: int) -> None:
    if not delete_draft(draft_id):
        raise HTTPException(status_code=404, detail=f"Draft {draft_id} not found.")