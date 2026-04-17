"""
api/routers/section.py
----------------------
POST /section/refine  — refine one section through a chat turn
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from api.schemas import LLMConfig
from section_chat import refine_section

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/section", tags=["section"])


# ── Schemas ───────────────────────────────────────────────────────────────────

class ChatTurn(BaseModel):
    role:    str   # "user" | "assistant"
    content: str


class SectionRefineRequest(BaseModel):
    # The section being refined
    section_id:      int
    section_content: str
    section_title:   str = ""
    section_brief:   str = ""

    # Conversation so far (not including the new message)
    history: List[ChatTurn] = []

    # The new instruction from the user
    user_message: str

    # Blog-level context
    blog_title:    str = ""
    voice_profile: str = ""

    llm: LLMConfig


class SectionRefineResponse(BaseModel):
    section_id:      int
    revised_content: str
    # Echo the user message back so the client can append it to history
    user_message:    str


# ── Endpoint ──────────────────────────────────────────────────────────────────

@router.post("/refine", response_model=SectionRefineResponse)
async def refine_section_endpoint(req: SectionRefineRequest) -> SectionRefineResponse:
    """
    Takes the current section markdown + conversation history + a new user
    instruction and returns the rewritten section.

    The client (Streamlit) owns the chat history — it sends the full history
    on every request and appends the response to its local list.
    """
    if not req.section_content.strip():
        raise HTTPException(status_code=422, detail="section_content cannot be empty.")
    if not req.user_message.strip():
        raise HTTPException(status_code=422, detail="user_message cannot be empty.")

    try:
        revised = refine_section(
            section_content=req.section_content,
            user_message=req.user_message.strip(),
            history=[t.model_dump() for t in req.history],
            blog_title=req.blog_title,
            section_title=req.section_title,
            section_brief=req.section_brief,
            voice_profile=req.voice_profile,
            llm_provider=req.llm.llm_provider,
            llm_model=req.llm.llm_model,
            api_key=req.llm.api_key,
            ollama_base_url=req.llm.ollama_base_url,
        )
    except Exception as e:
        logger.exception("Section refinement failed for section %d", req.section_id)
        raise HTTPException(status_code=500, detail=str(e))

    return SectionRefineResponse(
        section_id=req.section_id,
        revised_content=revised,
        user_message=req.user_message.strip(),
    )