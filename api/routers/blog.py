"""
api/routers/blog.py
-------------------
POST /blog/plan   — Phase 1: run router + research + orchestrator, pause at interrupt
POST /blog/write  — Phase 2: resume graph with edited plan, return final markdown
"""

from __future__ import annotations

import logging
import os
import uuid
from datetime import date

from fastapi import APIRouter, HTTPException

from api.schemas import PlanRequest, PlanResponse, WriteRequest, WriteResponse
from graph import graph
from langgraph.types import Command

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/blog", tags=["blog"])


def _config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


@router.post("/plan", response_model=PlanResponse)
async def plan_blog(req: PlanRequest) -> PlanResponse:
    """
    Phase 1: generate a plan and pause at the human_review interrupt.

    Returns the draft plan for the client to display and edit.
    The thread_id must be passed back with /blog/write to resume.
    """
    if req.tavily_key:
        os.environ["TAVILY_API_KEY"] = req.tavily_key

    thread_id = str(uuid.uuid4())
    config    = _config(thread_id)

    try:
        result = graph.invoke(
            {
                "topic":          req.topic,
                "sections":       [],
                "voice_profile":  req.voice_profile,
                "as_of":          req.as_of or date.today().isoformat(),
                "recency_days":   30,
                "mode":           "closed_book",
                "needs_research": False,
                "queries":        [],
                "evidence":       [],
                "llm_provider":    req.llm.llm_provider,
                "llm_model":       req.llm.llm_model,
                "api_key":         req.llm.api_key,
                "ollama_base_url": req.llm.ollama_base_url,
            },
            config=config,
        )
    except Exception as e:
        logger.exception("Phase 1 failed for thread %s", thread_id)
        raise HTTPException(status_code=500, detail=str(e))

    interrupt_data = result.get("__interrupt__")
    if not interrupt_data:
        raise HTTPException(
            status_code=500,
            detail="Graph did not pause at human_review. Check graph wiring.",
        )

    plan_dict = interrupt_data[0].value
    return PlanResponse(
        thread_id=thread_id,
        plan=plan_dict,
        mode=result.get("mode", "closed_book"),
        evidence_count=len(result.get("evidence") or []),
    )


@router.post("/write", response_model=WriteResponse)
async def write_blog(req: WriteRequest) -> WriteResponse:
    """
    Phase 2: resume from the interrupt with the user-edited plan.

    Workers fire in parallel, reducer assembles final Markdown.
    """
    config = _config(req.thread_id)

    try:
        final_state = graph.invoke(
            Command(resume=req.edited_plan),
            config=config,
        )
    except Exception as e:
        logger.exception("Phase 2 failed for thread %s", req.thread_id)
        raise HTTPException(status_code=500, detail=str(e))

    final_md = final_state.get("final", "")
    if not final_md:
        raise HTTPException(status_code=500, detail="Graph produced empty output.")

    plan_obj = final_state.get("plan")
    return WriteResponse(
        thread_id=req.thread_id,
        final=final_md,
        plan=plan_obj.model_dump() if plan_obj else req.edited_plan,
        topic=final_state.get("topic", ""),
    )