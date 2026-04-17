"""
api/routers/personas.py
-----------------------
GET    /personas          — list all saved personas
POST   /personas          — save a new (or overwrite existing) persona
DELETE /personas/{id}     — delete by id
"""

from __future__ import annotations

import logging
from typing import List

from fastapi import APIRouter, HTTPException

from api.schemas import PersonaResponse, PersonaSaveRequest
from persona_db import delete_persona, list_personas, save_persona

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/personas", tags=["personas"])


def _to_response(p) -> PersonaResponse:
    return PersonaResponse(
        id=p.id,
        name=p.name,
        description=p.description,
        profile=p.profile,
        created_at=p.created_at,
    )


@router.get("", response_model=List[PersonaResponse])
async def get_personas() -> List[PersonaResponse]:
    """Return all personas ordered newest-first."""
    return [_to_response(p) for p in list_personas()]


@router.post("", response_model=PersonaResponse)
async def create_persona(req: PersonaSaveRequest) -> PersonaResponse:
    """
    Save a persona. If a persona with the same name already exists
    it is overwritten (upsert) — consistent with persona_db behaviour.
    """
    if not req.name.strip():
        raise HTTPException(status_code=422, detail="Persona name cannot be empty.")
    if not req.profile.strip():
        raise HTTPException(status_code=422, detail="Profile cannot be empty.")

    try:
        saved = save_persona(
            name=req.name.strip(),
            description=req.description.strip(),
            profile=req.profile.strip(),
        )
    except Exception as e:
        logger.exception("Failed to save persona")
        raise HTTPException(status_code=500, detail=str(e))

    return _to_response(saved)


@router.delete("/{persona_id}", status_code=204)
async def remove_persona(persona_id: int) -> None:
    """Delete a persona by id. Returns 404 if not found."""
    deleted = delete_persona(persona_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Persona {persona_id} not found.")