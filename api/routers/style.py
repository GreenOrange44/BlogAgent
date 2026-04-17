"""
api/routers/style.py
--------------------
POST /style/extract     — extract style profile from raw text
POST /style/upload-pdf  — extract text from PDF, then run style extraction
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from api.schemas import LLMConfig, StyleExtractRequest, StyleExtractResponse
from style_graph import style_graph
from pdf_utils import extract_text_from_pdf

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/style", tags=["style"])


@router.post("/extract", response_model=StyleExtractResponse)
async def extract_style(req: StyleExtractRequest) -> StyleExtractResponse:
    """Run the style extraction graph on raw text."""
    if not req.raw_notes.strip():
        raise HTTPException(status_code=422, detail="raw_notes cannot be empty.")

    try:
        result = style_graph.invoke({
            "raw_notes":    req.raw_notes.strip(),
            "errors":       [],
            "llm_provider": req.llm.llm_provider,
            "llm_model":    req.llm.llm_model,
            "api_key":      req.llm.api_key,
        })
    except Exception as e:
        logger.exception("Style extraction failed")
        raise HTTPException(status_code=500, detail=str(e))

    return StyleExtractResponse(
        final_system_prompt=result["final_system_prompt"],
        errors=result.get("errors", []),
    )


@router.post("/upload-pdf", response_model=StyleExtractResponse)
async def upload_pdf(
    file: UploadFile = File(...),
    llm_provider: str = Form("openai"),
    llm_model:    str = Form("gpt-4o-mini"),
    api_key:      str = Form(...),
) -> StyleExtractResponse:
    """
    Accept a PDF upload, extract text, then run style extraction.

    Uses multipart/form-data so the PDF bytes and LLM config
    arrive in a single request without base64 encoding.
    """
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=422, detail="Only PDF files are accepted.")

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=422, detail="Uploaded file is empty.")

    try:
        raw_text = extract_text_from_pdf(raw_bytes)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        logger.exception("PDF extraction failed")
        raise HTTPException(status_code=500, detail=str(e))

    llm_config = LLMConfig(
        llm_provider=llm_provider,
        llm_model=llm_model,
        api_key=api_key,
    )
    req = StyleExtractRequest(raw_notes=raw_text, llm=llm_config)
    return await extract_style(req)