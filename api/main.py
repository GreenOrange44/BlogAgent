"""
api/main.py
-----------
FastAPI application entry point.

Run with:
    uvicorn api.main:app --reload --port 8000

Endpoints:
    POST   /blog/plan
    POST   /blog/write
    POST   /style/extract
    POST   /style/upload-pdf
    GET    /personas
    POST   /personas
    DELETE /personas/{id}
    GET    /healthz
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from persona_db import init_db as init_persona_db
from blog_db import init_db as init_blog_db
from api.routers import blog, personas, style, section, drafts

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: initialise DB. Shutdown: nothing needed yet."""
    logger.info("Starting up — initialising databases...")
    init_persona_db()
    init_blog_db()
    logger.info("Databases ready.")
    yield
    logger.info("Shutting down.")


app = FastAPI(
    title="Blog Writer API",
    version="0.1.0",
    description="LangGraph-powered blog generation with style personas.",
    lifespan=lifespan,
)

# ── CORS ──────────────────────────────────────────────────────────────────────
# Streamlit dev server runs on 8501; adjust origins for production.
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("CORS_ORIGINS", "http://localhost:8501").split(","),
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Routers ───────────────────────────────────────────────────────────────────
app.include_router(blog.router)
app.include_router(style.router)
app.include_router(personas.router)
app.include_router(section.router)
app.include_router(drafts.router)


# ── Health ────────────────────────────────────────────────────────────────────
@app.get("/healthz", tags=["meta"])
async def health():
    return {"status": "ok"}