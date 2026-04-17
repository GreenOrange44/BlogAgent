"""
models.py — Pydantic models and LangGraph TypedDicts.
"""

from __future__ import annotations

import operator
from typing import Annotated, List, TypedDict

from pydantic import BaseModel, Field


class StyleProfile(BaseModel):
    lexicon_and_diction: List[str] = Field(
        description="Vocabulary level, specific jargon, recurring idioms, and transition words."
    )
    syntax_and_rhythm: List[str] = Field(
        description="Sentence length variation, active vs. passive voice, punctuation habits, pacing."
    )
    structural_framing: List[str] = Field(
        description="Argument organisation: intro style, thesis placement, transitions, BLUF tendencies."
    )
    pedagogy: List[str] = Field(
        description="Methods used to explain ideas: analogies, examples, first-principles, practical focus."
    )
    tone_and_vibe: List[str] = Field(
        description="Emotional resonance: authoritative, empathetic, sarcastic, energetic. Formality level."
    )
    formatting_and_quirks: List[str] = Field(
        description="Visual habits: bullet use, bolding, blockquotes, capitalisation, unique deviations."
    )


class GraphState(TypedDict):
    raw_notes: str
    style_profile: StyleProfile
    best_examples: str
    final_system_prompt: str
    errors: Annotated[List[str], operator.add]
    # LLM config — passed in from app.py sidebar selections
    llm_provider: str
    llm_model: str
    api_key: str
