"""
style_graph.py — style extraction pipeline.
Nodes read llm_provider / llm_model / api_key from GraphState.
"""

from __future__ import annotations

import logging
import time
from typing import List

from langgraph.graph import StateGraph, START, END

from llm_factory import get_llm
from models import GraphState, StyleProfile
from prompts import ANALYZE_STYLE_PROMPT, EXTRACT_EXAMPLES_PROMPT, build_blueprint

logger = logging.getLogger(__name__)

MAX_RETRIES = 1
BASE_DELAY  = 2.0
BACKOFF     = 2.0


def _with_retry(fn, *args, label: str = "call", **kwargs):
    NON_RETRYABLE = (PermissionError, ValueError, NotImplementedError)
    delay = BASE_DELAY
    last_exc: Exception | None = None

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            return fn(*args, **kwargs)
        except NON_RETRYABLE as e:
            logger.error("[%s] Non-retryable: %s", label, e)
            raise
        except Exception as e:
            last_exc = e
            if attempt < MAX_RETRIES:
                logger.warning("[%s] Attempt %d/%d failed: %s. Retrying in %.1fs.",
                               label, attempt, MAX_RETRIES, e, delay)
                time.sleep(delay)
                delay *= BACKOFF
            else:
                logger.error("[%s] Failed after %d attempts: %s", label, MAX_RETRIES, e)

    raise last_exc


def _llm_from_state(state: GraphState):
    return get_llm(
        provider=state.get("llm_provider"),
        model=state.get("llm_model"),
        api_key=state.get("api_key"),
    )


def analyze_style_node(state: GraphState) -> dict:
    llm = _llm_from_state(state)
    chain = ANALYZE_STYLE_PROMPT | llm.with_structured_output(StyleProfile)
    try:
        result = _with_retry(chain.invoke, {"raw_notes": state["raw_notes"]}, label="analyze_style")
        return {"style_profile": result, "errors": []}
    except Exception as e:
        logger.error("analyze_style_node failed: %s", e)
        blank = StyleProfile(
            lexicon_and_diction=["extraction failed"],
            syntax_and_rhythm=["extraction failed"],
            structural_framing=["extraction failed"],
            pedagogy=["extraction failed"],
            tone_and_vibe=["extraction failed"],
            formatting_and_quirks=["extraction failed"],
        )
        return {"style_profile": blank, "errors": [f"analyze_style failed: {e}"]}


def extract_examples_node(state: GraphState) -> dict:
    llm = _llm_from_state(state)
    chain = EXTRACT_EXAMPLES_PROMPT | llm
    try:
        result = _with_retry(chain.invoke, {"raw_notes": state["raw_notes"]}, label="extract_examples")
        return {"best_examples": result.content, "errors": []}
    except Exception as e:
        logger.error("extract_examples_node failed: %s", e)
        return {
            "best_examples": "(example extraction failed)",
            "errors": [f"extract_examples failed: {e}"],
        }


def compile_blueprint_node(state: GraphState) -> dict:
    profile  = state.get("style_profile")
    examples = state.get("best_examples", "")
    errors   = state.get("errors", [])

    if profile is None:
        return {"final_system_prompt": "ERROR: style profile unavailable.", "errors": errors}

    blueprint = build_blueprint(profile, examples)

    if errors:
        blueprint += "\n\n---\n\n> **Extraction warnings:**\n"
        blueprint += "\n".join(f"> - {e}" for e in errors)

    return {"final_system_prompt": blueprint}


def build_style_graph():
    g = StateGraph(GraphState)
    g.add_node("analyze_style",     analyze_style_node)
    g.add_node("extract_examples",  extract_examples_node)
    g.add_node("compile_blueprint", compile_blueprint_node)
    g.add_edge(START, "analyze_style")
    g.add_edge(START, "extract_examples")
    g.add_edge("analyze_style",    "compile_blueprint")
    g.add_edge("extract_examples", "compile_blueprint")
    g.add_edge("compile_blueprint", END)
    return g.compile()


style_graph = build_style_graph()