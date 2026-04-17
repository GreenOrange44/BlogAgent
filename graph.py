"""
graph.py
--------
Blog generation graph with:
  - Router node: decides closed_book / hybrid / open_book upfront
  - Research node: Tavily search, only fires when router says so
  - Orchestrator: rich Plan with per-section goals, bullets, word targets
  - human_review: interrupt() so user can edit plan before workers fire
  - Parallel workers: write one section each, citation-aware
  - Reducer: sort + assemble final Markdown

Two-phase caller pattern (same as before):
  # Phase 1
  config = {"configurable": {"thread_id": "<uuid>"}}
  result = graph.invoke({"topic": ..., "sections": [], ...}, config=config)
  plan_data = result["__interrupt__"][0].value   # show this to user

  # Phase 2 — resume with edited plan dict
  graph.invoke(Command(resume=edited_plan_dict), config=config)
"""

from __future__ import annotations

import operator
from datetime import date, timedelta
from typing import TypedDict, List, Optional, Literal, Annotated

from pydantic import BaseModel, Field
from langgraph.graph import StateGraph, START, END
from langgraph.types import Send, interrupt, Command
from langgraph.checkpoint.sqlite import SqliteSaver
from langchain_core.messages import SystemMessage, HumanMessage

import logging
from llm_factory import get_llm

logger = logging.getLogger(__name__)


# ── Schemas ───────────────────────────────────────────────────────────────────

class Task(BaseModel):
    id: int
    title: str
    goal: str = Field(
        ...,
        description="One sentence: what the reader can do/understand after this section.",
    )
    bullets: List[str] = Field(
        ..., min_length=2, max_length=6,
        description="2–6 concrete, non-overlapping subpoints to cover. Aim for 3+.",
    )
    target_words: int = Field(..., description="Target word count (120–550).")
    tags: List[str] = Field(default_factory=list)
    requires_research: bool = False
    requires_citations: bool = False
    requires_code: bool = False


class Plan(BaseModel):
    blog_title: str
    audience: str
    tone: str
    blog_kind: Literal[
        "explainer", "tutorial", "news_roundup", "comparison", "system_design"
    ] = "explainer"
    constraints: List[str] = Field(default_factory=list)
    tasks: List[Task]


class EvidenceItem(BaseModel):
    title: str
    url: str
    published_at: Optional[str] = None
    snippet: Optional[str] = None
    source: Optional[str] = None


class RouterDecision(BaseModel):
    needs_research: bool
    mode: Literal["closed_book", "hybrid", "open_book"]
    reason: str
    queries: List[str] = Field(default_factory=list)
    max_results_per_query: int = Field(5)


class EvidencePack(BaseModel):
    evidence: List[EvidenceItem] = Field(default_factory=list)


# ── States ────────────────────────────────────────────────────────────────────

class BlogState(TypedDict):
    topic: str
    voice_profile: str
    # routing / research
    mode: str
    needs_research: bool
    queries: List[str]
    evidence: List[EvidenceItem]
    plan: Optional[Plan]
    # recency control
    as_of: str          # ISO date e.g. "2026-03-29"
    recency_days: int
    # workers
    sections: Annotated[List[tuple], operator.add]
    final: str
    # LLM config
    llm_provider:    str
    llm_model:       str
    api_key:         str
    ollama_base_url: str


class WorkerState(TypedDict):
    """Typed state for each parallel worker — passed via Send()."""
    task: dict          # Task.model_dump()
    plan: dict          # Plan.model_dump()
    topic: str
    mode: str
    as_of: str
    recency_days: int
    evidence: List[dict]
    voice_profile: str
    llm_provider:    str
    llm_model:       str
    api_key:         str
    ollama_base_url: str


# ── Prompts ───────────────────────────────────────────────────────────────────

ROUTER_SYSTEM = """You are a routing module for a technical blog planner.

Decide whether web research is needed BEFORE planning.

Modes:
- closed_book: evergreen topics where correctness does not depend on recent facts.
- hybrid: mostly evergreen but needs up-to-date examples/tools/models.
- open_book: mostly volatile — weekly roundups, "latest", rankings, pricing, policy.

If needs_research=true, output 3–10 high-signal, scoped queries.
For open_book weekly roundup, queries should reflect the last 7 days."""

RESEARCH_SYSTEM = """You are a research synthesizer for technical writing.

Given raw web search results, produce a deduplicated EvidenceItem list.
Rules:
- Only include items with a non-empty url.
- Prefer authoritative sources (official docs, company blogs, reputable outlets).
- Normalize published_at to ISO YYYY-MM-DD if you can infer it. If not, set null.
- Keep snippets short. Deduplicate by URL."""

ORCH_SYSTEM = """You are a senior technical writer and developer advocate.
Produce a highly actionable outline for a technical blog post.

Hard requirements:
- 5–9 sections with goal, 3–6 bullets, and target word count each.
- At least 2 sections should cover: code sketch, edge cases/failure modes,
  performance/cost, or debugging tips.

Grounding:
- closed_book: keep evergreen, ignore evidence.
- hybrid: use evidence for up-to-date examples; mark those sections
  requires_research=True, requires_citations=True.
- open_book: set blog_kind=news_roundup; summarise events + implications only.
  If evidence is empty, say so transparently."""

WORKER_SYSTEM = """You are a senior technical writer and developer advocate.
Write ONE section of a technical blog post in Markdown.

Hard constraints:
- Cover ALL bullets in order. Stay within ±15% of target_words.
- Start with '## <Section Title>'. Output section content only.
- If blog_kind == news_roundup: summarise events and implications only.
  Do NOT turn this into a tutorial or how-to.
- If requires_citations: cite evidence as Markdown links ([Source](URL)).
  Only use provided URLs. If unsupported, write "Not found in provided sources."
- If requires_code: include at least one minimal correct code snippet."""


# ── Helpers ───────────────────────────────────────────────────────────────────

def _iso_to_date(s: Optional[str]):
    if not s:
        return None
    try:
        from datetime import date
        return date.fromisoformat(s[:10])
    except Exception:
        return None


def _today_iso() -> str:
    return date.today().isoformat()


def _llm(state: dict):
    """Build LLM from state's provider config."""
    return get_llm(
        provider=state.get("llm_provider"),
        model=state.get("llm_model"),
        api_key=state.get("api_key"),
        ollama_base_url=state.get("ollama_base_url"),
    )


# ── Nodes ─────────────────────────────────────────────────────────────────────

def router_node(state: BlogState) -> dict:
    """Decide mode and whether to fetch research before planning."""
    as_of = state.get("as_of") or _today_iso()
    decision: RouterDecision = _llm(state).with_structured_output(RouterDecision).invoke([
        SystemMessage(content=ROUTER_SYSTEM),
        HumanMessage(content=f"Topic: {state['topic']}\nAs-of date: {as_of}"),
    ])

    recency_days = {"open_book": 7, "hybrid": 45}.get(decision.mode, 3650)

    return {
        "needs_research": decision.needs_research,
        "mode": decision.mode,
        "queries": decision.queries,
        "recency_days": recency_days,
        "as_of": as_of,
        "evidence": [],
    }


def route_next(state: BlogState) -> str:
    return "research" if state["needs_research"] else "orchestrator"


def research_node(state: BlogState) -> dict:
    """Fetch Tavily results, synthesize into EvidenceItem list, apply recency filter."""
    try:
        from langchain_community.tools.tavily_search import TavilySearchResults
    except ModuleNotFoundError:
        try:
            from langchain.tools.tavily_search import TavilySearchResults
        except ModuleNotFoundError as exc:
            logger.warning(
                "Tavily search integration unavailable; skipping research phase: %s",
                exc,
            )
            return {"evidence": []}

    queries = (state.get("queries") or [])[:10]
    raw: List[dict] = []

    for q in queries:
        try:
            results = TavilySearchResults(max_results=state.get("recency_days", 6)).invoke({"query": q})
            for r in results or []:
                raw.append({
                    "title":        r.get("title", ""),
                    "url":          r.get("url", ""),
                    "snippet":      r.get("content") or r.get("snippet", ""),
                    "published_at": r.get("published_date") or r.get("published_at"),
                    "source":       r.get("source"),
                })
        except Exception:
            pass  # one failing query shouldn't abort the whole research phase

    if not raw:
        return {"evidence": []}

    pack: EvidencePack = _llm(state).with_structured_output(EvidencePack).invoke([
        SystemMessage(content=RESEARCH_SYSTEM),
        HumanMessage(content=(
            f"As-of: {state['as_of']}\nRecency days: {state['recency_days']}\n\n"
            f"Raw results:\n{raw}"
        )),
    ])

    # Deduplicate by URL
    dedup = {e.url: e for e in pack.evidence if e.url}
    evidence = list(dedup.values())

    # Hard recency filter for open_book
    if state.get("mode") == "open_book":
        from datetime import date, timedelta
        as_of_d = date.fromisoformat(state["as_of"])
        cutoff   = as_of_d - timedelta(days=int(state["recency_days"]))
        evidence = [e for e in evidence if (d := _iso_to_date(e.published_at)) and d >= cutoff]

    return {"evidence": evidence}


def orchestrator_node(state: BlogState) -> dict:
    """
    Generate the full blog Plan using mode + evidence.

    Retries up to MAX_PLAN_RETRIES times. On validation failure the error
    message is fed back to the model as a repair prompt so it can fix the
    specific fields that failed (e.g. too-few bullets) without starting over.
    """
    MAX_PLAN_RETRIES = 3
    mode     = state.get("mode", "closed_book")
    evidence = state.get("evidence") or []
    llm      = _llm(state)

    base_human = (
        f"Topic: {state['topic']}\n"
        f"Mode: {mode}\n"
        f"As-of: {state.get('as_of')} (recency_days={state.get('recency_days')})\n"
        f"{'Force blog_kind=news_roundup' if mode == 'open_book' else ''}\n\n"
        f"Evidence (use only for fresh claims):\n"
        f"{[e.model_dump() for e in evidence[:16]]}"
    )

    messages = [SystemMessage(content=ORCH_SYSTEM), HumanMessage(content=base_human)]
    last_exc: Exception | None = None

    for attempt in range(1, MAX_PLAN_RETRIES + 1):
        try:
            plan: Plan = llm.with_structured_output(Plan).invoke(messages)
            if mode == "open_book":
                plan.blog_kind = "news_roundup"
            return {"plan": plan}

        except Exception as e:
            last_exc = e
            err_msg = str(e)
            logger.warning("orchestrator attempt %d/%d failed: %s", attempt, MAX_PLAN_RETRIES, err_msg)

            if attempt < MAX_PLAN_RETRIES:
                # Feed the validation error back so the model can self-repair
                repair_msg = (
                    f"Your previous response failed schema validation with this error:\n"
                    f"{err_msg}\n\n"
                    f"Common fixes:\n"
                    f"- Every section MUST have at least 2 bullets (aim for 3).\n"
                    f"- target_words must be between 120 and 550.\n"
                    f"- Do not omit any required field (goal, bullets, target_words).\n\n"
                    f"Please regenerate the full plan fixing all validation errors."
                )
                messages = messages + [HumanMessage(content=repair_msg)]

    raise last_exc


def human_review_node(state: BlogState) -> dict:
    """
    Interrupt here — surface the plan to the user for editing.
    The value passed to interrupt() is what Streamlit receives in
    result["__interrupt__"][0].value.
    When the user resumes via Command(resume=edited_plan_dict),
    that dict becomes the return value of interrupt() here.
    """
    edited_data = interrupt(state["plan"].model_dump())
    edited_plan = Plan(**edited_data)
    return {"plan": edited_plan}


def fanout(state: BlogState) -> List[Send]:
    """Fan out one Send per task after human_review completes."""
    evidence = state.get("evidence") or []
    return [
        Send("worker", WorkerState(
            task=task.model_dump(),
            plan=state["plan"].model_dump(),
            topic=state["topic"],
            mode=state.get("mode", "closed_book"),
            as_of=state.get("as_of", _today_iso()),
            recency_days=state.get("recency_days", 3650),
            evidence=[e.model_dump() for e in evidence],
            voice_profile=state.get("voice_profile", ""),
            llm_provider=state.get("llm_provider", ""),
            llm_model=state.get("llm_model", ""),
            api_key=state.get("api_key", ""),
            ollama_base_url=state.get("ollama_base_url", ""),
        ))
        for task in state["plan"].tasks
    ]


def worker_node(state: WorkerState) -> dict:
    """Write one section. Uses voice_profile as system prompt if present."""
    task = Task(**state["task"])
    plan = Plan(**state["plan"])
    evidence = [EvidenceItem(**e) for e in state.get("evidence", [])]

    bullets_text = "\n- " + "\n- ".join(task.bullets)
    evidence_text = "\n".join(
        f"- {e.title} | {e.url} | {e.published_at or 'date:unknown'}"
        for e in evidence[:20]
    ) if evidence else "None"

    voice_profile = (state.get("voice_profile") or "").strip()

    # Voice profile replaces the generic worker system prompt when present
    system_content = (
        voice_profile + "\n\n---\n\n" + WORKER_SYSTEM
        if voice_profile
        else WORKER_SYSTEM
    )

    content = get_llm(
        provider=state.get("llm_provider"),
        model=state.get("llm_model"),
        api_key=state.get("api_key"),
        ollama_base_url=state.get("ollama_base_url"),
    ).invoke([
        SystemMessage(content=system_content),
        HumanMessage(content=(
            f"Blog title: {plan.blog_title}\n"
            f"Audience: {plan.audience}\n"
            f"Tone: {plan.tone}\n"
            f"Blog kind: {plan.blog_kind}\n"
            f"Constraints: {plan.constraints}\n"
            f"Topic: {state['topic']}\n"
            f"Mode: {state['mode']}\n"
            f"As-of: {state['as_of']} (recency_days={state['recency_days']})\n\n"
            f"Section title: {task.title}\n"
            f"Goal: {task.goal}\n"
            f"Target words: {task.target_words}\n"
            f"requires_research: {task.requires_research}\n"
            f"requires_citations: {task.requires_citations}\n"
            f"requires_code: {task.requires_code}\n"
            f"Bullets:{bullets_text}\n\n"
            f"Evidence (cite only these URLs):\n{evidence_text}"
        )),
    ]).content.strip()

    return {"sections": [(task.id, content)]}


def reducer_node(state: BlogState) -> dict:
    """Sort sections by task id and assemble final Markdown."""
    ordered = sorted(state["sections"], key=lambda x: x[0])
    body = "\n\n".join(content for _, content in ordered)
    return {"final": f"# {state['plan'].blog_title}\n\n{body}\n"}


# ── Graph assembly ────────────────────────────────────────────────────────────

# SqliteSaver persists graph threads across process restarts.
# Uses the same DB file as persona_db for simplicity.
import os as _os
import sqlite3
_CHECKPOINT_DB = _os.getenv("CHECKPOINT_DB", "checkpoints.db")
conn = sqlite3.connect(_CHECKPOINT_DB, check_same_thread=False)
checkpointer = SqliteSaver(conn)


def build_graph():
    g = StateGraph(BlogState)

    g.add_node("router",       router_node)
    g.add_node("research",     research_node)
    g.add_node("orchestrator", orchestrator_node)
    g.add_node("human_review", human_review_node)
    g.add_node("worker",       worker_node)
    g.add_node("reducer",      reducer_node)

    g.add_edge(START, "router")
    g.add_conditional_edges("router", route_next, {
        "research":     "research",
        "orchestrator": "orchestrator",
    })
    g.add_edge("research",     "orchestrator")
    g.add_edge("orchestrator", "human_review")
    g.add_conditional_edges("human_review", fanout, ["worker"])
    g.add_edge("worker",       "reducer")
    g.add_edge("reducer",      END)

    return g.compile(checkpointer=checkpointer)


graph = build_graph()