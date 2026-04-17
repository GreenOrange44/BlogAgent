"""
app.py
------
Streamlit frontend. Calls FastAPI — no direct graph or db imports.

Start backend first:
    uvicorn api.main:app --reload --port 8000

Then:
    streamlit run app.py
"""

from __future__ import annotations

import logging
from datetime import date
from typing import Optional

import uuid
import requests
import streamlit as st

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

# ── Config ────────────────────────────────────────────────────────────────────

API_BASE = "http://localhost:8000"

PROVIDER_LABELS = {"openai": "OpenAI", "groq": "Groq", "gemini": "Google Gemini", "ollama": "Ollama (local)"}
PROVIDER_MODELS = {
    "openai":  ["gpt-4o-mini", "gpt-4o", "gpt-4-turbo", "gpt-3.5-turbo"],
    "groq":    ["llama-3.1-8b-instant", "llama-3.1-70b-versatile", "mixtral-8x7b-32768"],
    "gemini":  ["gemini-1.5-flash", "gemini-1.5-pro"],
    "ollama":  ["gemma3:4b", "gemma3:12b", "llama3.2:3b", "llama3.1:8b", "mistral:7b", "qwen2.5:7b"],
}
# Providers that need an API key (Ollama does not)
PROVIDER_NEEDS_KEY = {"openai": True, "groq": True, "gemini": True, "ollama": False}

# ── Helpers ───────────────────────────────────────────────────────────────────

def api_post(path: str, json: dict | None = None, files=None, data=None) -> dict:
    """POST to FastAPI. Raises st.error and returns {} on failure."""
    try:
        resp = requests.post(f"{API_BASE}{path}", json=json, files=files, data=data, timeout=300)
        resp.raise_for_status()
        return resp.json()
    except requests.exceptions.ConnectionError:
        st.error("Cannot reach the API server. Is it running on port 8000?")
    except requests.HTTPError as e:
        detail = e.response.json().get("detail", str(e)) if e.response else str(e)
        st.error(f"API error: {detail}")
    except Exception as e:
        st.error(f"Unexpected error: {e}")
    return {}


def api_get(path: str) -> list | dict:
    try:
        resp = requests.get(f"{API_BASE}{path}", timeout=30)
        resp.raise_for_status()
        return resp.json()
    except requests.exceptions.ConnectionError:
        st.error("Cannot reach the API server. Is it running on port 8000?")
    except Exception as e:
        st.error(f"API error: {e}")
    return []


def api_delete(path: str) -> bool:
    try:
        resp = requests.delete(f"{API_BASE}{path}", timeout=30)
        return resp.status_code == 204
    except Exception as e:
        st.error(f"API error: {e}")
        return False


def llm_payload() -> dict:
    return {
        "llm_provider":    st.session_state.llm_provider,
        "llm_model":       st.session_state.llm_model,
        "api_key":         st.session_state.api_key,
        "ollama_base_url": st.session_state.get("ollama_base_url", "http://localhost:11434/v1"),
    }


# ── Page setup ────────────────────────────────────────────────────────────────

st.set_page_config(page_title="Blog Writer", page_icon="✍️", layout="wide")

defaults: dict = {
    "active_persona":   None,
    "pending_profile":  None,
    "style_errors":     [],
    "blog_history":     [],
    "active_result":    None,
    "thread_id":        None,
    "pending_plan":     None,
    "llm_provider":     "openai",
    "llm_model":        "gpt-4o-mini",
    "api_key":          "",
    "tavily_key":       "",
    "ollama_base_url":  "http://localhost:11434/v1",
    "section_histories": {},   # {section_id: [{"role", "content"}, ...]}
    "section_contents":  {},   # {section_id: str} — tracks live edits per section
    "active_draft_id":   None,  # int — db id of the currently displayed draft
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.header("LLM settings")

    provider = st.selectbox(
        "Provider",
        options=list(PROVIDER_LABELS.keys()),
        format_func=lambda k: PROVIDER_LABELS[k],
        index=list(PROVIDER_LABELS.keys()).index(st.session_state.llm_provider),
    )
    if provider != st.session_state.llm_provider:
        st.session_state.llm_provider = provider
        st.session_state.llm_model    = PROVIDER_MODELS[provider][0]
        st.rerun()

    # Model dropdown — for Ollama, also allow free-text entry for any pulled model
    is_ollama = st.session_state.llm_provider == "ollama"

    if is_ollama:
        custom_model = st.text_input(
            "Model name",
            value=st.session_state.llm_model,
            placeholder="e.g. gemma3:4b, llama3.1:8b",
            help="Any model you have pulled with `ollama pull <name>`.",
        )
        st.session_state.llm_model = custom_model.strip() or PROVIDER_MODELS["ollama"][0]
    else:
        model = st.selectbox(
            "Model",
            options=PROVIDER_MODELS[st.session_state.llm_provider],
            index=(
                PROVIDER_MODELS[st.session_state.llm_provider].index(st.session_state.llm_model)
                if st.session_state.llm_model in PROVIDER_MODELS[st.session_state.llm_provider]
                else 0
            ),
        )
        st.session_state.llm_model = model

    # API key — hidden for Ollama
    if is_ollama:
        ollama_url = st.text_input(
            "Ollama base URL",
            value=st.session_state.ollama_base_url,
            placeholder="http://localhost:11434/v1",
            help="Change this if Ollama runs on a different host or port.",
        )
        st.session_state.ollama_base_url = ollama_url.strip() or "http://localhost:11434/v1"
        st.session_state.api_key = ""   # not needed
        api_key_ok = True               # Ollama needs no key
        st.info("Ollama runs locally — no API key needed.")
    else:
        api_key = st.text_input(
            "API key", type="password",
            value=st.session_state.api_key,
            placeholder=f"Paste your {PROVIDER_LABELS[provider]} key",
            help="Session only — never persisted.",
        )
        st.session_state.api_key = api_key
        api_key_ok = bool(api_key.strip())
        st.success("API key set") if api_key_ok else st.warning("Enter an API key")

    st.divider()
    st.header("Web research (optional)")
    tavily_key = st.text_input(
        "Tavily API key", type="password",
        value=st.session_state.tavily_key,
        placeholder="sk-tavily-...",
    )
    st.session_state.tavily_key = tavily_key
    if tavily_key.strip():
        st.success("Tavily key set")
    else:
        st.caption("Without this, open_book / hybrid topics fall back to closed_book.")

    st.divider()
    st.header("Writing persona")

    saved_personas = api_get("/personas") or []
    if saved_personas:
        options = {f"{p['name']}  —  {p['description'][:38]}": p for p in saved_personas}
        selected = st.selectbox("Load saved persona", ["— select —"] + list(options.keys()))
        if selected != "— select —":
            if st.button("Use this persona", type="primary", use_container_width=True):
                st.session_state.active_persona  = options[selected]
                st.session_state.pending_profile = None
                st.rerun()
    else:
        st.caption("No saved personas yet.")

    if st.session_state.active_persona:
        p = st.session_state.active_persona
        st.success(f"Active: **{p['name']}**")
        st.caption(p["description"])
        c1, c2 = st.columns(2)
        if c1.button("Deactivate", use_container_width=True):
            st.session_state.active_persona = None; st.rerun()
        if c2.button("Delete", use_container_width=True):
            if api_delete(f"/personas/{p['id']}"):
                st.session_state.active_persona = None; st.rerun()

    st.divider()
    st.header("Version history")
    sessions_data = api_get("/drafts/sessions") or []
    if not sessions_data:
        st.caption("No blogs yet.")
    else:
        for sess in sessions_data:
            display_title = sess.get("blog_title") or sess["topic"]
            with st.expander(display_title[:40], expanded=False):
                st.caption(f"{sess['topic'][:36]}  ·  {sess['mode']}  ·  {sess['created_at'][:10]}")
                drafts_data = (api_get(f"/drafts/sessions/{sess['thread_id']}") or {}).get("drafts", [])
                for draft in drafts_data:
                    plan_title = (draft.get("plan") or {}).get("blog_title", "")
                    label = f"v{draft['version']}  —  {plan_title[:28] or 'draft'}  ·  {draft['created_at'][11:16]}"
                    if st.button(label, key=f"draft_{draft['id']}", use_container_width=True):
                        st.session_state.active_result = {
                            "final":  draft["final_md"],
                            "plan":   draft["plan"],
                            "topic":  sess["topic"],
                        }
                        st.session_state.active_draft_id   = draft["id"]
                        # Keys come back as ints from blog_db._row_to_draft
                        st.session_state.section_contents  = dict(draft["section_edits"])
                        st.session_state.section_histories = {}
                        st.rerun()

# ── Main layout ───────────────────────────────────────────────────────────────

st.title("Blog Writer")
col_left, col_right = st.columns([1, 2], gap="large")

with col_left:

    # ── Step 1: Persona ───────────────────────────────────────────────────────

    st.subheader("Step 1 — Writing persona")

    if st.session_state.active_persona:
        p = st.session_state.active_persona
        st.success(f"Using **{p['name']}**")
        with st.expander("View style blueprint"):
            profile_text = p.get("profile", "")
            st.text(profile_text[:1500] + ("\n[truncated]" if len(profile_text) > 1500 else ""))
    else:
        mode = st.radio("Sample source", ["Upload PDF", "Paste text"],
                        horizontal=True, label_visibility="collapsed")
        raw_text = ""; pdf_error = None

        if mode == "Upload PDF":
            up = st.file_uploader("PDF", type=["pdf"], label_visibility="collapsed")
            if up:
                if st.button("Extract from PDF", disabled=not api_key_ok, use_container_width=True):
                    with st.spinner("Uploading and analysing PDF..."):
                        result = api_post(
                            "/style/upload-pdf",
                            files={"file": (up.name, up.getvalue(), "application/pdf")},
                            data={
                                "llm_provider": st.session_state.llm_provider,
                                "llm_model":    st.session_state.llm_model,
                                "api_key":      st.session_state.api_key,
                            },
                        )
                        if result:
                            st.session_state.pending_profile = result.get("final_system_prompt")
                            st.session_state.style_errors    = result.get("errors", [])
                            st.rerun()
        else:
            raw_text = st.text_area(
                "Writing sample",
                placeholder="Paste diary entries, blog posts — 500+ words ideal.",
                height=120, label_visibility="collapsed",
            )
            if st.button("Extract my style",
                         disabled=not (raw_text.strip() and api_key_ok),
                         use_container_width=True):
                with st.spinner("Analysing writing style..."):
                    result = api_post("/style/extract", json={
                        "raw_notes": raw_text.strip(),
                        "llm": llm_payload(),
                    })
                    if result:
                        st.session_state.pending_profile = result.get("final_system_prompt")
                        st.session_state.style_errors    = result.get("errors", [])
                        st.rerun()

        # ---- Save extracted profile ----
        if st.session_state.pending_profile:
            st.success("Style extracted — give it a name to save.")
            if st.session_state.style_errors:
                with st.expander("Warnings"):
                    for e in st.session_state.style_errors:
                        st.warning(e)

            pname = st.text_input("Persona name", placeholder="e.g. My casual blog voice")
            pdesc = st.text_input("Short description", placeholder="e.g. Conversational, analogy-heavy")

            if st.button("Save persona", type="primary",
                         disabled=not (pname.strip() and pdesc.strip()),
                         use_container_width=True):
                result = api_post("/personas", json={
                    "name":        pname.strip(),
                    "description": pdesc.strip(),
                    "profile":     st.session_state.pending_profile,
                })
                if result:
                    st.session_state.active_persona  = result
                    st.session_state.pending_profile = None
                    st.session_state.style_errors    = []
                    st.rerun()

    st.divider()

    # ── Step 2: Topic ─────────────────────────────────────────────────────────

    st.subheader("Step 2 — Topic")
    plan_pending = st.session_state.pending_plan is not None

    topic = st.text_area(
        "Topic",
        placeholder=(
            "'Why most productivity advice fails engineers'  ← evergreen\n"
            "'AI news this week'  ← triggers web research"
        ),
        height=90, label_visibility="collapsed",
        disabled=plan_pending,
    )
    as_of_date = st.date_input(
        "As-of date", value=date.today(),
        disabled=plan_pending,
        help="Used to judge evidence recency.",
    )

    if not plan_pending:
        if st.button("Plan my blog", type="primary",
                     disabled=not (topic.strip() and api_key_ok),
                     use_container_width=True):
            with st.spinner("Routing and planning..."):
                result = api_post("/blog/plan", json={
                    "topic":         topic.strip(),
                    "as_of":         as_of_date.isoformat(),
                    "voice_profile": (st.session_state.active_persona or {}).get("profile", ""),
                    "tavily_key":    st.session_state.tavily_key or None,
                    "llm":           llm_payload(),
                })
                if result:
                    st.session_state.thread_id   = result["thread_id"]
                    st.session_state.pending_plan = result["plan"]
                    st.session_state.pending_plan["_meta"] = {
                        "mode":           result.get("mode", "closed_book"),
                        "evidence_count": result.get("evidence_count", 0),
                        "topic":          topic.strip(),
                    }
                    st.rerun()

        if not api_key_ok:
            st.caption("Set your API key in the sidebar first.")

# ── Phase 2: Plan review ──────────────────────────────────────────────────────

if st.session_state.pending_plan is not None:
    plan_data = st.session_state.pending_plan
    meta      = plan_data.pop("_meta", {})

    with col_left:
        st.divider()
        st.subheader("Step 3 — Review & edit plan")

        mode_icons = {"news_roundup": "🟠", "tutorial": "🟢",
                      "explainer": "🔵", "comparison": "🟣", "system_design": "⚫"}
        kind = plan_data.get("blog_kind", "explainer")
        st.caption(
            f"{mode_icons.get(kind,'⚪')} Kind: **{kind}**  ·  "
            f"Mode: {meta.get('mode','—')}  ·  "
            f"Evidence: {meta.get('evidence_count', 0)} items"
        )

        blog_title = st.text_input("Blog title", value=plan_data["blog_title"], key="edit_title")

        edited_tasks = []
        for i, task in enumerate(plan_data["tasks"]):
            with st.expander(f"Section {task['id']} — {task['title']}", expanded=False):
                new_title = st.text_input("Title",  value=task["title"],  key=f"t_{i}")
                new_goal  = st.text_input("Goal",   value=task["goal"],   key=f"g_{i}")
                new_bullets = st.text_area(
                    "Bullets (one per line)",
                    value="\n".join(task["bullets"]),
                    height=100, key=f"b_{i}",
                )
                new_words = st.slider("Target words", 120, 550,
                                      value=min(max(task.get("target_words", 250), 120), 550),
                                      key=f"w_{i}")
                cr, cc = st.columns(2)
                needs_research  = cr.checkbox("Needs research",  value=task.get("requires_research",  False), key=f"nr_{i}")
                needs_citations = cr.checkbox("Needs citations", value=task.get("requires_citations", False), key=f"nc_{i}")
                needs_code      = cc.checkbox("Needs code",      value=task.get("requires_code",      False), key=f"nk_{i}")
                keep = st.checkbox("Include section", value=True, key=f"keep_{i}")

            if keep:
                bullets = [b.strip() for b in new_bullets.split("\n") if b.strip()]
                edited_tasks.append({
                    "id":                 task["id"],
                    "title":              new_title.strip() or task["title"],
                    "goal":               new_goal.strip()  or task["goal"],
                    "bullets":            bullets or task["bullets"],
                    "target_words":       new_words,
                    "tags":               task.get("tags", []),
                    "requires_research":  needs_research,
                    "requires_citations": needs_citations,
                    "requires_code":      needs_code,
                })

        cw, cc2 = st.columns(2)
        write_clicked  = cw.button("Write blog", type="primary",
                                   disabled=not edited_tasks, use_container_width=True)
        cancel_clicked = cc2.button("Cancel", use_container_width=True)

        if cancel_clicked:
            st.session_state.pending_plan = None
            st.session_state.thread_id    = None
            st.rerun()

    if write_clicked and edited_tasks:
        edited_plan = {
            "blog_title":  blog_title.strip() or plan_data["blog_title"],
            "audience":    plan_data.get("audience", "developers"),
            "tone":        plan_data.get("tone", "informative"),
            "blog_kind":   plan_data.get("blog_kind", "explainer"),
            "constraints": plan_data.get("constraints", []),
            "tasks":       edited_tasks,
        }
        with col_right:
            with st.spinner(f"Writing {len(edited_tasks)} sections..."):
                result = api_post("/blog/write", json={
                    "thread_id":   st.session_state.thread_id,
                    "edited_plan": edited_plan,
                    "llm":         llm_payload(),
                })
                if result:
                    result["topic"] = meta.get("topic", "")
                    st.session_state.active_result    = result
                    st.session_state.pending_plan     = None
                    st.session_state.thread_id        = None
                    st.session_state.section_histories = {}
                    st.session_state.section_contents  = {}

                    # Persist to DB
                    active_persona = st.session_state.active_persona
                    _plan = result.get("plan") or {}
                    _blog_title = _plan.get("blog_title", "") if isinstance(_plan, dict) else ""
                    save_resp = api_post("/drafts", json={
                        "thread_id":  result.get("thread_id", str(uuid.uuid4())),
                        "topic":      meta.get("topic", ""),
                        "blog_title": _blog_title,
                        "mode":       meta.get("mode", "closed_book"),
                        "persona_id": active_persona["id"] if active_persona else None,
                        "final_md":   result.get("final", ""),
                        "plan":       _plan,
                        "section_edits": {},
                    })
                    if save_resp:
                        st.session_state.active_draft_id = save_resp.get("id")
                    st.rerun()

# ── Output ────────────────────────────────────────────────────────────────────

def _parse_sections(final_md: str, plan: dict) -> list[dict]:
    """
    Split the assembled markdown back into per-section dicts.
    Returns [{"id", "title", "brief", "content"}, ...] matched to plan tasks.
    Fallback: treat the whole blog as one section if splitting fails.
    """
    import re
    tasks = plan.get("tasks", []) if plan else []
    task_map = {t["title"]: t for t in tasks}

    # Split on ## headings
    parts = re.split(r'(^## .+$)', final_md, flags=re.MULTILINE)
    sections = []
    i = 1  # skip the # Title at index 0
    while i < len(parts) - 1:
        heading = parts[i].strip()
        body    = parts[i + 1].strip() if i + 1 < len(parts) else ""
        title   = heading.lstrip("#").strip()
        task    = task_map.get(title, {})
        sections.append({
            "id":      task.get("id", i),
            "title":   title,
            "brief":   task.get("goal", ""),
            "content": heading + "\n\n" + body,
        })
        i += 2

    if not sections and final_md.strip():
        sections = [{"id": 0, "title": "Full blog", "brief": "", "content": final_md}]

    return sections


def _reassemble(blog_title: str, sections: list[dict], section_contents: dict) -> str:
    """Rebuild final_md from section_contents (which may have been updated by chat)."""
    header = f"# {blog_title}\n\n" if blog_title else ""
    bodies = []
    for s in sections:
        current = section_contents.get(s["id"], s["content"])
        bodies.append(current)
    return header + "\n\n".join(bodies) + "\n"


with col_right:
    if st.session_state.active_result and not st.session_state.pending_plan:
        result   = st.session_state.active_result
        final_md = result.get("final", "")
        plan     = result.get("plan", {})

        if not final_md:
            st.warning("Result is empty.")
        else:
            blog_title = plan.get("blog_title", "") if plan else ""
            sections   = _parse_sections(final_md, plan)

            # Initialise per-section content store on first render.
            # Keys are always int — normalise any str keys that arrived from DB.
            st.session_state.section_contents = {
                int(k): v for k, v in st.session_state.section_contents.items()
            }
            for s in sections:
                sid = int(s["id"])
                if sid not in st.session_state.section_contents:
                    st.session_state.section_contents[sid] = s["content"]
                if sid not in st.session_state.section_histories:
                    st.session_state.section_histories[sid] = []

            # ── Tabs: section view vs full preview vs raw ─────────────────────
            tab_sections, tab_preview, tab_raw = st.tabs(["Sections + chat", "Full preview", "Markdown"])

            # ── Section chat tab ──────────────────────────────────────────────
            with tab_sections:
                for s in sections:
                    sid      = s["id"]
                    history  = st.session_state.section_histories[sid]
                    current  = st.session_state.section_contents[sid]

                    with st.expander(f"## {s['title']}", expanded=False):
                        # Current section content
                        st.markdown(current)
                        st.divider()

                        # Chat history for this section
                        if history:
                            for turn in history:
                                with st.chat_message(turn["role"]):
                                    st.markdown(turn["content"])

                        # Chat input
                        user_msg = st.chat_input(
                            "Refine this section...",
                            key=f"chat_input_{sid}",
                        )

                        if user_msg:
                            # Show user message immediately
                            with st.chat_message("user"):
                                st.markdown(user_msg)

                            with st.chat_message("assistant"):
                                with st.spinner("Rewriting..."):
                                    resp = api_post("/section/refine", json={
                                        "section_id":      sid,
                                        "section_content": current,
                                        "section_title":   s["title"],
                                        "section_brief":   s["brief"],
                                        "history":         history,
                                        "user_message":    user_msg,
                                        "blog_title":      blog_title,
                                        "voice_profile":   (st.session_state.active_persona or {}).get("profile", ""),
                                        "llm":             llm_payload(),
                                    })

                            if resp:
                                revised = resp["revised_content"]

                                # Update section content
                                st.session_state.section_contents[sid] = revised

                                # Append both turns to history
                                st.session_state.section_histories[sid] = history + [
                                    {"role": "user",      "content": user_msg},
                                    {"role": "assistant", "content": revised},
                                ]

                                # Persist updated edits to DB
                                draft_id = st.session_state.get("active_draft_id")
                                if draft_id:
                                    api_post(
                                        f"/drafts/{draft_id}/edits",
                                        json={"section_edits": {
                                            str(k): v for k, v in
                                            st.session_state.section_contents.items()
                                        }},
                                    )
                                st.rerun()

                        # Revert button — only shown if section has been edited
                        if history:
                            if st.button("Revert to original", key=f"revert_{sid}",
                                         use_container_width=True):
                                st.session_state.section_contents[sid] = s["content"]
                                st.session_state.section_histories[sid] = []
                                # Sync revert to DB
                                draft_id = st.session_state.get("active_draft_id")
                                if draft_id:
                                    api_post(
                                        f"/drafts/{draft_id}/edits",
                                        json={"section_edits": {
                                            str(k): v for k, v in
                                            st.session_state.section_contents.items()
                                        }},
                                    )
                                st.rerun()

            # ── Full preview tab ──────────────────────────────────────────────
            with tab_preview:
                live_md = _reassemble(blog_title, sections,
                                      st.session_state.section_contents)
                st.markdown(live_md)

            # ── Raw tab ───────────────────────────────────────────────────────
            with tab_raw:
                live_md = _reassemble(blog_title, sections,
                                      st.session_state.section_contents)
                st.code(live_md, language="markdown")

            # ── Download (always uses live content) ───────────────────────────
            live_md  = _reassemble(blog_title, sections,
                                   st.session_state.section_contents)
            filename = blog_title.lower().replace(" ", "_") + ".md" if blog_title else "blog.md"
            st.download_button(
                "Download .md", data=live_md,
                file_name=filename, mime="text/markdown",
                use_container_width=True,
            )

    elif not st.session_state.pending_plan:
        st.info("Your generated blog will appear here.")