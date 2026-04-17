"""
section_chat.py
---------------
Standalone LangChain chain for refining one blog section through conversation.

Not a LangGraph graph — no checkpointer, no state, no interrupt needed.
The caller owns chat history and sends it on every request.

refine_section() takes the current section markdown + full conversation
history + the new user message and returns a rewritten section.
"""

from __future__ import annotations

from typing import List

from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

from llm_factory import get_llm

# ── Prompt ────────────────────────────────────────────────────────────────────

SECTION_CHAT_SYSTEM = """You are a precise writing assistant helping the author \
refine one section of their blog post.

Your role:
- Rewrite or adjust the section based on the author's instruction.
- Preserve the author's voice — do not genericise or sanitise their style.
- Keep the ## heading unchanged unless the author explicitly asks to change it.
- Output ONLY the revised section markdown. No preamble, no commentary, \
no "Here is the revised section:" — just the section content starting with ##.
- If the instruction is a question rather than an edit request, answer it \
in a short prose reply (no ## heading needed).

You have full context: the section brief, the blog title, the author's voice \
profile, and the conversation so far."""


def refine_section(
    *,
    section_content: str,
    user_message: str,
    history: List[dict],          # [{"role": "user"|"assistant", "content": str}, ...]
    blog_title: str = "",
    section_title: str = "",
    section_brief: str = "",
    voice_profile: str = "",
    llm_provider: str = "openai",
    llm_model: str = "gpt-4o-mini",
    api_key: str = "",
    ollama_base_url: str = "",
) -> str:
    """
    Refine a blog section via a single chat turn.

    Args:
        section_content : current markdown of the section
        user_message    : the author's new instruction / question
        history         : list of prior {"role", "content"} dicts (oldest first)
        blog_title      : title of the overall blog post
        section_title   : title of this section
        section_brief   : original brief the worker used to write this section
        voice_profile   : compiled style blueprint (optional)
        llm_*           : provider config

    Returns:
        Rewritten section markdown (or a short answer if user asked a question).
    """
    llm = get_llm(
        provider=llm_provider,
        model=llm_model,
        api_key=api_key,
        ollama_base_url=ollama_base_url or None,
    )

    # Build system prompt — inject context so every turn is fully grounded
    context_block = f"Blog title: {blog_title}\n" if blog_title else ""
    if section_title:
        context_block += f"Section title: {section_title}\n"
    if section_brief:
        context_block += f"Original brief: {section_brief}\n"
    if voice_profile:
        context_block += f"\n--- VOICE PROFILE ---\n{voice_profile}\n--- END VOICE PROFILE ---\n"

    system_content = SECTION_CHAT_SYSTEM
    if context_block:
        system_content += f"\n\n{context_block}"

    system_content += f"\n\n--- CURRENT SECTION ---\n{section_content}\n--- END SECTION ---"

    # Reconstruct message list: system + history + new user message
    messages = [SystemMessage(content=system_content)]

    for turn in history:
        role    = turn.get("role", "user")
        content = turn.get("content", "")
        if role == "user":
            messages.append(HumanMessage(content=content))
        else:
            messages.append(AIMessage(content=content))

    messages.append(HumanMessage(content=user_message))

    response = llm.invoke(messages)
    return response.content.strip()