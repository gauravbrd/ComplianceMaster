from typing import Optional

from openai import OpenAI

from config.settings import (
    LLM_PROVIDER,
    LMSTUDIO_BASE_URL,
    LMSTUDIO_MODEL,
    OPENAI_API_KEY,
    OPENAI_MODEL,
    SYSTEM_PROMPT,
    TOP_K_RESULTS,
)
from src.rag.retriever import format_context, search_documents


def _get_client() -> Optional[OpenAI]:
    if LLM_PROVIDER == "openai" and OPENAI_API_KEY:
        return OpenAI(api_key=OPENAI_API_KEY)
    if LLM_PROVIDER == "lmstudio":
        return OpenAI(base_url=LMSTUDIO_BASE_URL, api_key="not-needed")
    return None


def _get_model() -> str:
    if LLM_PROVIDER == "openai":
        return OPENAI_MODEL
    return LMSTUDIO_MODEL


def ask_question(
    question: str,
    category_filter: Optional[str] = None,
    top_k: int = TOP_K_RESULTS,
    chat_history: Optional[list[dict]] = None,
) -> dict:
    """RAG pipeline: retrieve context and generate an answer."""
    hits = search_documents(question, top_k=top_k, category_filter=category_filter)
    context = format_context(hits)

    client = _get_client()
    if client is None:
        return {
            "answer": _retrieval_only_response(question, hits),
            "sources": hits,
            "mode": "retrieval_only",
        }

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if chat_history:
        for msg in chat_history[-6:]:
            messages.append({"role": msg["role"], "content": msg["content"]})

    user_content = f"""Based on the following FDA regulatory document excerpts, answer the question.

DOCUMENT CONTEXT:
{context}

QUESTION: {question}

Provide a thorough, well-structured answer with specific citations to the source documents."""

    messages.append({"role": "user", "content": user_content})

    try:
        response = client.chat.completions.create(
            model=_get_model(),
            messages=messages,
            temperature=0.2,
            max_tokens=2000,
        )
        answer = response.choices[0].message.content or "No response generated."
    except Exception as e:
        answer = (
            f"LLM unavailable ({e}). Showing retrieved excerpts instead:\n\n"
            + _retrieval_only_response(question, hits)
        )

    return {
        "answer": answer,
        "sources": hits,
        "mode": LLM_PROVIDER,
    }


def _retrieval_only_response(question: str, hits: list[dict]) -> str:
    if not hits:
        return (
            "No relevant documents found. Please upload FDA guidance documents "
            "related to your question and try again."
        )

    lines = [f"**Retrieved excerpts for:** {question}\n"]
    for i, hit in enumerate(hits, 1):
        preview = hit["content"][:500] + ("..." if len(hit["content"]) > 500 else "")
        lines.append(
            f"**{i}. {hit['filename']}** (relevance: {hit['relevance_score']})\n{preview}\n"
        )
    lines.append(
        "\n*Enable an LLM provider in Settings for synthesized answers. "
        "Start LM Studio locally or add an OpenAI API key.*"
    )
    return "\n".join(lines)
