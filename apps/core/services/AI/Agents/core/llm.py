"""Local Ollama model factory, model constants and text extraction.

This is the single home for the bits every agent and worker shares around the
local LLM:

- the model / context constants and ``build_llm`` (an Ollama ``ChatOllama``);
- plain-text extraction from a message / chunk (``chunk_text`` / ``message_text``).

Workers and managers both import this module; there is no second copy.  The SQL
guardrail lives in :mod:`core.guardrail`, the shared streaming loop in
:mod:`core.streaming`, and the plan/worker data shapes in ``..contracts``.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, Optional
from uuid import uuid4

from langchain_ollama import ChatOllama

from apps.core import config

DEFAULT_MODEL = config.get("OLLAMA_MODEL", "qwen3.5")
VISION_MODEL = config.get("OLLAMA_VISION_MODEL", "gemma3:4b")
NUM_CTX = int(config.get("OLLAMA_NUM_CTX", "32768"))
RESERVED_RESPONSE_TOKENS = int(config.get("AI_RESERVED_RESPONSE_TOKENS", "0"))


def _int_token_count(value: Any) -> Optional[int]:
    try:
        count = int(value)
    except (TypeError, ValueError):
        return None
    return count if count >= 0 else None


def extract_usage(message: Any) -> Optional[Dict[str, int]]:
    """Extract exact token counts from a LangChain/Ollama response message."""
    usage = getattr(message, "usage_metadata", None) or {}
    response = getattr(message, "response_metadata", None) or {}
    additional = getattr(message, "additional_kwargs", None) or {}

    input_tokens = None
    output_tokens = None
    total_tokens = None

    for source, input_key, output_key, total_key in (
        (usage, "input_tokens", "output_tokens", "total_tokens"),
        (response, "prompt_eval_count", "eval_count", None),
        (additional, "prompt_eval_count", "eval_count", None),
    ):
        if not isinstance(source, dict):
            continue
        input_tokens = input_tokens or _int_token_count(source.get(input_key))
        output_tokens = output_tokens or _int_token_count(source.get(output_key))
        if total_key:
            total_tokens = total_tokens or _int_token_count(source.get(total_key))

    if input_tokens is None and output_tokens is None:
        return None
    input_tokens = input_tokens or 0
    output_tokens = output_tokens or 0
    total_tokens = total_tokens or (input_tokens + output_tokens)
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
    }


def build_usage_call(
    message: Any,
    *,
    model: Any,
    agent: str = "",
    node: str = "",
) -> Optional[Dict[str, Any]]:
    usage = extract_usage(message)
    if usage is None:
        return None

    model_name = str(
        getattr(model, "model", None)
        or getattr(model, "model_name", None)
        or agent
        or DEFAULT_MODEL
    )
    configured = _int_token_count(getattr(model, "num_ctx", None)) or NUM_CTX
    return {
        "call_id": uuid4().hex,
        "model": model_name,
        "agent": agent,
        "node": node,
        "input_tokens": usage["input_tokens"],
        "output_tokens": usage["output_tokens"],
        "total_tokens": usage["total_tokens"],
        "max_context_tokens": configured,
    }


def usage_summary(calls: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate model calls; used context is peak prompt input, not a sum."""
    normalized = [call for call in calls if isinstance(call, dict)]
    used_tokens = max(
        (_int_token_count(call.get("input_tokens")) or 0 for call in normalized),
        default=0,
    )
    max_context_tokens = max(
        (_int_token_count(call.get("max_context_tokens")) or 0 for call in normalized),
        default=NUM_CTX,
    )
    output_tokens = sum(
        _int_token_count(call.get("output_tokens")) or 0 for call in normalized
    )
    remaining_tokens = max(max_context_tokens - used_tokens, 0)
    return {
        "type": "context_usage",
        "used_tokens": used_tokens,
        "max_context_tokens": max_context_tokens,
        "remaining_context_tokens": remaining_tokens,
        "usage_percent": (
            round((used_tokens / max_context_tokens) * 100, 1)
            if max_context_tokens
            else 0.0
        ),
        "reserved_response_tokens": max(RESERVED_RESPONSE_TOKENS, 0),
        "output_tokens": output_tokens,
        "model_calls": len(normalized),
        "model": (
            normalized[-1].get("model", DEFAULT_MODEL) if normalized else DEFAULT_MODEL
        ),
        "calls": normalized,
        "exact": bool(normalized),
    }


def build_llm(
    model: Optional[str] = None,
    *,
    temperature: float = 0.0,
    num_ctx: Optional[int] = None,
    vision: bool = False,
) -> ChatOllama:
    """Build a local Ollama chat model (vision model when ``vision=True``)."""
    name = model or (VISION_MODEL if vision else DEFAULT_MODEL)
    return ChatOllama(
        model=name,
        temperature=temperature,
        num_ctx=num_ctx or NUM_CTX,
        reasoning=False,
    )


def chunk_text(message: Any) -> str:
    """Return the plain text of a message / chunk (str or block list)."""
    content = getattr(message, "content", "") or ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                parts.append(str(block.get("text", "")))
        return "".join(parts)
    return str(content)


def message_text(message: Any) -> str:
    """Return the plain text of an LLM response message."""
    return chunk_text(message)
