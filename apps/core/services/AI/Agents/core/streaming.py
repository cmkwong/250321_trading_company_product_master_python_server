"""Shared background-thread streaming loop for the agent graphs.

Workers and the turn engine consume their LangGraph agent the same way: on a
background thread, with a ``status`` heartbeat while the model prefills or a
tool executes (both otherwise produce no events and read as a hang), yielding
``status`` / ``token`` events and a terminal ``_done`` / ``error``.

The canonical ``HEARTBEAT_SECONDS`` lives here.  ``core.engine`` re-exports it
and passes it to :func:`stream_agent` explicitly, so tests can patch
``engine.HEARTBEAT_SECONDS`` and still drive the manager's heartbeat.
"""

from __future__ import annotations

import contextvars
import json
import queue
import threading
import time
from typing import Any, Callable, Dict, Optional

from . import tracing
from . import settings as _settings
from .llm import chunk_text, usage_summary

# How long stream_agent() waits for the next agent event before emitting a
# "waiting for model..." heartbeat, so a slow prefill / tool call doesn't read
# as a hang.  Tests override this on the manager module.
HEARTBEAT_SECONDS = 5.0


def _compact_json(value: Any, limit: int) -> str:
    """Render ``value`` as one compact single-line string, truncated to ``limit``."""
    if isinstance(value, str):
        text = value
    else:
        try:
            text = json.dumps(value, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            text = str(value)
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _tool_result_line(msg: Any, name: str) -> str:
    """One-line summary of a ``ToolMessage``'s output for the live status stream."""
    content = getattr(msg, "content", "") or ""
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                parts.append(str(block.get("text", "")))
        content = "".join(parts)

    data = None
    if isinstance(content, str):
        try:
            data = json.loads(content)
        except (ValueError, TypeError):
            data = None

    if isinstance(data, dict):
        if data.get("ok") is False or data.get("error"):
            err = _compact_json(data.get("error") or "failed", 160)
            return f"result: {name} -> ERROR: {err}"
        if isinstance(data.get("rows"), (list, tuple)):
            return f"result: {name} -> {len(data['rows'])} row(s)"
        if data.get("summary"):
            return f"result: {name} -> {_compact_json(data['summary'], 160)}"
        return f"result: {name} -> {_compact_json(data, 160)}"
    return f"result: {name} -> {_compact_json(content, 160)}"


def stream_agent(
    agent: Any,
    inp: Dict[str, Any],
    *,
    recursion_limit: int = 25,
    heartbeat_seconds: Optional[float] = None,
    config: Optional[Dict[str, Any]] = None,
    run_name: Optional[str] = None,
    trace_inputs: Optional[Dict[str, Any]] = None,
    tags: Optional[list] = None,
    metadata: Optional[Dict[str, Any]] = None,
    finalize: Optional[Callable[[Dict[str, Any]], Dict[str, Any]]] = None,
):
    """Consume an agent graph on a background thread, yielding event dicts.

    Yields ``{"type": "status"|"token", ...}``, then a terminal
    ``{"type": "_done", "state": {...}, "final": {...}}`` or
    ``{"type": "error", "error": ...}``.

    ``config`` (a LangChain ``RunnableConfig``) is merged into the config passed
    to ``agent.stream``; ``recursion_limit`` fills in when ``config`` omits it.

    When ``run_name`` is given, the whole stream is wrapped in a LangSmith turn
    span (:func:`tracing.turn_span`) opened inside the producer thread, and
    ``finalize`` (run in the same thread, before the span closes) returns the
    plan/text that become the run's outputs.  The caller's ``contextvars``
    context is copied into the thread so the graph nests under the span.
    """
    heartbeat = HEARTBEAT_SECONDS if heartbeat_seconds is None else heartbeat_seconds
    verbose = _settings.show_tool_details()
    announced = set()
    announced_args = set()
    arg_buffers: Dict[Any, str] = {}
    id_to_name: Dict[str, str] = {}
    seen_tool_ids = set()
    baseline = len((inp.get("messages") if isinstance(inp, dict) else None) or [])
    q: "queue.Queue[Any]" = queue.Queue()

    def _produce() -> None:
        try:
            cfg = {"recursion_limit": recursion_limit, **(config or {})}
            state: Dict[str, Any] = {}
            with tracing.turn_span(
                run_name,
                inputs=trace_inputs,
                tags=tags,
                metadata=metadata,
            ) as run:
                for mode, data in agent.stream(
                    inp,
                    config=cfg,
                    stream_mode=["messages", "values"],
                ):
                    if mode == "values":
                        state = data
                    q.put(("item", (mode, data)))
                extra = (finalize(state) if finalize is not None else {}) or {}
                tracing.finish_turn(run, extra.get("plan"), extra.get("text", ""))
            q.put(("done", {"state": state, "final": extra}))
        except Exception as exc:  # noqa: BLE001 - surface as a terminal event
            q.put(("error", exc))

    ctx = contextvars.copy_context()
    threading.Thread(target=ctx.run, args=(_produce,), daemon=True).start()

    idle_since = time.monotonic()
    while True:
        try:
            kind, payload = q.get(timeout=heartbeat)
        except queue.Empty:
            idle = int(time.monotonic() - idle_since)
            yield {"type": "status", "text": f"waiting for model… ({idle}s)"}
            continue

        idle_since = time.monotonic()
        if kind == "done":
            payload = payload or {}
            state = payload.get("state", {})
            calls = state.get("usage_calls", []) if isinstance(state, dict) else []
            yield usage_summary(calls)
            yield {
                "type": "_done",
                "state": state,
                "final": payload.get("final", {}),
            }
            return
        if kind == "error":
            yield {"type": "error", "error": str(payload)}
            return

        mode, data = payload
        if mode == "messages":
            chunk, metadata = data
            if metadata.get("langgraph_node") != "model":
                continue
            for tc in getattr(chunk, "tool_call_chunks", None) or []:
                tc = tc or {}
                if not isinstance(tc, dict):
                    continue
                name = tc.get("name")
                idx = tc.get("index")
                call_id = tc.get("id")
                key = idx if idx is not None else (call_id or name)
                if name:
                    if call_id:
                        id_to_name[call_id] = name
                    if key not in announced:
                        announced.add(key)
                        yield {"type": "status", "text": f"calling tool: {name}"}
                if verbose:
                    args = tc.get("args")
                    if args is not None:
                        fragment = (
                            args
                            if isinstance(args, str)
                            else json.dumps(args, ensure_ascii=False, default=str)
                        )
                        arg_buffers[key] = arg_buffers.get(key, "") + fragment
                    if key not in announced_args and key in arg_buffers:
                        raw = arg_buffers[key].strip()
                        try:
                            parsed = json.loads(raw) if raw else {}
                        except (ValueError, TypeError):
                            parsed = None
                        if parsed is not None:
                            announced_args.add(key)
                            yield {
                                "type": "status",
                                "text": f"  args: {_compact_json(parsed, 300)}",
                            }
            text = chunk_text(chunk)
            if text:
                yield {"type": "token", "text": text}
        elif verbose:  # "values": full state snapshot (already captured in _produce)
            messages = data.get("messages", []) if isinstance(data, dict) else []
            for msg in messages[baseline:]:
                if getattr(msg, "type", None) != "tool":
                    continue
                tid = getattr(msg, "tool_call_id", None) or getattr(msg, "id", None)
                dedup = tid if tid is not None else id(msg)
                if dedup in seen_tool_ids:
                    continue
                seen_tool_ids.add(dedup)
                name = (
                    getattr(msg, "name", None)
                    or (id_to_name.get(tid) if tid is not None else None)
                    or "tool"
                )
                yield {"type": "status", "text": _tool_result_line(msg, name)}
