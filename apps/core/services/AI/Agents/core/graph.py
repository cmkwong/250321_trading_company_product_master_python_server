"""Explicit LangGraph tool-calling loop shared by the agents.

This is the graph ``langchain.agents.create_agent`` builds internally, spelled
out so it can be extended and tested directly::

    START -> model -> (tool_calls?) -> tools -> model -> ... -> END

The model node is named ``"model"`` because :mod:`core.streaming` filters token
chunks on ``langgraph_node == "model"``; the tools node is the classic
``ToolNode`` and the loop back is the local ``should_continue`` (which also
nudges a model that announces a tool call in prose without making it).

Notes:

- The system prompt is prepended to the message list on every model call and is
  never written into ``state["messages"]``, matching ``create_agent``.
- ``ToolNode`` uses its default error handler, which is also what
  ``create_agent`` constructs; the workers already return JSON error envelopes,
  so a failing tool is surfaced as a tool message the model can read.
- Unlike ``create_agent``'s per-call ``Send`` edge, ``should_continue``
  re-routes to ``tools`` whenever the last ``AIMessage`` carries any
  ``tool_calls``, and to ``nudge`` when the message names a tool it did not call
  (re-routing to ``model`` once with a corrective message).
"""

from __future__ import annotations

import json
from typing import Annotated, Any, Dict, List, Optional, Sequence, Type
from operator import add

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel

from .llm import build_usage_call

# Node names are public so streaming and tests reference the same strings.
MODEL_NODE = "model"
TOOLS_NODE = "tools"
FORMAT_NODE = "format"
NUDGE_NODE = "nudge"
CLARIFY_NODE = "clarify"

_FORMAT_INSTRUCTION = (
    "Convert your findings above into the required structured result. "
    "Use ONLY facts from the conversation and tool results. "
    "Answer the user question."
)

# Marker prepended to the corrective message the ``nudge`` node injects when a
# model writes about a tool call ("Let me use X") without actually emitting one.
_NUDGE_PREFIX = "Reminder: you announced a tool call"

# Phrases that, together with a tool name in the prose, signal the model meant
# to call a tool but stopped at prose instead. Kept narrow so a factual mention
# of a tool name in a JSON answer does not trigger a spurious extra round-trip.
_INTENT_CUES = (
    "let me",
    "i'll",
    "i will",
    "use the",
    "call the",
    "invoke",
    "going to call",
    "going to use",
    "need to use",
)

# Hard stop for runaway model->tools loops so we fail gracefully before
# LangGraph raises a recursion-limit error.
_MAX_TOOL_ROUNDS = 8
# If the model keeps asking for the exact same tool call with the same args,
# stop looping and let format/end produce the best possible result.
_MAX_REPEAT_CALL_STREAK = 3


# Custom state class to hold structured response when using a response model.
class _State(MessagesState):
    structured_response: Any
    clarification: str
    usage_calls: Annotated[List[Dict[str, Any]], add]


def call_model(
    state: MessagesState,
    model: Any,
    bound: Any,
    system_prompt: str,
    agent_name: str,
):
    messages = state["messages"]
    if system_prompt:
        messages = [SystemMessage(content=system_prompt), *messages]
    response = bound.invoke(messages)
    call = build_usage_call(response, model=model, agent=agent_name, node=MODEL_NODE)
    return {
        "messages": [response],
        **({"usage_calls": [call]} if call else {}),
    }


def format_result(
    state: _State,
    model: Any,
    response_model: Optional[Type[BaseModel]],
    system_prompt: str,
    agent_name: str,
):
    msgs = [*state["messages"], HumanMessage(content=_FORMAT_INSTRUCTION)]
    if system_prompt:
        msgs = [SystemMessage(content=system_prompt), *msgs]
    try:
        raw = model.with_structured_output(
            response_model, method="json_schema", include_raw=True
        ).invoke(msgs)
        out = raw.get("parsed") if isinstance(raw, dict) else raw
        raw_message = raw.get("raw") if isinstance(raw, dict) else None
        call = build_usage_call(
            raw_message, model=model, agent=agent_name, node=FORMAT_NODE
        )
    except TypeError:
        try:
            out = model.with_structured_output(
                response_model, method="json_schema"
            ).invoke(msgs)
            call = None
        except Exception:  # noqa: BLE001
            return {"structured_response": None}
    except Exception:  # noqa: BLE001
        return {"structured_response": None}
    return {
        "structured_response": out,
        **({"usage_calls": [call]} if call else {}),
    }


# Helper functions for tool usage analysis and corrective nudges.
def announced_tool(message: Any, tools: Sequence[Any]) -> Optional[str]:
    """Return a tool name the model wrote about but did not call, else None."""
    text = str(getattr(message, "content", "") or "").lower()
    if not text:
        return None
    for tool_ in tools:
        name = getattr(tool_, "name", None)
        if not name:
            continue
        if name.lower() in text and any(cue in text for cue in _INTENT_CUES):
            return name
    return None


def tool_round_count(messages: Sequence[Any]) -> int:
    return sum(
        1
        for msg in messages
        if getattr(msg, "type", None) == "ai" and getattr(msg, "tool_calls", None)
    )


def tool_call_signature(message: Any) -> str:
    parts: List[str] = []
    for tc in getattr(message, "tool_calls", None) or []:
        name = str((tc or {}).get("name") or "")
        args = (tc or {}).get("args") or {}
        try:
            args_json = json.dumps(args, sort_keys=True, ensure_ascii=False)
        except TypeError:
            args_json = repr(args)
        parts.append(f"{name}:{args_json}")
    return "|".join(parts)


def repeated_call_streak(messages: Sequence[Any]) -> int:
    streak = 0
    current = ""
    for msg in reversed(messages):
        if getattr(msg, "type", None) == "human":
            break
        if getattr(msg, "type", None) != "ai":
            continue
        if not getattr(msg, "tool_calls", None):
            break
        sig = tool_call_signature(msg)
        if not sig:
            break
        if not current:
            current = sig
            streak = 1
            continue
        if sig == current:
            streak += 1
            continue
        break
    return streak


# Corrective nudge for announced but uncalled tools.
# This function generates a message prompting the model to call a tool it
# mentioned but did not actually invoke, ensuring that the model follows
# through on its announced intentions.
def nudge(state: MessagesState, tools: Sequence[Any]):
    """Append a corrective message asking the model to make the announced call."""
    name = announced_tool(state["messages"][-1], tools)
    return {
        "messages": [
            HumanMessage(
                content=(
                    f"{_NUDGE_PREFIX}. You wrote that you would use the "
                    f"`{name}` tool but did not call relatively. Call the correct tool, then "
                    f"answer with the single JSON object."
                )
            )
        ]
    }


def clarify(state: _State, interrupt_names: set):
    """End the turn on an interrupt tool (e.g. ``ask_user``) before ``format``.

    Appends a matching ``ToolMessage`` for every pending ``tool_call`` id so
    the replayed conversation stays valid (plain-text content keeps
    ``_collect_agent_results`` from treating them as sub-agent envelopes),
    and stores the question for the caller to surface.
    """
    last = state["messages"][-1]
    question = ""
    tool_messages = []
    for tc in getattr(last, "tool_calls", None) or []:
        call_id = tc.get("id")
        name = tc.get("name")
        if name in interrupt_names:
            question = str((tc.get("args") or {}).get("question") or "").strip()
            tool_messages.append(
                ToolMessage(
                    content="awaiting user input", tool_call_id=call_id, name=name
                )
            )
        else:
            tool_messages.append(
                ToolMessage(
                    content="skipped: awaiting user input",
                    tool_call_id=call_id,
                    name=name,
                )
            )
    return {"messages": tool_messages, "clarification": question}


def should_continue(
    state: MessagesState,
    tools: Sequence[Any],
    interrupt_enabled: bool,
    interrupt_names: set,
):
    """Route after the model node: tools / clarify / nudge / end.

    Replaces the stock ``tools_condition`` so that a model which ends its
    turn with prose announcing a tool call ("Let me use X") is nudged once
    to actually make the call, instead of the graph silently ending with no
    tool call and no JSON (the qwen failure mode this loop is built to
    survive).  A call to an interrupt tool (``ask_user``) stops the turn
    before the ``format`` node so the question reaches the user directly.
    """
    last = state["messages"][-1]
    if getattr(last, "tool_calls", None):
        if interrupt_enabled and any(
            (tc.get("name") in interrupt_names)
            for tc in getattr(last, "tool_calls", None) or []
        ):
            return "clarify"
        rounds = tool_round_count(state["messages"])
        if rounds > _MAX_TOOL_ROUNDS:
            return END
        if repeated_call_streak(state["messages"]) > _MAX_REPEAT_CALL_STREAK:
            return END
        return "tools"
    msgs = state["messages"]
    # Already nudged once; let the format node / END take the result.
    if (
        len(msgs) >= 2
        and getattr(msgs[-2], "type", None) == "human"
        and str(getattr(msgs[-2], "content", "") or "").startswith(_NUDGE_PREFIX)
    ):
        return END
    if announced_tool(last, tools):
        return "nudge"
    return END


def build_tool_graph(
    model: Any,
    tools: Sequence[Any],
    system_prompt: str = "",
    response_model: Optional[Type[BaseModel]] = None,
    interrupt_tools: Sequence[str] = (),
):
    """Compile a ReAct-style tool-calling graph with token-usage capture."""
    tools = list(tools)
    bound = model.bind_tools(tools) if tools else model
    # Only interrupt on names that are actually bound to this graph, so a domain
    # that does not expose ``ask_user`` (e.g. sales) never gets a dormant clarify
    # node.
    bound_names = {getattr(t, "name", None) for t in tools}
    interrupt_names = {str(n) for n in (interrupt_tools or ())} & bound_names
    interrupt_enabled = bool(response_model) and bool(interrupt_names)
    agent_name = str(getattr(model, "model", None) or "agent")

    graph = StateGraph(_State)
    graph.add_node(
        MODEL_NODE,
        lambda state: call_model(state, model, bound, system_prompt, agent_name),
    )
    graph.add_edge(START, MODEL_NODE)
    end_target = END

    if response_model:
        graph.add_node(
            FORMAT_NODE,
            lambda state: format_result(
                state, model, response_model, system_prompt, agent_name
            ),
        )
        graph.add_edge(FORMAT_NODE, END)
        end_target = FORMAT_NODE

    if not tools:
        graph.add_edge(MODEL_NODE, end_target)
        return graph.compile()

    graph.add_node(NUDGE_NODE, lambda state: nudge(state, tools))
    graph.add_node(TOOLS_NODE, ToolNode(tools))
    path_map = {"tools": TOOLS_NODE, "nudge": NUDGE_NODE, END: end_target}
    if interrupt_enabled:
        graph.add_node(CLARIFY_NODE, lambda state: clarify(state, interrupt_names))
        graph.add_edge(CLARIFY_NODE, END)
        path_map["clarify"] = CLARIFY_NODE
    graph.add_conditional_edges(
        MODEL_NODE,
        lambda state: should_continue(state, tools, interrupt_enabled, interrupt_names),
        path_map,
    )
    graph.add_edge(TOOLS_NODE, MODEL_NODE)
    graph.add_edge(NUDGE_NODE, MODEL_NODE)
    return graph.compile()
