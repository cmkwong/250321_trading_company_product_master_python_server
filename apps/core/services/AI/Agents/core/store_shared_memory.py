"""Per-conversation fact store shared by the manager agent and all sub-agents.

The manager saves what each sub-agent found (rows, plans, SQL) after every turn.
Any agent can then read it back:
- ``digest()`` is a short key list that is put at the top of a task (cheap);
- ``recall_shared_memory`` is a tool that returns the full data on demand.

This module imports nothing from the project, so it can never create an import cycle.
"""

from __future__ import annotations

import json
import time
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from langchain_core.tools import tool


@dataclass
class Fact:
    key: str
    summary: str  # one line, shown in the digest
    value: Any  # full data, returned by recall
    source: str = ""  # which agent produced it
    created_at: float = field(default_factory=lambda: time.time())


@dataclass
class SharedMemory:
    facts: Dict[str, Fact] = field(default_factory=dict)
    turn: int = 0

    # ---- basic operations ----
    def put(self, key: str, summary: str, value: Any, source: str = "") -> None:
        self.facts[key] = Fact(key, summary, value, source)

    def clear(self) -> None:
        self.facts.clear()
        self.turn = 0

    def drop_prefix(self, prefix: str) -> int:
        """Delete stale facts, e.g. drop_prefix("rows_") after data was written."""
        keys = [k for k in self.facts if k.startswith(prefix)]
        for k in keys:
            del self.facts[k]
        return len(keys)

    def search(self, query: str) -> List[Fact]:
        words = [w for w in query.lower().split() if w]
        return [
            f
            for f in self.facts.values()
            if all(w in f"{f.key} {f.summary}".lower() for w in words)
        ]

    # ---- what the agents see ----
    def digest(self, max_items: int = 12) -> str:
        """Short list of stored keys (about 100 tokens) for the top of a task."""
        if not self.facts:
            return ""
        lines = [
            f"- {f.key} [{f.source}]: {f.summary}"
            for f in list(self.facts.values())[-max_items:]
        ]
        return (
            "Shared memory (earlier results; call recall_shared_memory to read):\n"
            + "\n".join(lines)
        )

    # ---- filled by the manager once per turn ----
    def ingest_plan(self, plan: Dict[str, Any]) -> None:
        """Save what this turn's sub-agents found. Failed sub-agents are skipped."""
        t = self.turn
        for wr in plan.get("agent_results") or []:
            if not wr.get("ok") or wr.get("error"):
                continue  # never store failures as knowledge
            agent = wr.get("agent", "unknown")
            tables = ",".join(wr.get("tables_used") or [])
            for i, q in enumerate(wr.get("queries") or []):
                rows = q.get("rows") or []
                if not rows:
                    continue
                query_text = " ".join(str(q.get("query", "")).split())[:120]
                self.put(
                    f"rows_t{t}_{agent}_{i}",
                    f"{len(rows)} rows, columns {','.join(rows[0])}; "
                    f"tables {tables}; query: {query_text}",
                    rows,
                    agent,
                )
            if wr.get("sql") or wr.get("plan"):
                self.put(
                    f"plan_t{t}_{agent}",
                    f"{str(wr.get('summary', ''))[:200]} "
                    f"({len(wr.get('sql') or [])} sql statements)",
                    {"plan": wr.get("plan"), "sql": wr.get("sql")},
                    agent,
                )


# ---------------------------------------------------------------------------
# Access from tools. Tools only receive their own arguments, so the active
# store is passed through a ContextVar. The module-level fallback covers a
# worker thread that did not inherit the context (see "Check" at the end).
# ---------------------------------------------------------------------------
_current: ContextVar[Optional[SharedMemory]] = ContextVar("shared_memory", default=None)
_fallback: Optional[SharedMemory] = None


def bind_memory(mem: SharedMemory) -> None:
    """Make ``mem`` the active store. Call at the start of every manager turn."""
    global _fallback
    _current.set(mem)
    _fallback = mem


def current_memory() -> SharedMemory:
    """
    Return the currently active shared memory instance.
    If no memory is bound to the current context, fall back to the module-level memory.
    If neither is available, create a new SharedMemory instance.
    """
    return _current.get() or _fallback or SharedMemory()


def with_memory(task: str) -> str:
    """Put the digest above a task. Use it in every sub-agent's human message."""
    digest = current_memory().digest()
    return f"{digest}\n\n{task}" if digest else task


@tool
def recall_shared_memory(query: str = "", key: str = "", limit: int = 20) -> str:
    """Read results other agents already found in this conversation (table lists, earlier plans and SQLs).
    Call this BEFORE running a new SELECT. Pass `key` for an exact fact, or `query` words to search.
    `limit` caps how many rows of a fact are returned (default 20) so the reply stays small.
    """
    mem = current_memory()
    if key:
        hits = [mem.facts[key]] if key in mem.facts else []
    else:
        hits = mem.search(query) if query.strip() else list(mem.facts.values())
    if not hits:
        return json.dumps({"ok": True, "found": 0, "keys": list(mem.facts)})
    facts = []
    for f in hits[-3:]:  # newest three
        value = f.value
        total = len(value) if isinstance(value, list) else None
        truncated = total is not None and total > limit
        if truncated:
            value = value[:limit]
        item = {
            "key": f.key,
            "source": f.source,
            "summary": f.summary,
            "value": value,
        }
        if truncated:
            item["note"] = (
                f"showing {limit} of {total} rows; raise `limit` or refine the "
                f"query to read the rest"
            )
        facts.append(item)
    return json.dumps(
        {"ok": True, "found": len(hits), "facts": facts},
        ensure_ascii=False,
        default=str,
    )


MEMORY_PROMPT = """
## Shared memory
Earlier agents in this conversation saved their results (rows, plans, SQL).
The task may begin with a "Shared memory" list of keys.
- Before running a query or reading a schema, call recall_shared_memory.
- Reuse the facts. Query again only if the fact is missing or data changed since.
- References like "these", "them" or "the above" mean the facts in that list.
"""
