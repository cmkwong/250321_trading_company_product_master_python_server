"""Deterministic replay of the turn that triggers Ollama's qwen3.5 tool-call XML 500.

Rebuilds the exact conversation (task + list_master_tables + 3x get_master_table_schema
+ build_product_sql + execute_select_query) with real tool outputs, binds every
PLAN_TOOL, and invokes once.  With qwen3.5 on Ollama 0.40.16 this deterministically
raises:

    ollama._types.ResponseError: XML syntax error on line 12:
        element <function> closed by </parameter> (status code: 500)

Run after enabling Ollama TRACE (OLLAMA_DEBUG=2) to capture the raw payload in
%LOCALAPPDATA%\\Ollama\\server.log, then use extract_trace.py to unescape it.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")
import django  # noqa: E402

django.setup()

from langchain_core.messages import (  # noqa: E402
    AIMessage as A,
    HumanMessage as H,
    SystemMessage as S,
    ToolMessage as T,
)

from apps.core.services.AI.Agents.domains.product.manager import (  # noqa: E402
    ProductMasterAgent,
)

TASK = (
    "Task:\nPlease help me review which of product category has no attribute yet.\n\n"
    "Use the tools that fit the request. Answer informational requests from data; draft SQL "
    "only for change requests. When you are done, answer with the single JSON object from the "
    "system prompt (intent, answer, summary, plan, sql, missing_data, risks) and nothing else. "
    "Never announce a tool call you do not make in this same turn. If you cannot continue "
    "without a decision or fact only the user can supply (which category, which option, which "
    "value), call `ask_user(question)` and end the turn; the user's reply arrives next turn."
)

P1 = (
    "I need to find which product categories have no attributes assigned. Let me first "
    "understand the schema of the relevant tables and then query for this information."
)
P2 = (
    "Now I understand the schema. The `master_product_category_attribute_assign` table links "
    "categories to attributes. To find categories with no attributes, I need to:\n"
    "1. Get all categories\n2. Find which ones have no entries in the assignment table\n\n"
    "Let me build a SQL query to find categories without any assigned attributes."
)
P3 = (
    "The query returned 62 categories with no attributes assigned, but only showed the first "
    "20 rows (LIMIT 200 was applied). Let me run the query without a limit to get all 62 categories."
)

BUILD_Q = (
    "Find all product categories that have no attributes assigned yet. Show category id, name, "
    "and description for each category with zero attribute assignments."
)
SELECT_SQL = (
    "SELECT \n    mc.id AS category_id,\n    mc.name AS category_name,\n"
    "    mc.description AS category_description\nFROM master_categories mc\n"
    "LEFT JOIN master_product_category_attribute_assign mpcaa ON mc.id = mpcaa.category_id\n"
    "WHERE mpcaa.id IS NULL\nORDER BY mc.id"
)


def _tc(i, n, a):
    return {"name": n, "args": a, "id": i, "type": "tool_call"}


def main() -> int:
    agent = ProductMasterAgent()
    tl = {t.name: t for t in agent.PLAN_TOOLS}

    msgs = [
        H(content=TASK),
        A(content="", tool_calls=[_tc("2df85166-47d8-4395-a103-ebc7afb9c25f", "list_master_tables", {})]),
        T(content=tl["list_master_tables"].invoke({}), name="list_master_tables",
          tool_call_id="2df85166-47d8-4395-a103-ebc7afb9c25f"),
        A(content=P1, tool_calls=[
            _tc("bee37958-e7a8-45f3-98bf-a2582572ee2e", "get_master_table_schema", {"table_name": "master_categories"}),
            _tc("4f1cd905-60b1-4a97-b588-7d70158af30c", "get_master_table_schema", {"table_name": "master_product_attributes"}),
            _tc("6509aa8b-9cac-4812-84df-c353d6a681ce", "get_master_table_schema", {"table_name": "master_product_category_attribute_assign"}),
        ]),
        T(content=tl["get_master_table_schema"].invoke({"table_name": "master_categories"}), name="get_master_table_schema",
          tool_call_id="bee37958-e7a8-45f3-98bf-a2582572ee2e"),
        T(content=tl["get_master_table_schema"].invoke({"table_name": "master_product_attributes"}), name="get_master_table_schema",
          tool_call_id="4f1cd905-60b1-4a97-b588-7d70158af30c"),
        T(content=tl["get_master_table_schema"].invoke({"table_name": "master_product_category_attribute_assign"}), name="get_master_table_schema",
          tool_call_id="6509aa8b-9cac-4812-84df-c353d6a681ce"),
        A(content=P2, tool_calls=[_tc("06e57746-0a4f-433b-a8ae-552857e17f02", "build_product_sql", {"question": BUILD_Q})]),
        T(content=tl["build_product_sql"].invoke({"question": BUILD_Q}), name="build_product_sql",
          tool_call_id="06e57746-0a4f-433b-a8ae-552857e17f02"),
        A(content=P3, tool_calls=[_tc("a59e898d-3206-45fd-b14a-72a98319ea7b", "execute_select_query", {"query": SELECT_SQL, "limit": 100})]),
        T(content=tl["execute_select_query"].invoke({"query": SELECT_SQL, "limit": 100}), name="execute_select_query",
          tool_call_id="a59e898d-3206-45fd-b14a-72a98319ea7b"),
    ]

    full = [S(content=agent.PLAN_PROMPT)] + msgs
    print("CHARS", sum(len(m.content) for m in full), flush=True)

    bound = agent.llm.bind_tools(agent.PLAN_TOOLS)
    try:
        r = bound.invoke(full)
        print("OK calls=", [(t["name"], list(t["args"].keys())) for t in getattr(r, "tool_calls", [])], flush=True)
        print("content=", repr(r.content)[:400], flush=True)
        return 0
    except Exception as e:
        print("ERR", type(e).__name__, "status=", getattr(e, "status_code", None), flush=True)
        print(str(e), flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
