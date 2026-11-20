"""Product-domain manager (``ProductMasterAgent``) and its tool lists.

The conversation memory lives in :mod:`...core.store_conversation`, the turn engine / plan
schema / guardrail in :mod:`...core.engine`, and the command parsing / general
supervisor in :mod:`...core.router`.  This module only supplies the product-domain
prompts, tools and the ``ProductMasterAgent`` subclass.
"""

from __future__ import annotations

from apps.core.services.AI.Agents.core.engine import DomainManagerAgent

from apps.core.services.AI.Agents.domains.product.prompts import (
    SYSTEM_PROMPT,
    SUBAGENT_ROUTING_PROMPT,
    ACT_SYSTEM_PROMPT,
)
from apps.core.services.AI.Agents.domains.product.tools import (
    PLAN_TOOLS as PRODUCT_PLAN_TOOLS,
    ACT_TOOLS as PRODUCT_ACT_TOOLS,
    SUBAGENT_TOOLS as PRODUCT_SUBAGENT_TOOLS,
)
from apps.core.services.AI.Agents.core.store_shared_memory import (
    MEMORY_PROMPT,
    recall_shared_memory,
)

MANAGER_MEMORY_PROMPT = MEMORY_PROMPT + """
## Delegation
- Before delegating, check the shared memory list. Do not repeat work whose result
  is already stored; reuse it.
- Write each sub-agent `task` so it can be understood alone: state the goal and the
  exact names, ids or values it needs, or name the memory key that holds them.
  Resolve words like "these", "them" or "that table" from memory before delegating.
- Never pass raw SQL as a task unless the user asked you to run that SQL.
- Pick the sub-agent by the kind of work (see the routing rules above), not by
  which sub-agent ran last.
- If the user uses an informal or wrong table or column name, map it to the closest
  real name from the schema. If more than one fits, ask instead of guessing.
"""

# Re-exported at module level so tests and downstream code can read them.
PLAN_TOOLS = PRODUCT_PLAN_TOOLS
ACT_TOOLS = PRODUCT_ACT_TOOLS
SUBAGENT_TOOLS = PRODUCT_SUBAGENT_TOOLS


class ProductMasterAgent(DomainManagerAgent):
    """Product-domain manager: product-master tools and prompts."""

    DOMAIN = "product"

    PLAN_TOOLS = (*PRODUCT_PLAN_TOOLS, recall_shared_memory)
    ACT_TOOLS = PRODUCT_ACT_TOOLS
    PLAN_PROMPT = SYSTEM_PROMPT + SUBAGENT_ROUTING_PROMPT + MANAGER_MEMORY_PROMPT
    ACT_PROMPT = ACT_SYSTEM_PROMPT
