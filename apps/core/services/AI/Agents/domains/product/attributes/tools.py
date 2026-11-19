"""Tools for the product-attribute sub-agent.

This module owns the attribute/category-specific readers and SQL builders
(``fetch_category_tree``, ``fetch_attribute_catalog``,
``fetch_attribute_assignments``, ``build_*_attribute*``) plus the
``suggest_category_attributes`` helper.  The generic read / web tools stay in
:mod:`core.plan_tools` and are re-imported here only to assemble
``ATTRIBUTE_TOOLS``.  Nothing here writes data: every builder returns SQL text.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from pydantic import BaseModel, Field, field_validator, model_validator

from apps.core.services.AI.Agents.core import master_api
from apps.core.services.AI.Agents.core import sql as sqlguard
from apps.core.services.AI.Agents.core.contracts import (
    MasterApiError,
    _tool_error,
    extract_json_block,
)
from apps.core.services.AI.Agents.core.llm import (
    DEFAULT_MODEL,
    build_llm,
    message_text,
)
from apps.core.services.AI.Agents.core.master_api import _rows
from apps.core.services.AI.Agents.core.plan_tools import (
    execute_select_query,
    get_master_table_schema,
    list_master_tables,
    read_master_schema_file,
    read_table_definition,
)
from concurrent.futures import ThreadPoolExecutor

MAX_CATEGORIES_PER_CALL = 20  # tool limit (what the agent may send)
LLM_CHUNK_SIZE = 10  # categories per LLM call inside the tool
MAX_PARALLEL_CHUNKS = 4


class _Reuse(BaseModel):
    name: str
    reason: str = ""


class _New(BaseModel):
    name: str = Field(description="snake_case, e.g. suitable_pet")
    label: str = Field(description="short Title Case label, max 3 words")
    description: str = ""
    multiple_selection: bool = False
    values: List[str] = Field(default_factory=list, description="2-12 dropdown values")
    reason: str = ""

    @field_validator("name")
    @classmethod
    def _snake(cls, v: str) -> str:
        return re.sub(r"[^a-z0-9]+", "_", str(v).strip().lower()).strip("_")


class _CategoryProposal(BaseModel):
    category: str = Field(description="Category name, copied EXACTLY from the input")
    reuse: List[_Reuse] = Field(
        default_factory=list, description="Existing attributes to assign"
    )
    create: List[_New] = Field(
        default_factory=list, description="New attributes to create"
    )
    missing_data: List[str] = Field(default_factory=list, description="Open questions")


class _BatchProposal(BaseModel):
    results: List[_CategoryProposal] = Field(
        description="Exactly one entry per input category"
    )


class AttributeStep(BaseModel):
    """One action for a category: reuse an existing attribute or create a new one."""

    kind: Literal["assign", "create"]
    attribute: str = Field(description="snake_case attribute name")
    reason: str = ""
    # create-only fields
    label: str = ""
    description: str = ""
    multiple_selection: bool = False
    values: List[str] = Field(default_factory=list, max_length=12)

    @model_validator(mode="after")
    def _check_kind(self) -> "AttributeStep":
        if not self.attribute:
            raise ValueError("attribute must not be empty")
        if self.kind == "create" and not self.label:
            raise ValueError("a create step needs a label")
        if self.kind == "assign" and (self.values or self.description or self.label):
            raise ValueError("an assign step must not carry create-only fields")
        return self


class CategoryRef(BaseModel):
    id: Any = None
    name: Optional[str] = None


class CategorySuggestion(BaseModel):
    category: CategoryRef
    steps: List[AttributeStep] = Field(default_factory=list)
    missing_data: List[str] = Field(default_factory=list)
    risks: List[str] = Field(default_factory=list)


class SuggestResult(BaseModel):
    ok: bool = True
    results: List[CategorySuggestion] = Field(default_factory=list)
    not_found: List[str] = Field(default_factory=list)


_PROPOSE_PROMPT = """You are a product-data architect for a trading company.
You receive SEVERAL categories. For EACH one, decide which attributes buyers
need to filter and compare its products.

Rules:
1. Return exactly one result per input category, with `category` copied exactly.
2. PREFER reusing an existing attribute. Create a new one only if no existing
   attribute covers the meaning (check names AND labels, including synonyms).
3. Choose attributes that distinguish products inside THAT category
   (material, size, capacity, power type...). Skip generic ones it does not need.
4. name: snake_case ASCII. label: short Title Case, max 3 words.
5. Dropdown values: 2-12 concise, mutually exclusive, real-world values.
   If values are open-ended, leave values empty.
6. multiple_selection = true only when a product can have several values at once.
7. Do not repeat attributes already assigned to that category.
8. At most MAX_NEW new attributes PER category. Put doubts in missing_data.
9. Use each category's description to understand what it covers. If it is
   empty or unclear, add a question to missing_data instead of guessing.
10. If several categories need the same new attribute, use the SAME name,
    label and values for all of them.
Return ONLY a JSON object: {"results": [{category, reuse, create, missing_data}, ...]}."""


def _propose_chunk(
    chunk: List[Dict[str, Any]], catalog: list, max_new: int
) -> Dict[str, _CategoryProposal]:
    """
    ONE LLM call for a chunk of categories. Returns {lowercase name: proposal}.
    """
    llm = build_llm(DEFAULT_MODEL, temperature=0)
    messages = [
        SystemMessage(content=_PROPOSE_PROMPT.replace("MAX_NEW", str(max_new))),
        HumanMessage(
            content=json.dumps(
                {
                    "categories": [
                        {
                            "name": item["cat"].get("name"),
                            "description": item["description"],
                            "already_assigned": item["assigned"],
                        }
                        for item in chunk
                    ],
                    "existing_attributes": [
                        {"name": a.get("name"), "label": a.get("label")}
                        for a in catalog
                    ],
                },
                ensure_ascii=False,
            )
        ),
    ]
    batch: Optional[_BatchProposal] = None
    try:
        out = llm.with_structured_output(_BatchProposal, method="json_schema").invoke(
            messages
        )
        if isinstance(out, _BatchProposal):
            batch = out
        elif isinstance(out, dict):
            batch = _BatchProposal.model_validate(out)
    except Exception:  # noqa: BLE001 - model/package without structured output
        pass
    if batch is None:
        raw = message_text(llm.invoke(messages))
        batch = _BatchProposal.model_validate(extract_json_block(raw) or {})
    return {p.category.strip().lower(): p for p in batch.results}


# Propose attributes for a batch of categories, handling chunking and parallel execution.
def _propose_batch(
    items: List[Dict[str, Any]], catalog: list, max_new: int
) -> Dict[str, _CategoryProposal]:
    chunks = [
        items[i : i + LLM_CHUNK_SIZE] for i in range(0, len(items), LLM_CHUNK_SIZE)
    ]
    merged: Dict[str, _CategoryProposal] = {}
    if len(chunks) == 1:
        return _propose_chunk(chunks[0], catalog, max_new)
    with ThreadPoolExecutor(max_workers=min(len(chunks), MAX_PARALLEL_CHUNKS)) as pool:
        for part in pool.map(lambda c: _propose_chunk(c, catalog, max_new), chunks):
            merged.update(part)
    return merged


# Input schema for the suggest_category_attributes tool.
class SuggestAttributesInput(BaseModel):
    categories: List[str] = Field(
        description=(
            f"Exact category NAMES from fetch_category_tree, e.g. ['Wok', 'Frying Pan']. "
            f"Maximum {MAX_CATEGORIES_PER_CALL} per call; for more, call the tool again "
            "with the next batch. Do not translate, pluralise or guess."
        )
    )
    category_descriptions: List[str] = Field(
        default_factory=list,
        description=(
            "OPTIONAL. Same order and length as `categories`: 1-2 sentences per category "
            "saying what products belong in it and how buyers use them. Use '' for unknown "
            "ones. Use the user's wording; do not invent facts."
        ),
    )
    max_new: int = Field(
        default=5,
        ge=1,
        le=8,
        description="Maximum number of NEW attributes per category (1-8). Default 5.",
    )


# Build the steps and risks for a given category proposal
# considering existing attributes and newly created ones.
def _build_steps(
    proposal: _CategoryProposal,
    by_name: Dict[str, Any],
    assigned: List[str],
    max_new: int,
    created: set,
) -> tuple[List[AttributeStep], List[str]]:
    steps: List[AttributeStep] = []
    risks: List[str] = []

    for r in proposal.reuse:
        if r.name not in by_name:
            risks.append(
                f"model proposed unknown existing attribute {r.name!r}; ignored"
            )
        elif r.name not in assigned:
            steps.append(
                AttributeStep(kind="assign", attribute=r.name, reason=r.reason)
            )

    for n in proposal.create[:max_new]:
        if not n.name:
            continue
        if n.name in by_name or n.name in created:
            if n.name not in assigned:
                reason = (
                    "already exists; reused"
                    if n.name in by_name
                    else "created by an earlier step in this batch"
                )
                steps.append(
                    AttributeStep(kind="assign", attribute=n.name, reason=reason)
                )
            continue

        values = list(dict.fromkeys(v.strip() for v in n.values if v and v.strip()))[
            :12
        ]
        try:
            step = AttributeStep(
                kind="create",
                attribute=n.name,
                label=n.label or n.name,
                description=n.description,
                multiple_selection=n.multiple_selection,
                values=values,
                reason=n.reason,
            )
        except ValueError as exc:  # keep the batch alive, report instead
            risks.append(f"invalid create step {n.name!r} skipped: {exc}")
            continue
        created.add(n.name)  # only after the step was accepted
        steps.append(step)
    return steps, risks


# Tool for suggesting category attributes based on existing catalog and assigned attributes.
@tool(args_schema=SuggestAttributesInput)
def suggest_category_attributes(
    categories: List[str],
    category_descriptions: Optional[List[str]] = None,
    max_new: int = 5,
) -> str:
    """Decide which attributes (label + dropdown values) EACH of several product categories should have.

    Pass a batch of up to 20 categories in ONE call (do not call once per category).
    Returns a JSON envelope with `results`: one entry per category, each with `steps`
    (kind "assign" an existing attribute, or "create" a new one with label and values).
    A new attribute shared by several categories is "create" only once; later
    categories get "assign". It builds NO SQL and writes nothing: call the build_*
    tools for each step. Do NOT use when the user already gave exact attribute names
    and values.
    """
    try:
        names = [str(c).strip() for c in (categories or []) if str(c).strip()]
        if not names:
            return json.dumps(
                {
                    "ok": False,
                    "error": "no categories given",
                    "hint": "Pass category names from fetch_category_tree.",
                },
                ensure_ascii=False,
            )
        if len(names) > MAX_CATEGORIES_PER_CALL:
            return json.dumps(
                {
                    "ok": False,
                    "error": f"{len(names)} categories given; the limit is {MAX_CATEGORIES_PER_CALL}",
                    "hint": f"Call again in batches of at most {MAX_CATEGORIES_PER_CALL}.",
                },
                ensure_ascii=False,
            )
        max_new = max(1, min(int(max_new or 5), 8))
        descs = list(category_descriptions or [])

        # --- read each table ONCE ---
        cats = _rows("master_categories")
        catalog = _rows("master_product_attributes")
        assign = _rows("master_product_category_attribute_assign")

        by_name = {str(a.get("name")): a for a in catalog}
        attr_name_by_id = {str(a.get("id")): str(a.get("name")) for a in catalog}
        assigned_by_cat: Dict[str, set] = {}
        for r in assign:
            assigned_by_cat.setdefault(str(r.get("category_id")), set()).add(
                str(r.get("attribute_id"))
            )
        cat_index: Dict[str, Dict[str, Any]] = {}
        for c in cats:
            cat_index[str(c.get("name", "")).lower()] = c
            cat_index[str(c.get("id", "")).lower()] = c

        # --- resolve the requested categories ---
        items: List[Dict[str, Any]] = []
        not_found: List[str] = []
        seen: set = set()
        for i, name in enumerate(names):
            cat = cat_index.get(name.lower())
            if cat is None:
                not_found.append(name)
                continue
            cid = str(cat.get("id"))
            if cid in seen:
                continue
            seen.add(cid)
            description = (descs[i] if i < len(descs) else "").strip() or str(
                cat.get("description") or ""
            ).strip()
            assigned = sorted(
                attr_name_by_id[a]
                for a in assigned_by_cat.get(cid, ())
                if a in attr_name_by_id
            )
            items.append({"cat": cat, "description": description, "assigned": assigned})

        if not items:
            return json.dumps(
                {
                    "ok": False,
                    "error": f"categories not found: {not_found!r}",
                    "hint": "Use fetch_category_tree to find the exact names.",
                },
                ensure_ascii=False,
            )

        # --- LLM proposals (chunked, parallel) ---
        proposals = _propose_batch(items, catalog, max_new)

        # --- merge ---
        results: List[CategorySuggestion] = []
        created: set = set()
        for item in items:
            cat = item["cat"]
            ref = CategoryRef(id=cat.get("id"), name=cat.get("name"))
            proposal = proposals.get(str(cat.get("name", "")).strip().lower())
            if proposal is None:
                results.append(
                    CategorySuggestion(
                        category=ref,
                        missing_data=["model returned no proposal for this category"],
                    )
                )
                continue
            steps, risks = _build_steps(
                proposal, by_name, item["assigned"], max_new, created
            )
            results.append(
                CategorySuggestion(
                    category=ref,
                    steps=steps,
                    missing_data=proposal.missing_data,
                    risks=risks,
                )
            )

        return SuggestResult(results=results, not_found=not_found).model_dump_json()
    except MasterApiError as exc:
        return _tool_error(exc)
    except Exception as exc:  # noqa: BLE001 - always return an envelope
        return json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False)


@tool
def fetch_category_tree() -> str:
    """Fetch every master_categories row and render it as an indented tree with ids."""
    try:
        rows = master_api._rows("master_categories")
    except MasterApiError as exc:
        return _tool_error(exc)

    by_id: Dict[str, Dict[str, Any]] = {str(r.get("id")): r for r in rows}
    depth_cache: Dict[str, int] = {}

    def depth(node: Dict[str, Any]) -> int:
        nid = str(node.get("id"))
        if nid in depth_cache:
            return depth_cache[nid]
        d = 0
        seen = {nid}
        cur = node
        while cur.get("parent_id"):
            pid = str(cur.get("parent_id"))
            if pid not in by_id or pid in seen:
                break
            seen.add(pid)
            cur = by_id[pid]
            d += 1
        depth_cache[nid] = d
        return d

    lines = []
    for row in sorted(rows, key=lambda r: str(r.get("name", "")).lower()):
        indent = "  " * depth(row)
        lines.append(f"{indent}{row.get('name')}")
    return json.dumps(
        {"ok": True, "count": len(rows), "tree": lines}, ensure_ascii=False
    )


@tool
def fetch_attribute_catalog() -> str:
    """Fetch every master_product_attributes row (name, label, multiple_selection, id)."""
    try:
        rows = master_api._rows("master_product_attributes")
    except MasterApiError as exc:
        return _tool_error(exc)

    lines = []
    for row in sorted(rows, key=lambda r: str(r.get("name", "")).lower()):
        lines.append(
            f"{row.get('name')} | label={row.get('label') or ''}"
            f" | multiple={bool(row.get('multiple_selection'))}"
        )
    return json.dumps(
        {"ok": True, "count": len(rows), "attributes": lines}, ensure_ascii=False
    )


@tool
def fetch_attribute_assignments(category: str, summarize: bool = False) -> str:
    """List attributes already assigned to a category (by name or id). Pass summarize=True for a compact list of names."""
    try:
        categories = master_api._rows("master_categories")
        cat, candidates = master_api._resolve(categories, "id", "name", category)
        if cat is None:
            return json.dumps(
                {
                    "ok": False,
                    "error": f"category not found: {category!r}",
                    "candidates": candidates,
                },
                ensure_ascii=False,
            )

        assigns = master_api._rows("master_product_category_attribute_assign")
        attributes = master_api._rows("master_product_attributes")
        attr_by_id = {str(a.get("id")): a for a in attributes}

        cat_assigns = [
            a for a in assigns if str(a.get("category_id")) == str(cat.get("id"))
        ]

        resolved = []
        for a in cat_assigns:
            attr = attr_by_id.get(str(a.get("attribute_id")), {})
            resolved.append(
                {
                    "attribute_name": attr.get("name", "?"),
                    "attribute_id": a.get("attribute_id"),
                }
            )
    except MasterApiError as exc:
        return _tool_error(exc)

    if summarize:
        names = sorted({r["attribute_name"] for r in resolved})
        return json.dumps(
            {
                "ok": True,
                "category": cat.get("name"),
                "category_id": cat.get("id"),
                "assigned_attributes": names,
                "count": len(names),
            },
            ensure_ascii=False,
        )

    resolved.sort(key=lambda r: r["attribute_name"])
    return json.dumps(
        {
            "ok": True,
            "category": cat.get("name"),
            "category_id": cat.get("id"),
            "assignments": resolved,
            "count": len(resolved),
        },
        ensure_ascii=False,
    )


@tool
def build_category_attribute_assign_sql(category: str, attributes: List[str]) -> str:
    """Build an idempotent MySQL INSERT..SELECT assigning attribute names to a category (name or id). Resolves ids, skips already-assigned pairs, and returns SQL plus verification statements. Read-only: nothing is executed."""
    try:
        categories = master_api._rows("master_categories")
        all_attrs = master_api._rows("master_product_attributes")

        cat, cat_candidates = master_api._resolve(categories, "id", "name", category)
        if cat is None:
            return json.dumps(
                {
                    "ok": False,
                    "error": f"category not found: {category!r}",
                    "candidates": cat_candidates,
                },
                ensure_ascii=False,
            )

        matched = []
        unknown = []
        for raw in attributes or []:
            target = str(raw).strip()
            if not target:
                continue
            match, candidates = master_api._resolve(all_attrs, "id", "name", target)
            if match is not None:
                matched.append(match)
            else:
                unknown.append({"attribute": target, "candidates": candidates})

        if not matched:
            return json.dumps(
                {
                    "ok": False,
                    "error": "no attributes resolved",
                    "category": cat.get("name"),
                    "unknown": unknown,
                },
                ensure_ascii=False,
            )

        assigns = master_api._rows("master_product_category_attribute_assign")
        existing_ids = {
            str(a.get("attribute_id"))
            for a in assigns
            if str(a.get("category_id")) == str(cat.get("id"))
        }

        already = [a["name"] for a in matched if str(a.get("id")) in existing_ids]
        to_add = [a for a in matched if str(a.get("id")) not in existing_ids]

        cat_id = sqlguard._sql_literal(cat.get("id"))
        names_lit = ", ".join(sqlguard._sql_literal(a["name"]) for a in to_add)
        ids_lit = ", ".join(sqlguard._sql_literal(a["id"]) for a in to_add)

        if to_add:
            sql = (
                "INSERT INTO master_product_category_attribute_assign "
                "(id, category_id, attribute_id)\n"
                "SELECT UUID(), c.id, a.id\n"
                "FROM master_categories AS c\n"
                "JOIN master_product_attributes AS a ON a.name IN (" + names_lit + ")\n"
                "WHERE c.id = " + cat_id + "\n"
                "  AND NOT EXISTS (\n"
                "    SELECT 1 FROM master_product_category_attribute_assign AS x\n"
                "    WHERE x.category_id = c.id AND x.attribute_id = a.id\n"
                "  );"
            )
            verification_before = (
                "SELECT a.name AS attribute_name, a.id AS attribute_id\n"
                "FROM master_categories c\n"
                "JOIN master_product_attributes a ON a.name IN (" + names_lit + ")\n"
                "WHERE c.id = " + cat_id + ";"
            )
            verification_after = (
                "SELECT COUNT(*) AS assigned FROM master_product_category_attribute_assign\n"
                "WHERE category_id = "
                + cat_id
                + " AND attribute_id IN ("
                + ids_lit
                + ");"
            )
        else:
            sql = "-- nothing to insert: all requested attributes are already assigned"
            verification_before = "-- nothing to verify (no new rows)"
            verification_after = "-- nothing to verify (no new rows)"

    except MasterApiError as exc:
        return _tool_error(exc)

    return json.dumps(
        {
            "ok": True,
            "category": cat.get("name"),
            "category_id": cat.get("id"),
            "to_add": [a["name"] for a in to_add],
            "already_assigned": already,
            "unknown_attributes": unknown,
            "sql": sql,
            "verification_before": verification_before,
            "verification_after": verification_after,
            "notes": "UUID() generates the 36-char id; NOT EXISTS keeps the insert idempotent.",
        },
        ensure_ascii=False,
    )


# Build SQL for creating a new product attribute. Returns a dict with SQL and verification queries.
def _create_attribute_sql(
    name,  # attribute name
    label="",
    description="",
    multiple_selection=False,
    dropdown_reference="",
    catalog_default_display=False,
) -> dict:
    """Pure builder. Returns a dict, never a JSON string."""
    name = (name or "").strip()
    label = (label or "").strip() or name
    if not sqlguard.ATTRIBUTE_NAME_RE.match(name):
        return {
            "ok": False,
            "error": f"invalid attribute name {name!r} (must be snake_case)",
        }

    existing = master_api._rows("master_product_attributes")
    if any(str(a.get("name", "")) == name for a in existing):
        return {"ok": True, "already_exists": True, "name": name, "sql": ""}

    lit = sqlguard._sql_literal
    cols = ["id", "name", "label"]
    vals = ["UUID()", lit(name), lit(label)]
    if description:
        cols.append("description")
        vals.append(lit(description))
    if dropdown_reference:
        cols.append("dropdown_reference")
        vals.append(lit(dropdown_reference))
    cols += ["multiple_selection", "catalog_default_display"]
    vals += [
        "1" if multiple_selection else "0",
        "1" if catalog_default_display else "0",
    ]

    sql = (
        f"INSERT INTO master_product_attributes ({', '.join(cols)})\n"
        f"SELECT {', '.join(vals)}\n"
        f"WHERE NOT EXISTS (SELECT 1 FROM master_product_attributes WHERE name = {lit(name)});"
    )
    return {
        "ok": True,
        "name": name,
        "sql": sql,
        "verification_before": f"SELECT id, name FROM master_product_attributes WHERE name = {lit(name)};",
        "verification_after": f"SELECT COUNT(*) AS created FROM master_product_attributes WHERE name = {lit(name)};",
    }


@tool
def build_create_attribute_sql(
    name: str,
    label: str = "",
    description: str = "",
    multiple_selection: bool = False,
    dropdown_reference: str = "",
    catalog_default_display: bool = False,
) -> str:
    """Build an idempotent INSERT for ONE attribute whose name/label are already decided.
    To decide the attributes for a category, use `suggest_category_attributes` first."""
    try:
        return json.dumps(
            _create_attribute_sql(
                name,
                label,
                description,
                multiple_selection,
                dropdown_reference,
                catalog_default_display,
            ),
            ensure_ascii=False,
        )
    except MasterApiError as exc:
        return _tool_error(exc)


@tool
def build_attribute_dropdown_sql(attribute: str, values: List[str]) -> str:
    """Build idempotent MySQL INSERTs adding dropdown values to an attribute (by snake_case name). Works for an existing attribute and for a NEW one whose create SQL has not run yet (`pending: true`). Read-only: nothing is executed."""
    try:
        name = str(attribute or "").strip()

        all_attrs = master_api._rows("master_product_attributes")
        attr, candidates = master_api._resolve(all_attrs, "id", "name", name)

        if attr is not None:
            attr_name = str(attr.get("name"))
            pending = False
        elif sqlguard.ATTRIBUTE_NAME_RE.match(name):
            # not in the DB yet: assume its create SQL will run first
            attr_name = name
            pending = True
        else:
            return json.dumps(
                {
                    "ok": False,
                    "error": f"invalid attribute name {name!r} (must be snake_case)",
                    "candidates": candidates,
                },
                ensure_ascii=False,
            )

        lit = sqlguard._sql_literal
        name_lit = lit(attr_name)

        statements = []
        for raw in values or []:
            value = str(raw).strip()
            if not value:
                continue
            val_lit = lit(value)
            stmt = (
                "INSERT INTO master_product_attribute_dropdown (id, attribute_id, value)\n"
                f"SELECT UUID(), a.id, {val_lit}\n"
                "FROM master_product_attributes AS a\n"
                f"WHERE a.name = {name_lit}\n"
                "  AND NOT EXISTS (\n"
                "    SELECT 1 FROM master_product_attribute_dropdown AS d\n"
                f"    WHERE d.attribute_id = a.id AND d.value = {val_lit}\n"
                "  );"
            )
            statements.append({"value": value, "sql": stmt})

        verification_before = (
            "SELECT d.value FROM master_product_attribute_dropdown AS d\n"
            "JOIN master_product_attributes AS a ON a.id = d.attribute_id\n"
            f"WHERE a.name = {name_lit};"
        )
        return json.dumps(
            {
                "ok": True,
                "attribute": attr_name,
                "pending": pending,
                "statements": statements,
                "verification_before": verification_before,
                "notes": (
                    "Attribute does not exist yet; run its create SQL first."
                    if pending
                    else "Joined by attribute name; NOT EXISTS keeps each insert idempotent."
                ),
            },
            ensure_ascii=False,
        )
    except MasterApiError as exc:
        return _tool_error(exc)


ATTRIBUTE_TOOLS = [
    suggest_category_attributes,
    list_master_tables,
    get_master_table_schema,
    fetch_category_tree,
    fetch_attribute_catalog,
    fetch_attribute_assignments,
    read_master_schema_file,
    read_table_definition,
    build_category_attribute_assign_sql,
    build_create_attribute_sql,
    build_attribute_dropdown_sql,
    execute_select_query,
]

ALLOWED_ATTRIBUTE_TABLES = (
    "master_product_attributes",
    "master_product_attribute_dropdown",
    "master_product_category_attribute_assign",
)
