"""Planning / read-only tools shared across domain managers (``/plan`` mode).

These generic tools read the master/product-master database (via the Node
server) or the server's schema modules on disk, draft write SQL as *text* for
human review, run read-only SELECT queries, and fetch/search the web.  Nothing
here writes data -- every INSERT/UPDATE the tools draft is returned as text to
be executed later via ``/act`` mode (:mod:`Agents.core.act_tools`).

Domain-specific tools (attribute readers/builders, the SQL ``describe_tables``
helper, etc.) live with their sub-agent packages under
:mod:`Agents.domains.product`.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse

import requests
from bs4 import BeautifulSoup
from langchain_core.tools import tool

from apps.core import config
from . import settings
from .contracts import MasterApiError, _tool_error
from . import master_api, schema_catalog, sql as sqlguard, web


@tool
def list_master_tables() -> str:
    """List the master table names available via the Node API (names only, no schema)."""
    try:
        data = master_api._api_get("/trade_business/panel/master/schema")
    except MasterApiError as exc:
        return _tool_error(exc)
    schemas = data.get("schemas", {})
    names = sorted(schemas.keys()) if isinstance(schemas, dict) else []
    allowed = [n for n in names if n in settings.QUERY_ALLOWED_TABLES]
    return json.dumps(
        {"ok": True, "readable_tables": allowed},
        ensure_ascii=False,
    )


@tool
def get_master_table_schema(table_name: str) -> str:
    """Return the field schema (type, notNull, references) for one master table."""
    try:
        table_name = master_api._check_table(table_name)
        data = master_api._api_get(f"/trade_business/panel/master/schema/{table_name}")
    except MasterApiError as exc:
        return _tool_error(exc)

    schema = data.get("schema") or data.get("schemas", {}).get(table_name, {})
    fields = schema.get("fields", {})
    compact = {}
    for field, definition in fields.items():
        compact[field] = {
            k: v
            for k, v in definition.items()
            if k in ("type", "notNull", "primaryKey", "references", "description")
        }
    return json.dumps(
        {"ok": True, "table": schema.get("name", table_name), "fields": compact},
        ensure_ascii=False,
    )


@tool
def fetch_master_rows(table_name: str, limit: int = 100) -> str:
    """Fetch up to `limit` rows from one master table (timestamps omitted)."""
    try:
        rows = master_api._rows(table_name)
        cleaned = master_api._compact(rows, limit=limit)
        for row in cleaned:
            master_api._normalise_bool(table_name, row)
    except MasterApiError as exc:
        return _tool_error(exc)
    return json.dumps(
        {"ok": True, "table": table_name, "rows": cleaned, "total": len(rows)},
        ensure_ascii=False,
    )


@tool
def read_master_schema_file(file_name: str) -> str:
    """Read a schema module (e.g. master.js, products.js) from the Node server's table_schema folder."""
    try:
        name = (file_name or "").strip()
        if name.endswith(".js"):
            name = name[:-3]
        if not sqlguard.IDENTIFIER_RE.match(name):
            raise MasterApiError(
                f"Invalid schema file name: {file_name!r}",
                hint="Provide a bare filename like 'master' or 'products'.",
            )

        path = (schema_catalog.SCHEMA_DIR / f"{name}.js").resolve()
        if schema_catalog.SCHEMA_DIR.resolve() not in path.parents:
            raise MasterApiError(
                f"Path escapes the schema directory: {name}",
                hint="Provide a bare filename only.",
            )
        if not path.is_file():
            raise MasterApiError(
                f"Schema file not found: {path}",
                hint=f"Available under: {schema_catalog.SCHEMA_DIR}",
            )

        content = path.read_text(encoding="utf-8", errors="replace")
        if len(content) > schema_catalog.MAX_FILE_CHARS:
            content = content[: schema_catalog.MAX_FILE_CHARS] + "\n...[truncated]..."
    except (MasterApiError, OSError) as exc:
        return _tool_error(exc)

    return json.dumps(
        {"ok": True, "file": path.name, "content": content},
        ensure_ascii=False,
    )


@tool
def read_table_definition(table_name: str) -> str:
    """Read a table's field definitions from the Node schema files (products/master). Returns field names and their types. Read-only."""
    fields = schema_catalog.extract_table_fields(table_name)
    if not fields:
        return json.dumps(
            {"ok": False, "error": f"table not found in schema files: {table_name}"},
            ensure_ascii=False,
        )
    return json.dumps(
        {"ok": True, "table": table_name, "fields": fields}, ensure_ascii=False
    )


@tool
def execute_select_query(query: str, limit: int = 100) -> str:
    """Run ONE read-only SELECT against the product-master database and return its rows.

    Only tables in QUERY_ALLOWED_TABLES may be referenced. Writes, DDL, comments and
    multiple statements are rejected locally and again by the Node server. A LIMIT is
    appended when absent and returned rows are capped at AI_MAX_ROWS. Use it to verify
    existing rows / ids before proposing changes; never to write data.
    """
    try:
        sql = sqlguard.assert_select_only(query)
        sqlguard._assert_allowed_tables(sqlguard._mask_quoted(sql))

        cap = max(1, min(int(limit or 100), master_api.AI_MAX_ROWS))
        sql = sqlguard.ensure_limit(sql, cap)

        data = master_api._api_post(master_api.SELECT_QUERY_PATH, {"query": sql})
        payload = data.get("data") or {}
        rows = payload.get("rows")
        if not isinstance(rows, list):
            raise MasterApiError(
                "Unexpected 'data.rows' payload.",
                hint="The Node API did not return a list of rows.",
            )

        total = int(payload.get("rowCount", len(rows)))
        returned = rows[:cap]
        return json.dumps(
            {
                "ok": True,
                "query": sql,
                "rowCount": total,
                "returned": len(returned),
                "truncated": len(rows) > len(returned) or total > len(returned),
                "rows": returned,
            },
            ensure_ascii=False,
        )
    except (
        Exception
    ) as exc:  # noqa: BLE001 - render any failure as a stable JSON string
        return _tool_error(exc)


_UUID_EXPR = "UUID()"


def _is_uuid_expr(value: Any) -> bool:
    """True when a value is the raw ``UUID()`` SQL expression (unquoted)."""
    return isinstance(value, str) and value.strip().upper() == "UUID()"


def _quote_write_value(value: Any) -> str:
    if _is_uuid_expr(value):
        return "UUID()"
    if isinstance(value, bool):
        return "1" if value else "0"
    if value is None:
        return "NULL"
    if isinstance(value, (int, float)):
        return str(value)
    return sqlguard._sql_literal(value)


def _resolve_write_table(table: str) -> Tuple[str, Dict[str, Any]]:
    """Check the table is write-allowed and return (clean_table_name, schema_fields).

    The name is canonicalised first (singular/plural toggle, fuzzy match), so a
    mistyped name such as ``master_product_attribute`` resolves to
    ``master_product_attributes`` instead of failing.
    """
    raw = (table or "").strip()
    canonical = sqlguard.canonical_write_table(raw)
    if not canonical:
        write_tables = settings.WRITE_ALLOWED_TABLES
        raise MasterApiError(
            f"Table not allowed for writing: {raw}",
            hint=f"Allowed tables: {', '.join(write_tables)}",
        )
    table = canonical
    fields = schema_catalog.extract_table_fields(table) or {}
    if not fields:
        raise MasterApiError(
            f"schema not found for {table}", hint="Check the table name."
        )
    return table, fields


def _normalize_columns(
    data: Optional[Dict[str, Any]],
    fields: Dict[str, Any],
    table: str,
    *,
    empty_msg: str,
    empty_hint: str,
) -> Dict[str, Any]:
    """Strip column names, reject empty input, and reject columns not in the schema."""
    data = {str(k).strip(): v for k, v in (data or {}).items() if str(k).strip()}
    if not data:
        raise MasterApiError(empty_msg, hint=empty_hint)
    unknown = [k for k in data if k not in fields]
    if unknown:
        raise MasterApiError(
            f"unknown columns for {table}: {', '.join(unknown)}",
            hint=f"Known fields: {', '.join(fields.keys())}",
        )
    return data


def _build_payload(
    table: str,
    sql: str,
    verb: str,
    *,
    verification_before: str = "",
    verification_after: str = "",
    **extra: Any,
) -> str:
    """Run the write-only guard and build the JSON string both tools return."""
    sqlguard.assert_write_only(sql, verbs=(verb,))
    return json.dumps(
        {
            "ok": True,
            "table": table,
            **extra,
            "sql": sql,
            "verification_before": verification_before,
            "verification_after": verification_after,
            "note": f"Review this {verb} before switching to /act mode.",
        },
        ensure_ascii=False,
    )


def _expand_rows(values: Dict[str, Any]) -> Tuple[List[str], List[List[Any]]]:
    """Turn column-oriented values (lists, or scalars that are broadcast) into rows."""
    list_lens = {c: len(v) for c, v in values.items() if isinstance(v, (list, tuple))}
    if list_lens:
        distinct = set(list_lens.values())
        if len(distinct) != 1:
            raise MasterApiError(
                f"list length mismatch: {list_lens}",
                hint="All column lists must have the same number of items.",
            )
        n_rows = distinct.pop()
    else:
        n_rows = 1  # all scalars -> single row

    if n_rows == 0:
        raise MasterApiError(
            "empty value lists", hint="Provide at least one value per column."
        )

    cols = list(values.keys())
    rows = [
        [v[i] if isinstance(v := values[c], (list, tuple)) else v for c in cols]
        for i in range(n_rows)
    ]
    return cols, rows


def _dedupe_rows(rows: List[List[Any]]) -> List[List[Any]]:
    """Drop exact duplicate rows and keep the first occurrence."""
    seen, unique = set(), []
    for r in rows:
        key = json.dumps(r, sort_keys=True, default=str)
        if key not in seen:
            seen.add(key)
            unique.append(r)
    return unique

def _prepare_insert_rows(
    values: List[Dict[str, Any]],
    fields: Dict[str, Any],
    table: str,
) -> Tuple[List[str], List[List[Any]]]:
    """Validate row dictionaries and align their values by column name."""
    if not isinstance(values, list) or not values:
        raise MasterApiError(
            "values must be a non-empty list of row dictionaries",
            hint='Example: [{"category_id": "cat-1", "attribute_id": "attr-1"}]',
        )

    columns = None
    rows = []

    for index, row in enumerate(values):
        if not isinstance(row, dict):
            raise MasterApiError(
                f"values[{index}] must be a dictionary",
                hint="Each dictionary represents one row to insert.",
            )

        # Reject ambiguous names rather than silently overwriting a column.
        cleaned_names = [str(key).strip() for key in row]
        if any(not name for name in cleaned_names):
            raise MasterApiError(
                f"values[{index}] contains an empty column name",
                hint="Provide non-empty schema column names.",
            )
        if len(cleaned_names) != len(set(cleaned_names)):
            raise MasterApiError(
                f"values[{index}] contains duplicate normalized column names",
                hint="Remove duplicate column names after stripping whitespace.",
            )

        normalized = _normalize_columns(
            row,
            fields,
            table,
            empty_msg=f"values[{index}] is empty",
            empty_hint="Provide at least one column per row.",
        )

        if columns is None:
            columns = list(normalized)
        elif set(normalized) != set(columns):
            missing = sorted(set(columns) - set(normalized))
            extra = sorted(set(normalized) - set(columns))
            raise MasterApiError(
                f"values[{index}] has inconsistent columns: "
                f"missing={missing}, extra={extra}",
                hint="Every row must contain the same columns. "
                "Use None explicitly for SQL NULL, not for a default.",
            )

        # Dictionary key order may differ between rows.
        rows.append([normalized[column] for column in columns])

    return columns, rows


def _insert_verification(
    table: str,
    columns: List[str],
    rows: List[List[Any]],
) -> str:
    """Match supplied values, including NULL; skip generated expressions."""
    predicates = []

    for row in rows:
        conditions = []
        for column, value in zip(columns, row):
            if _is_uuid_expr(value):
                continue
            if value is None:
                conditions.append(f"{column} IS NULL")
            else:
                conditions.append(f"{column} = {_quote_write_value(value)}")

        # A row containing only generated expressions cannot be matched.
        if not conditions:
            return ""

        predicates.append("(" + " AND ".join(conditions) + ")")

    predicates = list(dict.fromkeys(predicates))
    return f"SELECT * FROM {table}\nWHERE\n  " + "\n  OR ".join(predicates) + ";"


@tool
def build_insert_sql(
    table: str,
    values: List[Dict[str, Any]],
) -> str:
    """
    Draft ONE multi-row INSERT for a write-allowed master table.
    Nothing is executed; SQL is returned for review in /plan mode.

    values MUST be a non-empty list of row dictionaries.
    Each dictionary represents ONE complete row.
    Every dictionary must contain the same column names; key order may differ.
    There is no row-count limit.

    For category-attribute assignments, put category_id and attribute_id
    together in each dictionary. Repeat category_id in another dictionary
    when assigning another attribute to that category.
    Never supply parallel column lists or infer a Cartesian product.

    Example:
      values = [
        {"category_id": "cat-1", "attribute_id": "attr-1"},
        {"category_id": "cat-1", "attribute_id": "attr-2"},
        {"category_id": "cat-2", "attribute_id": "attr-3"}
      ]

    Omitted columns use database defaults.
    For configured UUID primary keys without a database default,
    include "id": "UUID()" explicitly (MySQL-compatible databases only).
    """
    try:
        table, fields = _resolve_write_table(table)
        columns, rows = _prepare_insert_rows(values, fields, table)

        # Preserve requested rows; do not silently deduplicate assignments.
        values_sql = ",\n  ".join(
            "(" + ", ".join(_quote_write_value(value) for value in row) + ")"
            for row in rows
        )

        sql = f"INSERT INTO {table} ({', '.join(columns)})\n" f"VALUES\n  {values_sql};"

        return _build_payload(
            table,
            sql,
            "INSERT",
            verification_after=_insert_verification(table, columns, rows),
            row_count=len(rows),
            duplicates_removed=0,
        )
    except MasterApiError as exc:
        return _tool_error(exc)

def _validate_update_mapping(
    data: Dict[str, Any],
    fields: Dict[str, Any],
    table: str,
    *,
    argument: str,
) -> Dict[str, Any]:
    """Validate a non-empty mapping of columns to literal values."""
    if not isinstance(data, dict) or not data:
        raise MasterApiError(
            f"{argument} must be a non-empty dictionary",
            hint=f"Provide column-value pairs in {argument}.",
        )

    names = [str(key).strip() for key in data]
    if any(not name for name in names):
        raise MasterApiError(
            f"{argument} contains an empty column name",
            hint="Use non-empty schema column names.",
        )
    if len(names) != len(set(names)):
        raise MasterApiError(
            f"{argument} contains duplicate normalized column names",
            hint="Remove duplicate names after stripping whitespace.",
        )

    normalized = _normalize_columns(
        data,
        fields,
        table,
        empty_msg=f"no {argument} provided",
        empty_hint="Provide at least one column-value pair.",
    )

    for column, value in normalized.items():
        if isinstance(value, (list, tuple, dict, set)):
            raise MasterApiError(
                f"{argument}.{column} must be a scalar value",
                hint="Use a string, number, boolean, or None. "
                "Lists and nested objects are not supported.",
            )

        # Existing quoting helpers may treat UUID() as raw SQL.
        # This tool accepts literals only, not generated expressions.
        if _is_uuid_expr(value):
            raise MasterApiError(
                f"{argument}.{column} cannot contain a UUID() expression",
                hint="Provide a literal value, not a generated SQL expression.",
            )

    return normalized


def _build_equality_where(where: Dict[str, Any]) -> str:
    """Build AND-connected equality predicates with NULL support."""
    return "\n  AND ".join(
        (
            f"{column} IS NULL"
            if value is None
            else f"{column} = {_quote_write_value(value)}"
        )
        for column, value in where.items()
    )


@tool
def build_update_sql(
    table: str,
    set_values: Dict[str, Any],
    where: Dict[str, Any],
) -> str:
    """
    Draft ONE UPDATE for a write-allowed master table.
    Nothing is executed; SQL is returned for review in /plan mode.

    set_values is a non-empty dictionary of columns to new literal values.
    where is a REQUIRED non-empty dictionary of columns to matching values.
    All where conditions are joined with AND.
    None in where means IS NULL; None in set_values means SET column = NULL.
    Raw SQL, operators, lists, and generated expressions are not supported.

    One UPDATE can affect multiple rows if they match the same conditions.
    No row-count limit is imposed.

    Example:
      set_values = {"attribute_id": "new-attribute-id"}
      where = {
        "category_id": "category-id",
        "attribute_id": "old-attribute-id"
      }
    """
    try:
        table, fields = _resolve_write_table(table)

        set_values = _validate_update_mapping(
            set_values, fields, table, argument="set_values"
        )
        where = _validate_update_mapping(where, fields, table, argument="where")

        where_sql = _build_equality_where(where)
        sets_sql = ",\n    ".join(
            f"{column} = {_quote_write_value(value)}"
            for column, value in set_values.items()
        )

        sql = f"UPDATE {table}\n" f"SET {sets_sql}\n" f"WHERE {where_sql};"

        return _build_payload(
            table,
            sql,
            "UPDATE",
            verification_before=(f"SELECT * FROM {table}\nWHERE {where_sql};"),
            verification_after="",
        )
    except MasterApiError as exc:
        return _tool_error(exc)


@tool
def fetch_web_content(url: str, format: str = "text", max_chars: int = 0) -> str:
    """Fetch a URL and return its raw content as 'text' (collapsed whitespace) or 'html' (raw markup). Private/loopback hosts are blocked unless AI_WEB_ALLOW_PRIVATE_HOSTS=1."""
    try:
        fmt = (format or "text").strip().lower()
        if fmt not in ("text", "html"):
            raise MasterApiError(
                f"unsupported format {format!r}", hint="Use 'text' or 'html'."
            )
        cap = int(max_chars) if max_chars else web.WEB_FETCH_MAX_CHARS
        if fmt == "html":
            content = web.fetch_html(url, max_chars=cap)
        else:
            content = web.fetch_text(url, max_chars=cap)
        return json.dumps(
            {
                "ok": True,
                "url": url,
                "format": fmt,
                "chars": len(content),
                "content": content,
            },
            ensure_ascii=False,
        )
    except Exception as exc:  # noqa: BLE001
        return _tool_error(exc)


_DDG_ENDPOINT = "https://html.duckduckgo.com/html/"


@tool
def search_web(query: str, max_results: int = 5) -> str:
    """Search the web via DuckDuckGo and return [{title, url, snippet}]. Best-effort scraping with no API key; rate limits return ok:false with a hint."""
    try:
        provider = (
            str(config.get("AI_WEB_SEARCH_PROVIDER", "duckduckgo")).strip().lower()
        )
        if provider in ("none", "off", "0", ""):
            return json.dumps(
                {
                    "ok": False,
                    "error": "web search disabled",
                    "hint": "Set AI_WEB_SEARCH_PROVIDER=duckduckgo to enable.",
                },
                ensure_ascii=False,
            )
        if provider != "duckduckgo":
            return json.dumps(
                {
                    "ok": False,
                    "error": f"unknown provider {provider!r}",
                    "hint": "Supported providers: duckduckgo (default) or none.",
                },
                ensure_ascii=False,
            )

        q = (query or "").strip()
        if not q:
            raise MasterApiError("empty query", hint="Provide a search term.")
        max_results = max(1, min(int(max_results or 5), 10))

        session = requests.Session()
        session.trust_env = False
        resp = session.get(
            _DDG_ENDPOINT,
            params={"q": q},
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=master_api.REQUEST_TIMEOUT,
        )
        if resp.status_code in (202, 429, 403):
            return json.dumps(
                {
                    "ok": False,
                    "error": "rate_limited",
                    "hint": "DuckDuckGo rate-limited the request; retry later.",
                },
                ensure_ascii=False,
            )
        resp.raise_for_status()

        soup = BeautifulSoup(resp.text, "html.parser")
        results: List[Dict[str, str]] = []
        for el in soup.select("div.result"):
            classes = el.get("class") or []
            if "result--ad" in classes:
                continue
            a = el.select_one("a.result__a")
            if a is None:
                continue
            snippet_el = el.select_one("a.result__snippet") or el.select_one(
                ".result__snippet"
            )
            href = a.get("href") or ""
            url = href
            if "duckduckgo.com/l/" in href:
                uddg = parse_qs(urlparse(href).query).get("uddg")
                if uddg:
                    url = uddg[0]
            results.append(
                {
                    "title": " ".join(a.get_text(separator=" ").split()),
                    "url": url,
                    "snippet": (
                        " ".join(snippet_el.get_text(separator=" ").split())
                        if snippet_el
                        else ""
                    ),
                }
            )
        results = results[:max_results]
        if not results:
            return json.dumps(
                {
                    "ok": True,
                    "query": q,
                    "results": [],
                    "count": 0,
                    "hint": "No results found (or DuckDuckGo changed its HTML).",
                },
                ensure_ascii=False,
            )
        return json.dumps(
            {"ok": True, "query": q, "results": results, "count": len(results)},
            ensure_ascii=False,
        )
    except Exception as exc:  # noqa: BLE001
        return _tool_error(exc)


ASK_USER_TOOL_NAME = "ask_user"


@tool
def ask_user(question: str) -> str:
    """Ask the user a clarifying question and pause the turn until they reply.

    Call this ONLY when you cannot continue without a decision or fact that only
    the user can supply (e.g. which category, which option, which value). Do not
    call it for rhetorical questions or when the data already answers.
    """
    return json.dumps(
        {"ok": True, "awaiting": "user_input", "question": question},
        ensure_ascii=False,
    )


PLAN_TOOLS = [
    list_master_tables,
    get_master_table_schema,
    fetch_master_rows,
    read_master_schema_file,
    read_table_definition,
    build_insert_sql,
    build_update_sql,
    execute_select_query,
    fetch_web_content,
    search_web,
    ask_user,
]
