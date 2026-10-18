"""Static read-only check on SQL before it ever reaches BigQuery.

Layer 2 of 3 (IAM -> parser -> bytes cap). Rejects anything that is not a single SELECT-style
query, and any table outside the allowed datasets.
"""
from __future__ import annotations

import logging

import sqlglot
from sqlglot import exp

logging.getLogger("sqlglot").setLevel(logging.ERROR)  # "falling back to Command" warnings; we block those


class GuardError(ValueError):
    """SQL refused. The message is written for the LLM to act on."""


def _types(*names):
    return tuple(t for n in names if (t := getattr(exp, n, None)) is not None)


# statement kinds that write, change state or run arbitrary code
FORBIDDEN = _types("Insert", "Update", "Delete", "Merge", "Create", "Drop", "Alter", "AlterTable",
                   "TruncateTable", "Command", "Into", "Grant", "Revoke", "Copy", "LoadData", "Use", "Set",
                   "Transaction", "Commit", "Rollback", "Export", "Declare")
READ_ROOTS = _types("Select", "Union", "Intersect", "Except", "SetOperation", "Subquery")


def check(sql: str, allowed_datasets: list[str]) -> list[str]:
    """Return the fully-qualified tables the query reads, or raise GuardError."""
    if not sql or not sql.strip():
        raise GuardError("Empty SQL.")
    try:
        stmts = [s for s in sqlglot.parse(sql, read="bigquery") if s is not None]
    except sqlglot.errors.ParseError as e:
        raise GuardError(f"SQL could not be parsed: {str(e).splitlines()[0]}") from None
    if len(stmts) != 1:
        raise GuardError(f"Exactly one statement is allowed, got {len(stmts)}.")
    tree = stmts[0]
    if not isinstance(tree, READ_ROOTS):
        raise GuardError(f"Only read-only SELECT queries are allowed, got {tree.key.upper()}.")
    bad = next((n for n in tree.walk() if isinstance(n, FORBIDDEN)), None)
    if bad is not None:
        raise GuardError(f"Only read-only SELECT queries are allowed ({bad.key.upper()} found).")

    ctes = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
    allowed = {d.lower() for d in allowed_datasets}
    tables = []
    for t in tree.find_all(exp.Table):
        if not t.name:  # e.g. UNNEST / table functions carry no table name
            continue
        if not t.db and not t.catalog and t.name.lower() in ctes:
            continue
        if not (t.catalog and t.db):
            raise GuardError(f"Use fully-qualified table names like `{allowed_datasets[0]}.orders` "
                             f"(got `{t.sql(dialect='bigquery')}`).")
        if "information_schema" in t.sql(dialect="bigquery").lower():
            raise GuardError("INFORMATION_SCHEMA is not available; use the describe_table tool instead.")
        if isinstance(t.this, exp.Dot) or "." in t.name:
            raise GuardError(f"Unsupported table reference `{t.sql(dialect='bigquery')}`; use project.dataset.table.")
        ds = f"{t.catalog}.{t.db}".lower()
        if ds not in allowed:
            raise GuardError(f"Table `{t.catalog}.{t.db}.{t.name}` is outside the allowed datasets "
                             f"({', '.join(allowed_datasets)}).")
        tables.append(f"{t.catalog}.{t.db}.{t.name}")
    if not tables:
        raise GuardError("The query reads no table from the allowed datasets.")
    return sorted(set(tables))
