"""Tools the agent can call, their JSON schemas, and the per-question trace."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

from . import schema as schema_mod
from .bq import BQ, Result, _norm, gb


@dataclass
class Attempt:
    sql: str
    status: str = "drafted"   # guard_block | dry_run_error | over_cap | run_error | ok | limit
    bytes_processed: int = 0  # bytes the executed query processed (0 if never executed)
    dry_run_bytes: int = 0
    rows: int | None = None
    error: str = ""


@dataclass
class Trace:
    question: str
    mode: str
    model: str
    steps: int = 0
    attempts: list[Attempt] = field(default_factory=list)
    events: list[dict] = field(default_factory=list)   # every tool call, short form
    answer: str = ""
    final_sql: str = ""
    chart: dict = field(default_factory=dict)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    llm_calls: int = 0
    seconds: float = 0.0
    error: str = ""

    @property
    def retries(self) -> int:
        return max(0, len(self.attempts) - 1)

    @property
    def guard_blocks(self) -> int:
        return sum(a.status == "guard_block" for a in self.attempts)

    @property
    def bytes_processed(self) -> int:
        return sum(a.bytes_processed for a in self.attempts)

    def to_dict(self) -> dict:
        d = asdict(self)
        d |= {"retries": self.retries, "guard_blocks": self.guard_blocks, "bytes_processed": self.bytes_processed}
        return d


TOOLS = [
    {"type": "function", "function": {
        "name": "describe_table",
        "description": "Columns, types, sample rows and known values of one table.",
        "parameters": {"type": "object", "properties": {"table": {"type": "string"}}, "required": ["table"]}}},
    {"type": "function", "function": {
        "name": "sample_values",
        "description": "Distinct example values of a text column (exact spelling), from a sample. Free.",
        "parameters": {"type": "object", "properties": {"table": {"type": "string"}, "column": {"type": "string"}},
                       "required": ["table", "column"]}}},
    {"type": "function", "function": {
        "name": "dry_run",
        "description": "Validate a SELECT query and report bytes it would scan, without running it. "
                       "Required before run_query.",
        "parameters": {"type": "object", "properties": {"sql": {"type": "string"}}, "required": ["sql"]}}},
    {"type": "function", "function": {
        "name": "run_query",
        "description": "Run a query that passed dry_run (exact same SQL). Returns columns, first rows and stats.",
        "parameters": {"type": "object", "properties": {"sql": {"type": "string"}}, "required": ["sql"]}}},
    {"type": "function", "function": {
        "name": "final_answer",
        "description": "Finish: plain-English answer, the final SQL you ran, and how to chart the result.",
        "parameters": {"type": "object", "properties": {
            "answer": {"type": "string"},
            "sql": {"type": "string"},
            "chart": {"type": "object", "properties": {
                "type": {"type": "string", "enum": ["bar", "line", "scatter", "table"]},
                "x": {"type": "string"}, "y": {"type": "string"}, "color": {"type": "string"}},
                "required": ["type"]}},
            "required": ["answer", "sql", "chart"]}}},
]


def _records(df, n=20):
    return json.loads(df.head(n).to_json(orient="records", date_format="iso", default_handler=str))


class Toolbox:
    def __init__(self, bq: BQ, schema: dict, trace: Trace, max_attempts: int):
        self.bq, self.schema, self.trace, self.max_attempts = bq, schema, trace, max_attempts
        self.results: dict[str, Result] = {}
        self._by_sql: dict[str, Attempt] = {}

    # attempts are distinct SQL texts
    def attempt(self, sql: str) -> Attempt | None:
        key = _norm(sql)
        if key in self._by_sql:
            return self._by_sql[key]
        if len(self.trace.attempts) >= self.max_attempts:
            return None
        a = Attempt(sql=key)
        self._by_sql[key] = a
        self.trace.attempts.append(a)
        return a

    def call(self, name: str, args: dict) -> tuple[dict, bool]:
        fn = getattr(self, f"t_{name}", None)
        if fn is None:
            out = {"error": f"Unknown tool {name!r}."}
        else:
            try:
                out = fn(**args)
            except TypeError as e:
                out = {"error": f"Bad arguments for {name}: {e}"}
        self.trace.events.append({"tool": name, "ok": "error" not in out,
                                  "detail": (out.get("error") or args.get("sql") or args.get("table") or "")[:300]})
        return out, name == "final_answer" and "error" not in out

    # ---- tools ------------------------------------------------------------------------------
    def t_describe_table(self, table: str):
        return schema_mod.describe(self.schema, table)

    def t_sample_values(self, table: str, column: str):
        t = self.schema["tables"].get(table.split(".")[-1].strip("`"))
        if not t:
            return {"error": f"Unknown table {table!r}."}
        if column in t["enums"]:
            return {"column": column, "values": t["enums"][column], "complete": True}
        vals = sorted({str(r.get(column)) for r in t["samples"] if r.get(column) is not None})
        if not vals:
            return {"error": f"No sampled values for {column!r}; check the column name with describe_table."}
        return {"column": column, "examples": vals, "complete": False}

    def t_dry_run(self, sql: str):
        a = self.attempt(sql)
        if a is None:
            return {"error": f"SQL draft limit ({self.max_attempts}) reached. Call final_answer with the best "
                             f"query that already ran."}
        d = self.bq.dry_run(sql)
        a.status, a.dry_run_bytes, a.error = ("dry_run_ok" if d.ok else d.status), d.bytes_processed, d.error
        if not d.ok:
            return {"ok": False, "status": d.status, "error": d.error}
        return {"ok": True, "would_scan": gb(d.bytes_processed)}

    def t_run_query(self, sql: str):
        a = self._by_sql.get(_norm(sql))
        if a is None:
            return {"error": "Call dry_run with this exact SQL before run_query."}
        r = self.bq.run(sql)
        a.status, a.error = r.status, r.error
        if not r.ok:
            return {"ok": False, "status": r.status, "error": r.error}
        a.bytes_processed, a.rows = r.bytes_processed, len(r.df)
        self.results[a.sql] = r
        warnings = []
        if r.df.empty:
            warnings.append("Result is empty: check filters, value spelling and date ranges.")
        null_cols = [c for c in r.df.columns if len(r.df) and r.df[c].isna().all()]
        if null_cols:
            warnings.append(f"Columns entirely NULL: {null_cols}.")
        if r.truncated:
            warnings.append(f"Only the first {len(r.df)} rows were returned; aggregate further if needed.")
        num = r.df.select_dtypes("number")
        stats = {c: {"min": _f(num[c].min()), "max": _f(num[c].max()), "nulls": int(num[c].isna().sum())}
                 for c in num.columns} if len(r.df) else {}
        return {"ok": True, "row_count": len(r.df), "columns": [f"{c} ({t})" for c, t in r.df.dtypes.items()],
                "rows": _records(r.df), "stats": stats, "warnings": warnings, "scanned": gb(r.bytes_processed)}

    def t_final_answer(self, answer: str, sql: str, chart: dict | None = None):
        self.trace.answer, self.trace.final_sql, self.trace.chart = answer, _norm(sql or ""), chart or {}
        return {"ok": True}


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None
