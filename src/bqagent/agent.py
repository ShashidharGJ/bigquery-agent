"""The analyst agent: question -> schema-aware SQL -> dry run -> run -> inspect -> fix -> answer + chart."""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass

import pandas as pd

from . import schema as schema_mod
from .bq import BQ, _norm, gb
from .config import ROOT, Config
from .llm import LLM
from .tools import TOOLS, Attempt, Toolbox, Trace

GLOSSARY_PATH = ROOT / "eval" / "glossary.md"

SYSTEM = """You are a careful data analyst. You answer business questions by querying BigQuery \
(GoogleSQL dialect) on the dataset `{dataset}`.

## Tables (always use the fully-qualified name in backticks)
{schema}

## Business definitions (follow these exactly)
{glossary}

## Rules
- Read-only: a single SELECT query (WITH/CTEs fine). Each query may scan at most {cap}; select only needed columns.
- TIMESTAMP columns: use EXTRACT(YEAR FROM ts), DATE(ts), DATE_TRUNC(DATE(ts), MONTH), TIMESTAMP_DIFF(a, b, DAY).
- Use SAFE_DIVIDE for ratios. Don't round in SQL. Return only the columns the question asks for.
- Unsure of a column or the exact spelling of a value? Use describe_table or sample_values (free).
{workflow}"""

AGENT_WORKFLOW = """
## Workflow
1. Write one query and call dry_run. If it fails, read the error and fix the SQL.
2. Call run_query with exactly the SQL that passed dry_run, then inspect the rows and warnings.
   If the result is empty, mostly NULL or implausible, fix the SQL and try again. At most {max_attempts} drafts.
3. Call final_answer: a short plain-English answer with the key numbers, the exact SQL you ran, and a chart
   (type bar|line|scatter|table; x and y are result column names; use table for a single number)."""

SINGLE_SHOT_WORKFLOW = "\nReply with only the SQL query, in one ```sql code block."


@dataclass
class Answer:
    trace: Trace
    df: pd.DataFrame | None

    @property
    def ok(self) -> bool:
        return self.df is not None


def _glossary() -> str:
    return GLOSSARY_PATH.read_text().split("\n", 1)[-1].strip() if GLOSSARY_PATH.exists() else "(none)"


def _assistant_dict(msg) -> dict:
    d = {"role": "assistant", "content": msg.content or ""}
    if msg.tool_calls:
        d["tool_calls"] = [{"id": tc.id, "type": "function",
                            "function": {"name": tc.function.name, "arguments": tc.function.arguments or "{}"}}
                           for tc in msg.tool_calls]
    return d


def extract_sql(text: str) -> str:
    m = re.search(r"```(?:sql)?\s*(.+?)```", text or "", re.DOTALL | re.IGNORECASE)
    return (m.group(1) if m else text or "").strip()


class Agent:
    def __init__(self, cfg: Config, bq: BQ, llm: LLM, schema: dict | None = None):
        self.cfg, self.bq, self.llm = cfg, bq, llm
        self.schema = schema if schema is not None else schema_mod.load()

    def system_prompt(self, mode: str) -> str:
        wf = AGENT_WORKFLOW.format(max_attempts=self.cfg.agent.max_sql_attempts) if mode == "agent" \
            else SINGLE_SHOT_WORKFLOW
        return SYSTEM.format(dataset=self.cfg.dataset, schema=schema_mod.render(self.schema),
                             glossary=_glossary(), cap=gb(self.cfg.bytes_cap), workflow=wf)

    def ask(self, question: str, mode: str = "agent") -> Answer:
        trace = Trace(question=question, mode=mode, model=self.llm.model)
        self.llm.reset_usage()
        t0 = time.time()
        try:
            df = self._single_shot(question, trace) if mode == "single_shot" else self._loop(question, trace)
        except Exception as e:  # LLM/API failure: record it, don't crash the eval
            trace.error, df = f"{type(e).__name__}: {e}"[:500], None
        trace.seconds = round(time.time() - t0, 2)
        trace.prompt_tokens = self.llm.usage["prompt_tokens"]
        trace.completion_tokens = self.llm.usage["completion_tokens"]
        trace.llm_calls = self.llm.usage["calls"]
        return Answer(trace, df)

    # ---- full agent -------------------------------------------------------------------------
    def _loop(self, question: str, trace: Trace):
        import openai

        tools = Toolbox(self.bq, self.schema, trace, self.cfg.agent.max_sql_attempts)
        messages = [{"role": "system", "content": self.system_prompt("agent")},
                    {"role": "user", "content": question}]
        for _ in range(self.cfg.agent.max_steps):
            trace.steps += 1
            try:
                msg = self.llm.chat(messages, TOOLS)
            except openai.BadRequestError as e:  # Groq: model produced a malformed tool call
                if "tool_use_failed" not in str(e) and "Failed to call a function" not in str(e):
                    raise
                messages.append({"role": "user", "content": "Your last tool call was malformed. "
                                                            "Call exactly one tool with valid JSON arguments."})
                continue
            messages.append(_assistant_dict(msg))
            if not msg.tool_calls:
                messages.append({"role": "user", "content": "Use the tools: dry_run, run_query, then final_answer."})
                continue
            for tc in msg.tool_calls:
                try:
                    args = json.loads(tc.function.arguments or "{}")
                    out, done = tools.call(tc.function.name, args)
                except json.JSONDecodeError:
                    out, done = {"error": "Arguments were not valid JSON."}, False
                messages.append({"role": "tool", "tool_call_id": tc.id,
                                 "content": json.dumps(out, default=str)[:8000]})
                if done:
                    return self._finish(trace, tools)
        trace.error = f"stopped after {self.cfg.agent.max_steps} steps"
        return self._finish(trace, tools)

    def _finish(self, trace: Trace, tools: Toolbox):
        """Return the dataframe of the final SQL (running it if the model never did)."""
        key = trace.final_sql
        if key and key in tools.results:
            return tools.results[key].df
        if key:  # claimed SQL never executed: execute it as one more (counted) attempt
            a = tools._by_sql.get(key) or Attempt(sql=key)
            if a not in trace.attempts:
                trace.attempts.append(a)
            r = self.bq.run(key, require_dry_run=False)
            a.status, a.error = r.status, r.error
            if r.ok:
                a.bytes_processed, a.rows = r.bytes_processed, len(r.df)
                return r.df
            return None
        ok = [a for a in trace.attempts if a.sql in tools.results]  # no final_answer: last good result
        if ok:
            trace.final_sql = ok[-1].sql
            return tools.results[ok[-1].sql].df
        return None

    # ---- baseline: one shot, no tools, no retry ---------------------------------------------
    def _single_shot(self, question: str, trace: Trace):
        trace.steps = 1
        msg = self.llm.chat([{"role": "system", "content": self.system_prompt("single_shot")},
                             {"role": "user", "content": question}])
        sql = _norm(extract_sql(msg.content))
        trace.final_sql = sql
        a = Attempt(sql=sql)
        trace.attempts.append(a)
        r = self.bq.run(sql, require_dry_run=False)
        a.status, a.error = r.status, r.error
        if not r.ok:
            return None
        a.bytes_processed, a.rows = r.bytes_processed, len(r.df)
        trace.chart = {"type": "table"}
        return r.df
