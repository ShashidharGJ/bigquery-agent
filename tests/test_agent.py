import json
from types import SimpleNamespace as NS

import pandas as pd

from bqagent.agent import Agent, extract_sql
from bqagent.bq import BQ
from tests.conftest import DS, FakeClient, FakeLLM, tool_msg

BAD = f"SELECT COUNT(*) AS n FROM `{DS}.orders` WHERE contry = 'Brazil'"
GOOD = f"SELECT COUNT(*) AS n FROM `{DS}.orders` o JOIN `{DS}.users` u ON o.user_id = u.id WHERE u.country = 'Brasil'"


def agent_with(cfg, schema, tmp_path, script, rules):
    client = FakeClient(rules)
    bq = BQ(cfg, client=client, audit_path=tmp_path / "a.jsonl")
    return Agent(cfg, bq, FakeLLM(script), schema=schema), client


def test_self_fix_loop(cfg, schema, tmp_path):
    """dry_run fails -> agent fixes -> run -> final_answer. One retry recorded."""
    rules = [("contry", RuntimeError("Unrecognized name: contry"), 0),
             ("Brasil", pd.DataFrame({"n": [42]}), 5_000_000)]
    script = [tool_msg("dry_run", {"sql": BAD}),
              tool_msg("sample_values", {"table": "users", "column": "country"}),
              tool_msg("dry_run", {"sql": GOOD}),
              tool_msg("run_query", {"sql": GOOD}),
              tool_msg("final_answer", {"answer": "42 orders", "sql": GOOD, "chart": {"type": "table"}})]
    ag, client = agent_with(cfg, schema, tmp_path, script, rules)
    res = ag.ask("How many orders from Brazil?")
    t = res.trace
    assert res.df["n"][0] == 42 and t.answer == "42 orders"
    assert [a.status for a in t.attempts] == ["dry_run_error", "ok"]
    assert t.retries == 1 and t.bytes_processed == 5_000_000
    assert t.prompt_tokens == 500 and not t.error
    # the tool result for sample_values carried the real spelling back to the model
    tool_results = [m for m in ag.llm.seen[2] if m["role"] == "tool"]
    assert "Brasil" in tool_results[-1]["content"]


def test_run_without_dry_run_refused(cfg, schema, tmp_path):
    rules = [("Brasil", pd.DataFrame({"n": [42]}), 1000)]
    script = [tool_msg("run_query", {"sql": GOOD}),
              tool_msg("dry_run", {"sql": GOOD}),
              tool_msg("run_query", {"sql": GOOD}),
              tool_msg("final_answer", {"answer": "42", "sql": GOOD, "chart": {"type": "table"}})]
    ag, client = agent_with(cfg, schema, tmp_path, script, rules)
    res = ag.ask("q")
    assert res.ok and [k for k, _ in client.calls] == ["dry", "run"]
    assert "dry_run" in json.loads([m for m in ag.llm.seen[1] if m["role"] == "tool"][0]["content"])["error"]


def test_guard_block_counts_and_attempt_limit(cfg, schema, tmp_path):
    bad = f"DELETE FROM `{DS}.orders` WHERE TRUE"
    script = [tool_msg("dry_run", {"sql": bad}),
              tool_msg("dry_run", {"sql": bad + " AND 1=1"}),
              tool_msg("dry_run", {"sql": bad + " AND 2=2"}),
              tool_msg("dry_run", {"sql": GOOD}),  # 4th draft: over the limit of 3
              tool_msg("final_answer", {"answer": "can't", "sql": "", "chart": {"type": "table"}})]
    ag, client = agent_with(cfg, schema, tmp_path, script, [])
    res = ag.ask("delete cancelled orders")
    assert res.df is None and res.trace.guard_blocks == 3 and len(res.trace.attempts) == 3
    assert client.calls == []


def test_final_sql_never_run_is_executed(cfg, schema, tmp_path):
    rules = [("Brasil", pd.DataFrame({"n": [42]}), 1000)]
    script = [tool_msg("final_answer", {"answer": "42", "sql": GOOD, "chart": {"type": "table"}})]
    ag, _ = agent_with(cfg, schema, tmp_path, script, rules)
    res = ag.ask("q")
    assert res.df["n"][0] == 42 and len(res.trace.attempts) == 1


def test_text_reply_gets_nudged_then_step_limit(cfg, schema, tmp_path):
    script = [NS(content="I think it's 42", tool_calls=None)] * cfg.agent.max_steps
    ag, _ = agent_with(cfg, schema, tmp_path, script, [])
    res = ag.ask("q")
    assert res.df is None and "stopped after" in res.trace.error


def test_single_shot(cfg, schema, tmp_path):
    rules = [("Brasil", pd.DataFrame({"n": [42]}), 1000)]
    script = [NS(content=f"```sql\n{GOOD}\n```", tool_calls=None)]
    ag, _ = agent_with(cfg, schema, tmp_path, script, rules)
    res = ag.ask("q", mode="single_shot")
    assert res.df["n"][0] == 42 and res.trace.retries == 0


def test_extract_sql():
    assert extract_sql("here:\n```sql\nSELECT 1\n```") == "SELECT 1"
    assert extract_sql("SELECT 2") == "SELECT 2"


def test_system_prompt_has_schema_and_values(cfg, schema, tmp_path):
    ag, _ = agent_with(cfg, schema, tmp_path, [], [])
    p = ag.system_prompt("agent")
    assert f"`{DS}.users`" in p and "'Brasil'" in p and "dry_run" in p
