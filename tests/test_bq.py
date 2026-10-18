import pandas as pd

from bqagent.bq import BQ
from tests.conftest import DS, FakeClient

SQL = f"SELECT COUNT(*) AS n FROM `{DS}.orders`"


def make(cfg, tmp_path, rules):
    client = FakeClient(rules)
    return BQ(cfg, client=client, audit_path=tmp_path / "audit.jsonl"), client


def test_run_requires_dry_run(cfg, tmp_path):
    bq, client = make(cfg, tmp_path, [("orders", pd.DataFrame({"n": [1]}), 1000)])
    r = bq.run(SQL)
    assert not r.ok and r.status == "not_dry_run" and client.calls == []
    assert bq.dry_run(SQL).ok
    r = bq.run(SQL + " ;")  # whitespace / trailing semicolon normalised
    assert r.ok and r.df["n"][0] == 1


def test_over_cap_blocked_at_dry_run(cfg, tmp_path):
    bq, client = make(cfg, tmp_path, [("orders", pd.DataFrame(), cfg.bytes_cap + 1)])
    d = bq.dry_run(SQL)
    assert not d.ok and d.status == "over_cap" and "cap" in d.error
    assert all(kind == "dry" for kind, _ in client.calls)  # never executed


def test_guard_block_never_reaches_bigquery(cfg, tmp_path):
    bq, client = make(cfg, tmp_path, [])
    d = bq.dry_run(f"DELETE FROM `{DS}.orders` WHERE TRUE")
    assert d.status == "guard_block" and client.calls == []
    assert (tmp_path / "audit.jsonl").read_text().count("guard_block") == 1


def test_dry_run_error_text_returned(cfg, tmp_path):
    bq, _ = make(cfg, tmp_path, [("orders", RuntimeError("Unrecognized name: revenue at [1:8]"), 0)])
    d = bq.dry_run(SQL)
    assert d.status == "dry_run_error" and "Unrecognized name" in d.error


def test_trusted_run_dry_runs_itself(cfg, tmp_path):
    bq, client = make(cfg, tmp_path, [("orders", pd.DataFrame({"n": [5]}), 1000)])
    r = bq.run(SQL, require_dry_run=False)
    assert r.ok and [k for k, _ in client.calls] == ["dry", "run"]


def test_row_cap(cfg, tmp_path):
    bq, _ = make(cfg, tmp_path, [("orders", pd.DataFrame({"n": range(500)}), 1000)])
    r = bq.run(SQL, require_dry_run=False)
    assert r.truncated and len(r.df) == cfg.max_rows
