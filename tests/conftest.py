import json
from types import SimpleNamespace as NS

import pandas as pd
import pytest

from bqagent.config import Config

DS = "bigquery-public-data.thelook_ecommerce"


@pytest.fixture
def cfg():
    return Config(gcp={"project": "test"}, dataset=DS, allowed_datasets=[DS], bytes_cap=1_000_000_000,
                  max_rows=100, llm={"base_url": "http://x", "model": "fake-model"},
                  agent={"max_steps": 8, "max_sql_attempts": 3})


class FakeJob:
    def __init__(self, df=None, nbytes=1000):
        self.df, self.total_bytes_processed, self.total_bytes_billed = df, nbytes, nbytes

    def result(self, timeout=None, max_results=None):
        return NS(to_dataframe=lambda create_bqstorage_client=False: self.df.head(max_results))


class FakeClient:
    """rules: list of (substring, df | Exception, bytes). First rule whose substring is in the SQL wins."""

    def __init__(self, rules):
        self.rules, self.calls = rules, []

    def query(self, sql, job_config=None):
        dry = bool(getattr(job_config, "dry_run", False))
        self.calls.append(("dry" if dry else "run", sql))
        for sub, out, nbytes in self.rules:
            if sub in sql:
                if isinstance(out, Exception):
                    raise out
                return FakeJob(None if dry else out, nbytes)
        raise RuntimeError("Unrecognized name: no fake rule")


@pytest.fixture
def schema():
    return {"dataset": DS, "tables": {
        "users": {"full_id": f"{DS}.users", "rows": 100, "bytes": 1e6,
                  "columns": [{"name": "id", "type": "INTEGER", "description": ""},
                              {"name": "country", "type": "STRING", "description": ""}],
                  "samples": [{"id": 1, "country": "Brasil"}], "enums": {"country": ["Brasil", "China"]}},
        "orders": {"full_id": f"{DS}.orders", "rows": 500, "bytes": 2e6,
                   "columns": [{"name": "order_id", "type": "INTEGER", "description": ""},
                               {"name": "user_id", "type": "INTEGER", "description": ""}],
                   "samples": [], "enums": {}}}}


def tool_msg(name, args, call_id="c1"):
    return NS(content=None, tool_calls=[NS(id=call_id, function=NS(name=name, arguments=json.dumps(args)))])


class FakeLLM:
    """Replays scripted assistant messages."""

    def __init__(self, script, model="fake-model"):
        self.script, self.model, self.seen = list(script), model, []
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0}

    def reset_usage(self):
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0}

    def chat(self, messages, tools=None):
        self.seen.append([dict(m) for m in messages])
        self.usage["calls"] += 1
        self.usage["prompt_tokens"] += 100
        self.usage["completion_tokens"] += 10
        return self.script.pop(0)


@pytest.fixture
def df_count():
    return pd.DataFrame({"orders": [42]})
