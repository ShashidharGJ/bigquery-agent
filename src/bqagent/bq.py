"""BigQuery access with guardrails.

Layer 1  IAM: the service account only has roles/bigquery.jobUser (no write access anywhere).
Layer 2  Parser: guard.check() before anything is sent.
Layer 3  Bytes cap: dry run must fit under bytes_cap, and the real job carries maximum_bytes_billed,
         so BigQuery itself kills anything bigger.
Plus: run() refuses SQL that has not passed a dry run with exactly that text.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from . import guard
from .config import ROOT, Config


@dataclass
class DryRun:
    ok: bool
    sql: str
    bytes_processed: int = 0
    error: str = ""
    status: str = "ok"  # ok | guard_block | dry_run_error | over_cap


@dataclass
class Result:
    ok: bool
    sql: str
    df: pd.DataFrame = field(default_factory=pd.DataFrame)
    bytes_processed: int = 0
    bytes_billed: int = 0
    truncated: bool = False
    error: str = ""
    status: str = "ok"  # ok | not_dry_run | guard_block | over_cap | run_error
    seconds: float = 0.0


def make_client(cfg: Config):
    from google.cloud import bigquery

    if cfg.gcp.credentials_file:
        return bigquery.Client.from_service_account_json(cfg.gcp.credentials_file, project=cfg.gcp.project,
                                                         location=cfg.gcp.location)
    return bigquery.Client(project=cfg.gcp.project or None, location=cfg.gcp.location)


def _norm(sql: str) -> str:
    return " ".join(sql.split()).rstrip(";").strip()


def _err(e: Exception) -> str:
    msg = getattr(e, "message", None) or str(e)
    return msg.split("\n\nLocation:")[0].split("\n\n-----")[0][:800]


def gb(n: int) -> str:
    return f"{n / 1e9:.3f} GB"


class BQ:
    def __init__(self, cfg: Config, client=None, audit_path: Path | None = None):
        self.cfg = cfg
        self.client = client if client is not None else make_client(cfg)
        self.audit_path = audit_path if audit_path is not None else ROOT / "logs" / "audit.jsonl"
        self._dry_ok: set[str] = set()

    # ---- public API -------------------------------------------------------------------------
    def dry_run(self, sql: str) -> DryRun:
        from google.cloud import bigquery

        sql = _norm(sql)
        try:
            guard.check(sql, self.cfg.allowed_datasets)
        except guard.GuardError as e:
            return self._log(DryRun(False, sql, error=str(e), status="guard_block"), "dry_run")
        try:
            job = self.client.query(sql, job_config=bigquery.QueryJobConfig(dry_run=True, use_query_cache=False))
            n = int(job.total_bytes_processed or 0)
        except Exception as e:
            return self._log(DryRun(False, sql, error=_err(e), status="dry_run_error"), "dry_run")
        if n > self.cfg.bytes_cap:
            return self._log(DryRun(False, sql, n, status="over_cap", error=(
                f"Query would scan {gb(n)}, over the {gb(self.cfg.bytes_cap)} cap. Select only the columns "
                f"you need and filter on dates/partitions.")), "dry_run")
        self._dry_ok.add(sql)
        return self._log(DryRun(True, sql, n), "dry_run")

    def run(self, sql: str, require_dry_run: bool = True) -> Result:
        """Execute a query. With require_dry_run=False (trusted gold SQL) the dry run happens here."""
        from google.cloud import bigquery

        sql = _norm(sql)
        if sql not in self._dry_ok:
            if require_dry_run:
                return self._log(Result(False, sql, status="not_dry_run",
                                        error="Call dry_run with this exact SQL before run_query."), "run")
            d = self.dry_run(sql)
            if not d.ok:
                return Result(False, sql, bytes_processed=d.bytes_processed, error=d.error, status=d.status)
        t0 = time.time()
        try:
            job = self.client.query(sql, job_config=bigquery.QueryJobConfig(
                maximum_bytes_billed=self.cfg.bytes_cap, use_query_cache=True))
            rows = job.result(timeout=self.cfg.query_timeout_s, max_results=self.cfg.max_rows + 1)
            df = rows.to_dataframe(create_bqstorage_client=False)
        except Exception as e:
            status = "over_cap" if "bytesBilledLimitExceeded" in str(e) else "run_error"
            return self._log(Result(False, sql, error=_err(e), status=status, seconds=time.time() - t0), "run")
        truncated = len(df) > self.cfg.max_rows
        return self._log(Result(True, sql, df.head(self.cfg.max_rows), int(job.total_bytes_processed or 0),
                                int(job.total_bytes_billed or 0), truncated, seconds=time.time() - t0), "run")

    # ---- audit log ---------------------------------------------------------------------------
    def _log(self, r, kind):
        try:
            self.audit_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.audit_path, "a") as f:
                f.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "kind": kind, "status": r.status,
                                    "bytes": r.bytes_processed, "error": r.error[:300], "sql": r.sql}) + "\n")
        except OSError:
            pass
        return r
