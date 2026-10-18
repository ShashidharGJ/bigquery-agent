"""Load config.yaml (with ${ENV_VAR} substitution) and .env."""
from __future__ import annotations

import os
import re
from pathlib import Path

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[2]


class GCP(BaseModel):
    project: str = ""
    credentials_file: str = ""
    location: str = "US"


class LLMCfg(BaseModel):
    base_url: str
    api_key_env: str = "GROQ_API_KEY"
    model: str
    compare_model: str = ""
    temperature: float = 0


class AgentCfg(BaseModel):
    max_steps: int = 8
    max_sql_attempts: int = 3


class Pricing(BaseModel):
    bq_usd_per_tib: float = 6.25
    bq_min_bytes_per_query: int = 10 * 1024 * 1024
    llm_usd_per_million_tokens: dict[str, list[float]] = {}


class EvalCfg(BaseModel):
    delay_s: float = 2


class Config(BaseModel):
    gcp: GCP
    dataset: str
    allowed_datasets: list[str]
    bytes_cap: int = 1_000_000_000
    max_rows: int = 1000
    query_timeout_s: int = 60
    llm: LLMCfg
    agent: AgentCfg = AgentCfg()
    pricing: Pricing = Pricing()
    eval: EvalCfg = EvalCfg()


def _expand(text: str) -> str:
    return re.sub(r"\$\{(\w+)\}", lambda m: os.environ.get(m.group(1), ""), text)


def load(path: str | Path | None = None) -> Config:
    load_dotenv(ROOT / ".env")
    path = Path(path or ROOT / "config.yaml")
    return Config(**yaml.safe_load(_expand(path.read_text())))
