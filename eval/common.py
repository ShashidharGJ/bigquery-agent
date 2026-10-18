"""Shared eval helpers: gold set loading and cost maths."""
from __future__ import annotations

from pathlib import Path

import yaml

EVAL_DIR = Path(__file__).resolve().parent
RESULTS_DIR = EVAL_DIR.parent / "results"


def load_gold(path: Path = EVAL_DIR / "gold.yaml") -> list[dict]:
    items = yaml.safe_load(path.read_text())
    for it in items:
        it.setdefault("order_matters", False)
        it.setdefault("notes", "")
    ids = [it["id"] for it in items]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise ValueError(f"duplicate gold ids: {dupes}")
    return items


def bq_cost(bytes_per_query: list[int], pricing) -> float:
    """On-demand cost: each executed query billed at max(bytes, minimum)."""
    billed = sum(max(b, pricing.bq_min_bytes_per_query) for b in bytes_per_query)
    return billed / 2**40 * pricing.bq_usd_per_tib


def llm_cost(model: str, prompt_tokens: int, completion_tokens: int, pricing) -> float | None:
    p = pricing.llm_usd_per_million_tokens.get(model)
    if not p:
        return None
    return (prompt_tokens * p[0] + completion_tokens * p[1]) / 1e6
