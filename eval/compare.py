"""Execution accuracy: does the agent's result equal the gold result?

- Column names and column order are ignored (columns are matched by their values).
- Floats match within a relative tolerance (default 1e-4); ints and floats compare as numbers.
- Dates/timestamps at midnight compare as dates; 'YYYY-MM' strings count as the 1st of the month.
- Rows are compared as a multiset unless order_matters.
- strict: same number of columns. lenient: the prediction may have extra columns.
"""
from __future__ import annotations

import datetime as dt
import decimal
import math
import re

import pandas as pd

REL_TOL = 1e-4
_MIDNIGHT = re.compile(r"^(\d{4}-\d{2}-\d{2})[T ]00:00:00(\.0+)?(Z|[+-]00:?00)?$")


def norm(v):
    if v is None or v is pd.NaT:
        return None
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(v, bool):
        return float(v)
    if isinstance(v, (int, float, decimal.Decimal)) or hasattr(v, "dtype") and getattr(v.dtype, "kind", "") in "iuf":
        return float(v)
    if isinstance(v, (pd.Timestamp, dt.datetime)):
        ts = pd.Timestamp(v)
        return ts.date().isoformat() if ts == ts.normalize() else ts.isoformat()
    if isinstance(v, dt.date):
        return v.isoformat()
    s = str(v).strip()
    if re.fullmatch(r"\d{4}-\d{2}", s):
        return s + "-01"
    m = _MIDNIGHT.match(s)
    return m.group(1) if m else s


def _eq(a, b, tol=REL_TOL) -> bool:
    if isinstance(a, float) and isinstance(b, float):
        return math.isclose(a, b, rel_tol=tol, abs_tol=1e-9)
    return a == b


def _key(v):
    if v is None:
        return (0, 0.0, "")
    if isinstance(v, float):
        return (1, float(f"{v:.6g}"), "")
    return (2, 0.0, str(v))


def _columns(df: pd.DataFrame) -> list[list]:
    return [[norm(v) for v in df.iloc[:, i].tolist()] for i in range(df.shape[1])]


def _same(xs: list, ys: list, ordered: bool) -> bool:
    if len(xs) != len(ys):
        return False
    if not ordered:
        xs, ys = sorted(xs, key=_key), sorted(ys, key=_key)
    return all(_eq(a, b) for a, b in zip(xs, ys))


def _rows_match(gold_cols, pred_cols, mapping, ordered) -> bool:
    g = list(zip(*gold_cols)) if gold_cols else []
    p = list(zip(*[pred_cols[j] for j in mapping])) if mapping else []
    if not ordered:
        g, p = sorted(g, key=lambda r: tuple(map(_key, r))), sorted(p, key=lambda r: tuple(map(_key, r)))
    return len(g) == len(p) and all(all(_eq(a, b) for a, b in zip(rg, rp)) for rg, rp in zip(g, p))


def compare(gold: pd.DataFrame, pred: pd.DataFrame | None, order_matters: bool = False,
            lenient: bool = False) -> tuple[bool, str]:
    if pred is None:
        return False, "no result"
    if len(gold) != len(pred):
        return False, f"row count {len(pred)} != gold {len(gold)}"
    if pred.shape[1] < gold.shape[1] or (not lenient and pred.shape[1] != gold.shape[1]):
        return False, f"column count {pred.shape[1]} != gold {gold.shape[1]}"
    if len(gold) == 0:
        return True, "both empty"
    gc, pc = _columns(gold), _columns(pred)
    cands = [[j for j in range(len(pc)) if _same(gc[i], pc[j], order_matters)] for i in range(len(gc))]
    missing = [gold.columns[i] for i, c in enumerate(cands) if not c]
    if missing:
        return False, f"no matching column for gold {missing}"

    def search(i, used):  # backtracking over candidate columns (few columns, so this is cheap)
        if i == len(gc):
            return used if _rows_match(gc, pc, used, order_matters) else None
        for j in cands[i]:
            if j not in used and (r := search(i + 1, used + [j])) is not None:
                return r
        return None

    return (True, "match") if search(0, []) is not None else (False, "columns match but rows don't line up")
