"""Chart spec from the agent + result dataframe -> Altair (Vega-Lite) chart, or None for a table."""
from __future__ import annotations

import pandas as pd


def _col(df: pd.DataFrame, name: str | None) -> str | None:
    if not name:
        return None
    if name in df.columns:
        return name
    low = {c.lower(): c for c in df.columns}
    return low.get(name.lower())


def make_chart(df: pd.DataFrame | None, spec: dict | None):
    import altair as alt

    if df is None or df.empty or not spec or spec.get("type") in (None, "table") or len(df.columns) < 2:
        return None
    x, y, color = _col(df, spec.get("x")), _col(df, spec.get("y")), _col(df, spec.get("color"))
    if not x or not y or not pd.api.types.is_numeric_dtype(df[y]):
        num = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
        if not num:
            return None
        y = y if y in num else num[-1]
        x = x if x and x != y else next(c for c in df.columns if c != y)
    d = df.copy()
    for c in d.columns:  # dates from BigQuery arrive as dbdate/object; make them real datetimes
        if str(d[c].dtype) in ("dbdate", "object") and c == x:
            try:
                d[c] = pd.to_datetime(d[c])
            except (ValueError, TypeError):
                pass
    xtype = "T" if pd.api.types.is_datetime64_any_dtype(d[x]) else \
        ("Q" if pd.api.types.is_numeric_dtype(d[x]) and spec.get("type") == "scatter" else "O")
    if xtype == "O":
        d[x] = d[x].astype(str)
    enc = {"x": alt.X(f"{x}:{xtype}", sort=None if xtype != "O" or spec["type"] == "line" else "-y"),
           "y": alt.Y(f"{y}:Q"), "tooltip": list(d.columns)}
    if color:
        enc["color"] = alt.Color(f"{color}:N")
    base = alt.Chart(d.head(200))
    mark = {"bar": base.mark_bar(), "line": base.mark_line(point=True), "scatter": base.mark_circle(size=60)}
    return mark.get(spec["type"], base.mark_bar()).encode(**enc).properties(height=320)
