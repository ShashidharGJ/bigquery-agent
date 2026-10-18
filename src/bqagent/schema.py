"""Build and render the schema context the agent sees.

Uses only BigQuery's metadata and list-rows APIs (free: no query bytes billed):
  tables, columns + descriptions, row counts, 3 sample rows, and the values of low-cardinality
  text columns (from a 2,000-row sample), so the model knows e.g. country = 'Brasil'.

Run once per dataset:  uv run python -m bqagent.schema
"""
from __future__ import annotations

import datetime as dt
import decimal
import json
from pathlib import Path

from .config import ROOT, Config

SCHEMA_PATH = ROOT / "data" / "schema.json"
ENUM_MAX = 25        # a text column with at most this many distinct values in the sample counts as an enum
SAMPLE_ROWS = 2000


def _jsonable(v):
    if isinstance(v, (dt.date, dt.datetime, dt.time)):
        return v.isoformat()
    if isinstance(v, decimal.Decimal):
        return float(v)
    if isinstance(v, bytes):
        return v.hex()[:20]
    return v


def build(cfg: Config, client) -> dict:
    project, dataset = cfg.dataset.split(".", 1)
    out = {"dataset": cfg.dataset, "built": dt.date.today().isoformat(), "tables": {}}
    for item in client.list_tables(f"{project}.{dataset}"):
        t = client.get_table(item.reference)
        fields = [f for f in t.schema if f.field_type not in ("RECORD", "STRUCT")]
        cols = [{"name": f.name, "type": f.field_type, "description": f.description or ""} for f in fields]
        plain = [f for f in fields if f.field_type not in ("GEOGRAPHY", "BYTES", "JSON")]
        samples = [{k: _jsonable(v) for k, v in r.items()}
                   for r in client.list_rows(t, selected_fields=plain, max_results=3)]
        text = [f for f in fields if f.field_type == "STRING"]
        enums = {}
        if text:
            seen: dict[str, dict] = {f.name: {} for f in text}
            for r in client.list_rows(t, selected_fields=text, max_results=SAMPLE_ROWS):
                for f in text:
                    v = r[f.name]
                    if v is not None and len(seen[f.name]) <= ENUM_MAX:
                        seen[f.name][v] = seen[f.name].get(v, 0) + 1
            for name, counts in seen.items():
                if 0 < len(counts) <= ENUM_MAX and sum(counts.values()) >= 2 * len(counts):
                    enums[name] = sorted(counts, key=lambda k: -counts[k])
        out["tables"][t.table_id] = {"full_id": f"{project}.{dataset}.{t.table_id}", "rows": t.num_rows,
                                     "bytes": t.num_bytes, "columns": cols, "samples": samples, "enums": enums}
    return out


def save(schema: dict, path: Path = SCHEMA_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(schema, indent=1, default=str))


def load(path: Path = SCHEMA_PATH) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run `uv run python -m bqagent.schema` first")
    return json.loads(path.read_text())


def render(schema: dict) -> str:
    """Compact schema text for the system prompt."""
    lines = []
    for t in schema["tables"].values():
        lines.append(f"\nTABLE `{t['full_id']}`  ({t['rows']:,} rows, {t['bytes'] / 1e6:,.0f} MB)")
        for c in t["columns"]:
            extra = f" -- {c['description']}" if c["description"] else ""
            if c["name"] in t["enums"]:
                vals = t["enums"][c["name"]]
                extra += f"  values: {', '.join(map(repr, vals[:15]))}{' ...' if len(vals) > 15 else ''}"
            lines.append(f"  {c['name']} {c['type']}{extra}")
    return "\n".join(lines).strip()


def describe(schema: dict, table: str) -> dict:
    key = table.split(".")[-1].strip("`")
    t = schema["tables"].get(key)
    if not t:
        return {"error": f"Unknown table {table!r}. Tables: {', '.join(schema['tables'])}"}
    return {"table": t["full_id"], "rows": t["rows"], "columns": t["columns"], "sample_rows": t["samples"],
            "enum_values": t["enums"]}


def main():
    from .bq import make_client
    from .config import load as load_cfg

    cfg = load_cfg()
    s = build(cfg, make_client(cfg))
    save(s)
    print(render(s))
    print(f"\nSaved {SCHEMA_PATH} ({len(s['tables'])} tables)")


if __name__ == "__main__":
    main()
