"""Check every gold query: runs, under the bytes cap, returns rows. Prints a preview to eyeball.

  uv run python eval/validate_gold.py [--ids agg01,join08]
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bqagent.bq import BQ, gb
from bqagent.config import load
from eval.common import load_gold


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids")
    args = ap.parse_args()
    items = load_gold()
    print("questions per category:", dict(Counter(i["category"] for i in items)), "total", len(items))
    if args.ids:
        items = [i for i in items if i["id"] in set(args.ids.split(","))]

    cfg = load()
    bq = BQ(cfg)
    bad, total_bytes = [], 0
    for it in items:
        r = bq.run(it["gold_sql"], require_dry_run=False)
        total_bytes += r.bytes_processed
        problem = r.error if not r.ok else ("EMPTY RESULT" if r.df.empty else "")
        if problem:
            bad.append(it["id"])
        preview = "" if r.df.empty else r.df.head(3).to_string(index=False, max_colwidth=30).replace("\n", " | ")
        print(f"{'FAIL' if problem else 'ok  '} {it['id']:<7} rows={len(r.df):<5} scanned={gb(r.bytes_processed)}  "
              f"{problem[:150] or preview[:150]}")
    print(f"\n{len(items) - len(bad)}/{len(items)} ok, total scanned {gb(total_bytes)}")
    if bad:
        print("failed:", ", ".join(bad))
        sys.exit(1)


if __name__ == "__main__":
    main()
