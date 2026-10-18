"""Command line:  uv run bqagent ask "Monthly revenue in 2024" [--mode single_shot] [--chart out.html]"""
from __future__ import annotations

import argparse
import json

from .agent import Agent
from .bq import BQ, gb
from .chart import make_chart
from .config import load
from .llm import LLM


def build(model: str | None = None) -> Agent:
    cfg = load()
    return Agent(cfg, BQ(cfg), LLM(cfg, model))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="bqagent")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ask", help="ask a question in plain English")
    a.add_argument("question")
    a.add_argument("--mode", choices=["agent", "single_shot"], default="agent")
    a.add_argument("--model")
    a.add_argument("--chart", help="save the chart as HTML here")
    a.add_argument("--json", action="store_true", help="print the full trace as JSON")
    args = ap.parse_args(argv)

    res = build(args.model).ask(args.question, args.mode)
    t = res.trace
    if args.json:
        print(json.dumps(t.to_dict(), indent=2, default=str))
        return
    print(f"\n{t.answer or '(no answer text)'}\n")
    if res.df is not None:
        print(res.df.head(20).to_string(index=False), "\n")
    print("SQL:\n" + (t.final_sql or "(none)") + "\n")
    for i, at in enumerate(t.attempts, 1):
        print(f"  attempt {i}: {at.status:<14} scanned {gb(at.bytes_processed)}  {at.error[:120]}")
    print(f"\n{t.steps} steps, {t.retries} retries, {t.prompt_tokens + t.completion_tokens} tokens, "
          f"{t.seconds}s{'  ERROR: ' + t.error if t.error else ''}")
    if args.chart:
        ch = make_chart(res.df, t.chart)
        if ch is not None:
            ch.save(args.chart)
            print(f"Chart saved to {args.chart}")


if __name__ == "__main__":
    main()
