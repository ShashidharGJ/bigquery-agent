"""Run the gold set through the agent and score it. Resumable: rerun the same command to continue.

  uv run python eval/run_eval.py --mode agent
  uv run python eval/run_eval.py --mode single_shot
  uv run python eval/run_eval.py --mode agent --model openai/gpt-oss-120b
  uv run python eval/run_eval.py --mode agent --ids agg01,join08 --run smoke
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bqagent.agent import Agent
from bqagent.bq import BQ
from bqagent.config import load
from bqagent.llm import LLM
from eval.common import RESULTS_DIR, bq_cost, llm_cost, load_gold
from eval.compare import compare


def score_one(item: dict, agent: Agent, bq: BQ, mode: str, pricing) -> dict:
    row = {"id": item["id"], "category": item["category"], "difficulty": item["difficulty"],
           "question": item["question"], "mode": mode, "model": agent.llm.model,
           "gold_sql": item["gold_sql"].strip(), "ts": time.strftime("%Y-%m-%dT%H:%M:%S")}
    gold = bq.run(item["gold_sql"], require_dry_run=False)
    if not gold.ok:  # broken gold query: excluded from scoring, fix it with validate_gold.py
        return row | {"gold_error": gold.error}
    ans = agent.ask(item["question"], mode)
    t = ans.trace
    strict, reason = compare(gold.df, ans.df, item["order_matters"])
    lenient, _ = compare(gold.df, ans.df, item["order_matters"], lenient=True)
    executed = [a.bytes_processed for a in t.attempts if a.status == "ok"]
    return row | {
        "correct": strict, "correct_lenient": lenient, "reason": reason,
        "attempts": len(t.attempts), "retries": t.retries, "guard_blocks": t.guard_blocks,
        "statuses": [a.status for a in t.attempts], "steps": t.steps, "seconds": t.seconds,
        "prompt_tokens": t.prompt_tokens, "completion_tokens": t.completion_tokens, "llm_calls": t.llm_calls,
        "executed_bytes": executed, "bq_cost_usd": bq_cost(executed, pricing),
        "llm_cost_usd": llm_cost(agent.llm.model, t.prompt_tokens, t.completion_tokens, pricing),
        "final_sql": t.final_sql, "answer": t.answer, "error": t.error,
        "gold_rows": len(gold.df), "pred_rows": None if ans.df is None else len(ans.df)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["agent", "single_shot"], default="agent")
    ap.add_argument("--model", help="override llm.model from config.yaml")
    ap.add_argument("--run", help="run name (default: <mode>__<model>)")
    ap.add_argument("--ids", help="comma-separated question ids")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--fresh", action="store_true", help="discard previous results of this run")
    args = ap.parse_args()

    cfg = load()
    model = args.model or cfg.llm.model
    run = args.run or f"{args.mode}__{re.sub(r'[^A-Za-z0-9.-]+', '-', model)}"
    out = RESULTS_DIR / f"{run}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.fresh and out.exists():
        out.unlink()
    done = {json.loads(line)["id"] for line in out.open()} if out.exists() else set()

    items = load_gold()
    if args.ids:
        want = set(args.ids.split(","))
        items = [i for i in items if i["id"] in want]
    items = [i for i in items if i["id"] not in done][: args.limit]
    print(f"run {run}: {len(done)} done, {len(items)} to go -> {out}")

    bq = BQ(cfg)
    agent = Agent(cfg, bq, LLM(cfg, model))
    for n, item in enumerate(items, 1):
        row = score_one(item, agent, bq, args.mode, cfg.pricing)
        with out.open("a") as f:
            f.write(json.dumps(row, default=str) + "\n")
        mark = "GOLD-ERR" if "gold_error" in row else ("OK " if row["correct"] else "BAD")
        print(f"[{n}/{len(items)}] {mark} {item['id']:<7} attempts={row.get('attempts', '-')} "
              f"{row.get('seconds', '-')}s  {row.get('reason') or row.get('gold_error', '')[:80]}"
              f"{'  ERROR ' + row['error'][:80] if row.get('error') else ''}")
        if row.get("error", "").startswith("RateLimitError"):
            print("Rate limit reached: stopping. Rerun the same command later to continue.")
            break
        time.sleep(cfg.eval.delay_s)


if __name__ == "__main__":
    main()
