"""Summarise eval runs into results/report.md and results/summary.json.

  uv run python eval/report.py                 # every run in results/
  uv run python eval/report.py agent__llama-3.3-70b-versatile single_shot__llama-3.3-70b-versatile
"""
from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.common import RESULTS_DIR

CATS = ["aggregate", "join", "time_series", "window", "events", "tricky"]


def load_run(name: str) -> list[dict]:
    path = RESULTS_DIR / f"{name}.jsonl"
    return [json.loads(line) for line in path.open() if line.strip()]


def pct(x):
    return f"{100 * x:.0f}%"


def summarise(rows: list[dict]) -> dict:
    scored = [r for r in rows if "gold_error" not in r]
    n = len(scored)
    if not n:
        return {"n": 0}
    retried = [r for r in scored if r["retries"] > 0]
    secs = sorted(r["seconds"] for r in scored)
    llm = [r["llm_cost_usd"] for r in scored if r["llm_cost_usd"] is not None]
    return {
        "mode": scored[0]["mode"], "model": scored[0]["model"], "n": n,
        "gold_errors": len(rows) - n,
        "accuracy": sum(r["correct"] for r in scored) / n,
        "accuracy_lenient": sum(r["correct_lenient"] for r in scored) / n,
        "retry_rate": len(retried) / n,
        "mean_attempts": st.mean(r["attempts"] for r in scored),
        "recovery_rate": (sum(r["correct"] for r in retried) / len(retried)) if retried else None,
        "guard_blocks": sum(r["guard_blocks"] for r in scored),
        "errors": sum(bool(r["error"]) for r in scored),
        "p50_s": secs[n // 2], "p95_s": secs[min(n - 1, int(0.95 * n))],
        "tokens_per_q": st.mean(r["prompt_tokens"] + r["completion_tokens"] for r in scored),
        "gb_per_q": st.mean(sum(r["executed_bytes"]) for r in scored) / 1e9,
        "bq_cost_per_q": st.mean(r["bq_cost_usd"] for r in scored),
        "llm_cost_per_q": st.mean(llm) if llm else None,
        "by_category": {c: (sum(r["correct"] for r in scored if r["category"] == c),
                            sum(r["category"] == c for r in scored)) for c in CATS},
    }


def money(x):
    return "n/a" if x is None else f"${x:.5f}"


def main():
    names = sys.argv[1:] or sorted(p.stem for p in RESULTS_DIR.glob("*.jsonl"))
    runs = {n: load_run(n) for n in names}
    sums = {n: summarise(r) for n, r in runs.items()}
    sums = {n: s for n, s in sums.items() if s["n"]}
    if not sums:
        print("No scored results yet. Run eval/run_eval.py first.")
        return

    L = ["# Eval results: BigQuery analyst agent on thelook_ecommerce", "",
         "Execution accuracy = the agent's result set equals the gold query's result set (column names and "
         "order ignored, floats within 1e-4). Cost = BigQuery on-demand bytes (10 MB minimum per query) + "
         "LLM tokens at paid list price; actual cost on the free tiers was $0.", "",
         "| run | n | exec. accuracy | lenient | retry rate | mean attempts | recovered after retry | guard blocks "
         "| p50 / p95 s | tokens / q | GB scanned / q | BQ $ / q | LLM $ / q | total $ / q |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in sums.values():
        total = s["bq_cost_per_q"] + (s["llm_cost_per_q"] or 0)
        L.append(f"| {s['mode']} · `{s['model']}` | {s['n']} | **{pct(s['accuracy'])}** | "
                 f"{pct(s['accuracy_lenient'])} | {pct(s['retry_rate'])} | {s['mean_attempts']:.2f} | "
                 f"{'-' if s['recovery_rate'] is None else pct(s['recovery_rate'])} | {s['guard_blocks']} | "
                 f"{s['p50_s']:.1f} / {s['p95_s']:.1f} | {s['tokens_per_q']:,.0f} | {s['gb_per_q']:.3f} | "
                 f"{money(s['bq_cost_per_q'])} | {money(s['llm_cost_per_q'])} | {money(total)} |")
    L += ["", "## Accuracy by category", "", "| category | " + " | ".join(sums) + " |",
          "|---|" + "---|" * len(sums)]
    for c in CATS:
        cells = [f"{s['by_category'][c][0]}/{s['by_category'][c][1]}" for s in sums.values()]
        L.append(f"| {c} | " + " | ".join(cells) + " |")

    first = next(iter(sums))
    wrong = [r for r in runs[first] if "gold_error" not in r and not r["correct"]]
    rank = {"hard": 0, "medium": 1, "easy": 2}
    wrong.sort(key=lambda r: (rank.get(r["difficulty"], 3), -r["retries"]))
    if wrong:
        L += ["", f"## Failures worth reading ({first})", ""]
        for r in wrong[:5]:
            L += [f"### {r['id']}: {r['question']}", f"Why it failed: {r['reason']}"
                  f"{'; ' + r['error'] if r['error'] else ''}. Attempts: {r['statuses']}", "",
                  "Agent SQL:", "```sql", r["final_sql"] or "(none)", "```", "Gold SQL:", "```sql",
                  r["gold_sql"], "```", ""]
    gold_err = [r for rs in runs.values() for r in rs if "gold_error" in r]
    if gold_err:
        L += ["", "## Gold queries that failed (excluded)", ""] + \
             [f"- {r['id']}: {r['gold_error'][:200]}" for r in gold_err]

    (RESULTS_DIR / "report.md").write_text("\n".join(L) + "\n")
    (RESULTS_DIR / "summary.json").write_text(json.dumps(sums, indent=1, default=str))
    print("\n".join(L[:6 + len(sums)]))
    print(f"\nWrote {RESULTS_DIR / 'report.md'}")


if __name__ == "__main__":
    main()
