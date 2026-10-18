# BigQuery analyst agent

Ask a business question in plain English. The agent reads the schema, writes BigQuery SQL, **dry-runs it against a cost cap**, runs it, checks the result, **fixes its own errors**, and answers with a chart. It's read-only and measured on a 50-question gold set.

It works on any BigQuery dataset: change `dataset:` in `config.yaml` and rebuild the schema. The demo uses Google's public [`thelook_ecommerce`](https://console.cloud.google.com/marketplace/product/bigquery-public-data/thelook-ecommerce) dataset (orders, items, products, users, web events).

Everything here is free: open-weight models on Groq's free tier, the BigQuery sandbox (1 TB of queries a month), and open-source Python.

## Results

| run | exec. accuracy | retry rate | recovered after retry | GB scanned / q | total $ / q |
|---|---|---|---|---|---|
| single-shot (no tools) | _run eval_ | – | – | | |
| agent | _run eval_ | | | | |

Full table, accuracy per category and failure analysis: [`results/report.md`](results/report.md).
**Execution accuracy** means the agent's result set equals the gold query's result set. Column names and order are ignored and floats must match within 1e-4. The comparator is in [`eval/compare.py`](eval/compare.py).

## How it works

```mermaid
flowchart LR
    Q[Question] --> A[LLM agent]
    S[(schema.json<br/>columns, samples,<br/>enum values)] --> A
    G[glossary.md<br/>business definitions] --> A
    A -->|describe_table / sample_values| S
    A -->|dry_run| P{SQL guard<br/>sqlglot}
    P -->|blocked| A
    P --> D{BigQuery dry run<br/>bytes ≤ cap?}
    D -->|error / over cap| A
    D -->|ok| R[run_query<br/>maximum_bytes_billed]
    R -->|rows + stats + warnings| A
    A -->|final_answer| F[Answer + SQL + chart]
```

1. **Context.** [`schema.py`](src/bqagent/schema.py) caches columns, 3 sample rows per table and the values of low-cardinality text columns, so the model knows the data says `country = 'Brasil'`. It uses only BigQuery's free metadata APIs (0 bytes scanned). [`eval/glossary.md`](eval/glossary.md) pins business definitions ("revenue excludes cancelled and returned items").
2. **Loop.** [`agent.py`](src/bqagent/agent.py) uses OpenAI-style tool calling: `describe_table`, `sample_values`, `dry_run`, `run_query`, `final_answer`. It allows up to 3 SQL drafts and 8 steps. After each run the agent sees the row count, a preview, column stats and warnings (empty result, all-NULL columns) and decides whether to revise.
3. **Trace.** Every SQL attempt is recorded with its outcome (`guard_block`, `dry_run_error`, `over_cap`, `run_error`, `ok`), bytes and tokens. The eval metrics come straight from this trace.

## Guardrails

Three independent layers. Any one of them alone stops a write or a runaway query.

| layer | what | where |
|---|---|---|
| IAM | the service account has only `roles/bigquery.jobUser`: it can run queries, but it can't write anywhere | GCP |
| Parser | exactly one `SELECT`/`WITH` statement; DML, DDL, `MERGE`, `EXPORT`, `CALL` and scripting are rejected; every table must be in `allowed_datasets` | [`guard.py`](src/bqagent/guard.py) |
| Bytes cap | the dry run must come in under `bytes_cap`, and the real job carries `maximum_bytes_billed`, so BigQuery itself kills anything bigger | [`bq.py`](src/bqagent/bq.py) |

In code, `run_query` also refuses any SQL that hasn't passed a dry run with exactly that text, so the model can't skip the cost check. Every query is appended to `logs/audit.jsonl`.

## Run it

```bash
# 1. a personal GCP project (no billing = BigQuery sandbox) and a read-only service account
P=bq-agent-$RANDOM
gcloud projects create $P
gcloud services enable bigquery.googleapis.com --project=$P
gcloud iam service-accounts create bq-reader --project=$P
gcloud projects add-iam-policy-binding $P --role=roles/bigquery.jobUser \
  --member=serviceAccount:bq-reader@$P.iam.gserviceaccount.com
gcloud iam service-accounts keys create secrets/bq-reader.json --iam-account=bq-reader@$P.iam.gserviceaccount.com

# 2. config: a free key from console.groq.com
cp .env.example .env     # fill GROQ_API_KEY and GCP_PROJECT=$P

# 3. install, build the schema, ask
uv sync
uv run python -m bqagent.schema
uv run bqagent ask "Show monthly revenue for 2024" --chart chart.html
uv run streamlit run app.py
```

## Eval

```bash
uv run python eval/validate_gold.py                 # all 50 gold queries run, fit the cap, return rows
uv run python eval/run_eval.py --mode single_shot   # baseline: one SQL, no tools, no retries
uv run python eval/run_eval.py --mode agent         # full agent
uv run python eval/run_eval.py --mode agent --model openai/gpt-oss-120b
uv run python eval/report.py                        # -> results/report.md
```

- **Gold set:** [`eval/gold.yaml`](eval/gold.yaml) has 50 questions: 10 aggregate, 10 join, 10 time series, 8 window/ranking, 6 web-events funnel, and 6 "tricky" (business definitions, misspelled values, anti-joins).
- **Live comparison:** thelook is synthetic and regenerated, so expected results are never stored. Gold and agent SQL run side by side in the same eval run.
- **Resumable:** results are appended per question, so a free-tier rate limit just pauses the run. Rerun the same command to continue.
- **Cost per question:** BigQuery on-demand bytes (10 MB minimum per query) plus LLM tokens at paid list prices, both set in `config.yaml`. The actual spend on the free tiers is $0.

## Use your own data

Point `dataset` and `allowed_datasets` in `config.yaml` at your dataset and give the service account `roles/bigquery.dataViewer` on it. Then rerun `python -m bqagent.schema` and write a short `eval/glossary.md` with your business definitions.

## Tests

`uv run pytest` runs offline against a fake BigQuery client and a scripted fake LLM. It covers the guard (allowed and blocked SQL), the dry-run gate and bytes cap, the self-fix loop, the attempt limits, the comparator and the gold-set shape. CI runs the tests and ruff on every push.

## Layout

```
src/bqagent/   config · guard · bq · schema · llm · tools · agent · chart · cli
app.py         Streamlit UI
eval/          gold.yaml · glossary.md · compare.py · run_eval.py · report.py · validate_gold.py
tests/         offline unit tests
```
