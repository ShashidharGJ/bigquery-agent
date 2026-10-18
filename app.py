"""Streamlit UI:  uv run streamlit run app.py"""
from __future__ import annotations

import streamlit as st

from bqagent.agent import Agent
from bqagent.bq import BQ, gb
from bqagent.chart import make_chart
from bqagent.config import load
from bqagent.llm import LLM

EXAMPLES = [
    "Show monthly revenue for 2024.",
    "What were the top 5 product categories by revenue in 2024?",
    "How many orders were placed in 2024 by users from Brazil?",
    "What was the 2024 session conversion rate for each website traffic source?",
    "Which product category grew revenue the most from 2023 to 2024?",
]

st.set_page_config(page_title="BigQuery analyst agent", layout="wide")


@st.cache_resource
def get_agent(model: str):
    cfg = load()
    return Agent(cfg, BQ(cfg), LLM(cfg, model)), cfg


cfg0 = load()
with st.sidebar:
    st.header("Settings")
    model = st.selectbox("Model", [m for m in (cfg0.llm.model, cfg0.llm.compare_model) if m])
    mode = st.radio("Mode", ["agent", "single_shot"], help="single_shot = one SQL, no dry run or retries")
    st.header("Guardrails")
    st.markdown(f"""
- **Read-only IAM**: service account has only `bigquery.jobUser`
- **SQL parser**: one `SELECT`, no DML/DDL/scripting, tables only from `{', '.join(cfg0.allowed_datasets)}`
- **Bytes cap**: {gb(cfg0.bytes_cap)} per query, checked at dry run and enforced by BigQuery
- **Dry run first**: SQL must pass a dry run before it can run
- Max {cfg0.agent.max_sql_attempts} SQL drafts, {cfg0.agent.max_steps} steps per question""")
    st.header("Try")
    for q in EXAMPLES:
        if st.button(q, use_container_width=True):
            st.session_state["q"] = q

st.title("Ask your data")
st.caption(f"Dataset: `{cfg0.dataset}`")
question = st.text_input("Business question", key="q", placeholder=EXAMPLES[0])

if question:
    agent, cfg = get_agent(model)
    with st.spinner("Reading schema, writing SQL, checking cost..."):
        res = agent.ask(question, mode)
    t = res.trace
    if t.error:
        st.warning(t.error)
    st.subheader("Answer")
    st.write(t.answer or ("(single-shot mode returns the table only)" if mode == "single_shot" else "No answer."))
    if res.df is not None:
        chart = make_chart(res.df, t.chart)
        if chart is not None:
            st.altair_chart(chart, use_container_width=True)
        st.dataframe(res.df, use_container_width=True, hide_index=True)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("SQL attempts", len(t.attempts))
    c2.metric("Scanned", gb(t.bytes_processed))
    c3.metric("Tokens", f"{t.prompt_tokens + t.completion_tokens:,}")
    c4.metric("Seconds", t.seconds)
    with st.expander("SQL and trace", expanded=False):
        st.code(t.final_sql or "(none)", language="sql")
        for i, a in enumerate(t.attempts, 1):
            st.markdown(f"**Attempt {i}: `{a.status}`**, would scan {gb(a.dry_run_bytes)}"
                        + (f"  \n{a.error}" if a.error else ""))
            st.code(a.sql, language="sql")
        st.json(t.events)
