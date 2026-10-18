from collections import Counter

import pandas as pd

from bqagent.chart import make_chart
from bqagent.config import Pricing
from bqagent.guard import check
from eval.common import bq_cost, load_gold

DS = "bigquery-public-data.thelook_ecommerce"


def test_gold_set_shape():
    items = load_gold()
    assert len(items) == 50
    assert Counter(i["category"] for i in items) == {"aggregate": 10, "join": 10, "time_series": 10,
                                                     "window": 8, "events": 6, "tricky": 6}


def test_every_gold_query_passes_the_guard():
    for it in load_gold():
        assert check(it["gold_sql"], [DS]), it["id"]


def test_bq_cost_minimum_billing():
    p = Pricing(bq_usd_per_tib=6.25, bq_min_bytes_per_query=10 * 2**20)
    assert bq_cost([0], p) == bq_cost([1], p) == 10 * 2**20 / 2**40 * 6.25
    assert abs(bq_cost([2**40], p) - 6.25) < 1e-9


def test_chart_builds_and_falls_back():
    df = pd.DataFrame({"month": pd.to_datetime(["2024-01-01", "2024-02-01"]), "revenue": [1.0, 2.0]})
    assert make_chart(df, {"type": "line", "x": "month", "y": "revenue"}) is not None
    assert make_chart(df, {"type": "bar", "x": "MONTH", "y": "nope"}) is not None  # repaired
    assert make_chart(df, {"type": "table"}) is None
    assert make_chart(pd.DataFrame({"n": [1]}), {"type": "bar", "x": "n", "y": "n"}) is None
