import datetime as dt

import pandas as pd

from eval.compare import compare


def test_names_and_column_order_ignored():
    g = pd.DataFrame({"category": ["a", "b"], "revenue": [10.0, 20.0]})
    p = pd.DataFrame({"rev": [20.0, 10.0], "cat": ["b", "a"]})
    assert compare(g, p)[0]


def test_float_tolerance_and_int_vs_float():
    assert compare(pd.DataFrame({"x": [1 / 3]}), pd.DataFrame({"y": [0.33334]}))[0]
    assert compare(pd.DataFrame({"x": [3]}), pd.DataFrame({"y": [3.0]}))[0]
    assert not compare(pd.DataFrame({"x": [0.5]}), pd.DataFrame({"y": [50.0]}))[0]  # % vs fraction


def test_order_matters():
    g = pd.DataFrame({"m": [1, 2, 3]})
    p = pd.DataFrame({"m": [3, 2, 1]})
    assert compare(g, p)[0]
    assert not compare(g, p, order_matters=True)[0]


def test_extra_columns_strict_vs_lenient():
    g = pd.DataFrame({"name": ["a"], "rev": [1.0]})
    p = pd.DataFrame({"id": [7], "name": ["a"], "rev": [1.0]})
    assert not compare(g, p)[0]
    assert compare(g, p, lenient=True)[0]


def test_dates_months_and_timestamps():
    g = pd.DataFrame({"month": [dt.date(2024, 1, 1), dt.date(2024, 2, 1)], "v": [1, 2]})
    assert compare(g, pd.DataFrame({"m": ["2024-01", "2024-02"], "v": [1, 2]}))[0]
    assert compare(g, pd.DataFrame({"m": pd.to_datetime(["2024-01-01", "2024-02-01"]), "v": [1, 2]}))[0]
    assert compare(g, pd.DataFrame({"m": ["2024-01-01T00:00:00+00:00", "2024-02-01T00:00:00"], "v": [1, 2]}))[0]


def test_row_alignment_checked():
    g = pd.DataFrame({"k": ["a", "b"], "v": [1, 2]})
    p = pd.DataFrame({"k": ["a", "b"], "v": [2, 1]})  # same column multisets, wrong pairing
    assert not compare(g, p)[0]


def test_duplicate_columns_need_backtracking():
    g = pd.DataFrame({"a": [1, 2], "b": [2, 1]})
    p = pd.DataFrame({"x": [2, 1], "y": [1, 2]})
    assert compare(g, p)[0]


def test_nulls_and_missing_prediction():
    g = pd.DataFrame({"x": [None, 1.0]})
    assert compare(g, pd.DataFrame({"x": [1.0, float("nan")]}))[0]
    assert not compare(g, None)[0]
    assert not compare(g, pd.DataFrame({"x": [1.0]}))[0]


def test_empty_results():
    assert compare(pd.DataFrame({"x": []}), pd.DataFrame({"y": []}))[0]
