import pytest

from bqagent.guard import GuardError, check

DS = "bigquery-public-data.thelook_ecommerce"
A = [DS]

ALLOWED = [
    f"SELECT COUNT(*) FROM `{DS}.orders`",
    "SELECT COUNT(*) FROM `bigquery-public-data`.thelook_ecommerce.orders",
    f"WITH m AS (SELECT user_id FROM `{DS}.orders`) SELECT * FROM m",
    f"SELECT 1 FROM `{DS}.orders` UNION ALL SELECT 2 FROM `{DS}.users`",
    f"SELECT x FROM `{DS}.orders`, UNNEST([1, 2]) AS x",
    f"SELECT * FROM (SELECT id FROM `{DS}.users`) t",
    f"SELECT COUNT(*) FROM `{DS}.orders`;",
]

BLOCKED = {
    f"DELETE FROM `{DS}.orders` WHERE TRUE": "read-only",
    "CREATE TABLE `p.d.t` AS SELECT 1": "read-only",
    "DROP TABLE `p.d.t`": "read-only",
    "INSERT INTO `p.d.t` VALUES (1)": "read-only",
    f"UPDATE `{DS}.orders` SET status = 'x' WHERE TRUE": "read-only",
    "MERGE `p.d.t` T USING `p.d.s` S ON T.id = S.id WHEN MATCHED THEN DELETE": "read-only",
    f"EXPORT DATA OPTIONS(uri='gs://b/*') AS SELECT 1 FROM `{DS}.orders`": "read-only",
    "CALL `p.d.proc`()": "read-only",
    f"SELECT 1 FROM `{DS}.orders`; DROP TABLE x": "one statement",
    "SELECT * FROM `bigquery-public-data.samples.shakespeare`": "outside the allowed",
    "SELECT * FROM orders": "fully-qualified",
    f"SELECT * FROM `{DS}.INFORMATION_SCHEMA.COLUMNS`": "INFORMATION_SCHEMA",
    "SELECT * FROM `bigquery-public-data`.thelook_ecommerce.INFORMATION_SCHEMA.TABLES": "INFORMATION_SCHEMA",
    "SELECT 1": "no table",
    "SELEC 1 FRM": "parsed",
    "": "Empty",
}


@pytest.mark.parametrize("sql", ALLOWED)
def test_allowed(sql):
    assert check(sql, A)


@pytest.mark.parametrize("sql,why", BLOCKED.items())
def test_blocked(sql, why):
    with pytest.raises(GuardError, match=why):
        check(sql, A)


def test_returns_tables():
    assert check(f"SELECT 1 FROM `{DS}.orders` o JOIN `{DS}.users` u ON o.user_id = u.id", A) == [
        f"{DS}.orders", f"{DS}.users"]
