"""Part B — Task 4: Reconcile SQLite outputs against pandas and DuckDB, copy subscriber_features.csv,
record unpaged q01 row count, and time SQLite vs pandas vs DuckDB on q07 and q08.

Rounding note: SQL rounds a half away from zero while pandas rounds it to the even digit
(round-half-to-even), so the two engines can differ by 0.01 on an exact half (for example,
S1861 in q08 is -15.63 in SQLite versus -15.62 in pandas, where abs(-15.63 - -15.62) is
0.010000000000001563 in binary floating point). Numeric columns are therefore compared with
abs(a - b) <= 0.01 + 1e-9.
"""
import os
import re
import shutil
import sqlite3
import time
import duckdb
import numpy as np
import pandas as pd

TOL = 0.01 + 1e-9


def frames_match(df_sql, df_other):
    """Compare two DataFrames column by column within 0.01 + 1e-9 on numeric columns."""
    if df_sql.shape != df_other.shape or list(df_sql.columns) != list(df_other.columns):
        return False
    for col in df_sql.columns:
        s1 = df_sql[col]
        s2 = df_other[col]
        if pd.api.types.is_numeric_dtype(s1) and pd.api.types.is_numeric_dtype(s2):
            a = s1.to_numpy(dtype=float)
            b = s2.to_numpy(dtype=float)
            nan_mask = np.isnan(a) & np.isnan(b)
            close_mask = np.abs(a - b) <= TOL
            if not np.all(nan_mask | close_mask):
                return False
        else:
            if not (s1.fillna("").astype(str).reset_index(drop=True) == s2.fillna("").astype(str).reset_index(drop=True)).all():
                return False
    return True


def pandas_q02(plans, subscribers):
    m = subscribers.merge(plans, on="plan_id", how="inner")
    g = m.groupby("plan_id", as_index=False).agg(
        subscribers=("subscriber_id", "count"),
        avg_charges_inr=("monthly_charges_inr", "mean"),
        churn_sum=("churned", "sum"),
    )
    g["avg_charges_inr"] = g["avg_charges_inr"].round(2)
    g["churn_rate_pct"] = (100.0 * g["churn_sum"] / g["subscribers"]).round(2)
    return g[["plan_id", "subscribers", "avg_charges_inr", "churn_rate_pct"]].sort_values("plan_id").reset_index(drop=True)


def pandas_q03(plans, subscribers):
    m = plans[["plan_id", "plan_name"]].merge(subscribers[["plan_id", "subscriber_id"]], on="plan_id", how="left")
    g = m.groupby(["plan_id", "plan_name"], as_index=False)["subscriber_id"].count().rename(
        columns={"subscriber_id": "subscribers"}
    )
    return g.sort_values("plan_id").reset_index(drop=True)


def pandas_q05(tickets):
    billing_set = set(tickets.loc[tickets["category"] == "billing", "subscriber_id"])
    router_set = set(tickets.loc[tickets["category"] == "router", "subscriber_id"])
    return pd.DataFrame([{
        "n_union_all": len(billing_set) + len(router_set),
        "n_union": len(billing_set | router_set),
        "n_intersect": len(billing_set & router_set),
        "n_billing_only": len(billing_set - router_set),
    }])


def pandas_q07(subscribers):
    df = subscribers[["city", "subscriber_id", "monthly_charges_inr"]].copy()
    df = df.sort_values(
        ["city", "monthly_charges_inr", "subscriber_id"], ascending=[True, False, True]
    ).reset_index(drop=True)
    df["row_num"] = df.groupby("city").cumcount() + 1
    df["rnk"] = df.groupby("city")["monthly_charges_inr"].rank(method="min", ascending=False).astype(int)
    df["dense_rnk"] = df.groupby("city")["monthly_charges_inr"].rank(method="dense", ascending=False).astype(int)
    df["city_avg_charges_inr"] = df.groupby("city")["monthly_charges_inr"].transform("mean").round(2)
    out = df.loc[
        df["row_num"] <= 3,
        ["city", "subscriber_id", "monthly_charges_inr", "row_num", "rnk", "dense_rnk", "city_avg_charges_inr"],
    ]
    return out.reset_index(drop=True)


def pandas_q08(monthly_usage):
    u = monthly_usage.sort_values(["subscriber_id", "month"]).copy()
    u["usage_sep_gb"] = u.groupby("subscriber_id")["data_gb"].shift(1)
    u["usage_3m_avg_gb"] = u.groupby("subscriber_id")["data_gb"].transform(
        lambda s: s.rolling(3, min_periods=1).mean()
    )
    oct_u = u.loc[u["month"] == "2026-10"].copy()
    oct_u["usage_oct_gb"] = oct_u["data_gb"]
    oct_u["usage_change_pct"] = (
        100.0 * (oct_u["usage_oct_gb"] - oct_u["usage_sep_gb"]) / oct_u["usage_sep_gb"]
    ).round(2)
    oct_u["usage_3m_avg_gb"] = oct_u["usage_3m_avg_gb"].round(2)
    return (
        oct_u[["subscriber_id", "usage_oct_gb", "usage_sep_gb", "usage_change_pct", "usage_3m_avg_gb"]]
        .sort_values("subscriber_id")
        .reset_index(drop=True)
    )


def duckdb_q07(subscribers):
    con = duckdb.connect()
    con.register("subscribers", subscribers)
    df = con.execute("""
        WITH ranked AS (
            SELECT
                city,
                subscriber_id,
                monthly_charges_inr,
                ROW_NUMBER() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC, subscriber_id ASC) AS row_num,
                RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS rnk,
                DENSE_RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS dense_rnk,
                ROUND(AVG(monthly_charges_inr) OVER (PARTITION BY city), 2) AS city_avg_charges_inr
            FROM subscribers
        )
        SELECT
            city,
            subscriber_id,
            monthly_charges_inr,
            row_num,
            rnk,
            dense_rnk,
            city_avg_charges_inr
        FROM ranked
        WHERE row_num <= 3
        ORDER BY city ASC, row_num ASC
    """).df()
    con.close()
    return df


def duckdb_q08(monthly_usage):
    con = duckdb.connect()
    con.register("monthly_usage", monthly_usage)
    df = con.execute("""
        WITH usage_win AS (
            SELECT
                subscriber_id,
                month,
                data_gb AS usage_oct_gb,
                LAG(data_gb) OVER (PARTITION BY subscriber_id ORDER BY month ASC) AS usage_sep_gb,
                AVG(data_gb) OVER (
                    PARTITION BY subscriber_id
                    ORDER BY month ASC
                    ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
                ) AS usage_3m_avg_raw
            FROM monthly_usage
        )
        SELECT
            subscriber_id,
            usage_oct_gb,
            usage_sep_gb,
            ROUND(100.0 * (usage_oct_gb - usage_sep_gb) / usage_sep_gb, 2) AS usage_change_pct,
            ROUND(usage_3m_avg_raw, 2) AS usage_3m_avg_gb
        FROM usage_win
        WHERE month = '2026-10'
        ORDER BY subscriber_id ASC
    """).df()
    con.close()
    return df


def load_named_queries(path="queries.sql"):
    text = open(path, encoding="utf-8").read()
    parts = re.split(r"^-- name: (\w+)\s*$", text, flags=re.M)
    return {name: sql.strip().rstrip(";") for name, sql in zip(parts[1::2], parts[2::2])}


def main():
    os.makedirs("outputs", exist_ok=True)

    # Copy q09 output to outputs/subscriber_features.csv
    shutil.copyfile("outputs/sql_q09_features.csv", "outputs/subscriber_features.csv")

    # Load clean tables as DataFrames
    plans = pd.read_csv("data/plans.csv")
    subscribers = pd.read_csv("data/clean/subscribers.csv")
    tickets = pd.read_csv("data/clean/tickets.csv")
    monthly_usage = pd.read_csv("data/clean/monthly_usage.csv")

    # Load SQL outputs produced by run_queries.py
    sql_q02 = pd.read_csv("outputs/sql_q02_plan_summary.csv")
    sql_q03 = pd.read_csv("outputs/sql_q03_plan_leftjoin.csv")
    sql_q05 = pd.read_csv("outputs/sql_q05_set_operations.csv")
    sql_q07 = pd.read_csv("outputs/sql_q07_top_per_city.csv")
    sql_q08 = pd.read_csv("outputs/sql_q08_usage_trend.csv")

    # Recompute in pandas & DuckDB and time q07 / q08
    pd_q02 = pandas_q02(plans, subscribers)
    pd_q03 = pandas_q03(plans, subscribers)
    pd_q05 = pandas_q05(tickets)

    t0 = time.perf_counter()
    pd_q07 = pandas_q07(subscribers)
    t_pd_q07 = time.perf_counter() - t0

    t0 = time.perf_counter()
    pd_q08 = pandas_q08(monthly_usage)
    t_pd_q08 = time.perf_counter() - t0

    t0 = time.perf_counter()
    dk_q07 = duckdb_q07(subscribers)
    t_dk_q07 = time.perf_counter() - t0

    t0 = time.perf_counter()
    _ = duckdb_q08(monthly_usage)
    t_dk_q08 = time.perf_counter() - t0

    # Time SQLite on q07 and q08, and compute unpaged q01 row count
    queries = load_named_queries()
    con = sqlite3.connect("data/care.db")
    con.execute("PRAGMA foreign_keys = ON")
    try:
        t0 = time.perf_counter()
        pd.read_sql_query(queries["q07_top_per_city"], con)
        t_sq_q07 = time.perf_counter() - t0

        t0 = time.perf_counter()
        pd.read_sql_query(queries["q08_usage_trend"], con)
        t_sq_q08 = time.perf_counter() - t0

        unpaged_count = con.execute("""
            SELECT COUNT(*)
            FROM subscribers
            WHERE city IN ('Delhi', 'Pune')
              AND monthly_charges_inr BETWEEN 600 AND 900
              AND name LIKE 'A%'
        """).fetchone()[0]
    finally:
        con.close()

    with open("outputs/q01_unpaged_rows.txt", "w", encoding="utf-8") as f:
        f.write(f"{unpaged_count}\n")

    # Write reconciliation report
    rec_rows = [
        {"query": "q02", "engine": "pandas", "rows_sql": len(sql_q02), "rows_other": len(pd_q02), "match": frames_match(sql_q02, pd_q02)},
        {"query": "q03", "engine": "pandas", "rows_sql": len(sql_q03), "rows_other": len(pd_q03), "match": frames_match(sql_q03, pd_q03)},
        {"query": "q05", "engine": "pandas", "rows_sql": len(sql_q05), "rows_other": len(pd_q05), "match": frames_match(sql_q05, pd_q05)},
        {"query": "q07", "engine": "pandas", "rows_sql": len(sql_q07), "rows_other": len(pd_q07), "match": frames_match(sql_q07, pd_q07)},
        {"query": "q08", "engine": "pandas", "rows_sql": len(sql_q08), "rows_other": len(pd_q08), "match": frames_match(sql_q08, pd_q08)},
        {"query": "q07", "engine": "duckdb", "rows_sql": len(sql_q07), "rows_other": len(dk_q07), "match": frames_match(sql_q07, dk_q07)},
    ]
    rec_df = pd.DataFrame(rec_rows, columns=["query", "engine", "rows_sql", "rows_other", "match"])
    rec_df.to_csv("outputs/sql_pandas_reconciliation.csv", index=False)

    # Write engine timing comparison
    timing_rows = [
        {"engine": "sqlite", "query": "q07", "seconds": round(t_sq_q07, 6)},
        {"engine": "sqlite", "query": "q08", "seconds": round(t_sq_q08, 6)},
        {"engine": "pandas", "query": "q07", "seconds": round(t_pd_q07, 6)},
        {"engine": "pandas", "query": "q08", "seconds": round(t_pd_q08, 6)},
        {"engine": "duckdb", "query": "q07", "seconds": round(t_dk_q07, 6)},
        {"engine": "duckdb", "query": "q08", "seconds": round(t_dk_q08, 6)},
    ]
    timing_df = pd.DataFrame(timing_rows, columns=["engine", "query", "seconds"])
    timing_df.to_csv("outputs/engine_comparison.csv", index=False)

    print("Reconciliation:\n", rec_df.to_string(index=False))
    print("\nEngine timings:\n", timing_df.to_string(index=False))
    print(f"\nUnpaged q01 rows: {unpaged_count}")


if __name__ == "__main__":
    main()