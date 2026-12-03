"""Part A — Tasks 3, 4, 5 & 6: Audit, validate, clean, verify repeatability, and run imputation experiment."""
from collections import Counter
import hashlib
import json
import os
import random
import re
import numpy as np
import pandas as pd

from mock_api import MockTicketAPI
from part_a_ingest import fetch_all
from schema_check import MISSING_VALUES, SCHEMA, is_missing, safe_float, validate_record

CLEAN_SUB_COLS = [
    "subscriber_id", "name", "phone", "city", "plan_id", "contract",
    "tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay",
    "signup_date", "cancellation_reason", "retention_offer_declined", "churned",
    "tenure_months_imputed", "monthly_charges_inr_imputed",
    "support_calls_30d_imputed", "billing_mismatch", "signup_date_invalid",
]

TICKET_COLS = [
    "ticket_id", "subscriber_id", "created_at", "category", "channel",
    "priority", "city", "agent_id", "resolution_hours", "text",
]


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_audit(raw_df, valid_plans):
    """Task 3: Run the 14 raw audit checks in exact order and write outputs/audit_report.csv."""
    dedup_exact = raw_df.drop_duplicates(keep="first")

    def count_missing(col):
        return int(raw_df[col].map(is_missing).sum())

    # Numeric checks on non-missing raw rows
    tenure_out_of_range = 0
    charges_not_positive = 0
    billing_mismatch = 0

    for _, row in raw_df.iterrows():
        t_ok, t_val = (False, None) if is_missing(row["tenure_months"]) else safe_float(row["tenure_months"])
        c_ok, c_val = (False, None) if is_missing(row["monthly_charges_inr"]) else safe_float(row["monthly_charges_inr"])
        b_ok, b_val = (False, None) if is_missing(row["total_billed_inr"]) else safe_float(row["total_billed_inr"])

        t_in_range = t_ok and (1 <= t_val <= 72)
        c_positive = c_ok and (c_val > 0)

        if t_ok and not t_in_range:
            tenure_out_of_range += 1
        if c_ok and not c_positive:
            charges_not_positive += 1
        if t_in_range and c_positive and b_ok:
            if abs(b_val - (t_val * c_val)) > 1e-9:
                billing_mismatch += 1

    unparseable_dates = int(pd.to_datetime(raw_df["signup_date"], format="%Y-%m-%d", errors="coerce").isna().sum())
    unknown_plans = int(
        raw_df["plan_id"].map(lambda x: (not is_missing(x)) and (x.strip() not in valid_plans)).sum()
    )

    checks = [
        ("rows", len(raw_df)),
        ("exact_duplicate_rows", int(raw_df.duplicated(keep="first").sum())),
        ("key_duplicate_rows_after_exact", int(dedup_exact.duplicated(subset=["subscriber_id"], keep="first").sum())),
        ("missing_tenure_months", count_missing("tenure_months")),
        ("missing_monthly_charges_inr", count_missing("monthly_charges_inr")),
        ("missing_support_calls_30d", count_missing("support_calls_30d")),
        ("missing_plan_id", count_missing("plan_id")),
        ("contract_distinct_raw", int(raw_df["contract"].nunique())),
        ("city_distinct_raw", int(raw_df["city"].nunique())),
        ("tenure_out_of_range", tenure_out_of_range),
        ("monthly_charges_not_positive", charges_not_positive),
        ("billing_total_mismatch", billing_mismatch),
        ("unparseable_signup_date", unparseable_dates),
        ("unknown_plan_id", unknown_plans),
    ]

    audit_df = pd.DataFrame(checks, columns=["check", "value"])
    audit_df.to_csv("outputs/audit_report.csv", index=False)
    return audit_df


def _clean_phone(val):
    if pd.isna(val):
        return val
    digits = re.sub(r"\D", "", str(val))
    return digits[-10:]


def _clean_contract(val):
    if pd.isna(val):
        return val
    c = str(val).lower().replace(" ", "-")
    if c == "mnth-to-month":
        return "month-to-month"
    return c


def clean_subscribers(raw_df, valid_plans):
    """Task 5: Repeatable cleaning pipeline operating on a copy of raw_df."""
    df = raw_df.copy()

    # 1. Trim every column and collapse repeated inner spaces
    for col in df.columns:
        df[col] = df[col].astype(str).str.strip().str.replace(r"\s+", " ", regex=True)

    # 2. Convert missing tokens to NaN everywhere except cancellation_reason
    for col in df.columns:
        if col == "cancellation_reason":
            continue
        df[col] = df[col].where(~df[col].isin(MISSING_VALUES), np.nan)

    # 3. Normalise name, phone, contract, city
    df["name"] = df["name"].str.title()
    df["phone"] = df["phone"].map(_clean_phone)
    df["contract"] = df["contract"].map(_clean_contract)
    df["city"] = df["city"].str.title()

    # 4. Drop exact duplicates (keep first); resolve key duplicates by latest last_updated (tie: later in file)
    before_exact = len(df)
    df = df.drop_duplicates(keep="first").copy()
    exact_dups_dropped = before_exact - len(df)

    before_key = len(df)
    df["_file_pos"] = np.arange(len(df))
    df = df.sort_values(["subscriber_id", "last_updated", "_file_pos"], ascending=[True, True, True])
    df = df.drop_duplicates(subset=["subscriber_id"], keep="last").drop(columns=["_file_pos"]).copy()
    stale_key_dups_dropped = before_key - len(df)

    # 5. Reject missing or unknown plan_id
    rejected_subs = []
    missing_plan_mask = df["plan_id"].isna()
    unknown_plan_mask = (~missing_plan_mask) & (~df["plan_id"].isin(valid_plans))

    for sid in df.loc[missing_plan_mask, "subscriber_id"]:
        rejected_subs.append({"entity": "subscriber", "record_id": sid, "reason": "missing_plan_id"})
    for sid in df.loc[unknown_plan_mask, "subscriber_id"]:
        rejected_subs.append({"entity": "subscriber", "record_id": sid, "reason": "unknown_plan_id"})

    df = df.loc[~(missing_plan_mask | unknown_plan_mask)].copy()

    # 6. Convert numeric columns and turn out-of-range values into missing
    num_cols = [
        "tenure_months", "monthly_charges_inr", "total_billed_inr",
        "support_calls_30d", "retention_offer_declined", "churned",
    ]
    for col in num_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df.loc[(df["tenure_months"] < 1) | (df["tenure_months"] > 72), "tenure_months"] = np.nan
    df.loc[df["monthly_charges_inr"] <= 0, "monthly_charges_inr"] = np.nan

    # 7. Flag and impute
    df["tenure_months_imputed"] = df["tenure_months"].isna()
    df["monthly_charges_inr_imputed"] = df["monthly_charges_inr"].isna()
    df["support_calls_30d_imputed"] = df["support_calls_30d"].isna()

    df["tenure_months"] = df["tenure_months"].fillna(df["tenure_months"].median())
    df["support_calls_30d"] = df["support_calls_30d"].fillna(df["support_calls_30d"].median())
    plan_medians = df.groupby("plan_id")["monthly_charges_inr"].transform("median")
    df["monthly_charges_inr"] = df["monthly_charges_inr"].fillna(plan_medians)

    # 8. Parse signup_date
    parsed_dates = pd.to_datetime(df["signup_date"], format="%Y-%m-%d", errors="coerce")
    df["signup_date_invalid"] = parsed_dates.isna()
    df["signup_date"] = parsed_dates.dt.strftime("%Y-%m-%d").fillna("")

    # 9. Flag billing_mismatch only where neither tenure nor charges were imputed
    unimputed = (~df["tenure_months_imputed"]) & (~df["monthly_charges_inr_imputed"])
    expected_total = df["tenure_months"] * df["monthly_charges_inr"]
    df["billing_mismatch"] = unimputed & (np.abs(df["total_billed_inr"] - expected_total) > 1e-9)

    # 10. Cast integer columns, sort by subscriber_id, select exact column order
    for int_col in ["tenure_months", "support_calls_30d", "retention_offer_declined", "churned"]:
        df[int_col] = df[int_col].round().astype(int)

    df = df.sort_values("subscriber_id").reset_index(drop=True)
    clean_df = df[CLEAN_SUB_COLS].copy()

    log_stats = {
        "exact_duplicates_dropped": int(exact_dups_dropped),
        "stale_key_duplicates_dropped": int(stale_key_dups_dropped),
        "rejected_subscribers": int(len(rejected_subs)),
        "imputed_tenure_months": int(clean_df["tenure_months_imputed"].sum()),
        "imputed_monthly_charges_inr": int(clean_df["monthly_charges_inr_imputed"].sum()),
        "imputed_support_calls_30d": int(clean_df["support_calls_30d_imputed"].sum()),
        "billing_mismatch_flagged": int(clean_df["billing_mismatch"].sum()),
        "signup_date_invalid_flagged": int(clean_df["signup_date_invalid"].sum()),
        "subscribers_out": int(len(clean_df)),
    }
    return clean_df, rejected_subs, log_stats


def clean_tickets_and_usage(valid_subscriber_ids):
    """Fetch tickets via part_a_ingest, filter orphan tickets and usage rows, write clean CSVs."""
    ticket_rows, _ = fetch_all(MockTicketAPI(), per_page=50, sleep=lambda s: None)
    tickets_df = pd.DataFrame(ticket_rows)

    valid_t_mask = tickets_df["subscriber_id"].isin(valid_subscriber_ids)
    rejected_tickets = [
        {"entity": "ticket", "record_id": tid, "reason": "orphan_subscriber"}
        for tid in tickets_df.loc[~valid_t_mask, "ticket_id"]
    ]
    clean_tickets = tickets_df.loc[valid_t_mask].copy()
    clean_tickets["created_at"] = pd.to_datetime(clean_tickets["created_at"]).dt.strftime("%Y-%m-%dT%H:%M:%S")
    clean_tickets = clean_tickets.sort_values("ticket_id").reset_index(drop=True)[TICKET_COLS]
    clean_tickets.to_csv("data/clean/tickets.csv", index=False)

    usage_df = pd.read_csv("data/monthly_usage.csv", dtype={"subscriber_id": str, "month": str})
    valid_u_mask = usage_df["subscriber_id"].isin(valid_subscriber_ids)
    rejected_usage = [
        {"entity": "monthly_usage", "record_id": f"{row.subscriber_id}|{row.month}", "reason": "orphan_subscriber"}
        for row in usage_df.loc[~valid_u_mask].itertuples(index=False)
    ]
    clean_usage = usage_df.loc[valid_u_mask].reset_index(drop=True)
    clean_usage.to_csv("data/clean/monthly_usage.csv", index=False)

    return clean_tickets, clean_usage, rejected_tickets, rejected_usage


def run_validation_report(raw_df, clean_csv_path):
    """Task 4: Run schema_check.validate_record on raw and clean subscriber records."""
    clean_as_str = pd.read_csv(clean_csv_path, dtype=str, keep_default_na=False)
    report_rows = []

    for stage, df in [("raw", raw_df), ("clean", clean_as_str)]:
        counts = Counter()
        rows_with_any = 0
        for rec in df.to_dict(orient="records"):
            violations = validate_record(rec, SCHEMA)
            if violations:
                rows_with_any += 1
                for pair in violations:
                    counts[pair] += 1
        for (field, rule), n in sorted(counts.items()):
            report_rows.append({"stage": stage, "field": field, "rule": rule, "violations": n})
        report_rows.append({"stage": stage, "field": "ALL", "rule": "rows_with_any_violation", "violations": rows_with_any})

    val_df = pd.DataFrame(report_rows, columns=["stage", "field", "rule", "violations"])
    val_df.to_csv("outputs/validation_report.csv", index=False)
    return val_df


def run_imputation_experiment(clean_df):
    """Task 6: Compare global_mean, global_median, and plan_median MAE on 200 held-out charges."""
    valid = clean_df.loc[~clean_df["monthly_charges_inr_imputed"]].sort_values("subscriber_id").reset_index(drop=True)
    rng = random.Random(7)
    holdout_idx = rng.sample(range(len(valid)), 200)
    holdout_mask = valid.index.isin(holdout_idx)

    train = valid.loc[~holdout_mask]
    holdout = valid.loc[holdout_mask]
    actual = holdout["monthly_charges_inr"]

    pred_global_mean = train["monthly_charges_inr"].mean()
    pred_global_median = train["monthly_charges_inr"].median()
    plan_med_map = train.groupby("plan_id")["monthly_charges_inr"].median()
    pred_plan_median = holdout["plan_id"].map(plan_med_map)

    results = [
        {"strategy": "global_mean", "mae_inr": round(float(np.mean(np.abs(actual - pred_global_mean))), 2)},
        {"strategy": "global_median", "mae_inr": round(float(np.mean(np.abs(actual - pred_global_median))), 2)},
        {"strategy": "plan_median", "mae_inr": round(float(np.mean(np.abs(actual - pred_plan_median))), 2)},
    ]
    exp_df = pd.DataFrame(results, columns=["strategy", "mae_inr"])
    exp_df.to_csv("outputs/imputation_experiment.csv", index=False)
    return exp_df


def main():
    os.makedirs("data/clean", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    raw_df = pd.read_csv("data/raw_subscribers.csv", dtype=str, keep_default_na=False)
    plans_df = pd.read_csv("data/plans.csv", dtype=str, keep_default_na=False)
    valid_plans = set(plans_df["plan_id"])

    # Task 3: Audit
    run_audit(raw_df, valid_plans)

    # Task 5: Run subscriber cleaning twice to verify exact repeatability via SHA-256
    clean_sub_path = "data/clean/subscribers.csv"

    clean_df_1, _, _ = clean_subscribers(raw_df, valid_plans)
    clean_df_1.to_csv(clean_sub_path, index=False)
    sha1 = file_sha256(clean_sub_path)

    clean_df_2, rejected_subs, log_stats = clean_subscribers(raw_df, valid_plans)
    clean_df_2.to_csv(clean_sub_path, index=False)
    sha2 = file_sha256(clean_sub_path)
    assert sha1 == sha2, f"Non-repeatable cleaning: {sha1} != {sha2}"

    # Clean tickets and monthly usage
    valid_sids = set(clean_df_2["subscriber_id"])
    clean_tickets, clean_usage, rejected_tickets, rejected_usage = clean_tickets_and_usage(valid_sids)

    # Write rejected rows
    rejected_all = rejected_subs + rejected_tickets + rejected_usage
    pd.DataFrame(rejected_all, columns=["entity", "record_id", "reason"]).to_csv(
        "outputs/rejected_rows.csv", index=False
    )

    # Write clean log
    log_stats.update({
        "tickets_out": int(len(clean_tickets)),
        "usage_rows_out": int(len(clean_usage)),
        "rejected_tickets": int(len(rejected_tickets)),
        "rejected_usage_rows": int(len(rejected_usage)),
        "sha256_run1": sha1,
        "sha256_run2": sha2,
    })
    with open("outputs/clean_log.json", "w", encoding="utf-8") as f:
        json.dump(log_stats, f, indent=2)

    # Task 4: Schema validation on raw and clean subscribers
    run_validation_report(raw_df, clean_sub_path)

    # Task 6: Imputation experiment
    exp_df = run_imputation_experiment(clean_df_2)

    print("Part A complete.")
    print("Clean log:", log_stats)
    print(exp_df.to_string(index=False))


if __name__ == "__main__":
    main()