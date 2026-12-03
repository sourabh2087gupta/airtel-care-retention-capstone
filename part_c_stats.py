"""Part C — Tasks 1 to 4: Descriptives, outliers, sampling, CLT, hypothesis tests, CIs, and error rates."""
import csv
import json
import os
import numpy as np
import pandas as pd
from scipy import stats

METROS = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def run_descriptives_and_outliers(closed_df):
    """Task 1: Write outputs/descriptives.csv and outputs/outliers.csv."""
    s = closed_df["resolution_hours"]
    vals = s.to_numpy(dtype=float)

    n = int(len(vals))
    mean = float(np.mean(vals))
    median = float(np.median(vals))
    std_sample = float(np.std(vals, ddof=1))
    std_pop = float(np.std(vals, ddof=0))
    skew = float(s.skew())
    q1 = float(s.quantile(0.25))
    q3 = float(s.quantile(0.75))

    desc_rows = [
        ("n", n),
        ("mean", round(mean, 4)),
        ("median", round(median, 4)),
        ("std_sample", round(std_sample, 4)),
        ("std_population", round(std_pop, 4)),
        ("skew", round(skew, 4)),
        ("q1", round(q1, 4)),
        ("q3", round(q3, 4)),
    ]
    with open("outputs/descriptives.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value"])
        w.writerows(desc_rows)

    iqr = q3 - q1
    z_scores = np.abs((vals - mean) / std_pop)
    outlier_rows = [
        ("IQR", 1.0, int(np.sum(vals > q3 + 1.0 * iqr))),
        ("IQR", 1.5, int(np.sum(vals > q3 + 1.5 * iqr))),
        ("IQR", 3.0, int(np.sum(vals > q3 + 3.0 * iqr))),
        ("z-score", 3, int(np.sum(z_scores > 3.0))),
    ]
    with open("outputs/outliers.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["method", "parameter", "count"])
        w.writerows(outlier_rows)

    return mean, std_pop, skew


def run_sampling_and_clt(closed_df, pop_mean, pop_std, pop_skew):
    """Task 2: Write outputs/sampling.csv and outputs/clt.json."""
    pop_city_shares = closed_df["city"].value_counts(normalize=True)

    srs = closed_df.sample(400, random_state=7)
    stratified = closed_df.groupby("city", group_keys=False).sample(
        frac=400 / len(closed_df), random_state=7
    )
    convenience = closed_df.sort_values(["city", "ticket_id"]).head(400)

    sampling_rows = []
    for name, sample_df in [("srs", srs), ("stratified", stratified), ("convenience", convenience)]:
        mean_error = abs(float(sample_df["resolution_hours"].mean()) - pop_mean)
        sample_shares = sample_df["city"].value_counts(normalize=True).reindex(
            pop_city_shares.index, fill_value=0.0
        )
        city_tvd = 0.5 * float(np.abs(sample_shares - pop_city_shares).sum())
        sampling_rows.append({
            "method": name,
            "n": int(len(sample_df)),
            "mean_error": round(mean_error, 4),
            "city_tvd": round(city_tvd, 4),
        })

    pd.DataFrame(sampling_rows, columns=["method", "n", "mean_error", "city_tvd"]).to_csv(
        "outputs/sampling.csv", index=False
    )

    # CLT simulation: 500 samples of size 50 with replacement using default_rng(42)
    values = closed_df["resolution_hours"].to_numpy(dtype=float)
    rng = np.random.default_rng(42)
    sample_means = np.array([rng.choice(values, size=50, replace=True).mean() for _ in range(500)])

    emp_sd = float(np.std(sample_means, ddof=1))
    theo_se = float(pop_std / np.sqrt(50))
    clt_out = {
        "empirical_sd_of_means": round(emp_sd, 4),
        "theoretical_se": round(theo_se, 4),
        "ratio": round(emp_sd / theo_se, 4),
        "skew_of_means": round(float(pd.Series(sample_means).skew()), 4),
        "skew_of_population": round(pop_skew, 4),
    }
    with open("outputs/clt.json", "w", encoding="utf-8") as f:
        json.dump(clt_out, f, indent=2)


def run_hypothesis_tests(closed_df, agents_df):
    """Task 3: Run T1 to T5 at alpha=0.05 and write outputs/hypothesis_tests.csv."""
    alpha = 0.05
    rows = []

    # T1: One-sample t-test, H0: mean = 24 hours, two-sided
    vals = closed_df["resolution_hours"].to_numpy(dtype=float)
    n1 = len(vals)
    t1_stat = float((np.mean(vals) - 24.0) / (np.std(vals, ddof=1) / np.sqrt(n1)))
    df1 = n1 - 1
    p1 = float(2.0 * stats.t.sf(abs(t1_stat), df=df1))
    rows.append({
        "test_id": "T1",
        "description": "One-sample t-test: mean resolution time equals 24 hours",
        "statistic": round(t1_stat, 4),
        "df": int(df1),
        "p_value": p1,
        "decision": "reject_H0" if p1 < alpha else "fail_to_reject_H0",
    })

    # T2: Two-sample t-test (weekday vs weekend) using Welch SE and df = n1 + n2 - 2
    dow = pd.to_datetime(closed_df["created_at"]).dt.dayofweek
    wkday = closed_df.loc[dow < 5, "resolution_hours"].to_numpy(dtype=float)
    wkend = closed_df.loc[dow >= 5, "resolution_hours"].to_numpy(dtype=float)
    s_wd = np.std(wkday, ddof=1)
    s_we = np.std(wkend, ddof=1)
    t2_stat = float((np.mean(wkday) - np.mean(wkend)) / np.sqrt((s_wd ** 2) / len(wkday) + (s_we ** 2) / len(wkend)))
    df2 = len(wkday) + len(wkend) - 2
    p2 = float(2.0 * stats.t.sf(abs(t2_stat), df=df2))
    rows.append({
        "test_id": "T2",
        "description": "Two-sample t-test: weekday vs weekend mean resolution time",
        "statistic": round(t2_stat, 4),
        "df": int(df2),
        "p_value": p2,
        "decision": "reject_H0" if p2 < alpha else "fail_to_reject_H0",
    })

    # T3: Paired t-test on agents (hours_before - hours_after)
    diffs = (agents_df["hours_before"] - agents_df["hours_after"]).to_numpy(dtype=float)
    n3 = len(diffs)
    t3_stat = float(np.mean(diffs) / (np.std(diffs, ddof=1) / np.sqrt(n3)))
    df3 = n3 - 1
    p3 = float(2.0 * stats.t.sf(abs(t3_stat), df=df3))
    rows.append({
        "test_id": "T3",
        "description": "Paired t-test: agent resolution hours before vs after playbook training",
        "statistic": round(t3_stat, 4),
        "df": int(df3),
        "p_value": p3,
        "decision": "reject_H0" if p3 < alpha else "fail_to_reject_H0",
    })

    # T4: One-way ANOVA across the four metro cities (df = between-groups = 3)
    metro_df = closed_df.loc[closed_df["city"].isin(METROS)]
    groups = [metro_df.loc[metro_df["city"] == c, "resolution_hours"].to_numpy(dtype=float) for c in METROS]
    f_stat, p4 = stats.f_oneway(*groups)
    rows.append({
        "test_id": "T4",
        "description": "One-way ANOVA: equal mean resolution time across four metro cities",
        "statistic": round(float(f_stat), 4),
        "df": int(len(METROS) - 1),
        "p_value": float(p4),
        "decision": "reject_H0" if float(p4) < alpha else "fail_to_reject_H0",
    })

    # T5: Chi-square test of independence (four metro cities vs channel)
    contingency = pd.crosstab(metro_df["city"], metro_df["channel"])
    chi2_stat, p5, dof5, _ = stats.chi2_contingency(contingency)
    rows.append({
        "test_id": "T5",
        "description": "Chi-square independence test: channel mix vs four metro cities",
        "statistic": round(float(chi2_stat), 4),
        "df": int(dof5),
        "p_value": float(p5),
        "decision": "reject_H0" if float(p5) < alpha else "fail_to_reject_H0",
    })

    ht_df = pd.DataFrame(rows, columns=["test_id", "description", "statistic", "df", "p_value", "decision"])
    ht_df.to_csv("outputs/hypothesis_tests.csv", index=False)
    return ht_df


def run_intervals_and_error_rates(closed_df):
    """Task 4: Write outputs/confidence_intervals.csv and outputs/error_rates.csv."""
    ci_rows = []
    for city in METROS:
        vals = closed_df.loc[closed_df["city"] == city, "resolution_hours"].to_numpy(dtype=float)
        n = len(vals)
        mean = float(np.mean(vals))
        s = float(np.std(vals, ddof=1))
        t_crit = float(stats.t.ppf(0.975, df=n - 1))
        margin = t_crit * s / np.sqrt(n)
        ci_rows.append({
            "city": city,
            "n": int(n),
            "mean": round(mean, 4),
            "ci_low": round(mean - margin, 4),
            "ci_high": round(mean + margin, 4),
        })

    pd.DataFrame(ci_rows, columns=["city", "n", "mean", "ci_low", "ci_high"]).to_csv(
        "outputs/confidence_intervals.csv", index=False
    )

    # Error-rate simulation: 2,000 studies per scenario, fresh default_rng(11) each time
    values = closed_df["resolution_hours"].to_numpy(dtype=float)
    pop_mean = float(np.mean(values))
    scenarios = [(24, 40), (28, 40), (24, 160), (28, 160)]
    er_rows = []

    for true_mean, sample_size in scenarios:
        shifted = values - pop_mean + true_mean
        rng = np.random.default_rng(11)
        t_crit = float(stats.t.ppf(0.975, df=sample_size - 1))
        rejections = 0
        for _ in range(2000):
            sample = rng.choice(shifted, size=sample_size, replace=True)
            s_std = float(np.std(sample, ddof=1))
            if s_std == 0:
                continue
            t_stat = (float(np.mean(sample)) - 24.0) / (s_std / np.sqrt(sample_size))
            if abs(t_stat) > t_crit:
                rejections += 1
        er_rows.append({
            "true_mean": int(true_mean),
            "sample_size": int(sample_size),
            "rejection_rate": round(rejections / 2000.0, 4),
        })

    pd.DataFrame(er_rows, columns=["true_mean", "sample_size", "rejection_rate"]).to_csv(
        "outputs/error_rates.csv", index=False
    )


def main():
    os.makedirs("outputs", exist_ok=True)
    tickets_df = pd.read_csv("data/clean/tickets.csv")
    agents_df = pd.read_csv("data/agents.csv")

    closed_df = tickets_df.loc[tickets_df["resolution_hours"].notna()].copy()

    pop_mean, pop_std, pop_skew = run_descriptives_and_outliers(closed_df)
    run_sampling_and_clt(closed_df, pop_mean, pop_std, pop_skew)
    ht_df = run_hypothesis_tests(closed_df, agents_df)
    run_intervals_and_error_rates(closed_df)

    print("Part C statistics complete.")
    print(ht_df[["test_id", "statistic", "df", "p_value", "decision"]].to_string(index=False))


if __name__ == "__main__":
    main()