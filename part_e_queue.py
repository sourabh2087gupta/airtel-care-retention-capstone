"""Part E5: Priority queue combining Part E1 extractions with Part D churn scores."""
import json
import os
import pandas as pd

URGENCY_ORDER = {"urgent": 0, "normal": 1, "low": 2}
RISK_ORDER = {"High": 0, "Medium": 1, "Low": 2}


def main():
    os.makedirs("outputs", exist_ok=True)

    ext = pd.read_csv("outputs/extraction_results.csv")
    tickets = pd.read_csv("data/clean/tickets.csv", usecols=["ticket_id", "subscriber_id", "created_at"])
    scores = pd.read_csv("outputs/churn_scores.csv")
    features = pd.read_csv("outputs/subscriber_features.csv", usecols=["subscriber_id", "churned"])

    base_churn_rate = float(features["churned"].mean())
    churn_lookup = dict(zip(features["subscriber_id"], features["churned"]))

    accepted = ext.loc[ext["status"] == "accepted"].copy()
    df = (
        accepted
        .merge(tickets, on="ticket_id", how="left")
        .merge(scores, on="subscriber_id", how="left")
    )
    df["_urg_rank"] = df["urgency"].map(URGENCY_ORDER)
    df["_risk_rank"] = df["risk_band"].map(RISK_ORDER)

    urgency_only = (
        df.sort_values(["_urg_rank", "created_at", "ticket_id"], ascending=[True, True, True])
        .head(25)
        .reset_index(drop=True)
    )
    risk_aware = (
        df.sort_values(["_urg_rank", "_risk_rank", "created_at", "ticket_id"], ascending=[True, True, True, True])
        .head(25)
        .reset_index(drop=True)
    )

    queue_cols = ["ticket_id", "subscriber_id", "urgency", "issue_type", "risk_band", "churn_probability"]
    risk_aware[queue_cols].to_csv("outputs/priority_queue.csv", index=False)

    u_subs = urgency_only["subscriber_id"].unique()
    r_subs = risk_aware["subscriber_id"].unique()

    u_rate = float(sum(churn_lookup[s] for s in u_subs) / len(u_subs))
    r_rate = float(sum(churn_lookup[s] for s in r_subs) / len(r_subs))

    evaluation = {
        "base_churn_rate": round(base_churn_rate, 4),
        "urgency_only_distinct_subscribers": int(len(u_subs)),
        "urgency_only_churn_rate": round(u_rate, 4),
        "risk_aware_distinct_subscribers": int(len(r_subs)),
        "risk_aware_churn_rate": round(r_rate, 4),
        "risk_aware_lift": round(r_rate / base_churn_rate, 2),
        "urgency_only_low_band_tickets": int((urgency_only["risk_band"] == "Low").sum()),
    }
    with open("outputs/queue_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(evaluation, f, indent=2)

    print("Part E5 complete.")
    print("Queue evaluation:", evaluation)
    print("\nTop 5 priority queue rows:\n", risk_aware[queue_cols].head(5).to_string(index=False))


if __name__ == "__main__":
    main()