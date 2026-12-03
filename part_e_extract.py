"""Part E1: Validated ticket extraction with feedback retries and measured trade-offs."""
import json
import os
import pandas as pd

from contract import build_prompt, check, clean_for_prompt, parse
from mock_llm import mock_extract

CATEGORY_TO_ISSUE = {
    "billing": "billing",
    "router": "technical",
    "roaming": "technical",
    "sim": "technical",
    "cancellation": "cancellation",
    "other": "other",
}


def extract(ticket_id, text, max_attempts=2):
    """Run mock_extract up to max_attempts with strict parsing, validation, and retry feedback."""
    feedback = ""
    total_prompt_chars = 0
    last_failure_reason = ""

    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback=feedback)
        total_prompt_chars += len(prompt)
        raw = mock_extract(prompt, ticket_id, attempt)

        try:
            parsed = parse(raw)
        except ValueError as exc:
            last_failure_reason = "parse"
            feedback = f"Your previous response was invalid: JSON parse error ({exc}). Return raw JSON only."
            continue

        problems = check(parsed)
        if problems:
            last_failure_reason = "validation"
            feedback = f"Your previous response was invalid: {'; '.join(problems)}."
            continue

        return {
            "ticket_id": ticket_id,
            "status": "accepted",
            "attempts": attempt,
            "failure_reason": "",
            "issue_type": parsed["issue_type"],
            "urgency": parsed["urgency"],
            "prompt_chars": total_prompt_chars,
        }

    return {
        "ticket_id": ticket_id,
        "status": "rejected",
        "attempts": max_attempts,
        "failure_reason": last_failure_reason,
        "issue_type": "",
        "urgency": "",
        "prompt_chars": total_prompt_chars,
    }


def main():
    os.makedirs("outputs", exist_ok=True)
    tickets = pd.read_csv("data/clean/tickets.csv").sort_values("ticket_id").head(300).reset_index(drop=True)

    raw_texts = tickets["text"].astype(str).tolist()
    cleaned_texts = [clean_for_prompt(t) for t in raw_texts]

    chars_before = sum(len(t) for t in raw_texts)
    chars_after = sum(len(t) for t in cleaned_texts)
    cleaning_report = {
        "chars_before": int(chars_before),
        "chars_after": int(chars_after),
        "reduction_pct": round(100.0 * (chars_before - chars_after) / chars_before, 2),
    }
    with open("outputs/prompt_cleaning.json", "w", encoding="utf-8") as f:
        json.dump(cleaning_report, f, indent=2)

    tradeoff_rows = []
    results_at_2 = None

    for max_att in (1, 2, 3):
        records = [
            extract(tid, txt, max_attempts=max_att)
            for tid, txt in zip(tickets["ticket_id"], cleaned_texts)
        ]
        res_df = pd.DataFrame(records)
        accepted = int((res_df["status"] == "accepted").sum())
        rejected = int((res_df["status"] == "rejected").sum())
        mean_attempts = round(float(res_df["attempts"].sum()) / len(res_df), 4)
        prompt_chars = int(res_df["prompt_chars"].sum())

        tradeoff_rows.append({
            "max_attempts": max_att,
            "accepted": accepted,
            "rejected": rejected,
            "mean_attempts": mean_attempts,
            "prompt_chars": prompt_chars,
        })
        if max_att == 2:
            results_at_2 = res_df

    tradeoff_df = pd.DataFrame(
        tradeoff_rows,
        columns=["max_attempts", "accepted", "rejected", "mean_attempts", "prompt_chars"],
    )
    tradeoff_df.to_csv("outputs/extraction_tradeoff.csv", index=False)

    out_cols = ["ticket_id", "status", "attempts", "failure_reason", "issue_type", "urgency"]
    results_at_2[out_cols].to_csv("outputs/extraction_results.csv", index=False)

    # Quality check on accepted extractions at max_attempts=2
    merged = results_at_2.merge(tickets[["ticket_id", "category"]], on="ticket_id", how="left")
    acc_df = merged.loc[merged["status"] == "accepted"].copy()
    expected_issue = acc_df["category"].map(CATEGORY_TO_ISSUE)
    agreement = float((acc_df["issue_type"] == expected_issue).mean())

    quality_report = {
        "accepted": int(len(acc_df)),
        "issue_type_agreement": round(agreement, 4),
    }
    with open("outputs/extraction_quality.json", "w", encoding="utf-8") as f:
        json.dump(quality_report, f, indent=2)

    print("Part E1 complete.")
    print(tradeoff_df.to_string(index=False))
    print("Prompt cleaning:", cleaning_report)
    print("Quality:", quality_report)


if __name__ == "__main__":
    main()