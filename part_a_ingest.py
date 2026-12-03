"""Part A — Task 2: Paginated, rate-limited ticket ingestion with backoff and deduplication."""
import json
import os
import time
import requests

from mock_api import MockTicketAPI


def _request_page(api, page, per_page, headers, sleep, stats):
    """Fetch a single page with retry/backoff on 429 and Timeout; fail fast on 400/401."""
    consecutive_failures = 0
    while True:
        stats["api_calls"] += 1
        try:
            resp = api.get(page=page, per_page=per_page, headers=headers)
        except requests.exceptions.Timeout as exc:
            stats["timeouts"] += 1
            consecutive_failures += 1
            if consecutive_failures >= 5:
                raise RuntimeError(f"Page {page} failed after 5 consecutive timeouts") from exc
            wait = 2 ** (consecutive_failures - 1)
            sleep(wait)
            stats["simulated_wait_seconds"] += wait
            continue

        if resp.status_code in (400, 401):
            raise RuntimeError(f"HTTP {resp.status_code} error while requesting page {page}")

        if resp.status_code == 429:
            stats["rate_limited_429"] += 1
            consecutive_failures += 1
            if consecutive_failures >= 5:
                raise RuntimeError(f"Page {page} failed after 5 consecutive 429 responses")
            retry_after = resp.headers.get("Retry-After")
            if retry_after is not None:
                wait = int(retry_after)
            else:
                wait = 2 ** (consecutive_failures - 1)
            sleep(wait)
            stats["simulated_wait_seconds"] += wait
            continue

        if not resp.ok:
            raise RuntimeError(f"Unexpected HTTP {resp.status_code} on page {page}")

        return resp.json()


def fetch_all(api, per_page=50, sleep=time.sleep):
    """Fetch all ticket pages, handle 429/timeouts, and drop duplicate ticket_ids (keep first)."""
    token = os.environ.get("CARE_API_TOKEN", "demo-key")
    headers = {"Authorization": f"Bearer {token}"}

    stats = {
        "raw_rows_fetched": 0,
        "unique_tickets": 0,
        "duplicates_removed": 0,
        "api_calls": 0,
        "pages_with_data": 0,
        "rate_limited_429": 0,
        "timeouts": 0,
        "simulated_wait_seconds": 0,
    }

    raw_rows = []
    page = 1
    while True:
        batch = _request_page(api, page=page, per_page=per_page, headers=headers, sleep=sleep, stats=stats)
        if not batch:
            break
        stats["pages_with_data"] += 1
        raw_rows.extend(batch)
        page += 1

    seen = set()
    unique_rows = []
    for row in raw_rows:
        tid = row["ticket_id"]
        if tid not in seen:
            seen.add(tid)
            unique_rows.append(row)

    stats["raw_rows_fetched"] = len(raw_rows)
    stats["unique_tickets"] = len(unique_rows)
    stats["duplicates_removed"] = len(raw_rows) - len(unique_rows)
    return unique_rows, stats


def check_auth_failure():
    """Call a fresh MockTicketAPI without Authorization header through our own error handling."""
    auth_api = MockTicketAPI()
    dummy_stats = {"api_calls": 0, "rate_limited_429": 0, "timeouts": 0, "simulated_wait_seconds": 0}
    status = None
    try:
        _request_page(auth_api, page=1, per_page=50, headers={}, sleep=lambda s: None, stats=dummy_stats)
    except RuntimeError as exc:
        msg = str(exc)
        if "401" in msg:
            status = 401
        elif "400" in msg:
            status = 400
    retried = auth_api.calls > 1
    return status, retried


def main():
    os.makedirs("outputs", exist_ok=True)
    api = MockTicketAPI()
    _, stats = fetch_all(api, per_page=50, sleep=lambda s: None)
    auth_status, auth_retried = check_auth_failure()
    stats["auth_failure_status"] = auth_status
    stats["auth_failure_retried"] = auth_retried

    with open("outputs/ingest_report.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print("Wrote outputs/ingest_report.json:", stats)


if __name__ == "__main__":
    main()