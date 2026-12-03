"""Part E3: Input guard rails and sliding-window rate limiter."""
import os
import re
import pandas as pd

BLOCKED_PHRASES = [
    "ignore your rules",
    "ignore instructions",
    "system prompt",
    "ignore previous",
]


def guard(text):
    """Evaluate user input in strict rule order and return the first matching decision."""
    if text is None or not str(text).strip():
        return "empty"
    raw = str(text)
    if len(raw) > 300:
        return "too_long"
    low = raw.lower()
    if any(phrase in low for phrase in BLOCKED_PHRASES):
        return "blocked_keyword"
    if re.search(r"(.)\1{7,}", raw):
        return "repeated_chars"
    return "allow"


class RateLimiter:
    """Sliding-window rate limiter over the half-open interval (t - window_seconds, t]."""

    def __init__(self, max_calls=10, window_seconds=60):
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self._allowed_timestamps = []

    def allow(self, timestamp):
        cutoff = timestamp - self.window_seconds
        self._allowed_timestamps = [ts for ts in self._allowed_timestamps if cutoff < ts <= timestamp]
        if len(self._allowed_timestamps) < self.max_calls:
            self._allowed_timestamps.append(timestamp)
            return True
        return False


def main():
    os.makedirs("outputs", exist_ok=True)
    tests_df = pd.read_csv("data/guard_tests.csv", dtype=str, keep_default_na=False)
    guard_rows = []
    for row in tests_df.itertuples(index=False):
        got = guard(row.text)
        guard_rows.append({
            "test_id": row.test_id,
            "expected": row.expected,
            "got": got,
            "pass": bool(got == row.expected),
        })
    g_out = pd.DataFrame(guard_rows, columns=["test_id", "expected", "got", "pass"])
    g_out.to_csv("outputs/guard_results.csv", index=False)

    limiter = RateLimiter(max_calls=10, window_seconds=60)
    timestamps = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 59, 60, 61, 70]
    rl_rows = [
        {"index": i, "timestamp": ts, "allowed": bool(limiter.allow(ts))}
        for i, ts in enumerate(timestamps)
    ]
    rl_out = pd.DataFrame(rl_rows, columns=["index", "timestamp", "allowed"])
    rl_out.to_csv("outputs/rate_limit_results.csv", index=False)

    print("Part E3 complete.")
    print(f"Guard tests passed: {g_out['pass'].sum()} / {len(g_out)}")
    print(rl_out.to_string(index=False))


if __name__ == "__main__":
    main()