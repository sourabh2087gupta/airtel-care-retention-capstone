"""Part B — Tasks 1 & 2: Build constrained SQLite database, load clean tables, and prove constraints."""
import os
import sqlite3
import pandas as pd

DB_PATH = "data/care.db"
SCHEMA_PATH = "schema.sql"


def get_connection(db_path=DB_PATH):
    """Open SQLite connection with foreign-key enforcement always enabled."""
    con = sqlite3.connect(db_path)
    con.execute("PRAGMA foreign_keys = ON")
    return con


def _null_if_empty(val):
    if pd.isna(val) or str(val).strip() == "":
        return None
    return str(val)


def _float_or_none(val):
    if pd.isna(val) or str(val).strip() == "":
        return None
    return float(val)


def load_database():
    """Create schema and bulk-load all five tables from data/ and data/clean/."""
    os.makedirs("outputs", exist_ok=True)
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)

    with open(SCHEMA_PATH, encoding="utf-8") as f:
        schema_sql = f.read()

    con = get_connection()
    try:
        con.executescript(schema_sql)
        con.execute("PRAGMA foreign_keys = ON")

        # 1. plans
        plans_df = pd.read_csv("data/plans.csv")
        con.executemany(
            """
            INSERT INTO plans (plan_id, plan_name, line, monthly_price_inr, data_cap_gb)
            VALUES (?, ?, ?, ?, ?)
            """,
            [
                (
                    r.plan_id,
                    r.plan_name,
                    r.line,
                    float(r.monthly_price_inr),
                    int(r.data_cap_gb),
                )
                for r in plans_df.itertuples(index=False)
            ],
        )

        # 2. subscribers (bookkeeping columns excluded; autopay stored as 1/0; country uses DEFAULT 'India')
        subs_df = pd.read_csv(
            "data/clean/subscribers.csv",
            dtype={"subscriber_id": str, "phone": str, "signup_date": str, "cancellation_reason": str},
            keep_default_na=False,
        )
        con.executemany(
            """
            INSERT INTO subscribers (
                subscriber_id, name, phone, city, plan_id, contract,
                tenure_months, monthly_charges_inr, support_calls_30d, autopay,
                signup_date, cancellation_reason, retention_offer_declined, churned
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    r.subscriber_id,
                    r.name,
                    r.phone,
                    r.city,
                    r.plan_id,
                    r.contract,
                    int(r.tenure_months),
                    float(r.monthly_charges_inr),
                    int(r.support_calls_30d),
                    1 if r.autopay == "Yes" else 0,
                    _null_if_empty(r.signup_date),
                    _null_if_empty(r.cancellation_reason),
                    int(r.retention_offer_declined),
                    int(r.churned),
                )
                for r in subs_df.itertuples(index=False)
            ],
        )

        # 3. agents
        agents_df = pd.read_csv("data/agents.csv")
        con.executemany(
            """
            INSERT INTO agents (agent_id, agent_name, city, hours_before, hours_after)
            VALUES (?, ?, ?, ?, ?)
            """,
            [
                (
                    r.agent_id,
                    r.agent_name,
                    r.city,
                    float(r.hours_before),
                    float(r.hours_after),
                )
                for r in agents_df.itertuples(index=False)
            ],
        )

        # 4. tickets
        tickets_df = pd.read_csv(
            "data/clean/tickets.csv",
            dtype={"ticket_id": str, "subscriber_id": str, "agent_id": str},
            keep_default_na=False,
        )
        con.executemany(
            """
            INSERT INTO tickets (
                ticket_id, subscriber_id, created_at, category, channel,
                priority, city, agent_id, resolution_hours, text
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    r.ticket_id,
                    r.subscriber_id,
                    r.created_at,
                    r.category,
                    r.channel,
                    r.priority,
                    r.city,
                    r.agent_id,
                    _float_or_none(r.resolution_hours),
                    r.text,
                )
                for r in tickets_df.itertuples(index=False)
            ],
        )

        # 5. monthly_usage
        usage_df = pd.read_csv("data/clean/monthly_usage.csv", dtype={"subscriber_id": str, "month": str})
        con.executemany(
            """
            INSERT INTO monthly_usage (subscriber_id, month, data_gb)
            VALUES (?, ?, ?)
            """,
            [
                (r.subscriber_id, r.month, float(r.data_gb))
                for r in usage_df.itertuples(index=False)
            ],
        )

        con.commit()
    finally:
        con.close()


def run_constraint_tests():
    """Task 2: Test five integrity constraints and DEFAULT values; roll every test back."""
    con = get_connection()
    results = []
    try:
        existing_phone = con.execute(
            "SELECT phone FROM subscribers WHERE subscriber_id = 'S0001'"
        ).fetchone()[0]

        sub_insert = """
            INSERT INTO subscribers (
                subscriber_id, name, phone, city, plan_id, contract,
                tenure_months, monthly_charges_inr, support_calls_30d, autopay,
                signup_date, cancellation_reason, retention_offer_declined, churned
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """

        # 1. fk_unknown_plan
        try:
            con.execute(
                sub_insert,
                ("S9991", "Test User", "9000000001", "Delhi", "P99", "month-to-month", 12, 500.0, 0, 1, "2025-10-01", None, 0, 0),
            )
            results.append({"test": "fk_unknown_plan", "raised": False, "message": ""})
        except sqlite3.IntegrityError as exc:
            results.append({"test": "fk_unknown_plan", "raised": True, "message": str(exc)})
        finally:
            con.rollback()

        # 2. pk_duplicate
        try:
            con.execute(
                sub_insert,
                ("S0001", "Duplicate Id", "9000000002", "Delhi", "P01", "month-to-month", 12, 299.0, 0, 0, "2025-10-01", None, 0, 0),
            )
            results.append({"test": "pk_duplicate", "raised": False, "message": ""})
        except sqlite3.IntegrityError as exc:
            results.append({"test": "pk_duplicate", "raised": True, "message": str(exc)})
        finally:
            con.rollback()

        # 3. unique_phone
        try:
            con.execute(
                sub_insert,
                ("S9993", "Duplicate Phone", existing_phone, "Delhi", "P01", "month-to-month", 12, 299.0, 0, 0, "2025-10-01", None, 0, 0),
            )
            results.append({"test": "unique_phone", "raised": False, "message": ""})
        except sqlite3.IntegrityError as exc:
            results.append({"test": "unique_phone", "raised": True, "message": str(exc)})
        finally:
            con.rollback()

        # 4. not_null_name
        try:
            con.execute(
                sub_insert,
                ("S9994", None, "9000000004", "Delhi", "P01", "month-to-month", 12, 299.0, 0, 0, "2025-10-01", None, 0, 0),
            )
            results.append({"test": "not_null_name", "raised": False, "message": ""})
        except sqlite3.IntegrityError as exc:
            results.append({"test": "not_null_name", "raised": True, "message": str(exc)})
        finally:
            con.rollback()

        # 5. fk_unknown_subscriber
        try:
            con.execute(
                """
                INSERT INTO tickets (
                    ticket_id, subscriber_id, created_at, category, channel,
                    priority, city, agent_id, resolution_hours, text
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                ("T9999", "S9999", "2026-10-01T10:00:00", "billing", "app", "Low", "Delhi", "A01", 12.0, "Test ticket"),
            )
            results.append({"test": "fk_unknown_subscriber", "raised": False, "message": ""})
        except sqlite3.IntegrityError as exc:
            results.append({"test": "fk_unknown_subscriber", "raised": True, "message": str(exc)})
        finally:
            con.rollback()

        # 6. defaults (omit country and support_calls_30d, read them back, then rollback)
        try:
            con.execute(
                """
                INSERT INTO subscribers (
                    subscriber_id, name, phone, city, plan_id, contract,
                    tenure_months, monthly_charges_inr, autopay,
                    signup_date, cancellation_reason, retention_offer_declined, churned
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                ("S9995", "Default Tester", "9000000005", "Mumbai", "P01", "one-year", 12, 299.0, 1, "2025-10-01", None, 0, 0),
            )
            country_val, calls_val = con.execute(
                "SELECT country, support_calls_30d FROM subscribers WHERE subscriber_id = 'S9995'"
            ).fetchone()
            results.append({
                "test": "defaults",
                "raised": False,
                "message": f"country={country_val};support_calls_30d={calls_val}",
            })
        finally:
            con.rollback()

    finally:
        con.close()

    tests_df = pd.DataFrame(results, columns=["test", "raised", "message"])
    tests_df.to_csv("outputs/constraint_tests.csv", index=False)
    return tests_df


def write_db_counts():
    """Verify and record exact row counts for all five tables after rollback."""
    con = get_connection()
    tables = ["plans", "subscribers", "agents", "tickets", "monthly_usage"]
    rows = []
    try:
        for tbl in tables:
            cnt = con.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
            rows.append({"table": tbl, "rows": int(cnt)})
    finally:
        con.close()

    counts_df = pd.DataFrame(rows, columns=["table", "rows"])
    counts_df.to_csv("outputs/db_counts.csv", index=False)
    return counts_df


def main():
    load_database()
    tests_df = run_constraint_tests()
    counts_df = write_db_counts()
    print("Database counts:\n", counts_df.to_string(index=False))
    print("\nConstraint tests:\n", tests_df.to_string(index=False))


if __name__ == "__main__":
    main()