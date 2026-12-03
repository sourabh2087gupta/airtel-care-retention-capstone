"""Part A — Task 4: Strict schema validation without normalisation."""

SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {"type": "str", "required": True, "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]},
    "contract": {"type": "str", "required": True, "allowed": ["month-to-month", "one-year", "two-year"]},
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {"type": "float", "required": True, "min": 1, "max": 3000},
    "support_calls_30d": {"type": "int", "required": True, "min": 0, "max": 20},
    "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}

MISSING_VALUES = {"", "NA", "null", "None"}


def is_missing(value):
    """Return True if value is None or a missing placeholder after trimming."""
    if value is None:
        return True
    return str(value).strip() in MISSING_VALUES


def safe_int(value):
    """Attempt strict integer conversion without crashing; rejects floats like '30.0'."""
    try:
        if isinstance(value, bool):
            return False, None
        return True, int(str(value))
    except (ValueError, TypeError):
        return False, None


def safe_float(value):
    """Attempt float conversion without crashing."""
    try:
        if isinstance(value, bool):
            return False, None
        return True, float(str(value))
    except (ValueError, TypeError):
        return False, None


def validate_record(record, schema=SCHEMA):
    """Validate one record dict against schema without normalising values.
    Returns a list of (field, rule) violation pairs."""
    violations = []
    for field, rules in schema.items():
        val = record.get(field)

        # 1. Required check
        if is_missing(val):
            if rules.get("required"):
                violations.append((field, "required"))
            continue

        # 2. Type check (no string normalisation)
        expected_type = rules.get("type")
        if expected_type == "int":
            ok, parsed = safe_int(val)
            if not ok:
                violations.append((field, "type"))
                continue
        elif expected_type == "float":
            ok, parsed = safe_float(val)
            if not ok:
                violations.append((field, "type"))
                continue
        else:
            parsed = str(val)

        # 3. min, max, allowed in exact order
        if "min" in rules and parsed < rules["min"]:
            violations.append((field, "min"))
        if "max" in rules and parsed > rules["max"]:
            violations.append((field, "max"))
        if "allowed" in rules and parsed not in rules["allowed"]:
            violations.append((field, "allowed"))

    return violations