"""Part E1: Single-source extraction contract used for both prompt generation and strict validation."""
import json

CONTRACT = {
    "reasoning": {"type": "str", "nullable": False, "description": "string (one sentence)"},
    "customer_name": {"type": "str", "nullable": True, "description": "string or null"},
    "product": {"type": "str", "nullable": True, "description": "string or null"},
    "issue_type": {
        "type": "str",
        "nullable": False,
        "allowed": ["billing", "technical", "cancellation", "other"],
        "description": "one of billing, technical, cancellation, other",
    },
    "urgency": {
        "type": "str",
        "nullable": False,
        "allowed": ["urgent", "normal", "low"],
        "description": "one of urgent, normal, low",
    },
    "refund_requested": {"type": "bool", "nullable": False, "description": "boolean"},
    "amount_inr": {"type": "number", "nullable": True, "description": "number or null"},
}


def clean_for_prompt(text):
    """Strip shouting exclamation marks and collapse repeated whitespace."""
    return " ".join(str(text).replace("!", "").split())


def build_prompt(text, feedback=""):
    """Build the extraction prompt directly from CONTRACT with MESSAGE: <text> as the final line."""
    contract_spec = {
        k: {key: v[key] for key in ("type", "nullable", "allowed") if key in v}
        for k, v in CONTRACT.items()
    }
    lines = [
        "Write only valid JSON following this contract:",
        json.dumps(contract_spec),
    ]
    if feedback:
        lines.append(feedback)
    lines.append(f"MESSAGE: {text}")
    return "\n".join(lines)


def parse(raw):
    """Strict JSON object parser with zero repair; code fences or non-objects raise ValueError."""
    if not isinstance(raw, str):
        raise ValueError("Response is not a string")
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON: {exc}") from exc
    if not isinstance(obj, dict):
        raise ValueError("Parsed JSON is not an object")
    return obj


def _matches_type(val, expected_type):
    if expected_type == "str":
        return isinstance(val, str)
    if expected_type == "bool":
        return isinstance(val, bool)
    if expected_type == "number":
        return (not isinstance(val, bool)) and isinstance(val, (int, float))
    return False


def check(result):
    """Validate a parsed dict against CONTRACT and return a list of problem descriptions."""
    problems = []
    if not isinstance(result, dict):
        return ["Result must be a JSON object"]

    for field, rule in CONTRACT.items():
        if field not in result:
            problems.append(f"missing key '{field}'")
            continue

        val = result[field]
        if val is None:
            if not rule["nullable"]:
                problems.append(f"'{field}' cannot be null")
            continue

        if not _matches_type(val, rule["type"]):
            problems.append(f"'{field}' must be of type {rule['type']}")
            continue

        if "allowed" in rule and val not in rule["allowed"]:
            problems.append(f"'{field}' must be one of {rule['allowed']}")

    return problems