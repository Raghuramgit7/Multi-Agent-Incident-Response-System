"""Tool 1: Log query.

Reads a service's log file and returns lines matching a severity filter and/or
a text substring. In the real world this would hit Loki / CloudWatch / Elastic;
here we read a local file so the logic is identical but dependency-free.

Design notes (interview talking points):
- We cap the number of returned lines so a noisy service can't blow up the
  agent's context window.
- We return a structured dict (not just a string) so the agent — and our tests —
  can reason about counts, not just text.
"""

from pathlib import Path
from src.config import LOGS_DIR

# Severities ordered by importance. "min_severity=WARN" means WARN and ERROR.
_SEVERITY_ORDER = {"DEBUG": 0, "INFO": 1, "WARN": 2, "ERROR": 3}


def query_logs(
    service: str,
    min_severity: str = "INFO",
    contains: str | None = None,
    max_lines: int = 20,
) -> dict:
    """Return log lines for a service filtered by severity and optional text.

    Args:
        service: service name, e.g. "checkout-service" (maps to <service>.log).
        min_severity: only return lines at this severity or higher.
        contains: optional substring the line must contain.
        max_lines: hard cap on returned lines to protect the context window.

    Returns:
        dict with keys: service, matched_count, returned_count, lines, truncated.
    """
    min_severity = min_severity.upper()
    if min_severity not in _SEVERITY_ORDER:
        return {"error": f"unknown severity '{min_severity}'. "
                         f"valid: {list(_SEVERITY_ORDER)}"}

    log_path = Path(LOGS_DIR) / f"{service}.log"
    if not log_path.exists():
        return {"error": f"no log file found for service '{service}'"}

    threshold = _SEVERITY_ORDER[min_severity]
    matched: list[str] = []

    for raw in log_path.read_text().splitlines():
        line = raw.strip()
        if not line:
            continue
        # severity is the second whitespace-separated token after the timestamp
        parts = line.split()
        if len(parts) < 2:
            continue
        sev = parts[1].upper()
        if _SEVERITY_ORDER.get(sev, -1) < threshold:
            continue
        if contains and contains.lower() not in line.lower():
            continue
        matched.append(line)

    returned = matched[:max_lines]
    return {
        "service": service,
        "matched_count": len(matched),
        "returned_count": len(returned),
        "truncated": len(matched) > len(returned),
        "lines": returned,
    }


# Lets you run this file directly to eyeball the output:  python -m src.tools.log_query
if __name__ == "__main__":
    import json
    print(json.dumps(query_logs("checkout-service", min_severity="ERROR"), indent=2))
