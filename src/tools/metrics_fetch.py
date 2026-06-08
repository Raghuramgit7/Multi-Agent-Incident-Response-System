"""Tool 2: Metrics fetch.

Reads time-series metrics for a service and returns both the raw samples and a
computed summary (peaks + whether thresholds were breached). In production this
would query Prometheus; here we read local JSON.

Design notes:
- We compute peaks and threshold breaches *in the tool*, not in the LLM. LLMs are
  bad at arithmetic over many numbers; do the math in code and hand the agent
  conclusions it can reason about. This is a key reliability pattern.
"""

import json
from pathlib import Path
from src.config import METRICS_DIR

# Alerting thresholds. Crossing these is what makes a metric "interesting".
_THRESHOLDS = {
    "cpu_pct": 85.0,
    "mem_pct": 85.0,
    "latency_p99_ms": 1000.0,
    "error_rate": 0.10,
}


def fetch_metrics(service: str) -> dict:
    """Return metric samples for a service plus a computed summary.

    Args:
        service: service name (maps to <service>.json).

    Returns:
        dict with keys: service, sample_count, peaks, breaches, samples.
        peaks    -> max observed value per metric.
        breaches -> metrics whose peak crossed its alerting threshold.
    """
    path = Path(METRICS_DIR) / f"{service}.json"
    if not path.exists():
        return {"error": f"no metrics found for service '{service}'"}

    try:
        data = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        return {"error": f"metrics file for '{service}' is not valid JSON: {exc}"}

    samples = data.get("samples", [])
    if not samples:
        return {"error": f"metrics file for '{service}' has no samples"}

    # Compute the peak (max) of each numeric metric across all samples.
    peaks: dict[str, float] = {}
    for sample in samples:
        for metric, value in sample.items():
            if metric == "timestamp":
                continue
            if not isinstance(value, (int, float)):
                continue
            peaks[metric] = max(peaks.get(metric, float("-inf")), value)

    # A breach = peak crossed the threshold for that metric.
    breaches = {
        metric: {"peak": peaks[metric], "threshold": limit}
        for metric, limit in _THRESHOLDS.items()
        if metric in peaks and peaks[metric] >= limit
    }

    return {
        "service": service,
        "sample_count": len(samples),
        "peaks": peaks,
        "breaches": breaches,
        "samples": samples,
    }


if __name__ == "__main__":
    print(json.dumps(fetch_metrics("checkout-service"), indent=2))
