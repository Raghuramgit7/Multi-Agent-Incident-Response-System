"""Phase 1 tests: prove each tool works in isolation before the agent uses them.

Run with:  .venv/bin/python -m pytest -v
"""

from src.tools.log_query import query_logs
from src.tools.metrics_fetch import fetch_metrics
from src.tools.runbook_lookup import lookup_runbook


# ---------- log_query ----------

def test_log_query_filters_by_severity():
    result = query_logs("checkout-service", min_severity="ERROR")
    assert result["matched_count"] == 5
    assert all("ERROR" in line for line in result["lines"])


def test_log_query_contains_filter():
    result = query_logs("checkout-service", min_severity="ERROR", contains="PoolExhausted")
    assert result["matched_count"] == 2


def test_log_query_respects_max_lines():
    result = query_logs("checkout-service", min_severity="INFO", max_lines=2)
    assert result["returned_count"] == 2
    assert result["truncated"] is True


def test_log_query_unknown_service_returns_error():
    result = query_logs("does-not-exist")
    assert "error" in result


def test_log_query_invalid_severity_returns_error():
    result = query_logs("checkout-service", min_severity="LOUD")
    assert "error" in result


# ---------- fetch_metrics ----------

def test_fetch_metrics_computes_peaks():
    result = fetch_metrics("checkout-service")
    assert result["peaks"]["cpu_pct"] == 91.2
    assert result["sample_count"] == 6


def test_fetch_metrics_flags_breaches():
    result = fetch_metrics("checkout-service")
    # CPU, latency, and error_rate all breach; memory does not.
    assert set(result["breaches"]) == {"cpu_pct", "latency_p99_ms", "error_rate"}
    assert "mem_pct" not in result["breaches"]


def test_fetch_metrics_unknown_service_returns_error():
    result = fetch_metrics("nope")
    assert "error" in result


# ---------- lookup_runbook ----------

def test_lookup_runbook_ranks_gateway_timeout_first():
    result = lookup_runbook("payment gateway timeout error")
    assert result["results"][0]["name"] == "gateway-timeout"


def test_lookup_runbook_finds_db_pool():
    result = lookup_runbook("db connection pool exhausted")
    assert result["results"][0]["name"] == "db-pool-exhausted"


def test_lookup_runbook_empty_query_returns_error():
    result = lookup_runbook("")
    assert "error" in result
