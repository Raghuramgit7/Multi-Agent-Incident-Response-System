"""Wrap the plain Phase-1 functions as LangChain tools.

The @tool decorator turns a function into something the LLM can call. The
*docstring and type hints become the tool's schema* — that's how the model knows
what each tool does and what arguments to pass. Write these docstrings carefully:
they are effectively prompt text the model reads when deciding what to do.

Note we keep the real logic in src/tools/ (tested in Phase 1) and only add a
thin LangChain wrapper here. Separation of concerns: business logic vs. framework.
"""

import json
from langchain_core.tools import tool

from src.tools.log_query import query_logs
from src.tools.metrics_fetch import fetch_metrics
# Phase 1 keyword lookup kept for reference/fallback; Phase 3 uses semantic search.
from src.tools.runbook_lookup import lookup_runbook  # noqa: F401


@tool
def get_logs(service: str, min_severity: str = "ERROR", contains: str = "") -> str:
    """Search a service's logs. Use this to see recent errors/warnings.

    Args:
        service: the service name, e.g. "checkout-service".
        min_severity: one of DEBUG, INFO, WARN, ERROR. Returns this level and above.
        contains: optional text the log line must contain (e.g. an error code).
    """
    result = query_logs(
        service=service,
        min_severity=min_severity,
        contains=contains or None,
    )
    return json.dumps(result, indent=2)


@tool
def get_metrics(service: str) -> str:
    """Fetch a service's recent metrics (CPU, memory, latency, error rate).

    Returns peak values and which metrics breached their alerting thresholds.
    Use this to confirm whether an incident shows up in the numbers.

    Args:
        service: the service name, e.g. "checkout-service".
    """
    result = fetch_metrics(service=service)
    return json.dumps(result, indent=2)


@tool
def find_runbook(query: str) -> str:
    """Look up the remediation runbook for a symptom or error.

    Uses semantic search (vector store / long-term memory), so it matches by
    meaning, not just keywords. Use this AFTER you understand the problem.

    Args:
        query: a short description of the problem, e.g. "payment gateway timeout".
    """
    # Phase 3 upgrade: semantic_search (vector store) replaces the keyword lookup.
    # Same return shape, so the agent behaves identically — just retrieves better.
    from src.memory.vector_store import semantic_search
    result = semantic_search(query=query)
    return json.dumps(result, indent=2)


# The list the agent will be given.
ALL_TOOLS = [get_logs, get_metrics, find_runbook]
