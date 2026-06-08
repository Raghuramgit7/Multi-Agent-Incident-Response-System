"""CrewAI-native tool wrappers around the same Phase 1 functions.

CrewAI reaches tools differently from LangChain. To control argument schemas
precisely (so optional args stay optional), we subclass crewai.tools.BaseTool and
attach an explicit Pydantic args_schema. The underlying logic is still the same
tested functions from src/tools/ and src/memory/ — two frameworks, one tool core.

We deliberately give the DIAGNOSIS agent only logs+metrics tools, and the
REMEDIATION agent only the runbook tool. Scoping tools to roles is what keeps each
specialist focused and reliable.
"""

import json
from typing import Optional, Type

from pydantic import BaseModel, Field, field_validator
from crewai.tools import BaseTool

from src.tools.log_query import query_logs
from src.tools.metrics_fetch import fetch_metrics
from src.memory.vector_store import semantic_search


def _coerce_to_str(value):
    """Normalize flaky LLM tool inputs into a plain string.

    Small models sometimes pass a dict like {"description": "..."} or
    {"query": "..."} instead of a bare string (they echo the schema shape).
    Rather than fail the whole run, we extract a sensible string. This kind of
    defensive input handling is a practical necessity with smaller models.
    """
    if isinstance(value, dict):
        for key in ("description", "query", "value", "text"):
            if key in value and isinstance(value[key], str):
                return value[key]
        # Fall back to the first string value present.
        for v in value.values():
            if isinstance(v, str):
                return v
        return json.dumps(value)
    return value


# ---------- argument schemas ----------

class GetLogsArgs(BaseModel):
    service: str = Field(..., description="Service name, e.g. 'checkout-service'.")
    min_severity: str = Field("ERROR", description="DEBUG/INFO/WARN/ERROR; returns this level and above.")
    contains: Optional[str] = Field(None, description="Optional substring the log line must contain.")

    @field_validator("service", "min_severity", "contains", mode="before")
    @classmethod
    def _flatten(cls, v):
        return _coerce_to_str(v)


class GetMetricsArgs(BaseModel):
    service: str = Field(..., description="Service name, e.g. 'checkout-service'.")

    @field_validator("service", mode="before")
    @classmethod
    def _flatten(cls, v):
        return _coerce_to_str(v)


class FindRunbookArgs(BaseModel):
    query: str = Field(..., description="Short description of the problem, e.g. 'payment gateway timeout'.")

    @field_validator("query", mode="before")
    @classmethod
    def _flatten(cls, v):
        return _coerce_to_str(v)


# ---------- tools ----------

class GetLogsTool(BaseTool):
    name: str = "get_logs"
    description: str = (
        "Search a service's logs. Returns lines at the given severity or higher, "
        "optionally filtered by a substring. Use to find recent errors/warnings."
    )
    args_schema: Type[BaseModel] = GetLogsArgs

    def _run(self, service: str, min_severity: str = "ERROR", contains: Optional[str] = None) -> str:
        result = query_logs(service=service, min_severity=min_severity, contains=contains or None)
        return json.dumps(result, indent=2)


class GetMetricsTool(BaseTool):
    name: str = "get_metrics"
    description: str = (
        "Fetch a service's recent metrics (CPU, memory, latency, error rate). "
        "Returns peak values and which metrics breached alerting thresholds."
    )
    args_schema: Type[BaseModel] = GetMetricsArgs

    def _run(self, service: str) -> str:
        result = fetch_metrics(service=service)
        return json.dumps(result, indent=2)


class FindRunbookTool(BaseTool):
    name: str = "find_runbook"
    description: str = (
        "Look up the remediation runbook for a symptom or error using semantic "
        "search over the runbook knowledge base. Use AFTER the problem is understood."
    )
    args_schema: Type[BaseModel] = FindRunbookArgs

    def _run(self, query: str) -> str:
        result = semantic_search(query=query)
        return json.dumps(result, indent=2)


DIAGNOSIS_TOOLS = [GetLogsTool(), GetMetricsTool()]
REMEDIATION_TOOLS = [FindRunbookTool()]
