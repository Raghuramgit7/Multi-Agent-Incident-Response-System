"""Structured handoff contracts between agents.

In Phase 5 agents passed free-form text, which let detail leak (the diagnosis
described symptoms but didn't name the root-cause error, so remediation matched a
weaker runbook). Here we define explicit Pydantic models that each agent fills in.

Why this matters: a structured handoff is a CONTRACT. The diagnostician must
produce a root_cause; the remediator must declare approval_needed. Downstream
agents (and our router) get clean, typed fields instead of guessing from prose.
"""

from enum import Enum
from typing import List
from pydantic import BaseModel, Field


class Severity(str, Enum):
    low = "low"
    medium = "medium"
    high = "high"
    critical = "critical"


class RiskLevel(str, Enum):
    low = "low"
    medium = "medium"
    high = "high"


class Diagnosis(BaseModel):
    """Output contract for the Diagnostician agent."""
    service: str = Field(..., description="Affected service name.")
    root_cause: str = Field(..., description="The primary root-cause error/signature, e.g. 'GatewayTimeout'.")
    evidence: List[str] = Field(
        default_factory=list,
        description="Specific log lines and metric values supporting the diagnosis.",
    )
    severity: Severity = Field(..., description="Overall incident severity.")
    confidence: float = Field(
        ..., ge=0.0, le=1.0,
        description="0-1 confidence in this diagnosis; low values trigger more investigation.",
    )


class Remediation(BaseModel):
    """Output contract for the Remediation Specialist agent."""
    runbook: str = Field(..., description="Name of the matched runbook.")
    steps: List[str] = Field(default_factory=list, description="Ordered remediation steps.")
    risk_level: RiskLevel = Field(..., description="Risk of executing the fix.")
    approval_needed: bool = Field(..., description="True if any step is customer-impacting / needs human sign-off.")
    approval_reason: str = Field("", description="Why approval is needed, if it is.")


class IncidentReport(BaseModel):
    """Output contract for the Communications Specialist agent."""
    title: str = Field(..., description="One-line incident title.")
    summary: str = Field(..., description="Stakeholder-facing summary of what happened and the plan.")
    impact: str = Field(..., description="Customer/business impact.")
    status: str = Field(..., description="Current status, e.g. 'awaiting approval', 'mitigation proposed'.")
