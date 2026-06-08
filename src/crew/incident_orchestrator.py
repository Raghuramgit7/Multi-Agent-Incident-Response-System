"""Phase 6: three agents + conditional handoff routing.

Agents:
    1. Diagnostician  (logs+metrics)  -> Diagnosis  {service, root_cause, evidence, severity, confidence}
    2. Remediator     (runbook store) -> Remediation {runbook, steps, risk_level, approval_needed}
    3. Communicator   (no tools)      -> IncidentReport {title, summary, impact, status}

Handoff logic (this is the point of Phase 6):
  - Structured handoffs: each agent emits a typed Pydantic object, so the next
    stage gets clean fields instead of parsing prose.
  - Conditional routing: a router inspects each result and decides the next step.
      * low diagnosis confidence  -> flag for re-investigation (don't trust it blindly)
      * remediation needs approval -> route THROUGH a human-review gate (Phase 7 hook)
      * otherwise                  -> straight to reporting

Design choice: CrewAI's sequential Crew is a fixed pipeline and doesn't do
content-based branching well, so we run each agent with CrewAI but implement the
ROUTING in our own orchestrator. Framework for agent execution; code for control
flow. This hybrid is deliberate and worth explaining.
"""

from crewai import Agent, Task, Crew, Process, LLM

from src import config
from src.crew.crew_tools import DIAGNOSIS_TOOLS, REMEDIATION_TOOLS
from src.crew.schemas import Diagnosis, Remediation, IncidentReport
from src.observability.logging_setup import get_logger, new_correlation_id
from src.observability.resilience import retry, run_stage, AgentError
from src.observability.human_review import (
    Approver, AutoApprover, request_approval,
)

log = get_logger("orchestrator")

# Confidence below this triggers a re-investigation flag instead of blind trust.
CONFIDENCE_THRESHOLD = 0.5


def _crew_llm() -> LLM:
    return LLM(
        model=f"ollama/{config.OLLAMA_MODEL}",
        base_url=config.OLLAMA_BASE_URL,
        temperature=0.0,
    )


# ---------------- agents ----------------

def _diagnostician(llm) -> Agent:
    return Agent(
        role="Incident Diagnostician",
        goal="Determine WHAT is wrong using logs and metrics, and name the root-cause error.",
        backstory=(
            "A meticulous SRE. You cite exact log lines and metric values. You name a "
            "specific root-cause error signature (e.g. 'GatewayTimeout', 'PoolExhausted'), "
            "not just symptoms. You report your confidence honestly."
        ),
        tools=DIAGNOSIS_TOOLS,
        llm=llm,
        allow_delegation=False,
        verbose=True,
    )


def _remediator(llm) -> Agent:
    return Agent(
        role="Remediation Specialist",
        goal="Map a confirmed root cause to the correct runbook and lay out the fix.",
        backstory=(
            "You look up runbooks rather than inventing steps, and you explicitly declare "
            "whether the fix is customer-impacting and needs human approval."
        ),
        tools=REMEDIATION_TOOLS,
        llm=llm,
        allow_delegation=False,
        verbose=True,
    )


def _communicator(llm) -> Agent:
    return Agent(
        role="Communications Specialist",
        goal="Write a clear, stakeholder-facing incident report from the diagnosis and remediation.",
        backstory=(
            "An incident commander who turns technical findings into a concise update for "
            "engineers and stakeholders: what happened, the impact, the plan, and current status."
        ),
        tools=[],  # communication needs no external tools
        llm=llm,
        allow_delegation=False,
        verbose=True,
    )


# ---------------- single-agent task runners (each returns a typed object) ----------------

@retry(max_attempts=3, base_delay=2.0)
def _run_task(agent: Agent, description: str, expected_output: str, output_model):
    """Run one agent on one task and parse its result into a Pydantic model.

    Wrapped in retry(): if the LLM server blips or parsing transiently fails, we
    back off and try again rather than crashing the whole incident flow.
    """
    task = Task(
        description=description,
        expected_output=expected_output,
        agent=agent,
        output_pydantic=output_model,
    )
    crew = Crew(agents=[agent], tasks=[task], process=Process.sequential, verbose=False)
    result = crew.kickoff()
    # result.pydantic holds the parsed model when output_pydantic is set.
    return result.pydantic if result.pydantic is not None else result


# ---------------- the orchestrator with routing ----------------

def handle_incident(incident: str, approver: Approver | None = None) -> dict:
    """Run the 3-agent flow with conditional routing, logging, error handling,
    and a real human-review gate.

    Args:
        incident: the incident report text.
        approver: how to obtain human approval when a fix needs it. Defaults to
            AutoApprover(approve=False) so non-interactive runs safely BLOCK rather
            than silently approving customer-impacting actions.
    """
    if approver is None:
        approver = AutoApprover(approve=False)

    llm = _crew_llm()
    cid = new_correlation_id()
    log.info("[%s] incident received: %s", cid, incident)
    trace = {"correlation_id": cid, "incident": incident, "route": []}

    # ---- Stage 1: Diagnosis (with error handling) ----
    try:
        diagnosis: Diagnosis = run_stage(
            "diagnose", _run_task,
            _diagnostician(llm),
            description=(
                f"Investigate this incident:\n'{incident}'\n\n"
                "Identify the affected service, use get_logs to find the error(s), and "
                "use get_metrics to confirm impact. Name the SPECIFIC root-cause error "
                "signature (e.g. 'GatewayTimeout', 'PoolExhausted'), list the evidence, "
                "set severity, and give your confidence (0-1)."
            ),
            expected_output="A Diagnosis object with service, root_cause, evidence, severity, confidence.",
            output_model=Diagnosis,
        )
    except AgentError as exc:
        log.error("[%s] diagnosis failed irrecoverably: %s", cid, exc)
        trace["route"].append("diagnose_failed")
        trace["status"] = "ABORTED: diagnosis stage failed"
        trace["error"] = str(exc)
        return trace

    trace["diagnosis"] = diagnosis.model_dump() if hasattr(diagnosis, "model_dump") else str(diagnosis)
    trace["route"].append("diagnose")
    log.info("[%s] diagnosis: root_cause=%s severity=%s confidence=%.2f", cid,
             getattr(diagnosis, "root_cause", "?"),
             getattr(diagnosis, "severity", "?"),
             getattr(diagnosis, "confidence", 0.0))

    # ---- ROUTING DECISION 1: low confidence -> flag for re-investigation ----
    if hasattr(diagnosis, "confidence") and diagnosis.confidence < CONFIDENCE_THRESHOLD:
        trace["route"].append("low_confidence_flag")
        trace["warning"] = (
            f"Diagnosis confidence {diagnosis.confidence:.2f} below "
            f"{CONFIDENCE_THRESHOLD}; recommend human re-investigation before acting."
        )
        log.warning("[%s] %s", cid, trace["warning"])

    # ---- Stage 2: Remediation ----
    root_cause = getattr(diagnosis, "root_cause", str(diagnosis))
    try:
        remediation: Remediation = run_stage(
            "remediate", _run_task,
            _remediator(llm),
            description=(
                f"The confirmed root cause is: '{root_cause}'.\n"
                "Call find_runbook with a SINGLE plain-text string describing this root cause "
                '(e.g. find_runbook(query="payment gateway timeout")). Do NOT pass a dict.\n'
                "Then list the remediation steps, set risk_level, and set approval_needed=true "
                "with an approval_reason if any step is customer-impacting."
            ),
            expected_output="A Remediation object with runbook, steps, risk_level, approval_needed, approval_reason.",
            output_model=Remediation,
        )
    except AgentError as exc:
        log.error("[%s] remediation failed: %s", cid, exc)
        trace["route"].append("remediate_failed")
        trace["status"] = "BLOCKED: could not determine remediation; escalate to human"
        trace["error"] = str(exc)
        return trace

    trace["remediation"] = remediation.model_dump() if hasattr(remediation, "model_dump") else str(remediation)
    trace["route"].append("remediate")
    log.info("[%s] remediation: runbook=%s risk=%s approval_needed=%s", cid,
             getattr(remediation, "runbook", "?"),
             getattr(remediation, "risk_level", "?"),
             getattr(remediation, "approval_needed", True))

    # ---- ROUTING DECISION 2: approval needed -> REAL human-review gate ----
    approval_needed = getattr(remediation, "approval_needed", True)
    if approval_needed:
        trace["route"].append("human_review_gate")
        reason = getattr(remediation, "approval_reason", "") or "customer-impacting remediation"
        decision = request_approval(
            approver,
            steps=getattr(remediation, "steps", []),
            reason=reason,
        )
        trace["human_review"] = {
            "required": True,
            "reason": reason,
            "approved": decision.approved,
            "reviewer": decision.reviewer,
            "note": decision.note,
        }
        if decision.approved:
            trace["route"].append("approved_execute")
            trace["status"] = f"APPROVED by {decision.reviewer}: remediation cleared to execute"
            log.info("[%s] remediation APPROVED by %s", cid, decision.reviewer)
        else:
            trace["route"].append("rejected_hold")
            trace["status"] = f"HELD: remediation rejected by {decision.reviewer}"
            log.warning("[%s] remediation REJECTED by %s", cid, decision.reviewer)
    else:
        trace["route"].append("auto_proceed")
        trace["status"] = "Low-risk remediation; proceeding without human gate"
        log.info("[%s] low-risk remediation; no approval required", cid)

    # ---- Stage 3: Communications report ----
    try:
        report: IncidentReport = run_stage(
            "report", _run_task,
            _communicator(llm),
            description=(
                "Write a stakeholder-facing incident report.\n"
                f"Incident: {incident}\n"
                f"Diagnosis: {trace['diagnosis']}\n"
                f"Remediation: {trace['remediation']}\n"
                f"Approval required: {approval_needed}\n"
                f"Approval status: {trace.get('status', '')}\n"
                "Set status appropriately ('awaiting approval', 'approved', 'on hold', etc.)."
            ),
            expected_output="An IncidentReport object with title, summary, impact, status.",
            output_model=IncidentReport,
        )
        trace["report"] = report.model_dump() if hasattr(report, "model_dump") else str(report)
    except AgentError as exc:
        # Reporting is the least critical stage; degrade gracefully.
        log.error("[%s] reporting failed (non-fatal): %s", cid, exc)
        trace["report"] = {"error": "report generation failed", "detail": str(exc)}
    trace["route"].append("report")

    log.info("[%s] route: %s", cid, " -> ".join(trace["route"]))
    return trace


if __name__ == "__main__":
    import sys, json
    from src.observability.human_review import InteractiveApprover, AutoApprover

    args = sys.argv[1:]
    # Use --auto to run non-interactively (auto-deny approval, safe default).
    interactive = "--auto" not in args
    incident_words = [a for a in args if a != "--auto"]
    incident = " ".join(incident_words) or "checkout-service is timing out on payments for customers."

    approver = InteractiveApprover() if interactive else AutoApprover(approve=False)

    print(f"\n=== Incident ===\n{incident}\n")
    result = handle_incident(incident, approver=approver)
    print("\n=== ROUTE TAKEN ===")
    print(" -> ".join(result["route"]))
    print("\n=== FULL TRACE ===")
    print(json.dumps(result, indent=2, default=str))
