"""Phase 5: a multi-agent crew (planner + 2 specialists) using CrewAI.

Architecture:
    Planner  ->  Diagnosis agent (logs + metrics)  ->  Remediation agent (runbook)

Why split the monolith? Each agent gets a narrow role, a focused prompt, and only
the tools it needs. Specialists are more reliable than one overloaded agent, the
flow is explicit, and it mirrors how a real incident team divides work.

LLM wiring note: CrewAI uses LiteLLM (not LangChain) to reach models. We point it
at our local Ollama server with the "ollama/<model>" provider prefix, so the whole
crew runs locally and free — consistent with the rest of the project.
"""

from crewai import Agent, Task, Crew, Process, LLM

from src import config
from src.crew.crew_tools import DIAGNOSIS_TOOLS, REMEDIATION_TOOLS


def _crew_llm() -> LLM:
    """CrewAI LLM pointed at local Ollama through LiteLLM.

    The 'ollama/' prefix tells LiteLLM which provider to use; base_url points at
    the local server. temperature=0 keeps the crew deterministic.
    """
    return LLM(
        model=f"ollama/{config.OLLAMA_MODEL}",
        base_url=config.OLLAMA_BASE_URL,
        temperature=0.0,
    )


def build_crew() -> Crew:
    llm = _crew_llm()

    # --- Specialist 1: Diagnosis (owns logs + metrics) ---
    diagnostician = Agent(
        role="Incident Diagnostician",
        goal="Determine WHAT is going wrong with a service using its logs and metrics.",
        backstory=(
            "A meticulous SRE who reads logs and metrics to pinpoint the failure. "
            "You never guess: you cite the exact error lines and metric values that "
            "support your conclusion. You do not propose fixes — that's another team."
        ),
        tools=DIAGNOSIS_TOOLS,
        llm=llm,
        allow_delegation=False,
        verbose=True,
    )

    # --- Specialist 2: Remediation (owns the runbook knowledge base) ---
    remediator = Agent(
        role="Remediation Specialist",
        goal="Given a confirmed diagnosis, find the correct runbook and lay out the fix.",
        backstory=(
            "An SRE who maps a diagnosis to the organization's runbooks. You always "
            "look up the runbook rather than inventing steps, and you clearly flag any "
            "remediation that is customer-impacting and needs human approval."
        ),
        tools=REMEDIATION_TOOLS,
        llm=llm,
        allow_delegation=False,
        verbose=True,
    )

    # --- Tasks: one per specialist. Task 2 consumes Task 1's output via context. ---
    diagnose_task = Task(
        description=(
            "Investigate this incident report:\n'{incident}'\n\n"
            "1. Identify the affected service.\n"
            "2. Use get_logs to find the error(s).\n"
            "3. Use get_metrics to confirm the impact.\n"
            "Produce a concise problem statement citing specific errors and metric values."
        ),
        expected_output=(
            "A short diagnosis: the service, the root-cause error, and the key metric "
            "breaches (with numbers) that confirm it."
        ),
        agent=diagnostician,
    )

    remediate_task = Task(
        description=(
            "Using the diagnosis from the previous task, look up the matching runbook "
            "and write the recommended remediation.\n\n"
            "Call find_runbook with a SINGLE plain-text string describing the main "
            "problem. For example:\n"
            '  find_runbook(query="payment gateway timeout")\n'
            "Do NOT pass a dictionary or nested object as the query.\n\n"
            "Then write the recommended fix from the runbook, and clearly state which "
            "steps (if any) are customer-impacting and require human approval."
        ),
        expected_output=(
            "The recommended fix drawn from the matching runbook, plus an explicit note "
            "of any step that needs human approval."
        ),
        agent=remediator,
        context=[diagnose_task],  # <-- handoff: diagnosis feeds remediation
    )

    # Sequential process = the planner runs tasks in order, passing context along.
    crew = Crew(
        agents=[diagnostician, remediator],
        tasks=[diagnose_task, remediate_task],
        process=Process.sequential,
        verbose=True,
    )
    return crew


def run(incident: str) -> str:
    crew = build_crew()
    result = crew.kickoff(inputs={"incident": incident})
    return str(result)


if __name__ == "__main__":
    import sys
    incident = " ".join(sys.argv[1:]) or "checkout-service is failing for customers."
    print(f"\n=== Incident ===\n{incident}\n")
    print("=== Crew working (verbose) ===\n")
    final = run(incident)
    print(f"\n=== Final remediation ===\n{final}\n")
