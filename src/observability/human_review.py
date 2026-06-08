"""Human-review gate.

The safety capstone of the project. When a remediation is customer-impacting, the
system MUST pause and get explicit human approval before it would "execute". This
is the human-in-the-loop pattern that makes an autonomous agent safe to deploy.

We make the approver pluggable so the same gate works in three modes:
  - InteractiveApprover: prompts a human at the console (real use).
  - AutoApprover:        approves/denies automatically (tests, CI, demos).
A decision is always logged, so there is an audit trail of who approved what.
"""

from dataclasses import dataclass

from src.observability.logging_setup import get_logger

log = get_logger("human_review")


@dataclass
class ReviewDecision:
    approved: bool
    reviewer: str
    note: str = ""


class Approver:
    """Interface: given the proposed action, return a ReviewDecision."""

    def review(self, summary: str, reason: str) -> ReviewDecision:  # pragma: no cover
        raise NotImplementedError


class AutoApprover(Approver):
    """Non-interactive approver for tests/demos."""

    def __init__(self, approve: bool = True, reviewer: str = "auto"):
        self._approve = approve
        self._reviewer = reviewer

    def review(self, summary: str, reason: str) -> ReviewDecision:
        decision = ReviewDecision(
            approved=self._approve,
            reviewer=self._reviewer,
            note="auto-decision (non-interactive)",
        )
        log.info("AUTO review: approved=%s reviewer=%s", decision.approved, decision.reviewer)
        return decision


class InteractiveApprover(Approver):
    """Prompts a human at the console to approve or reject."""

    def review(self, summary: str, reason: str) -> ReviewDecision:
        print("\n" + "=" * 60)
        print("  HUMAN APPROVAL REQUIRED")
        print("=" * 60)
        print("Proposed remediation:\n")
        print(summary)
        print(f"\nWhy approval is needed:\n  {reason}")
        print("-" * 60)

        answer = input("Approve this remediation? [y/N]: ").strip().lower()
        approved = answer in ("y", "yes")
        reviewer = input("Your name/id (for the audit log): ").strip() or "unknown"
        note = ""
        if not approved:
            note = input("Reason for rejection (optional): ").strip()

        decision = ReviewDecision(approved=approved, reviewer=reviewer, note=note)
        log.info("HUMAN review: approved=%s reviewer=%s note=%s",
                 decision.approved, decision.reviewer, decision.note)
        return decision


def request_approval(approver: Approver, steps: list[str], reason: str) -> ReviewDecision:
    """Format the remediation steps and ask the given approver to decide."""
    summary = "\n".join(f"  {i+1}. {s}" for i, s in enumerate(steps))
    log.info("requesting human approval (reason: %s)", reason)
    return approver.review(summary, reason)
