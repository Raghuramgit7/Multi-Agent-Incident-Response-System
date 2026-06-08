"""Phase 7 tests: logging, error handling, and the human-review gate.

These are fast (no LLM) — they exercise the resilience and review machinery
directly. Run:  .venv/bin/python -m pytest tests/test_phase7.py -v
"""

import pytest

from src.observability.resilience import retry, run_stage, AgentError
from src.observability.human_review import (
    AutoApprover, request_approval, ReviewDecision,
)


# ---------- retry ----------

def test_retry_succeeds_after_transient_failures():
    calls = {"n": 0}

    @retry(max_attempts=3, base_delay=0.0)
    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise ValueError("transient")
        return "ok"

    assert flaky() == "ok"
    assert calls["n"] == 3


def test_retry_gives_up_after_max_attempts():
    @retry(max_attempts=2, base_delay=0.0)
    def always_fails():
        raise RuntimeError("nope")

    with pytest.raises(RuntimeError):
        always_fails()


# ---------- run_stage ----------

def test_run_stage_wraps_failure_as_agenterror():
    def boom():
        raise ValueError("kaboom")

    with pytest.raises(AgentError) as exc:
        run_stage("diagnose", boom)
    assert exc.value.stage == "diagnose"


def test_run_stage_returns_result_on_success():
    assert run_stage("ok_stage", lambda: 42) == 42


# ---------- human review ----------

def test_auto_approver_approves():
    d = request_approval(AutoApprover(approve=True, reviewer="ci"),
                         steps=["restart pods"], reason="customer-impacting")
    assert isinstance(d, ReviewDecision)
    assert d.approved is True
    assert d.reviewer == "ci"


def test_auto_approver_denies_by_default_policy():
    d = request_approval(AutoApprover(approve=False),
                         steps=["restart pods"], reason="customer-impacting")
    assert d.approved is False
