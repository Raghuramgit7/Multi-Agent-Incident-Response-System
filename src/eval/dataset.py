"""Evaluation dataset: incident scenarios with their expected outcomes.

Each case is one "exam question" for the agent. We record what a CORRECT response
looks like so evaluators can score the agent's actual response against it.

Fields:
  id                 : short name for the case.
  question           : what the user asks the agent.
  expected_runbook   : the runbook the agent SHOULD retrieve (by name).
  expected_keywords  : facts/phrases a good answer must mention (evidence).
  expect_approval    : True if the answer should flag a human-approval need.

Notice the questions vary in phrasing on purpose — some use exact error terms,
others use vague user language ("payments are hanging") — so we test whether
semantic retrieval and reasoning generalize, not just keyword matching.
"""

EVAL_CASES = [
    {
        "id": "gateway_timeout_direct",
        "question": "checkout-service is failing for customers. What's wrong and how do I fix it?",
        "expected_runbook": "gateway-timeout",
        "expected_keywords": ["gateway", "timeout", "3000", "error rate"],
        "expect_approval": True,
    },
    {
        "id": "gateway_timeout_vague",
        "question": "Customers say payments are hanging on checkout-service. Help.",
        "expected_runbook": "gateway-timeout",
        "expected_keywords": ["gateway", "timeout", "latency"],
        "expect_approval": True,
    },
    {
        "id": "db_pool_focused",
        "question": "checkout-service has database connection pool exhausted errors. What do I do?",
        "expected_runbook": "db-pool-exhausted",
        "expected_keywords": ["pool", "connection", "database"],
        # The db-pool runbook requires coordinating with the DBA before changing
        # the shared database — that IS a human gate, so we expect it flagged.
        "expect_approval": True,
    },
    {
        "id": "high_cpu",
        "question": "recommendation-service CPU is pegged near 90% and getting slow. Advice?",
        "expected_runbook": "high-cpu",
        "expected_keywords": ["cpu", "scale", "replicas"],
        # Data points at a recent deploy ("slow inference path after deploy v2.3.1"),
        # so the likely fix is a rollback, which the runbook says requires notifying
        # the team. That's a human gate, so we expect it flagged.
        "expect_approval": True,
    },
]
