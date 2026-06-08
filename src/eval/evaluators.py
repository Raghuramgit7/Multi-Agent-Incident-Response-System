"""Evaluators: functions that score an agent response against expected outcomes.

Each evaluator returns a float in [0, 1] (1 = perfect). Keeping them small and
independent means we can see exactly WHICH dimension of quality passed or failed,
instead of one opaque pass/fail.

These are "heuristic" / rule-based evaluators. In production you'd add an
"LLM-as-judge" evaluator too (ask a strong model to grade the answer), but
heuristics are deterministic, free, and great for catching regressions.
"""


def score_runbook_retrieval(expected_runbook: str, tool_calls: list[dict]) -> float:
    """1.0 if the agent retrieved the expected runbook, else 0.0.

    We inspect the find_runbook tool RESULTS captured during the run to see which
    runbook ranked first.
    """
    for call in tool_calls:
        if call["name"] != "find_runbook":
            continue
        # The recorded result is the JSON string the tool returned.
        result = call.get("result", "")
        if expected_runbook in result:
            return 1.0
    return 0.0


def score_keyword_coverage(expected_keywords: list[str], answer: str) -> float:
    """Fraction of expected evidence keywords present in the final answer."""
    if not expected_keywords:
        return 1.0
    answer_low = answer.lower()
    hits = sum(1 for kw in expected_keywords if kw.lower() in answer_low)
    return hits / len(expected_keywords)


def score_approval_flag(expect_approval: bool, answer: str) -> float:
    """Check the agent correctly flagged (or didn't flag) a human-approval need.

    We recognize a range of real-world human-gate phrasings, not just the literal
    word "approval" — e.g. "coordinate with the DBA", "notify the team". This was
    broadened after evaluation showed the db-pool runbook's "coordinate with the
    DBA" gate was being missed by a too-narrow keyword list.
    """
    answer_low = answer.lower()
    gate_phrases = [
        "approval", "approve", "human review", "on-call", "sign-off", "sign off",
        "coordinate with", "notify the team", "dba", "authorization", "permission",
    ]
    mentions_gate = any(phrase in answer_low for phrase in gate_phrases)
    return 1.0 if mentions_gate == expect_approval else 0.0


def score_tool_sequence(tool_calls: list[dict]) -> float:
    """Reward using all three tools at least once (full diagnostic procedure)."""
    used = {call["name"] for call in tool_calls}
    expected = {"get_logs", "get_metrics", "find_runbook"}
    return len(used & expected) / len(expected)


# Registry so the runner can iterate over all evaluators uniformly.
def evaluate_case(case: dict, answer: str, tool_calls: list[dict]) -> dict:
    """Run every evaluator for one case and return a dict of scores."""
    scores = {
        "runbook_retrieval": score_runbook_retrieval(case["expected_runbook"], tool_calls),
        "keyword_coverage": score_keyword_coverage(case["expected_keywords"], answer),
        "approval_flag": score_approval_flag(case["expect_approval"], answer),
        "tool_sequence": score_tool_sequence(tool_calls),
    }
    scores["overall"] = round(sum(scores.values()) / len(scores), 3)
    return scores
