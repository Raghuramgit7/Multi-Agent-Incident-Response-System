"""Local evaluation runner.

Runs the agent over every case in the dataset, scores each with our evaluators,
and prints a report. No external service required — results are immediate.

If a LangSmith API key is set in the environment, traces are automatically
uploaded too (see src/eval/langsmith_eval.py), but this runner stands alone.

Run:  python -m src.eval.run_eval
"""

import time

from src.agent.react_agent import run_with_trace
from src.eval.dataset import EVAL_CASES
from src.eval.evaluators import evaluate_case


def run_local_eval() -> dict:
    """Evaluate the agent over the dataset and print a per-case + summary report."""
    print(f"\nRunning evaluation over {len(EVAL_CASES)} cases...\n")
    per_case = []
    metric_totals: dict[str, float] = {}

    for case in EVAL_CASES:
        start = time.time()
        trace = run_with_trace(case["question"])
        elapsed = time.time() - start

        scores = evaluate_case(case, trace["answer"], trace["tool_calls"])
        per_case.append((case["id"], scores, elapsed))

        for metric, value in scores.items():
            metric_totals[metric] = metric_totals.get(metric, 0.0) + value

        print(f"[{case['id']}]  overall={scores['overall']:.2f}  ({elapsed:.1f}s)")
        print(f"    runbook_retrieval={scores['runbook_retrieval']:.2f}  "
              f"keyword_coverage={scores['keyword_coverage']:.2f}  "
              f"approval_flag={scores['approval_flag']:.2f}  "
              f"tool_sequence={scores['tool_sequence']:.2f}")

    n = len(EVAL_CASES)
    averages = {m: round(total / n, 3) for m, total in metric_totals.items()}

    print("\n================ SUMMARY ================")
    for metric, avg in averages.items():
        print(f"  {metric:>18}: {avg:.3f}")
    print("=========================================\n")

    return {"per_case": per_case, "averages": averages}


if __name__ == "__main__":
    run_local_eval()
