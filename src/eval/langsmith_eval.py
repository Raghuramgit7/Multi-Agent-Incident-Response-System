"""LangSmith integration (optional, activates only with an API key).

LangSmith gives you two things our local runner can't:
  1. A hosted UI showing every trace (each LLM + tool call, timings, token use).
  2. A managed Experiments view to compare eval runs over time (prompt v1 vs v2).

This module uploads our dataset and runs the same evaluators through LangSmith's
evaluate() so results appear in the LangSmith dashboard. If LANGSMITH_API_KEY is
not set, it prints setup instructions and exits cleanly — never blocks you.

Setup (free):
  1. Create an account at https://smith.langchain.com
  2. Settings -> API Keys -> create a key.
  3. Add to your .env:
         LANGSMITH_TRACING=true
         LANGSMITH_API_KEY=ls-...
         LANGSMITH_PROJECT=devops-incident-agent
  4. Run:  python -m src.eval.langsmith_eval

Run:  python -m src.eval.langsmith_eval
"""

import os

from src.agent.react_agent import run_with_trace
from src.eval.dataset import EVAL_CASES
from src.eval.evaluators import evaluate_case


def _has_key() -> bool:
    return bool(os.getenv("LANGSMITH_API_KEY"))


def _target(inputs: dict) -> dict:
    """Adapter: LangSmith passes a dict of inputs; we call our agent and return
    a dict of outputs. LangSmith records the trace automatically because tracing
    is enabled via env vars."""
    trace = run_with_trace(inputs["question"])
    return {"answer": trace["answer"], "tool_calls": trace["tool_calls"]}


def _make_evaluator(metric_name: str):
    """Wrap one of our scores as a LangSmith evaluator function."""
    def evaluator(run, example) -> dict:
        case = example.metadata or example.inputs  # our case fields live here
        answer = run.outputs.get("answer", "")
        tool_calls = run.outputs.get("tool_calls", [])
        scores = evaluate_case(case, answer, tool_calls)
        return {"key": metric_name, "score": scores[metric_name]}
    return evaluator


def main():
    if not _has_key():
        print(__doc__)
        print(">>> No LANGSMITH_API_KEY found. Skipping upload.")
        print(">>> Your local evaluation still works: python -m src.eval.run_eval")
        return

    # Tracing on -> every agent run is recorded in the LangSmith UI.
    os.environ.setdefault("LANGSMITH_TRACING", "true")

    from langsmith import Client
    from langsmith.evaluation import evaluate

    client = Client()
    dataset_name = "devops-incident-eval"

    # Create (or reuse) the dataset in LangSmith.
    if not client.has_dataset(dataset_name=dataset_name):
        ds = client.create_dataset(dataset_name=dataset_name)
        for case in EVAL_CASES:
            client.create_example(
                dataset_id=ds.id,
                inputs={"question": case["question"]},
                outputs={"expected_runbook": case["expected_runbook"]},
                metadata=case,  # full case so evaluators can read expectations
            )
        print(f"Created LangSmith dataset '{dataset_name}' with {len(EVAL_CASES)} cases.")
    else:
        print(f"Reusing existing LangSmith dataset '{dataset_name}'.")

    evaluators = [
        _make_evaluator(m)
        for m in ["runbook_retrieval", "keyword_coverage", "approval_flag", "tool_sequence"]
    ]

    print("Running evaluation through LangSmith (results will appear in the UI)...")
    evaluate(
        _target,
        data=dataset_name,
        evaluators=evaluators,
        experiment_prefix="incident-agent",
    )
    print("Done. Open https://smith.langchain.com to view traces and scores.")


if __name__ == "__main__":
    main()
