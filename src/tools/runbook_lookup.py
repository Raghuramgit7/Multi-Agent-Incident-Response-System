"""Tool 3: Runbook lookup.

Finds the most relevant remediation runbook for a given error/symptom query.

Phase 1 implementation: simple keyword overlap scoring (no embeddings).
Phase 3 will swap the internals for a Chroma vector store while keeping this
same function signature — so the agent code never changes. That stable interface
is the whole point of writing tools as clean functions.

Design notes:
- Returns a ranked list with scores so the agent can judge confidence.
- Keyword search is a deliberate baseline; in Phase 4 (LangSmith) we can measure
  whether the vector-store upgrade actually improves retrieval quality.
"""

import re
from pathlib import Path
from src.config import RUNBOOKS_DIR

_WORD = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> set[str]:
    return set(_WORD.findall(text.lower()))


def lookup_runbook(query: str, top_k: int = 2) -> dict:
    """Return the runbooks most relevant to a symptom/error query.

    Args:
        query: free-text symptom, e.g. "payment gateway timeout error".
        top_k: number of runbooks to return, ranked by relevance.

    Returns:
        dict with keys: query, results (list of {name, score, content}).
    """
    runbook_dir = Path(RUNBOOKS_DIR)
    files = sorted(runbook_dir.glob("*.md"))
    if not files:
        return {"error": "no runbooks found"}

    query_tokens = _tokenize(query)
    if not query_tokens:
        return {"error": "empty query"}

    scored = []
    for f in files:
        content = f.read_text()
        doc_tokens = _tokenize(content)
        # Score = how many query words appear in the doc (simple overlap).
        overlap = len(query_tokens & doc_tokens)
        score = overlap / len(query_tokens)
        scored.append((score, f.stem, content))

    scored.sort(key=lambda x: x[0], reverse=True)
    results = [
        {"name": name, "score": round(score, 3), "content": content}
        for score, name, content in scored[:top_k]
        if score > 0
    ]

    return {"query": query, "results": results}


if __name__ == "__main__":
    import json
    print(json.dumps(lookup_runbook("payment gateway timeout"), indent=2))
