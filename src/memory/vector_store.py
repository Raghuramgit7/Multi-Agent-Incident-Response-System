"""Long-term memory: a Chroma vector store over the runbooks.

This is the RAG (retrieval-augmented generation) backbone. We:
  1. Embed each runbook into a vector that captures its MEANING.
  2. Persist those vectors in Chroma (a local, on-disk vector database).
  3. At query time, embed the question and return the nearest runbooks by meaning,
     so "payments are hanging" can still find the "gateway timeout" runbook even
     though they share no keywords.

Why this matters vs. the Phase 1 keyword search: keyword search needs exact word
overlap; semantic search matches intent. We keep the same function name
(semantic_search) so the tool layer can swap to this without changing the agent.
"""

import os

# Chroma's anonymized telemetry is noisy and occasionally errors on some
# versions. Disable it before importing chromadb. Purely cosmetic.
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
os.environ.setdefault("CHROMA_TELEMETRY_ENABLED", "False")

from pathlib import Path

from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_core.documents import Document

from src import config

# A single named collection inside Chroma holds our runbook vectors.
_COLLECTION = "runbooks"


def _get_embeddings() -> OllamaEmbeddings:
    """The embedding model that turns text into vectors (local Ollama)."""
    return OllamaEmbeddings(
        model=config.OLLAMA_EMBED_MODEL,
        base_url=config.OLLAMA_BASE_URL,
    )


def _load_runbook_documents() -> list[Document]:
    """Read every runbook markdown file into a LangChain Document.

    metadata['name'] keeps the runbook's filename so we can cite which runbook
    a recommendation came from.
    """
    docs: list[Document] = []
    for path in sorted(Path(config.RUNBOOKS_DIR).glob("*.md")):
        docs.append(
            Document(page_content=path.read_text(), metadata={"name": path.stem})
        )
    return docs


def build_store(force: bool = False) -> Chroma:
    """Create (or load) the persisted Chroma store.

    Embedding is the expensive step, so we only ingest documents when the store
    doesn't exist yet (or force=True). After that we just open it from disk.
    """
    persist_dir = str(config.VECTOR_DB_DIR)
    already_built = config.VECTOR_DB_DIR.exists() and any(config.VECTOR_DB_DIR.iterdir())

    store = Chroma(
        collection_name=_COLLECTION,
        embedding_function=_get_embeddings(),
        persist_directory=persist_dir,
    )

    if force or not already_built:
        docs = _load_runbook_documents()
        if docs:
            # Wipe any partial state, then ingest fresh.
            try:
                store.delete_collection()
            except Exception:
                pass
            store = Chroma.from_documents(
                documents=docs,
                embedding=_get_embeddings(),
                collection_name=_COLLECTION,
                persist_directory=persist_dir,
            )
    return store


def semantic_search(query: str, top_k: int = 2) -> dict:
    """Return the runbooks most semantically similar to the query.

    Same return shape as the Phase 1 keyword lookup_runbook, so callers don't
    have to change: {query, results: [{name, score, content}]}.
    Here `score` is a similarity score in [0,1] (higher = closer in meaning).
    """
    if not query or not query.strip():
        return {"error": "empty query"}

    store = build_store()
    # similarity_search_with_relevance_scores returns (Document, score) pairs.
    hits = store.similarity_search_with_relevance_scores(query, k=top_k)

    results = [
        {
            "name": doc.metadata.get("name", "unknown"),
            "score": round(float(score), 3),
            "content": doc.page_content,
        }
        for doc, score in hits
    ]
    return {"query": query, "results": results}


# Build/refresh the store from the command line:  python -m src.memory.vector_store
if __name__ == "__main__":
    import json
    print("Building vector store from runbooks...")
    build_store(force=True)
    print("Done. Test query: 'payments are hanging for customers'\n")
    print(json.dumps(semantic_search("payments are hanging for customers"), indent=2))
