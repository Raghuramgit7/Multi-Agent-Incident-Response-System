"""LLM factory.

One place that builds the chat model. The rest of the codebase calls get_llm()
and never cares which provider is behind it. Swapping Ollama -> OpenAI later is a
one-line config change, not a code change.
"""

from src import config


def get_llm(temperature: float = 0.0):
    """Return a LangChain chat model based on LLM_PROVIDER in config.

    temperature=0.0 makes the agent deterministic/predictable, which is what we
    want for an incident-response tool (and for reproducible evaluation later).
    """
    provider = config.LLM_PROVIDER.lower()

    if provider == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(
            model=config.OLLAMA_MODEL,
            base_url=config.OLLAMA_BASE_URL,
            temperature=temperature,
        )

    if provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=config.LLM_MODEL,
            api_key=config.OPENAI_API_KEY,
            temperature=temperature,
        )

    raise ValueError(f"unknown LLM_PROVIDER '{provider}' (use 'ollama' or 'openai')")
