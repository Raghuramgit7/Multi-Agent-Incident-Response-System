"""Phase 2: a single ReAct agent built with LangGraph.

ReAct = Reason + Act. The agent loops:
  1. The LLM reasons about the question.
  2. It either calls a tool or gives a final answer.
  3. Tool output goes back to the LLM, which reasons again.
  4. Repeat until it answers.

We use LangGraph's prebuilt create_react_agent, which wires up exactly this loop:
an LLM node + a tool node + a conditional edge that loops while the LLM keeps
requesting tools. Later phases will replace this prebuilt with a custom graph so
you see the internals; for now this gets a working agent fast.
"""

from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import HumanMessage, SystemMessage

from src.llm import get_llm
from src.agent.tools import ALL_TOOLS

# The system prompt defines the agent's role and how it should use the tools.
SYSTEM_PROMPT = """You are an SRE incident-response assistant.

You have three tools: get_logs, get_metrics, find_runbook.

You MUST follow this exact procedure for every incident, in order:
1. Call get_logs to find the error(s) in the service's logs.
2. Call get_metrics to confirm the impact (latency, error rate, CPU, memory).
3. Call find_runbook to retrieve the recommended remediation. Pass it a short
   description of the main error you found (e.g. "payment gateway timeout").
4. ONLY AFTER calling all three tools, write your final answer.

Critical rules:
- NEVER describe or announce a tool call in text. Actually call the tool.
- Do NOT write your final answer until find_runbook has been called and returned.
- Your final answer must include: (a) what is happening, (b) the evidence
  (specific error lines and metric values), and (c) the recommended fix from the
  runbook. If the fix is customer-impacting, state that it needs human approval.
"""


def build_agent(checkpointer=None):
    """Construct the ReAct agent (LLM + tools + loop).

    Args:
        checkpointer: optional LangGraph checkpointer. When provided, the agent
            gains SHORT-TERM MEMORY: it persists conversation state keyed by a
            thread_id, so follow-up questions remember earlier turns.
    """
    llm = get_llm()
    agent = create_react_agent(llm, ALL_TOOLS, checkpointer=checkpointer)
    return agent


def _describe_message(msg) -> None:
    """Pretty-print one step of the agent's reasoning so we can watch the loop."""
    msg_type = msg.__class__.__name__

    # The LLM decided to call one or more tools.
    if getattr(msg, "tool_calls", None):
        for call in msg.tool_calls:
            args = ", ".join(f"{k}={v!r}" for k, v in call["args"].items())
            print(f"  [LLM -> tool] calling {call['name']}({args})")
    # A tool returned its result.
    elif msg_type == "ToolMessage":
        preview = msg.content.replace("\n", " ")
        if len(preview) > 200:
            preview = preview[:200] + " ...(truncated)"
        print(f"  [tool -> LLM] {msg.name} returned: {preview}")
    # The LLM produced plain text (reasoning or the final answer).
    elif msg_type == "AIMessage" and msg.content:
        print(f"  [LLM thinking/answer] {msg.content}")


def _stream_or_invoke(agent, inputs, config, stream):
    """Shared run logic: either stream steps or invoke once."""
    last_message = None
    if stream:
        seen = 0
        for state in agent.stream(inputs, config=config, stream_mode="values"):
            messages = state["messages"]
            for msg in messages[seen:]:
                _describe_message(msg)
            seen = len(messages)
            last_message = messages[-1]
        return last_message.content if last_message else ""

    result = agent.invoke(inputs, config=config)
    return result["messages"][-1].content


def run(question: str, max_steps: int = 8, stream: bool = True) -> str:
    """Run the agent on a single, stateless question (no memory)."""
    agent = build_agent()
    inputs = {
        "messages": [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=question),
        ]
    }
    config = {"recursion_limit": max_steps * 2}
    return _stream_or_invoke(agent, inputs, config, stream)


def run_with_trace(question: str, max_steps: int = 8) -> dict:
    """Run the agent and return the final answer PLUS the tool calls it made.

    Used by the evaluation harness so evaluators can inspect not just the answer
    but the agent's behavior (which tools it called and what they returned).

    Returns:
        {"answer": str, "tool_calls": [{"name", "args", "result"}]}
    """
    agent = build_agent()
    inputs = {
        "messages": [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=question),
        ]
    }
    config = {"recursion_limit": max_steps * 2}
    result = agent.invoke(inputs, config=config)
    messages = result["messages"]

    # Reconstruct tool calls by pairing each AI tool_call with its ToolMessage.
    tool_calls: list[dict] = []
    pending: dict[str, dict] = {}  # tool_call_id -> {name, args}
    for msg in messages:
        if getattr(msg, "tool_calls", None):
            for call in msg.tool_calls:
                pending[call["id"]] = {"name": call["name"], "args": call["args"]}
        elif msg.__class__.__name__ == "ToolMessage":
            info = pending.get(msg.tool_call_id, {"name": msg.name, "args": {}})
            tool_calls.append({
                "name": info["name"],
                "args": info["args"],
                "result": msg.content,
            })

    return {"answer": messages[-1].content, "tool_calls": tool_calls}


class Conversation:
    """A multi-turn session with SHORT-TERM MEMORY.

    All turns share one thread_id, so the agent remembers what was said earlier.
    The system prompt is sent only on the first turn; the checkpointer keeps the
    running history for us after that.

    Example:
        chat = Conversation()
        chat.ask("What's wrong with checkout-service?")
        chat.ask("Has the gateway issue happened before in this conversation?")
    """

    def __init__(self, thread_id: str = "session-1", max_steps: int = 8):
        # MemorySaver keeps history in RAM (fine for a demo). Swap for
        # SqliteSaver to persist across process restarts.
        self.agent = build_agent(checkpointer=MemorySaver())
        self.config = {
            "configurable": {"thread_id": thread_id},
            "recursion_limit": max_steps * 2,
        }
        self._first_turn = True

    def ask(self, question: str, stream: bool = True) -> str:
        # Only inject the system prompt once; later turns rely on saved history.
        msgs = []
        if self._first_turn:
            msgs.append(SystemMessage(content=SYSTEM_PROMPT))
            self._first_turn = False
        msgs.append(HumanMessage(content=question))
        return _stream_or_invoke(self.agent, {"messages": msgs}, self.config, stream)


if __name__ == "__main__":
    import sys
    q = " ".join(sys.argv[1:]) or "checkout-service is failing. What's wrong and how do I fix it?"
    print(f"\n=== Question ===\n{q}\n")
    print("=== Agent steps ===")
    answer = run(q)
    print(f"\n=== Final answer ===\n{answer}\n")
