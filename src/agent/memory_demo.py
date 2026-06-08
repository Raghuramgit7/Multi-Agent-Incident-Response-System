"""Demo: short-term (conversation) memory in action.

Turn 1 diagnoses the incident. Turn 2 asks a follow-up that ONLY makes sense if
the agent remembers turn 1 ("the fix you recommended"). If it answers correctly
without us repeating the context, short-term memory works.

Run:  python -m src.agent.memory_demo
"""

from src.agent.react_agent import Conversation


def main():
    chat = Conversation(thread_id="incident-demo")

    print("\n========== TURN 1 ==========")
    print("User: checkout-service is failing. What's wrong and how do I fix it?\n")
    chat.ask("checkout-service is failing. What's wrong and how do I fix it?")

    print("\n========== TURN 2 (tests memory) ==========")
    print("User: Which of the steps you just recommended needs human approval, and why?\n")
    # Note: we do NOT restate the incident. The agent must recall turn 1.
    answer = chat.ask("Which of the steps you just recommended needs human approval, and why?")
    print(f"\n=== Turn 2 final answer ===\n{answer}\n")


if __name__ == "__main__":
    main()
