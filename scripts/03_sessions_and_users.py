#!/usr/bin/env python3
"""
03_sessions_and_users.py — Demonstrates session and user tracking (SDK v4).

Real apps have multi-turn conversations, not isolated requests. Sessions group
related traces together; user IDs enable per-user debugging and analytics.

Shows:
  - Grouping multiple traces into a session (conversation)
  - Associating traces with user IDs
  - Using propagate_attributes() to set trace-level properties

UI: After running, go to Sessions (sidebar) to see grouped conversations,
    then Users (sidebar) to see alice and bob.

Note: session_id, user_id, and tags are set via propagate_attributes(),
which propagates them to all spans created within its context.
"""

import os, sys, uuid
sys.stdout.reconfigure(encoding="utf-8")
from dotenv import load_dotenv

load_dotenv()

from langfuse import get_client, observe, propagate_attributes
from ollama_client import OllamaClient
from prompt_loader import load_prompt, load_json

langfuse = get_client()
MODEL = os.getenv("OLLAMA_MODEL", "qwen3.5:4b")

openai_client = OllamaClient()


# ---------------------------------------------------------------------------
# Chat function that tracks session + user
# ---------------------------------------------------------------------------

@observe(as_type="generation", name="chat-turn")
def chat_turn(messages: list[dict]) -> str:
    """Single chat turn. Session and user are set by the caller via
    propagate_attributes(), which automatically applies them to this
    span and all child spans.
    """
    # Record model and input on the generation
    langfuse.update_current_generation(
        model=MODEL,
        input=messages,
    )

    response = openai_client.chat.completions.create(
        model=MODEL,
        messages=messages,
        max_tokens=200,
        temperature=0.7,
    )

    answer = response.choices[0].message.content
    langfuse.update_current_generation(
        output=answer,
        usage_details={
            "input": response.usage.prompt_tokens if response.usage else 0,
            "output": response.usage.completion_tokens if response.usage else 0,
        },
    )
    return answer


def simulate_conversation(user_id: str, session_id: str, conversation: list[str]):
    """Simulate a multi-turn conversation, accumulating message history.

    Each turn appends the user message and assistant reply to the messages
    list, giving the LLM full conversation context (like a real chatbot).
    Each turn creates a separate trace, but they share the same session_id
    so Langfuse groups them together in the Sessions view.

    propagate_attributes() is a context manager that sets session_id,
    user_id, and tags on ALL spans created within its scope.
    """
    messages = [
        {"role": "system", "content": load_prompt("03_chat_system.txt")},
    ]

    for i, user_msg in enumerate(conversation):
        print(f"  👤 User: {user_msg}")
        messages.append({"role": "user", "content": user_msg})

        with propagate_attributes(
            session_id=session_id,
            user_id=user_id,
            tags=["chat", "demo-sessions"],
        ):
            assistant_reply = chat_turn(messages)

        messages.append({"role": "assistant", "content": assistant_reply})
        print(f"  🤖 Bot:  {assistant_reply[:150]}...\n")


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("  Demo 03: Sessions & Users")
    print("=" * 60)

    # Load conversation data from external file
    conversations = load_json("03_conversations.json")

    for i, conv in enumerate(conversations, 1):
        session_id = f"session-{uuid.uuid4().hex[:8]}"
        user_id = conv["user_id"]
        print(f"\n📱 Session {i} ({session_id}) — User: {user_id}")
        print("-" * 40)
        simulate_conversation(
            user_id=user_id,
            session_id=session_id,
            conversation=conv["conversation"],
        )

    langfuse.flush()

    print("=" * 60)
    print("  ✅ Done! Open http://localhost:3000 →")
    print("     • Sessions (sidebar): see grouped conversation traces")
    print("     • Users (sidebar): see alice and bob with their usage")
    print("=" * 60)
