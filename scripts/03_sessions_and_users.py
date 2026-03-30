#!/usr/bin/env python3
"""
03_sessions_and_users.py — Demonstrates session and user tracking.

Shows:
  - Grouping multiple traces into a session (conversation)
  - Associating traces with user IDs
  - Viewing sessions in the Langfuse UI
"""

import os, sys, uuid
from datetime import datetime, timezone
sys.stdout.reconfigure(encoding="utf-8")
from dotenv import load_dotenv

load_dotenv()

from langfuse import get_client, observe
from langfuse.api.ingestion.types import IngestionEvent_TraceCreate, TraceBody
from ollama_client import OllamaClient
from prompt_loader import load_prompt

langfuse = get_client()
MODEL = os.getenv("OLLAMA_MODEL", "qwen3.5:4b")

openai_client = OllamaClient()


# ---------------------------------------------------------------------------
# Chat function that tracks session + user
# ---------------------------------------------------------------------------
@observe(as_type="generation", name="chat-turn")
def chat_turn(messages: list[dict], session_id: str, user_id: str) -> str:
    """Single chat turn, tracked under a session and user."""
    # Set session_id, user_id, and tags on the trace via the ingestion API.
    # The @observe decorator creates the trace, but does not support
    # session_id/user_id directly — we patch it via a trace update event.
    trace_id = langfuse.get_current_trace_id()
    langfuse.api.ingestion.batch(batch=[
        IngestionEvent_TraceCreate(
            id=str(uuid.uuid4()),
            timestamp=datetime.now(timezone.utc).isoformat(),
            body=TraceBody(
                id=trace_id,
                session_id=session_id,
                user_id=user_id,
                tags=["chat", "demo-sessions"],
            ),
        ),
    ])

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
    """Simulate a multi-turn conversation."""
    messages = [
        {"role": "system", "content": load_prompt("03_chat_system.txt")},
    ]

    for i, user_msg in enumerate(conversation):
        print(f"  👤 User: {user_msg}")
        messages.append({"role": "user", "content": user_msg})

        assistant_reply = chat_turn(messages, session_id=session_id, user_id=user_id)
        messages.append({"role": "assistant", "content": assistant_reply})
        print(f"  🤖 Bot:  {assistant_reply[:150]}...\n")


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("  Demo 03: Sessions & Users")
    print("=" * 60)

    # Conversation 1: User Alice
    session_1 = f"session-{uuid.uuid4().hex[:8]}"
    print(f"\n📱 Session 1 ({session_1}) — User: alice")
    print("-" * 40)
    simulate_conversation(
        user_id="alice",
        session_id=session_1,
        conversation=[
            "What is machine learning?",
            "How is it different from deep learning?",
            "Give me a real-world example.",
        ],
    )

    # Conversation 2: User Bob
    session_2 = f"session-{uuid.uuid4().hex[:8]}"
    print(f"\n📱 Session 2 ({session_2}) — User: bob")
    print("-" * 40)
    simulate_conversation(
        user_id="bob",
        session_id=session_2,
        conversation=[
            "What programming language should I learn first?",
            "Why Python over JavaScript?",
        ],
    )

    langfuse.flush()

    print("=" * 60)
    print("  ✅ Done! Open http://localhost:3000 →")
    print("     • Sessions: see grouped conversation traces")
    print("     • Users: see alice and bob with their usage")
    print("=" * 60)
