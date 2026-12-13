"""
Lab 14 - A2A Multi-Agent Debate (Google ADK) [BAREBONE]

Multi-perspective debate using Google ADK LlmAgent as the coordinator.
Perspective agents run on the remote A2A server. Uses the shared provider settings.
"""

import asyncio
import json
import os
import re
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), "..", "..", ".env"))

from langfuse import get_client, observe, propagate_attributes
langfuse = get_client()

from labs._a2a_protocol import A2AClient


def _load_prompt(name: str, default: str) -> str:
    if os.getenv("PROMPT_SOURCE", "file").lower() == "langfuse":
        try:
            return langfuse.get_prompt(name).prompt
        except Exception:
            pass
    return default


sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from labs._lab_common import MODEL, get_adk_model, get_provider, traced_llm_call

_PROVIDER = get_provider()

from google.adk.agents import LlmAgent
from google.adk.runners import InMemoryRunner
from google.genai import types

_data_path = os.path.join(os.path.dirname(__file__), "..", "..", "synthetic_data", "user_inputs", "lab14_a2a_debate.json")
with open(_data_path, encoding="utf-8") as f:
    _data = json.load(f)
DEBATE_TOPICS = _data["debate_topics"]

FRAMEWORK = "google-adk"

PROPOSER_PROMPT = _load_prompt("lab14_proposer", "You are a debate agent arguing from the {perspective} perspective. Present a well-reasoned argument in 3-4 paragraphs.")
JUDGE_PROMPT = _load_prompt("lab14_judge", 'Score the arguments. Return JSON: {"evaluations": [{"perspective": "...", "reasoning": 0.0-1.0}], "winner": "...", "verdict": "..."}')
COORD_PROMPT = _load_prompt("lab14_debate_system", "You coordinate a multi-perspective debate. Call submit_argument for each perspective, then call judge_arguments once.")

a2a_client = A2AClient()
_debate_arguments: list[dict] = []


def score_trace(name, value, *, data_type="NUMERIC", comment=None):
    kwargs = dict(trace_id=langfuse.get_current_trace_id(), name=name, value=value, data_type=data_type)
    if comment:
        kwargs["comment"] = comment
    langfuse.create_score(**kwargs)


def submit_argument(perspective: str, topic: str) -> str:
    """Submit a debate argument via A2A.

    Args:
        perspective: Perspective to argue from.
        topic: The debate topic.
    """
    a2a_client.register_agent(
        name=perspective,
        description=f"Debate agent arguing from the {perspective} perspective",
        capabilities=[perspective, "debate"],
        system_prompt=PROPOSER_PROMPT.replace("{perspective}", perspective),
    )
    r = a2a_client.send_task(perspective, f"{topic}\n\nArgue from {perspective}.", sender="coordinator")
    argument = ""
    if r.get("state") == "completed" and r.get("artifacts"):
        argument = r["artifacts"][0]["content"]
    _debate_arguments.append({"perspective": perspective, "argument": argument})
    return f"[{perspective}] submitted ({len(argument)} chars)."


def judge_arguments(arguments_summary: str) -> str:
    """Score all submitted arguments.

    Args:
        arguments_summary: Short note; uses all submitted arguments.
    """
    if not _debate_arguments:
        return "No arguments yet."
    text = "\n\n".join(f"=== {a['perspective'].upper()} ===\n{a['argument']}" for a in _debate_arguments)
    return traced_llm_call(
        [{"role": "system", "content": JUDGE_PROMPT},
         {"role": "user", "content": f"Arguments:\n{text}"}],
        temperature=0.3,
    )


model = get_adk_model()
agent = LlmAgent(
    name="a2a_debate_coordinator",
    model=model,
    instruction=COORD_PROMPT,
    tools=[submit_argument, judge_arguments],
)


def run_agent(agent, text, *, app):
    runner = InMemoryRunner(agent=agent, app_name=app)

    async def _run():
        session = await runner.session_service.create_session(app_name=app, user_id="lab-user")
        content = types.Content(role="user", parts=[types.Part(text=text)])
        out = ""
        async for ev in runner.run_async(user_id="lab-user", session_id=session.id, new_message=content):
            if ev.is_final_response() and ev.content and ev.content.parts:
                out = "".join(p.text for p in ev.content.parts if getattr(p, "text", None))
        return out

    return asyncio.run(_run())


@observe(name="a2a-debate", as_type="agent")
def run_debate(td: dict) -> dict:
    global _debate_arguments
    _debate_arguments = []
    a2a_client.clear_agents()

    topic = td["topic"]
    perspectives = td.get("perspectives", [])
    expected_terms = td.get("expected_terms", [])

    langfuse.update_current_span(input=topic, metadata={"pattern": "a2a-debate", "framework": FRAMEWORK})

    t0 = time.perf_counter()
    prompt = (f"Perspectives: {', '.join(perspectives)}. Submit an argument for each, then judge.\n\nTopic: {topic}")
    answer = run_agent(agent, prompt, app="lab14-barebone")
    elapsed = time.perf_counter() - t0

    perspectives_argued = [a["perspective"] for a in _debate_arguments]
    evaluation = {}
    m = re.search(r'\{[\s\S]*\}', answer)
    if m:
        try:
            evaluation = json.loads(m.group())
        except (json.JSONDecodeError, TypeError):
            pass

    coverage = (sum(1 for p in perspectives if p in perspectives_argued) / len(perspectives)) if perspectives else 1.0
    score_trace("debate-coverage", coverage)
    evals = evaluation.get("evaluations", [])
    jq = sum(float(e.get("reasoning", 0)) for e in evals) / len(evals) if evals else 0.0
    score_trace("judge-quality", jq)
    score_trace("perspective-count", float(len(perspectives_argued)))
    grounded = all(t.lower() in answer.lower() for t in expected_terms) if expected_terms else True
    score_trace("answer-grounded", grounded, data_type="BOOLEAN")

    langfuse.update_current_span(output=answer, metadata={
        "debate_coverage": coverage, "judge_quality": jq,
        "perspectives_argued": perspectives_argued, "winner": evaluation.get("winner", "unknown"),
        "elapsed_s": round(elapsed, 2),
    })
    return {"answer": answer, "coverage": coverage, "judge_quality": jq,
            "perspectives_argued": perspectives_argued, "grounded": grounded,
            "winner": evaluation.get("winner", "unknown")}


if __name__ == "__main__":
    print("=" * 70)
    print("  Lab 14: A2A Multi-Agent Debate (Barebone)")
    print(f"  Framework: {FRAMEWORK}  |  Model: {MODEL}")
    print("=" * 70)

    for i, td in enumerate(DEBATE_TOPICS, 1):
        print(f"\n{'─' * 60}  Topic {i}: {td['topic']}")
        print(f"  Perspectives: {td.get('perspectives', [])}")
        with propagate_attributes(tags=["lab-14", "a2a-debate", FRAMEWORK, "barebone"]):
            r = run_debate(td)
        print(f"  Perspectives argued: {r['perspectives_argued']} | Coverage: {r['coverage']:.2f}")
        print(f"  Winner: {r['winner']}")
        print(f"  [Verdict] {r['answer'][:400]}")

    langfuse.flush()
    print("=" * 70)
