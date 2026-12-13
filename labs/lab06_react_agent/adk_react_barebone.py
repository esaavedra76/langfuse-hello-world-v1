"""
Lab 06 - ReAct Agent (Google ADK) [BAREBONE]

Fact-verification agent using Google ADK's ``LlmAgent`` with plain-function
tools. ADK's internal agent loop drives the Reason / Act / Observe cycle.

Inline workflow with shared provider configuration.
"""

import asyncio
import os
import sys
import time

sys.stdout.reconfigure(encoding="utf-8")
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), "..", "..", ".env"))

from langfuse import get_client, observe, propagate_attributes
langfuse = get_client()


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

FACT_DATABASE = {
    "python_creator": "Guido van Rossum created Python in 1991.",
    "python_typing": "Python added type hints in version 3.5, released in 2015.",
    "docker_year": "Docker was first released in March 2013.",
    "kubernetes_origin": "Kubernetes was originally developed by Google and released in 2014.",
    "rust_creator": "Rust was created by Graydon Hoare at Mozilla. Version 1.0 released in May 2015.",
    "linux_creator": "Linux was created by Linus Torvalds in 1991.",
    "git_creator": "Git was created by Linus Torvalds in 2005 for Linux kernel development.",
}

CLAIMS = [
    "Python was created by Guido van Rossum and first released in 1991.",
    "Docker was released before Kubernetes.",
    "Rust was created at Google and first released in 2013.",
]
EXPECTED = [True, True, False]

FACTCHECK_PROMPT = _load_prompt("lab06_react_factcheck", "You are a fact-checking agent. Given a claim, verify it step by step.\n1. Use search_facts to find relevant information.\n2. Use verify_claim to check the claim against the evidence.\n3. Provide your final answer as VERIFIED: true or VERIFIED: false.")
VERIFY_PROMPT = _load_prompt("lab06_verify_claim", "You verify claims against evidence. Output exactly:\nVERIFIED: true|false\nConfidence: 0.0-1.0\nReason: one sentence")

FRAMEWORK = "google-adk"


def score_trace(name, value, *, data_type="NUMERIC", comment=None):
    kwargs = dict(trace_id=langfuse.get_current_trace_id(), name=name, value=value, data_type=data_type)
    if comment:
        kwargs["comment"] = comment
    langfuse.create_score(**kwargs)


def search_facts(query: str) -> str:
    """Search the fact database for relevant information.

    Args:
        query: A keyword like 'python', 'docker', or 'rust'.
    """
    query_lower = query.lower()
    results = [fact for key, fact in FACT_DATABASE.items()
               if any(word in key or word in fact.lower() for word in query_lower.split())]
    return "\n".join(results) if results else "No matching facts found."


def verify_claim(claim: str, evidence: str) -> str:
    """Verify a specific claim against provided evidence.

    Args:
        claim: The claim to verify.
        evidence: The evidence to check it against.
    """
    return traced_llm_call([
        {"role": "system", "content": VERIFY_PROMPT},
        {"role": "user", "content": f"Claim: {claim}\nEvidence: {evidence}"},
    ])


model = get_adk_model()
agent = LlmAgent(
    name="react_agent",
    model=model,
    instruction=FACTCHECK_PROMPT,
    tools=[search_facts, verify_claim],
)


def run_agent(agent, text: str, *, app: str) -> str:
    runner = InMemoryRunner(agent=agent, app_name=app)

    async def _run():
        session = await runner.session_service.create_session(app_name=app, user_id="lab-user")
        content = types.Content(role="user", parts=[types.Part(text=text)])
        out = ""
        async for event in runner.run_async(user_id="lab-user", session_id=session.id, new_message=content):
            if event.is_final_response() and event.content and event.content.parts:
                out = "".join(p.text for p in event.content.parts if getattr(p, "text", None))
        return out

    return asyncio.run(_run())


@observe(name="react-agent", as_type="agent")
def check_claim(claim: str, expected: bool) -> dict:
    langfuse.update_current_span(
        input=claim,
        metadata={"pattern": "react", "framework": FRAMEWORK, "expected": expected},
    )

    t0 = time.perf_counter()
    output = run_agent(agent, f"Verify this claim: {claim}", app="lab06-barebone")
    elapsed = time.perf_counter() - t0

    verdict_text = output.lower()
    if "verified: false" in verdict_text:
        verdict = False
    elif "verified: true" in verdict_text:
        verdict = True
    else:
        verdict = "true" in verdict_text and "false" not in verdict_text
    correct = verdict == expected

    score_trace("verification-accuracy", correct, data_type="BOOLEAN",
                comment=f"Verdict={verdict}, expected={expected}")

    langfuse.update_current_span(
        output=output,
        metadata={"verdict": verdict, "correct": correct, "elapsed_s": round(elapsed, 2)},
    )
    return {"verdict": verdict, "correct": correct, "output": output}


if __name__ == "__main__":
    print("=" * 70)
    print("  Lab 06: ReAct Agent (Barebone)")
    print(f"  Framework: {FRAMEWORK}  |  Model: {MODEL}")
    print("=" * 70)

    correct_count = 0
    for i, (claim, expected) in enumerate(zip(CLAIMS, EXPECTED), 1):
        print(f"\n{'─' * 60}  Claim {i}/{len(CLAIMS)}: {claim}")
        with propagate_attributes(tags=["lab-06", "react", FRAMEWORK, "barebone"]):
            result = check_claim(claim, expected)
        if result["correct"]:
            correct_count += 1
        label = "CORRECT" if result["correct"] else "WRONG"
        verdict_str = "TRUE" if result["verdict"] else "FALSE"
        expected_str = "TRUE" if expected else "FALSE"
        print(f"  Verdict: {verdict_str} (expected: {expected_str}) [{label}]")
        print(f"  [Output] {result['output'][:300]}")

    print(f"\n  Accuracy: {correct_count}/{len(CLAIMS)}")
    langfuse.flush()
    print("=" * 70)
