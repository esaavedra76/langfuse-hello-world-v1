"""
Lab 06 - ReAct Agent (Google ADK)

Fact-verification agent using Google ADK's ``LlmAgent`` with plain-function
tools. ADK's internal agent loop drives the Reason / Act / Observe cycle.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from labs._lab_common import (
    langfuse, observe, propagate_attributes,
    get_adk_model, run_adk_agent_sync, traced_llm_call,
    score_trace, print_header, print_result, print_footer, Timer,
)
from google.adk.agents import LlmAgent
from prompt_loader import load_prompt, load_user_inputs

_lab06_data = load_user_inputs("lab06_react_claims.json")
FACT_DATABASE = _lab06_data["fact_database"]
CLAIMS = _lab06_data["claims"]
EXPECTED = _lab06_data["expected"]

FRAMEWORK = "google-adk"


def search_facts(query: str) -> str:
    """Search the fact database for relevant information.

    Args:
        query: A keyword like 'python', 'docker', or 'rust'.

    Returns:
        Matching facts, one per line, or a not-found message.
    """
    query_lower = query.lower()
    results = []
    for key, fact in FACT_DATABASE.items():
        if any(word in key or word in fact.lower() for word in query_lower.split()):
            results.append(fact)
    return "\n".join(results) if results else "No matching facts found."


def verify_claim(claim: str, evidence: str) -> str:
    """Verify a specific claim against provided evidence.

    Args:
        claim: The claim to verify.
        evidence: The evidence to check it against.

    Returns:
        A verdict line like 'VERIFIED: true/false' with confidence and reason.
    """
    return traced_llm_call([
        {"role": "system", "content": load_prompt("lab06_verify_claim.txt")},
        {"role": "user", "content": f"Claim: {claim}\nEvidence: {evidence}"},
    ])


model = get_adk_model()
agent = LlmAgent(
    name="react_agent",
    model=model,
    instruction=load_prompt("lab06_react_factcheck.txt"),
    tools=[search_facts, verify_claim],
)


@observe(name="react-agent", as_type="agent")
def check_claim(claim: str, expected: bool) -> dict:
    langfuse.update_current_span(
        input=claim,
        metadata={"pattern": "react", "framework": FRAMEWORK, "expected": expected},
    )

    output = run_adk_agent_sync(agent, f"Verify this claim: {claim}", app_name="lab06-react")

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
        metadata={"verdict": verdict, "correct": correct},
    )
    return {"verdict": verdict, "correct": correct, "output": output}


if __name__ == "__main__":
    print_header(6, "ReAct Agent", FRAMEWORK)

    correct_count = 0
    for i, (claim, expected) in enumerate(zip(CLAIMS, EXPECTED), 1):
        print(f"\n{'─' * 60}")
        print(f"  Claim {i}/{len(CLAIMS)}: {claim}")

        with propagate_attributes(
            tags=["lab-06", "react", FRAMEWORK],
            metadata={"pattern": "react"},
        ):
            with Timer("react-check"):
                result = check_claim(claim, expected)

        if result["correct"]:
            correct_count += 1
        label = "CORRECT" if result["correct"] else "WRONG"
        verdict_str = "TRUE" if result["verdict"] else "FALSE"
        expected_str = "TRUE" if expected else "FALSE"
        print(f"  Verdict: {verdict_str} (expected: {expected_str}) [{label}]")
        print_result("Output", result["output"])

    print(f"\n{'─' * 60}")
    print(f"  Accuracy: {correct_count}/{len(CLAIMS)}")

    print_footer()
