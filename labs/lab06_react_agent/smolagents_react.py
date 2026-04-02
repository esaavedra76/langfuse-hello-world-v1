"""
Lab 06 - ReAct Agent (smolagents)

Fact-verification agent using the ReAct (Reasoning + Acting) pattern.
smolagents' ToolCallingAgent IS a ReAct agent by design — it naturally
follows the think-act-observe cycle.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from labs._lab_common import (
    langfuse, observe, propagate_attributes, get_smolagents_model,
    traced_llm_call, score_trace, print_header, print_result, print_footer, Timer,
)
from smolagents import ToolCallingAgent, tool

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

FRAMEWORK = "smolagents"


@tool
def search_facts(query: str) -> str:
    """Search the fact database for relevant information about a topic.
    Input a keyword like 'python', 'docker', 'rust', 'kubernetes', etc.

    Args:
        query: A search keyword or phrase to look up in the fact database.
    """
    query_lower = query.lower()
    results = []
    for key, fact in FACT_DATABASE.items():
        if any(word in key or word in fact.lower() for word in query_lower.split()):
            results.append(fact)
    return "\n".join(results) if results else "No matching facts found."


@tool
def verify_claim(claim: str, evidence: str) -> str:
    """Verify a specific claim against provided evidence using an LLM.
    Returns VERIFIED: true/false with confidence and reason.

    Args:
        claim: The claim to verify.
        evidence: The evidence to check the claim against.
    """
    return traced_llm_call([
        {"role": "system", "content": (
            "You verify claims against evidence. Output exactly:\n"
            "VERIFIED: true|false\nConfidence: 0.0-1.0\nReason: one sentence"
        )},
        {"role": "user", "content": f"Claim: {claim}\nEvidence: {evidence}"},
    ])


smolagents_model = get_smolagents_model()
agent = ToolCallingAgent(
    tools=[search_facts, verify_claim],
    model=smolagents_model,
    max_steps=8,
    system_prompt=(
        "You are a fact-checking agent. Given a claim, you must verify it step by step.\n"
        "1. Use search_facts to find relevant information for each part of the claim.\n"
        "2. Use verify_claim to check the claim against the gathered evidence.\n"
        "3. Provide your final answer clearly stating VERIFIED: true or VERIFIED: false."
    ),
)


def _extract_steps(agent_obj) -> tuple[list[str], int]:
    """Extract tool names and count steps from the agent's log."""
    tools = []
    for step in agent_obj.step_log:
        if hasattr(step, "tool_calls") and step.tool_calls:
            for tc in step.tool_calls:
                tools.append(tc.name)
    return tools, len(agent_obj.step_log)


@observe(name="react-agent")
def check_claim(claim: str, expected: bool) -> dict:
    langfuse.update_current_span(
        input=claim,
        metadata={"pattern": "react", "framework": FRAMEWORK, "expected": expected},
    )

    response = str(agent.run(f"Verify this claim: {claim}"))

    tools_used, step_count = _extract_steps(agent)
    response_lower = response.lower()

    verdict = "true" in response_lower and "false" not in response_lower
    if "verified: false" in response_lower:
        verdict = False
    elif "verified: true" in response_lower:
        verdict = True
    correct = verdict == expected

    score_trace("verification-accuracy", correct, data_type="BOOLEAN",
                comment=f"Verdict={verdict}, expected={expected}")
    efficiency = max(0.0, 1.0 - (len(tools_used) - 2) * 0.2)
    score_trace("efficiency", efficiency,
                comment=f"{len(tools_used)} tool calls, {step_count} steps")

    langfuse.update_current_span(
        output=response,
        metadata={
            "tools_called": tools_used,
            "tool_count": len(tools_used),
            "steps": step_count,
            "verdict": verdict,
            "correct": correct,
        },
    )
    return {"verdict": verdict, "correct": correct, "output": response}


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
