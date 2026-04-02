"""
Lab 06 - ReAct Agent (Pydantic AI)

Fact-verification agent using the ReAct (Reasoning + Acting) pattern.
Given a claim, the agent reasons about what to check, searches for evidence,
verifies the claim, and repeats until it can confirm or deny.

Pydantic AI's agent loop naturally implements ReAct — the agent reasons,
calls tools, observes results, and continues.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from labs._lab_common import (
    langfuse, observe, propagate_attributes,
    get_pydantic_model, pydantic_model_settings, traced_llm_call,
    score_trace, print_header, print_result, print_footer, Timer,
)
from pydantic_ai import Agent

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

FRAMEWORK = "pydantic-ai"

model = get_pydantic_model()
agent = Agent(
    model,
    system_prompt=(
        "You are a fact-checking agent. Given a claim, you must verify it step by step.\n"
        "Use search_facts to find relevant information, then verify_claim to check "
        "the claim against evidence.\n"
        "Think carefully about what needs to be verified. Search for each key fact "
        "separately if needed.\n"
        "After verification, provide your final verdict clearly stating "
        "VERIFIED: true or VERIFIED: false."
    ),
)


@agent.tool_plain
def search_facts(query: str) -> str:
    """Search the fact database for relevant information. Input a keyword like 'python', 'docker', 'rust', etc."""
    query_lower = query.lower()
    results = []
    for key, fact in FACT_DATABASE.items():
        if any(word in key or word in fact.lower() for word in query_lower.split()):
            results.append(fact)
    return "\n".join(results) if results else "No matching facts found."


@agent.tool_plain
def verify_claim(claim: str, evidence: str) -> str:
    """Verify a specific claim against provided evidence. Returns VERIFIED: true/false with confidence and reason."""
    return traced_llm_call([
        {"role": "system", "content": (
            "You verify claims against evidence. Output exactly:\n"
            "VERIFIED: true|false\nConfidence: 0.0-1.0\nReason: one sentence"
        )},
        {"role": "user", "content": f"Claim: {claim}\nEvidence: {evidence}"},
    ])


def _count_tool_calls(result) -> list[str]:
    names = []
    for msg in result.all_messages():
        for part in getattr(msg, "parts", []):
            if hasattr(part, "tool_name"):
                names.append(part.tool_name)
    return names


@observe(name="react-agent")
def check_claim(claim: str, expected: bool) -> dict:
    langfuse.update_current_span(
        input=claim,
        metadata={"pattern": "react", "framework": FRAMEWORK, "expected": expected},
    )

    result = agent.run_sync(
        f"Verify this claim: {claim}",
        model_settings=pydantic_model_settings(),
    )

    tools_used = _count_tool_calls(result)
    iterations = len([t for t in tools_used if t == "search_facts"])
    verdict = "true" in result.output.lower() and "false" not in result.output.lower()
    if "verified: false" in result.output.lower():
        verdict = False
    elif "verified: true" in result.output.lower():
        verdict = True
    correct = verdict == expected

    score_trace("verification-accuracy", correct, data_type="BOOLEAN",
                comment=f"Verdict={verdict}, expected={expected}")
    efficiency = max(0.0, 1.0 - (len(tools_used) - 2) * 0.2)
    score_trace("efficiency", efficiency,
                comment=f"{len(tools_used)} tool calls")

    langfuse.update_current_span(
        output=result.output,
        metadata={
            "tools_called": tools_used,
            "tool_count": len(tools_used),
            "iterations": iterations,
            "verdict": verdict,
            "correct": correct,
        },
    )
    return {"verdict": verdict, "correct": correct, "output": result.output}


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
