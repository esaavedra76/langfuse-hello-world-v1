"""
Lab 06 - ReAct Agent (LangGraph)

Fact-verification agent using the ReAct (Reasoning + Acting) pattern.
Implements an explicit Think -> Act -> Observe cyclic graph.
"""

import re, sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from labs._lab_common import (
    langfuse, observe, propagate_attributes, traced_llm_call,
    score_trace, print_header, print_result, print_footer, Timer,
)
from langgraph.graph import StateGraph, START, END
from typing import TypedDict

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
FRAMEWORK = "langgraph"
MAX_ITERATIONS = 5


class ReActState(TypedDict):
    claim: str
    thoughts: list
    actions: list
    observations: list
    iteration: int
    verdict: str


def search_facts(query: str) -> str:
    q = query.lower()
    hits = [f for k, f in FACT_DATABASE.items() if any(w in k or w in f.lower() for w in q.split())]
    return "\n".join(hits) if hits else "No matching facts found."


def _format_history(s: ReActState) -> str:
    parts = []
    for i in range(len(s["thoughts"])):
        parts.append(f"Thought {i+1}: {s['thoughts'][i]}")
        if i < len(s["actions"]): parts.append(f"Action {i+1}: {s['actions'][i]}")
        if i < len(s["observations"]): parts.append(f"Observation {i+1}: {s['observations'][i]}")
    return "\n".join(parts) if parts else "(no history yet)"


@observe(name="think")
def think_node(state: ReActState) -> dict:
    """LLM reasons about what to do next."""
    content = traced_llm_call([
        {"role": "system", "content": (
            "You are fact-checking a claim. Given the claim and history, decide your next step.\n"
            "Output EXACTLY one of these formats:\n"
            "Thought: your reasoning\nAction: search(query)\n"
            "OR\nThought: your reasoning\nAction: verify(evidence summary)\n"
            "OR\nThought: your reasoning\nAction: conclude(true) or conclude(false)"
        )},
        {"role": "user", "content": f"Claim: {state['claim']}\n\nHistory:\n{_format_history(state)}"},
    ])
    thought = content.split("Action:")[0].replace("Thought:", "").strip() if "Action:" in content else content
    m = re.search(r"Action:\s*(\w+)\((.+?)\)", content, re.DOTALL)
    a_type = m.group(1).lower() if m else "conclude"
    a_arg = m.group(2).strip().strip("'\"") if m else "false"

    result: dict = {
        "thoughts": list(state["thoughts"]) + [thought],
        "actions": list(state["actions"]) + [f"{a_type}({a_arg})"],
    }
    if a_type == "conclude":
        result["verdict"] = "true" if "true" in a_arg.lower() else "false"
    return result


@observe(name="act")
def act_node(state: ReActState) -> dict:
    """Execute the chosen action and record the observation."""
    last = state["actions"][-1] if state["actions"] else ""
    m = re.match(r"(\w+)\((.+)\)", last)
    a_type, a_arg = (m.group(1), m.group(2)) if m else ("", "")

    if a_type == "search":
        obs = search_facts(a_arg)
    elif a_type == "verify":
        obs = traced_llm_call([
            {"role": "system", "content": "You verify claims against evidence. Output exactly:\n"
             "VERIFIED: true|false\nConfidence: 0.0-1.0\nReason: one sentence"},
            {"role": "user", "content": f"Claim: {state['claim']}\nEvidence: {a_arg}"},
        ])
    else:
        obs = f"Concluded: {state.get('verdict', 'unknown')}"
    return {"observations": list(state["observations"]) + [obs], "iteration": state["iteration"] + 1}

def should_continue(state: ReActState) -> str:
    return END if state.get("verdict") or state["iteration"] >= MAX_ITERATIONS else "think"

graph = StateGraph(ReActState)
graph.add_node("think", think_node)
graph.add_node("act", act_node)
graph.add_edge(START, "think")
graph.add_edge("think", "act")
graph.add_conditional_edges("act", should_continue, {"think": "think", END: END})
react_agent = graph.compile()


@observe(name="react-agent")
def check_claim(claim: str, expected: bool) -> dict:
    langfuse.update_current_span(
        input=claim,
        metadata={"pattern": "react", "framework": FRAMEWORK, "expected": expected},
    )
    result = react_agent.invoke({
        "claim": claim, "thoughts": [], "actions": [], "observations": [],
        "iteration": 0, "verdict": "",
    })
    verdict = "true" in result.get("verdict", "false").lower()
    correct = verdict == expected
    iterations = result["iteration"]

    score_trace("verification-accuracy", correct, data_type="BOOLEAN",
                comment=f"Verdict={verdict}, expected={expected}")
    score_trace("efficiency", max(0.0, 1.0 - (iterations - 1) * 0.2),
                comment=f"{iterations} iterations")

    summary = "\n".join(f"  [{i+1}] {t}" for i, t in enumerate(result["thoughts"]))
    langfuse.update_current_span(
        output=summary,
        metadata={"iterations": iterations, "verdict": verdict, "correct": correct,
                  "actions": result["actions"], "chain_length": len(result["thoughts"])},
    )
    return {"verdict": verdict, "correct": correct, "output": summary, "iterations": iterations}


if __name__ == "__main__":
    print_header(6, "ReAct Agent", FRAMEWORK)
    correct_count = 0
    for i, (claim, expected) in enumerate(zip(CLAIMS, EXPECTED), 1):
        print(f"\n{'─' * 60}")
        print(f"  Claim {i}/{len(CLAIMS)}: {claim}")
        with propagate_attributes(
            tags=["lab-06", "react", FRAMEWORK], metadata={"pattern": "react"},
        ):
            with Timer("react-check"):
                result = check_claim(claim, expected)
        if result["correct"]:
            correct_count += 1
        label = "CORRECT" if result["correct"] else "WRONG"
        v = "TRUE" if result["verdict"] else "FALSE"
        e = "TRUE" if expected else "FALSE"
        print(f"  Verdict: {v} (expected: {e}) [{label}]")
        print(f"  Iterations: {result['iterations']}")
        print_result("Reasoning", result["output"])
    print(f"\n{'─' * 60}")
    print(f"  Accuracy: {correct_count}/{len(CLAIMS)}")
    print_footer()
