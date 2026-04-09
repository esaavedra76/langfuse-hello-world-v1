"""
Lab 06 - ReAct Agent (LangGraph) [BAREBONE]

Fact-verification agent using the ReAct (Reasoning + Acting) pattern.
Implements an explicit Think -> Act -> Observe cyclic graph with raw
Ollama HTTP calls.

Self-contained script -- no imports from shared project modules.
"""

import os, sys, re, time
sys.stdout.reconfigure(encoding="utf-8")
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), "..", "..", ".env"))

from langfuse import get_client, observe, propagate_attributes
langfuse = get_client()
# ── Prompt loading (supports PROMPT_SOURCE=langfuse) ─────────────────────

def _load_prompt(name: str, default: str) -> str:
    """Load prompt from Langfuse if PROMPT_SOURCE=langfuse, else use default."""
    if os.getenv("PROMPT_SOURCE", "file").lower() == "langfuse":
        try:
            prompt = langfuse.get_prompt(name)
            return prompt.prompt
        except Exception:
            pass
    return default


_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").lower()
_PROVIDER_MODEL_VARS = {"ollama": "OLLAMA_MODEL", "azure": "AZURE_MODEL", "gcp": "GEMINI_MODEL", "aws": "BEDROCK_MODEL"}
MODEL = os.getenv(_PROVIDER_MODEL_VARS.get(_PROVIDER, ""), "") or os.getenv("LLM_MODEL", "gemma4:e2b")
OLLAMA_BASE = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

import requests
from langgraph.graph import StateGraph, START, END
from typing import TypedDict

# -- Test data ----------------------------------------------------------------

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

# -- Inline prompts -----------------------------------------------------------

THINK_PROMPT = _load_prompt("lab06_react_think", "You are fact-checking a claim. Given the claim and history, decide your next step.\nOutput EXACTLY one of these formats:\nThought: your reasoning\nAction: search(query)\nOR\nThought: your reasoning\nAction: verify(evidence summary)\nOR\nThought: your reasoning\nAction: conclude(true) or conclude(false)")

VERIFY_PROMPT = _load_prompt("lab06_verify_claim", "You verify claims against evidence. Output exactly:\nVERIFIED: true|false\nConfidence: 0.0-1.0\nReason: one sentence")

# -- Framework setup ----------------------------------------------------------

FRAMEWORK = "langgraph"
MAX_ITERATIONS = 5

# -- LLM helpers --------------------------------------------------------------


def call_llm(messages, max_tokens=2048, temperature=0.7):
    """Call the LLM — auto-detects provider from LLM_PROVIDER."""
    if _PROVIDER == "gcp":
        api_key = os.environ["GEMINI_API_KEY"]
        contents, sys_parts = [], []
        for msg in messages:
            if msg["role"] == "system":
                sys_parts.append({"text": msg["content"] if isinstance(msg["content"], str) else str(msg["content"])})
                continue
            parts = []
            c = msg.get("content", "")
            if isinstance(c, str):
                parts.append({"text": c})
            for img in msg.get("images", []):
                parts.append({"inline_data": {"mime_type": "image/jpeg", "data": img}})
            if parts:
                contents.append({"role": "model" if msg["role"] == "assistant" else "user", "parts": parts})
        body = {"contents": contents, "generationConfig": {"maxOutputTokens": max_tokens, "temperature": temperature}}
        if sys_parts:
            body["systemInstruction"] = {"parts": sys_parts}
        resp = requests.post(
            f"https://aiplatform.googleapis.com/v1/publishers/google/models/{MODEL}:generateContent?key={api_key}",
            json=body, headers={"Content-Type": "application/json"}, timeout=300,
        )
        resp.raise_for_status()
        return "".join(p.get("text", "") for p in resp.json().get("candidates", [{}])[0].get("content", {}).get("parts", []))
    # Default: Ollama native API
    resp = requests.post(f"{OLLAMA_BASE}/api/chat", json={
        "model": MODEL, "messages": messages, "think": False, "stream": False,
        "options": {"num_predict": max_tokens, "temperature": temperature},
    }, timeout=300)
    resp.raise_for_status()
    return resp.json().get("message", {}).get("content", "")


@observe(as_type="generation")
def traced_llm_call(messages, *, max_tokens=2048, temperature=0.7):
    langfuse.update_current_generation(
        input=messages, model=MODEL, metadata={"provider": "ollama"},
    )
    content = call_llm(messages, max_tokens, temperature)
    langfuse.update_current_generation(output=content)
    return content


# -- Scoring ------------------------------------------------------------------


def score_trace(name, value, *, data_type="NUMERIC", comment=None):
    kwargs = dict(trace_id=langfuse.get_current_trace_id(), name=name, value=value, data_type=data_type)
    if comment:
        kwargs["comment"] = comment
    langfuse.create_score(**kwargs)


# -- Tool implementations ----------------------------------------------------


def search_facts(query: str) -> str:
    q = query.lower()
    hits = [f for k, f in FACT_DATABASE.items() if any(w in k or w in f.lower() for w in q.split())]
    return "\n".join(hits) if hits else "No matching facts found."


# -- Graph state & helpers ----------------------------------------------------


class ReActState(TypedDict):
    claim: str
    thoughts: list
    actions: list
    observations: list
    iteration: int
    verdict: str


def _format_history(s: ReActState) -> str:
    parts = []
    for i in range(len(s["thoughts"])):
        parts.append(f"Thought {i+1}: {s['thoughts'][i]}")
        if i < len(s["actions"]):
            parts.append(f"Action {i+1}: {s['actions'][i]}")
        if i < len(s["observations"]):
            parts.append(f"Observation {i+1}: {s['observations'][i]}")
    return "\n".join(parts) if parts else "(no history yet)"


# -- Graph nodes --------------------------------------------------------------


@observe(name="think")
def think_node(state: ReActState) -> dict:
    """LLM reasons about what to do next."""
    content = traced_llm_call([
        {"role": "system", "content": THINK_PROMPT},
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
            {"role": "system", "content": VERIFY_PROMPT},
            {"role": "user", "content": f"Claim: {state['claim']}\nEvidence: {a_arg}"},
        ])
    else:
        obs = f"Concluded: {state.get('verdict', 'unknown')}"
    return {"observations": list(state["observations"]) + [obs], "iteration": state["iteration"] + 1}


@observe(name="should_continue")
def should_continue(state: ReActState) -> str:
    result = END if state.get("verdict") or state["iteration"] >= MAX_ITERATIONS else "think"
    langfuse.update_current_span(
        output=result,
        metadata={"verdict": state.get("verdict"), "iteration": state["iteration"]},
    )
    return result


# -- Build graph: Think -> Act -> (continue or END) --------------------------

graph = StateGraph(ReActState)
graph.add_node("think", think_node)
graph.add_node("act", act_node)
graph.add_edge(START, "think")
graph.add_edge("think", "act")
graph.add_conditional_edges("act", should_continue, {"think": "think", END: END})
react_agent = graph.compile()


# -- Agent entry point --------------------------------------------------------


@observe(name="react-agent", as_type="agent")
def check_claim(claim: str, expected: bool) -> dict:
    langfuse.update_current_span(
        input=claim,
        metadata={"pattern": "react", "framework": FRAMEWORK, "expected": expected},
    )

    t0 = time.perf_counter()
    result = react_agent.invoke({
        "claim": claim, "thoughts": [], "actions": [], "observations": [],
        "iteration": 0, "verdict": "",
    })
    elapsed = time.perf_counter() - t0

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
        metadata={
            "iterations": iterations,
            "verdict": verdict,
            "correct": correct,
            "actions": result["actions"],
            "chain_length": len(result["thoughts"]),
            "elapsed_s": round(elapsed, 2),
        },
    )
    return {"verdict": verdict, "correct": correct, "output": summary, "iterations": iterations}


# -- Main ---------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 70)
    print("  Lab 06: ReAct Agent (Barebone)")
    print(f"  Framework: {FRAMEWORK}  |  Model: {MODEL}")
    print("=" * 70)

    correct_count = 0
    for i, (claim, expected) in enumerate(zip(CLAIMS, EXPECTED), 1):
        print(f"\n{'─' * 60}")
        print(f"  Claim {i}/{len(CLAIMS)}: {claim}")

        with propagate_attributes(tags=["lab-06", "react", FRAMEWORK, "barebone"]):
            result = check_claim(claim, expected)

        if result["correct"]:
            correct_count += 1
        label = "CORRECT" if result["correct"] else "WRONG"
        v = "TRUE" if result["verdict"] else "FALSE"
        e = "TRUE" if expected else "FALSE"
        print(f"  Verdict: {v} (expected: {e}) [{label}]")
        print(f"  Iterations: {result['iterations']}")
        display = result["output"][:300] + ("..." if len(result["output"]) > 300 else "")
        print(f"  [Reasoning] {display}")

    print(f"\n{'─' * 60}")
    print(f"  Accuracy: {correct_count}/{len(CLAIMS)}")

    langfuse.flush()
    print("\n" + "=" * 70)
    print("  Done! Open http://localhost:3000 -> Tracing to see results.")
    print("=" * 70)
