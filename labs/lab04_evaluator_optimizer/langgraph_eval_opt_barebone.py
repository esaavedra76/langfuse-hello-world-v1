"""
Lab 04 - Evaluator-Optimizer Loop (LangGraph) [BAREBONE]

Cyclic StateGraph: generate -> evaluate -> [optimize -> evaluate ...] -> END.
Iteratively refines a technical answer until quality threshold is met
(max 3 iterations).

Self-contained script -- no imports from shared project modules.
Uses LangGraph StateGraph with Langfuse tracing.
"""

import os, sys, time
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

# -- Test data -----------------------------------------------------------------

QUESTIONS = [
    "Explain the difference between REST and GraphQL APIs. When should you use each?",
    "What is a database index and how does it improve query performance?",
    "How does garbage collection work in Python?",
    # 8 explicit requirements -- hard to nail all of them in one pass
    "Compare event-driven architecture vs. request-response for a real-time analytics "
    "pipeline handling 50K events/sec. You MUST cover ALL of these: "
    "(1) throughput comparison with numbers, (2) p99 latency analysis, "
    "(3) failure recovery mechanisms for each, (4) back-pressure strategies for each, "
    "(5) operational complexity comparison, (6) a concrete Kafka vs REST example, "
    "(7) cost implications at scale, and (8) when to use a hybrid approach.",
    # 7 explicit requirements -- needs precise protocol-level detail
    "Explain how TLS 1.3 differs from TLS 1.2. You MUST cover ALL of these: "
    "(1) the exact number of round trips for each handshake, "
    "(2) how 0-RTT resumption works and its replay attack risk, "
    "(3) which specific cipher suites were removed and why each was dropped, "
    "(4) how forward secrecy is mandatory vs optional, "
    "(5) the role of HKDF in key derivation, "
    "(6) how server certificate encryption changed, and "
    "(7) performance benchmarks comparing the two versions.",
]
MAX_ITERATIONS = 3
QUALITY_THRESHOLD = 0.95

# -- Inline prompts ------------------------------------------------------------

GENERATOR_PROMPT = _load_prompt("lab04_generator", "You are a technical expert. Provide clear, accurate, comprehensive answers to technical questions. Include examples where helpful.")
EVALUATOR_PROMPT = _load_prompt("lab04_evaluator", (
    "You evaluate technical answers. Score each dimension 0.0-1.0.\n\n"
    "Accuracy: 1.0=all correct, 0.7=minor inaccuracies, 0.4=significant errors\n"
    "Completeness: 1.0=every asked aspect covered with concrete detail. "
    "Deduct 0.1 for each requirement that is missing or only vaguely mentioned. "
    "If the question lists N specific requirements, only give 1.0 if ALL N "
    "are covered in depth.\n"
    "Clarity: 1.0=well-structured and precise, 0.7=some vague sections\n\n"
    "Output EXACTLY this format:\n"
    "Accuracy: X.X\nCompleteness: X.X\nClarity: X.X\n"
    "Overall: X.X\nFeedback: one line of specific improvement suggestions"
))
OPTIMIZER_PROMPT = _load_prompt("lab04_optimizer", "You improve technical answers based on evaluator feedback. Rewrite the answer to address the specific feedback while keeping what was good.")

# -- Framework setup -----------------------------------------------------------

FRAMEWORK = "langgraph"

# -- Helpers -------------------------------------------------------------------


def score_trace(name, value, *, data_type="NUMERIC", comment=None):
    kwargs = dict(trace_id=langfuse.get_current_trace_id(), name=name, value=value, data_type=data_type)
    if comment:
        kwargs["comment"] = comment
    langfuse.create_score(**kwargs)


def call_llm(messages, max_tokens=2048, temperature=0.7):
    """Call Ollama chat API directly. Returns (content, usage_dict)."""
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
            elif isinstance(c, list):
                for part in c:
                    if part.get("type") == "text":
                        parts.append({"text": part["text"]})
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
    resp = requests.post(
        f"{OLLAMA_BASE}/v1/chat/completions",
        json={
            "model": MODEL,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        },
        timeout=120,
    )
    resp.raise_for_status()
    data = resp.json()
    content = data["choices"][0]["message"]["content"] or ""
    usage = {
        "input": data.get("usage", {}).get("prompt_tokens", 0),
        "output": data.get("usage", {}).get("completion_tokens", 0),
    }
    return content, usage


@observe(as_type="generation")
def traced_llm_call(messages, *, max_tokens=2048, temperature=0.7):
    """Langfuse-traced LLM call -- logs input, output, model, and token usage."""
    langfuse.update_current_generation(
        input=messages,
        model=MODEL,
    )
    content, usage = call_llm(messages, max_tokens, temperature)
    langfuse.update_current_generation(output=content, usage_details=usage)
    return content


import re as _re


def _parse_score(eval_text, dimension):
    """Extract a single numeric score for a dimension from evaluator output."""
    for line in eval_text.split("\n"):
        low = line.lower()
        # Match lines like "Accuracy: 0.9" but skip verdict lines with FULLY MET etc.
        if low.startswith(dimension) and "met" not in low and "missing" not in low:
            try: return float(line.split(":")[-1].strip())
            except ValueError: pass
    return None


def _parse_completeness_from_verdicts(eval_text):
    """Count FULLY MET / PARTIALLY MET / MISSING verdicts and compute completeness."""
    fully = len(_re.findall(r"FULLY MET", eval_text, _re.IGNORECASE))
    partial = len(_re.findall(r"PARTIALLY MET", eval_text, _re.IGNORECASE))
    missing = len(_re.findall(r"\bMISSING\b", eval_text, _re.IGNORECASE))
    total = fully + partial + missing
    if total == 0:
        return None
    return round((fully + 0.5 * partial) / total, 2)


def _parse_overall(eval_text):
    """Compute overall from sub-scores: Accuracy×0.4 + Completeness×0.4 + Clarity×0.2.

    Completeness is computed from verdicts when available (more reliable than LLM's
    self-reported score).  Falls back to the LLM's stated Overall if parsing fails.
    """
    acc = _parse_score(eval_text, "accuracy")
    # Prefer verdict-based completeness over LLM-stated completeness
    comp = _parse_completeness_from_verdicts(eval_text)
    if comp is None:
        comp = _parse_score(eval_text, "completeness")
    clar = _parse_score(eval_text, "clarity")
    if acc is not None and comp is not None and clar is not None:
        return round(acc * 0.4 + comp * 0.4 + clar * 0.2, 2)
    # Fallback: use LLM-stated overall
    stated = _parse_score(eval_text, "overall")
    return stated if stated is not None else 0.5


# -- State & Graph nodes -------------------------------------------------------


class EvalOptState(TypedDict):
    question: str
    answer: str
    evaluation: str
    score: float
    iteration: int
    converged: bool


@observe(name="generate")
def generate_node(state: EvalOptState) -> dict:
    return {"answer": traced_llm_call([
        {"role": "system", "content": GENERATOR_PROMPT},
        {"role": "user", "content": state["question"]},
    ])}


@observe(name="evaluate", as_type="evaluator")
def evaluate_node(state: EvalOptState) -> dict:
    eval_text = traced_llm_call([
        {"role": "system", "content": EVALUATOR_PROMPT},
        {"role": "user", "content": f"Question: {state['question']}\n\nAnswer: {state['answer']}"},
    ], temperature=0.0, max_tokens=1024)
    overall = _parse_overall(eval_text)
    it = state["iteration"]
    score_trace(f"iteration-{it}-quality", overall, comment=f"Iteration {it} evaluation")
    print(f"    Iteration {it}: score={overall:.2f}")
    return {"evaluation": eval_text, "score": overall,
            "iteration": it + 1, "converged": overall >= QUALITY_THRESHOLD}


@observe(name="optimize")
def optimize_node(state: EvalOptState) -> dict:
    return {"answer": traced_llm_call([
        {"role": "system", "content": OPTIMIZER_PROMPT},
        {"role": "user", "content": (f"Question: {state['question']}\n"
                                     f"Current answer: {state['answer']}\n"
                                     f"Feedback: {state['evaluation']}")},
    ])}


@observe(name="should_continue")
def should_continue(state: EvalOptState) -> str:
    if state["converged"] or state["iteration"] >= MAX_ITERATIONS:
        result = "done"
    else:
        result = "optimize"
    langfuse.update_current_span(
        output=result,
        metadata={"score": state["score"], "iteration": state["iteration"], "converged": state["converged"]},
    )
    return result


# Build the cyclic graph
graph = StateGraph(EvalOptState)
graph.add_node("generate", generate_node)
graph.add_node("evaluate", evaluate_node)
graph.add_node("optimize", optimize_node)
graph.add_edge(START, "generate")
graph.add_edge("generate", "evaluate")
graph.add_conditional_edges("evaluate", should_continue, {"optimize": "optimize", "done": END})
graph.add_edge("optimize", "evaluate")  # Loop back!
loop = graph.compile()


# -- Evaluator-Optimizer Loop --------------------------------------------------


@observe(name="eval-opt-loop", as_type="chain")
def refine_answer(question: str) -> dict:
    langfuse.update_current_span(input=question, metadata={
        "pattern": "evaluator-optimizer", "framework": FRAMEWORK,
        "max_iterations": MAX_ITERATIONS,
    })
    result = loop.invoke({"question": question, "answer": "", "evaluation": "",
                          "score": 0.0, "iteration": 0, "converged": False})
    score_trace("final-quality", result["score"])
    langfuse.update_current_span(output=result["answer"], metadata={
        "iterations": result["iteration"], "final_score": result["score"],
        "converged": result["converged"],
    })
    return {"answer": result["answer"], "score": result["score"],
            "iterations": result["iteration"], "converged": result["converged"]}


# -- Main ----------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 70)
    print(f"  Lab 04: Evaluator-Optimizer Loop (Barebone)")
    print(f"  Framework: {FRAMEWORK}  |  Model: {MODEL}")
    print("=" * 70)

    for i, question in enumerate(QUESTIONS, 1):
        print(f"\n{'---' * 20}")
        print(f"  Question {i}/{len(QUESTIONS)}")
        print(f"  Input: {question[:80]}...")

        with propagate_attributes(tags=["lab-04", "evaluator-optimizer", FRAMEWORK, "barebone"]):
            t0 = time.perf_counter()
            result = refine_answer(question)
            elapsed = time.perf_counter() - t0

        status = "CONVERGED" if result["converged"] else "MAX ITERATIONS"
        print(f"  Result: score={result['score']:.2f}, "
              f"iterations={result['iterations']}, [{status}] ({elapsed:.2f}s)")
        display = result["answer"][:300] + ("..." if len(result["answer"]) > 300 else "")
        print(f"\n  [Answer] {display}")

    langfuse.flush()
    print("\n" + "=" * 70)
    print("  Done! Open http://localhost:3000 -> Tracing to see results.")
    print("=" * 70)
