"""
Lab 04 - Evaluator-Optimizer Loop (smolagents) [BAREBONE]

ToolCallingAgent with generate/evaluate/optimize tools.
The agent orchestrates the evaluator-optimizer loop via tool calls.

Self-contained script -- no imports from shared project modules.
Uses smolagents ToolCallingAgent with Langfuse tracing.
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

from smolagents import ToolCallingAgent, OpenAIServerModel, tool
import requests

# -- Test data -----------------------------------------------------------------

QUESTIONS = [
    "Explain the difference between REST and GraphQL APIs. When should you use each?",
    "What is a database index and how does it improve query performance?",
    "How does garbage collection work in Python?",
    # Multi-dimensional trade-off -- easy to miss edge cases or give a shallow comparison
    "Compare event-driven architecture vs. request-response for a real-time analytics "
    "pipeline handling 50K events/sec. Cover throughput, latency, failure recovery, "
    "back-pressure handling, and operational complexity trade-offs with concrete examples.",
    # Requires precise technical depth across multiple domains -- first drafts are often vague
    "Explain how TLS 1.3 differs from TLS 1.2 in its handshake, cipher suite negotiation, "
    "and forward secrecy guarantees. Include the specific round-trip reduction and why "
    "certain legacy algorithms were removed.",
]
MAX_ITERATIONS = 3
QUALITY_THRESHOLD = 0.8

# -- Inline prompts ------------------------------------------------------------

GENERATOR_PROMPT = _load_prompt("lab04_generator", "You are a technical expert. Provide clear, accurate, comprehensive answers to technical questions. Include examples where helpful.")
EVALUATOR_PROMPT = _load_prompt("lab04_evaluator", (
    "You are a strict technical evaluator. Score each dimension 0.0-1.0 using these rubrics:\n\n"
    "Accuracy: 1.0=all correct, 0.7=minor inaccuracies, 0.4=significant errors, 0.0=wrong\n"
    "Completeness: 1.0=every asked aspect covered with examples, 0.7=misses 1-2 dimensions, "
    "0.4=superficial/missing major areas, 0.0=barely addresses question\n"
    "Clarity: 1.0=well-structured+precise, 0.7=some vague sections, 0.4=confusing, 0.0=incoherent\n\n"
    "Overall: weighted average (Accuracy 0.4, Completeness 0.4, Clarity 0.2). "
    "Be strict — a generic answer that lacks specifics should score below 0.7.\n\n"
    "Output EXACTLY this format:\nAccuracy: X.X\nCompleteness: X.X\nClarity: X.X\n"
    "Overall: X.X\nFeedback: one line of specific improvement suggestions"
))
OPTIMIZER_PROMPT = _load_prompt("lab04_optimizer", "You improve technical answers based on evaluator feedback. Rewrite the answer to address the specific feedback while keeping what was good.")

AGENT_PROMPT = (
    "Answer this technical question using the evaluator-optimizer loop:\n\n"
    "{question}\n\nProcess:\n"
    "1. generate_answer to produce an initial answer\n"
    "2. evaluate_answer to score it\n"
    "3. If Overall < 0.7, optimize_answer with feedback, then evaluate again\n"
    "4. Max {max_iter} evaluation cycles. Return the FINAL answer text."
)

# -- Framework setup -----------------------------------------------------------

FRAMEWORK = "smolagents"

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


def _parse_overall(eval_text):
    for line in eval_text.split("\n"):
        if "overall" in line.lower():
            try: return float(line.split(":")[-1].strip())
            except ValueError: pass
    return 0.5


# -- Tools ---------------------------------------------------------------------


@tool
def generate_answer(question: str) -> str:
    """Generate a comprehensive technical answer to a question. Use this first.
    Args:
        question: The technical question to answer.
    Returns:
        A comprehensive technical answer.
    """
    return traced_llm_call([{"role": "system", "content": GENERATOR_PROMPT},
                            {"role": "user", "content": question}])


@tool
def evaluate_answer(question: str, answer: str) -> str:
    """Score a technical answer on Accuracy, Completeness, Clarity, Overall (0-1). Use after generating or optimizing.
    Args:
        question: The original technical question.
        answer: The answer to evaluate.
    Returns:
        Scores and one line of feedback.
    """
    return traced_llm_call([{"role": "system", "content": EVALUATOR_PROMPT},
                            {"role": "user", "content": f"Question: {question}\n\nAnswer: {answer}"}])


@tool
def optimize_answer(question: str, answer: str, feedback: str) -> str:
    """Improve a technical answer based on evaluator feedback. Use when Overall score < 0.7.
    Args:
        question: The original technical question.
        answer: The current answer to improve.
        feedback: The evaluator's feedback and scores.
    Returns:
        An improved version of the answer.
    """
    return traced_llm_call([{"role": "system", "content": OPTIMIZER_PROMPT},
                            {"role": "user", "content": f"Question: {question}\nCurrent answer: {answer}\nFeedback: {feedback}"}])


smolagents_model = OpenAIServerModel(
    model_id=MODEL,
    api_base=f"{OLLAMA_BASE}/v1",
    api_key="ollama",
)
agent = ToolCallingAgent(
    tools=[generate_answer, evaluate_answer, optimize_answer],
    model=smolagents_model,
    max_steps=10,
)


# -- Score extraction ----------------------------------------------------------


def _extract_eval_scores(agent_obj) -> list[float]:
    """Walk the agent step log to find evaluation scores from tool observations."""
    scores = []
    for step in agent_obj.memory.steps:
        if hasattr(step, "observations") and step.observations:
            obs = step.observations if isinstance(step.observations, str) else str(step.observations)
            if "overall" in obs.lower():
                scores.append(_parse_overall(obs))
    return scores


# -- Evaluator-Optimizer Loop --------------------------------------------------


@observe(name="eval-opt-loop")
def refine_answer(question: str) -> dict:
    langfuse.update_current_span(input=question, metadata={
        "pattern": "evaluator-optimizer", "framework": FRAMEWORK,
        "max_iterations": MAX_ITERATIONS,
    })

    response = str(agent.run(AGENT_PROMPT.format(question=question, max_iter=MAX_ITERATIONS)))

    scores = _extract_eval_scores(agent)
    final_score = scores[-1] if scores else 0.5
    converged = final_score >= QUALITY_THRESHOLD

    for idx, s in enumerate(scores):
        score_trace(f"iteration-{idx}-quality", s, comment=f"Iteration {idx} evaluation")
        print(f"    Iteration {idx}: score={s:.2f}")
    score_trace("final-quality", final_score, comment=f"Final after {len(scores)} evaluation(s)")

    langfuse.update_current_span(output=response, metadata={
        "iterations": len(scores), "final_score": final_score, "converged": converged,
    })
    return {"answer": response, "score": final_score,
            "iterations": len(scores), "converged": converged}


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
