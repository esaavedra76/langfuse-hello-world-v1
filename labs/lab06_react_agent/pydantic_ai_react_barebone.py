"""
Lab 06 - ReAct Agent (Pydantic AI) [BAREBONE]

Fact-verification agent using the ReAct (Reasoning + Acting) pattern.
Given a claim, the agent reasons about what to check, searches for evidence,
verifies the claim, and provides a verdict.

Self-contained script -- no imports from shared project modules.
Pydantic AI's agent loop naturally implements ReAct (implicit).
"""

import os, sys, time, re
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
from pydantic_ai import Agent, ModelSettings
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.ollama import OllamaProvider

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

FACTCHECK_PROMPT = _load_prompt("lab06_react_factcheck", "You are a fact-checking agent. Given a claim, you must verify it step by step.\nUse search_facts to find relevant information, then verify_claim to check the claim against evidence.\nThink carefully about what needs to be verified. Search for each key fact separately if needed.\nAfter verification, provide your final verdict clearly stating VERIFIED: true or VERIFIED: false.")

VERIFY_PROMPT = _load_prompt("lab06_verify_claim", "You verify claims against evidence. Output exactly:\nVERIFIED: true|false\nConfidence: 0.0-1.0\nReason: one sentence")

# -- Framework setup ----------------------------------------------------------

FRAMEWORK = "pydantic-ai"

model = OpenAIChatModel(MODEL, provider=OllamaProvider(base_url=f"{OLLAMA_BASE.rstrip('/')}/v1"))
settings = ModelSettings(max_tokens=2048, temperature=0.7)

agent = Agent(
    model,
    system_prompt=FACTCHECK_PROMPT,
)

# -- LLM helper (for verify_claim sub-call) -----------------------------------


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


# -- Tools --------------------------------------------------------------------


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
        {"role": "system", "content": VERIFY_PROMPT},
        {"role": "user", "content": f"Claim: {claim}\nEvidence: {evidence}"},
    ])


# -- Scoring ------------------------------------------------------------------


def score_trace(name, value, *, data_type="NUMERIC", comment=None):
    kwargs = dict(trace_id=langfuse.get_current_trace_id(), name=name, value=value, data_type=data_type)
    if comment:
        kwargs["comment"] = comment
    langfuse.create_score(**kwargs)


# -- Tool-call counter --------------------------------------------------------


def _count_tool_calls(result) -> list[str]:
    names = []
    for msg in result.all_messages():
        for part in getattr(msg, "parts", []):
            if hasattr(part, "tool_name"):
                names.append(part.tool_name)
    return names


# -- Agent entry point --------------------------------------------------------


@observe(name="react-agent", as_type="agent")
def check_claim(claim: str, expected: bool) -> dict:
    langfuse.update_current_span(
        input=claim,
        metadata={"pattern": "react", "framework": FRAMEWORK, "expected": expected},
    )

    t0 = time.perf_counter()
    result = agent.run_sync(
        f"Verify this claim: {claim}",
        model_settings=settings,
    )
    elapsed = time.perf_counter() - t0

    tools_used = _count_tool_calls(result)
    iterations = len([t for t in tools_used if t == "search_facts"])

    # Parse verdict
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
            "elapsed_s": round(elapsed, 2),
        },
    )
    return {"verdict": verdict, "correct": correct, "output": result.output}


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
        verdict_str = "TRUE" if result["verdict"] else "FALSE"
        expected_str = "TRUE" if expected else "FALSE"
        print(f"  Verdict: {verdict_str} (expected: {expected_str}) [{label}]")
        display = result["output"][:300] + ("..." if len(result["output"]) > 300 else "")
        print(f"  [Output] {display}")

    print(f"\n{'─' * 60}")
    print(f"  Accuracy: {correct_count}/{len(CLAIMS)}")

    langfuse.flush()
    print("\n" + "=" * 70)
    print("  Done! Open http://localhost:3000 -> Tracing to see results.")
    print("=" * 70)
