"""
Lab 14 - A2A Multi-Agent Debate (Pydantic AI) [BAREBONE]

Multiple agents argue different perspectives on a topic, then a judge evaluates:
  1. Propose: Each perspective agent presents their argument via remote A2A server
  2. Judge: A judge agent scores all arguments and picks a winner
  3. Synthesize: The judge's verdict becomes the final answer

Perspective agents run on the remote A2A server (Docker container)
which calls Ollama for LLM inference. The judge runs locally.

Self-contained script -- no imports from shared project modules.
Uses Pydantic AI Agent with Langfuse tracing.
"""

import os, sys, json, re, time
sys.stdout.reconfigure(encoding="utf-8")
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), "..", "..", ".env"))

from langfuse import get_client, observe, propagate_attributes
langfuse = get_client()

# ── Prompt loading (supports PROMPT_SOURCE=langfuse) ─────────────────────

def _load_prompt(name: str, default: str) -> str:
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

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from labs._a2a_protocol import A2AClient

# ── Test data ────────────────────────────────────────────────────────────

_data_path = os.path.join(os.path.dirname(__file__), "..", "..", "synthetic_data", "user_inputs", "lab14_a2a_debate.json")
with open(_data_path, encoding="utf-8") as f:
    _lab14_data = json.load(f)
DEBATE_TOPICS = _lab14_data["debate_topics"]

FRAMEWORK = "pydantic-ai"

# ── Inline prompts ───────────────────────────────────────────────────────

PROPOSER_PROMPT = _load_prompt("lab14_proposer", """You are a debate participant arguing from the perspective of: {perspective}

Present a well-reasoned argument for your position on the given topic. Include:
- A clear thesis statement
- 3-4 supporting arguments with evidence or examples
- Acknowledgment of potential counterarguments
- A concise conclusion

Be persuasive but intellectually honest. Avoid strawman arguments.""")

JUDGE_PROMPT = _load_prompt("lab14_judge", """You are a debate judge evaluating arguments from multiple participants on a topic.

For each participant's argument, evaluate:
- Strength of reasoning (0.0-1.0)
- Quality of evidence (0.0-1.0)
- Acknowledgment of counterarguments (0.0-1.0)

Then synthesize a balanced final verdict that:
1. Summarizes the strongest points from each side
2. Identifies areas of agreement
3. Provides a nuanced conclusion that considers all perspectives
4. Recommends the most pragmatic approach

Output your evaluation as JSON followed by your synthesis:
{"evaluations": [{"perspective": "name", "reasoning": 0.X, "evidence": 0.X, "counterarguments": 0.X}], "winner": "perspective_name or tie", "reasoning": "brief explanation"}

Then write your synthesized verdict below the JSON.""")

# ── LLM helpers ──────────────────────────────────────────────────────────


def call_llm(messages, max_tokens=2048, temperature=0.7):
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
    resp = requests.post(f"{OLLAMA_BASE}/api/chat", json={
        "model": MODEL, "messages": messages, "think": False, "stream": False,
        "options": {"num_predict": max_tokens, "temperature": temperature},
    }, timeout=300)
    resp.raise_for_status()
    return resp.json().get("message", {}).get("content", "")


@observe(as_type="generation")
def traced_llm_call(messages, *, max_tokens=2048, temperature=0.7):
    langfuse.update_current_generation(
        input=messages,
        model=MODEL,
        metadata={"provider": _PROVIDER},
    )
    content = call_llm(messages, max_tokens, temperature)
    langfuse.update_current_generation(output=content)
    return content


# ── Scoring ──────────────────────────────────────────────────────────────

def score_trace(name, value, *, data_type="NUMERIC", comment=None):
    kwargs = dict(trace_id=langfuse.get_current_trace_id(), name=name, value=value, data_type=data_type)
    if comment:
        kwargs["comment"] = comment
    langfuse.create_score(**kwargs)


# ── Framework setup ──────────────────────────────────────────────────────

model = OpenAIChatModel(MODEL, provider=OllamaProvider(base_url=f"{OLLAMA_BASE.rstrip('/')}/v1"))
settings = ModelSettings(max_tokens=2048, temperature=0.7)

# ── Remote A2A client ───────────────────────────────────────────────────

a2a_client = A2AClient()

# ── Debate state (module-level for tool access) ─────────────────────────

_debate_arguments: list[dict] = []

# ── Agent setup ──────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a debate coordinator. You manage a multi-perspective debate on a given topic.

Your workflow:
1. For each perspective provided, call submit_argument to generate that perspective's argument
2. After all perspectives have argued, call judge_arguments to evaluate them
3. Return the judge's synthesized verdict as your final answer

Always submit ALL perspectives before judging."""

agent = Agent(
    model,
    system_prompt=SYSTEM_PROMPT,
)


@agent.tool_plain
def submit_argument(perspective: str, topic: str) -> str:
    """Submit a debate argument from a specific perspective. Call this once for each perspective in the debate. The perspective agent will generate a well-reasoned argument via the remote A2A server.

    Args:
        perspective: The perspective to argue from (e.g., 'advocate', 'critic', 'pragmatist').
        topic: The debate topic to argue about.
    """
    a2a_client.clear_agents()
    a2a_client.register_agent(
        name=perspective,
        description=f"Debate agent arguing from the {perspective} perspective",
        capabilities=[perspective, "debate", "argumentation"],
        system_prompt=PROPOSER_PROMPT.replace("{perspective}", perspective),
    )

    result = a2a_client.send_task(perspective, topic, sender="coordinator")

    if result.get("state") == "completed" and result.get("artifacts"):
        argument = result["artifacts"][0]["content"]
    else:
        argument = f"(A2A agent for {perspective} failed: {result.get('error', 'unknown')})"

    _debate_arguments.append({
        "perspective": perspective,
        "argument": argument,
    })

    return f"[{perspective}] argument submitted ({len(argument)} chars). Summary: {argument[:200]}..."


@agent.tool_plain
def judge_arguments(arguments_summary: str) -> str:
    """Evaluate all submitted debate arguments and produce a verdict. Call this after all perspectives have submitted their arguments. The judge will score each argument and synthesize a final verdict.

    Args:
        arguments_summary: A brief note about what arguments to judge (the tool uses all submitted arguments).
    """
    if not _debate_arguments:
        return "No arguments have been submitted yet."

    arguments_text = "\n\n".join(
        f"=== {a['perspective'].upper()} ===\n{a['argument']}"
        for a in _debate_arguments
    )

    messages = [
        {"role": "system", "content": JUDGE_PROMPT},
        {"role": "user", "content": f"Arguments:\n{arguments_text}"},
    ]
    verdict = traced_llm_call(messages, temperature=0.3)
    return verdict


# ── Tool-call counter ────────────────────────────────────────────────────

def _count_tool_calls(result) -> dict:
    submit_count = 0
    judge_count = 0
    for msg in result.all_messages():
        for part in getattr(msg, "parts", []):
            if hasattr(part, "tool_name"):
                if part.tool_name == "submit_argument":
                    submit_count += 1
                elif part.tool_name == "judge_arguments":
                    judge_count += 1
    return {"submit_count": submit_count, "judge_count": judge_count}


# ── Agent entry point ────────────────────────────────────────────────────

@observe(name="a2a-debate", as_type="agent")
def run_debate(topic_data: dict) -> dict:
    global _debate_arguments
    _debate_arguments = []

    topic = topic_data["topic"]
    perspectives = topic_data.get("perspectives", [])
    expected_terms = topic_data.get("expected_terms", [])

    langfuse.update_current_span(
        input=topic,
        metadata={"pattern": "a2a-debate", "framework": FRAMEWORK, "difficulty": topic_data.get("difficulty")},
    )

    perspectives_str = ", ".join(perspectives)
    t0 = time.perf_counter()
    result = agent.run_sync(
        f"Conduct a multi-perspective debate on this topic. "
        f"The perspectives to argue are: {perspectives_str}. "
        f"Submit an argument for EACH perspective, then judge all arguments.\n\n"
        f"Topic: {topic}",
        model_settings=settings,
    )
    elapsed = time.perf_counter() - t0

    answer = result.output or "(no answer)"
    tool_info = _count_tool_calls(result)
    perspectives_argued = [a["perspective"] for a in _debate_arguments]

    # Parse judge evaluation from the verdict
    evaluation = {}
    try:
        json_match = re.search(r'\{[\s\S]*\}', answer)
        if json_match:
            evaluation = json.loads(json_match.group())
    except (json.JSONDecodeError, TypeError):
        pass

    # Score: debate-coverage (NUMERIC 0.0-1.0)
    if perspectives:
        coverage = sum(1 for p in perspectives if p in perspectives_argued) / len(perspectives)
    else:
        coverage = 1.0
    score_trace(
        "debate-coverage", coverage,
        comment=f"Expected: {perspectives}, Argued: {perspectives_argued}",
    )

    # Score: judge-quality (NUMERIC 0.0-1.0)
    evals = evaluation.get("evaluations", [])
    if evals:
        reasoning_scores = [float(e.get("reasoning", 0)) for e in evals]
        judge_quality = sum(reasoning_scores) / len(reasoning_scores)
    else:
        judge_quality = 0.0
    score_trace(
        "judge-quality", judge_quality,
        comment=f"Average reasoning score across {len(evals)} evaluations",
    )

    # Score: answer-grounded (BOOLEAN)
    grounded = all(t.lower() in answer.lower() for t in expected_terms) if expected_terms else True
    score_trace(
        "answer-grounded", grounded,
        data_type="BOOLEAN",
        comment=f"Expected terms: {expected_terms}" if expected_terms else "No expected terms",
    )

    # Score: perspective-count (NUMERIC)
    score_trace(
        "perspective-count", float(len(perspectives_argued)),
        comment=f"{len(perspectives_argued)} perspective agents argued",
    )

    langfuse.update_current_span(
        output=answer,
        metadata={
            "debate_coverage": coverage,
            "judge_quality": judge_quality,
            "perspectives_argued": perspectives_argued,
            "tool_calls": tool_info,
            "winner": evaluation.get("winner", "unknown"),
            "elapsed_s": round(elapsed, 2),
        },
    )

    return {
        "answer": answer,
        "coverage": coverage,
        "judge_quality": judge_quality,
        "perspectives_argued": perspectives_argued,
        "grounded": grounded,
        "winner": evaluation.get("winner", "unknown"),
    }


# ── Main ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 70)
    print("  Lab 14: A2A Multi-Agent Debate (Barebone)")
    print(f"  Framework: {FRAMEWORK}  |  Model: {MODEL}")
    print("=" * 70)

    for i, topic_data in enumerate(DEBATE_TOPICS, 1):
        topic = topic_data["topic"]
        print(f"\n{'─' * 60}")
        print(f"  Topic {i}/{len(DEBATE_TOPICS)} [{topic_data.get('difficulty', '?')}]")
        print(f"  Input: {topic}")
        print(f"  Perspectives: {topic_data.get('perspectives', [])}")

        with propagate_attributes(
            tags=["lab-14", "a2a-debate", FRAMEWORK, "barebone"],
            metadata={"pattern": "a2a-debate"},
        ):
            t0 = time.perf_counter()
            result = run_debate(topic_data)
            elapsed = time.perf_counter() - t0

        print(f"  Perspectives argued: {result['perspectives_argued']}")
        print(f"  Coverage: {result['coverage']:.2f} | Judge quality: {result['judge_quality']:.2f}")
        print(f"  Winner: {result['winner']}")
        answer_display = result["answer"][:300] + ("..." if len(result["answer"]) > 300 else "")
        print(f"  [Verdict] {answer_display}")
        print(f"  Grounded: {result['grounded']}")

    langfuse.flush()
    print("\n" + "=" * 70)
    print("  Done! Open http://localhost:3000 -> Tracing to see results.")
    print("=" * 70)
