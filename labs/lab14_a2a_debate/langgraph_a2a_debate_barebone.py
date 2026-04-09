"""
Lab 14 - A2A Multi-Agent Debate (LangGraph) [BAREBONE]

Multiple agents argue different perspectives on a topic, then a judge evaluates:
  1. Propose: Each perspective agent presents their argument via inline A2A protocol
  2. Judge: A judge agent scores all arguments and picks a winner
  3. Synthesize: The judge's verdict becomes the final answer

Self-contained script -- no imports from shared project modules.
Uses LangGraph StateGraph with raw HTTP LLM calls and Langfuse tracing.
"""

import os, sys, json, re, time, uuid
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
from langgraph.graph import StateGraph, START, END
from typing import TypedDict
from dataclasses import dataclass, field
from enum import Enum

# ── Test data ────────────────────────────────────────────────────────────

_data_path = os.path.join(os.path.dirname(__file__), "..", "..", "synthetic_data", "user_inputs", "lab14_a2a_debate.json")
with open(_data_path, encoding="utf-8") as f:
    _lab14_data = json.load(f)
DEBATE_TOPICS = _lab14_data["debate_topics"]

FRAMEWORK = "langgraph"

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


# ── Inline A2A protocol ─────────────────────────────────────────────────

class TaskState(Enum):
    SUBMITTED = "submitted"
    WORKING = "working"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class Artifact:
    content: str
    metadata: dict = field(default_factory=dict)


@dataclass
class Task:
    task_id: str
    input_text: str
    sender: str
    receiver: str
    state: TaskState = TaskState.SUBMITTED
    artifacts: list = field(default_factory=list)
    error: str | None = None


@dataclass
class AgentCard:
    name: str
    description: str
    capabilities: list
    agent_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])


class A2AAgent:
    def __init__(self, card, handler):
        self.card = card
        self._handler = handler

    def process_task(self, task):
        task.state = TaskState.WORKING
        try:
            artifact = self._handler(task)
            task.artifacts.append(artifact)
            task.state = TaskState.COMPLETED
        except Exception as e:
            task.state = TaskState.FAILED
            task.error = str(e)
        return task


# ── Build perspective agents ─────────────────────────────────────────────

def _make_proposer_handler(perspective):
    prompt = PROPOSER_PROMPT.replace("{perspective}", perspective)

    @observe(name=f"proposer-{perspective}")
    def handler(task):
        messages = [
            {"role": "system", "content": prompt},
            {"role": "user", "content": f"Topic: {task.input_text}\n\nPresent your argument from the {perspective} perspective."},
        ]
        result = traced_llm_call(messages)
        langfuse.update_current_span(
            input=task.input_text,
            output=result[:500],
            metadata={"perspective": perspective},
        )
        return Artifact(content=result, metadata={"perspective": perspective})

    return handler


# ── Graph state ──────────────────────────────────────────────────────────

class DebateState(TypedDict):
    topic: str
    perspectives: list
    proposals: list
    judge_evaluation: dict
    answer: str
    perspectives_argued: list


# ── Graph nodes ──────────────────────────────────────────────────────────

@observe(name="propose-arguments")
def propose_node(state: DebateState) -> dict:
    topic = state["topic"]
    perspectives = state["perspectives"]

    proposals = []
    perspectives_argued = []

    for perspective in perspectives:
        card = AgentCard(
            name=perspective,
            description=f"Debate agent for {perspective}",
            capabilities=[perspective],
        )
        agent = A2AAgent(card, _make_proposer_handler(perspective))
        task = Task(
            task_id=str(uuid.uuid4())[:8],
            input_text=topic,
            sender="coordinator",
            receiver=card.agent_id,
        )
        completed = agent.process_task(task)
        if completed.state == TaskState.COMPLETED and completed.artifacts:
            proposals.append({
                "perspective": perspective,
                "argument": completed.artifacts[0].content,
            })
            perspectives_argued.append(perspective)

    langfuse.update_current_span(
        output={"perspectives_argued": perspectives_argued, "proposal_count": len(proposals)},
    )
    return {"proposals": proposals, "perspectives_argued": perspectives_argued}


@observe(name="judge-debate", as_type="evaluator")
def judge_node(state: DebateState) -> dict:
    topic = state["topic"]
    proposals = state["proposals"]

    arguments_text = "\n\n".join(
        f"=== {p['perspective'].upper()} ===\n{p['argument']}"
        for p in proposals
    )

    messages = [
        {"role": "system", "content": JUDGE_PROMPT},
        {"role": "user", "content": f"Debate topic: {topic}\n\nArguments:\n{arguments_text}"},
    ]
    content = traced_llm_call(messages, temperature=0.3)

    evaluation = {}
    try:
        json_match = re.search(r'\{[\s\S]*\}', content)
        if json_match:
            evaluation = json.loads(json_match.group())
    except (json.JSONDecodeError, TypeError):
        evaluation = {"evaluations": [], "winner": "tie", "reasoning": "Could not parse evaluation"}

    langfuse.update_current_span(
        output={"evaluation": evaluation, "raw_length": len(content)},
    )
    return {"judge_evaluation": evaluation}


@observe(name="format-output")
def format_node(state: DebateState) -> dict:
    evaluation = state["judge_evaluation"]
    proposals = state["proposals"]
    topic = state["topic"]

    parts = [f"Debate Topic: {topic}\n"]
    for p in proposals:
        parts.append(f"[{p['perspective']}]: {p['argument'][:200]}...")

    winner = evaluation.get("winner", "tie")
    reasoning = evaluation.get("reasoning", "No reasoning provided")
    parts.append(f"\nJudge's verdict: Winner = {winner}")
    parts.append(f"Reasoning: {reasoning}")

    for ev in evaluation.get("evaluations", []):
        parts.append(
            f"  {ev.get('perspective', '?')}: reasoning={ev.get('reasoning', 0)}, "
            f"evidence={ev.get('evidence', 0)}, counterarguments={ev.get('counterarguments', 0)}"
        )

    answer = "\n".join(parts)
    langfuse.update_current_span(output=answer[:500])
    return {"answer": answer}


# ── Build graph ──────────────────────────────────────────────────────────

graph = StateGraph(DebateState)
graph.add_node("propose", propose_node)
graph.add_node("judge", judge_node)
graph.add_node("format", format_node)

graph.add_edge(START, "propose")
graph.add_edge("propose", "judge")
graph.add_edge("judge", "format")
graph.add_edge("format", END)

debate_agent = graph.compile()


# ── Agent entry point ────────────────────────────────────────────────────

@observe(name="a2a-debate", as_type="agent")
def run_debate(topic_data: dict) -> dict:
    topic = topic_data["topic"]
    perspectives = topic_data.get("perspectives", [])
    expected_terms = topic_data.get("expected_terms", [])

    langfuse.update_current_span(
        input=topic,
        metadata={"pattern": "a2a-debate", "framework": FRAMEWORK, "difficulty": topic_data.get("difficulty")},
    )

    t0 = time.perf_counter()
    result = debate_agent.invoke({
        "topic": topic,
        "perspectives": perspectives,
        "proposals": [],
        "judge_evaluation": {},
        "answer": "",
        "perspectives_argued": [],
    })
    elapsed = time.perf_counter() - t0

    answer = result.get("answer", "(no answer)")
    perspectives_argued = result.get("perspectives_argued", [])
    evaluation = result.get("judge_evaluation", {})

    # Score: debate-coverage (NUMERIC 0.0-1.0)
    if perspectives:
        coverage = len(perspectives_argued) / len(perspectives)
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
