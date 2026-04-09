"""
Lab 14 - A2A Multi-Agent Debate (LangGraph)

Multiple agents argue different perspectives on a topic, then a judge evaluates:
  1. Propose: Each perspective agent presents their argument via A2A protocol
  2. Judge: A judge agent scores all arguments and picks a winner
  3. Synthesize: The judge's verdict becomes the final answer

Uses LangGraph StateGraph with Langfuse tracing.
"""

import sys, os, json, time, re

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from labs._lab_common import (
    langfuse, observe, propagate_attributes, traced_llm_call,
    score_trace, print_header, print_result, print_footer, Timer,
)
from labs._a2a_protocol import (
    AgentCard, A2AAgent, AgentRegistry, Task, Artifact, TaskState,
    create_task, route_task,
)
from langgraph.graph import StateGraph, START, END
from typing import TypedDict
from prompt_loader import load_prompt, load_user_inputs

_lab14_data = load_user_inputs("lab14_a2a_debate.json")
DEBATE_TOPICS = _lab14_data["debate_topics"]
FRAMEWORK = "langgraph"

PROPOSER_PROMPT = load_prompt("lab14_proposer.txt")
JUDGE_PROMPT = load_prompt("lab14_judge.txt")


# ── Build A2A perspective agents ────────────────────────────────────────

def _make_proposer_handler(perspective: str):
    """Create a handler for a perspective agent."""
    prompt = PROPOSER_PROMPT.replace("{perspective}", perspective)

    @observe(name=f"proposer-{perspective}")
    def handler(task: Task) -> Artifact:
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


def build_registry(perspectives: list[str]) -> AgentRegistry:
    """Build an A2A registry with one agent per perspective."""
    registry = AgentRegistry()
    for perspective in perspectives:
        card = AgentCard(
            name=perspective,
            description=f"Debate agent arguing from the {perspective} perspective",
            capabilities=[perspective, "debate", "argumentation"],
        )
        agent = A2AAgent(card, _make_proposer_handler(perspective))
        registry.register(agent)
    return registry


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
    registry = build_registry(perspectives)

    proposals = []
    perspectives_argued = []

    for perspective in perspectives:
        matching = [a for a in registry.discover_all() if a.card.name == perspective]
        if matching:
            agent = matching[0]
            task = create_task(topic, sender="coordinator", receiver=agent.card.agent_id)
            completed = route_task(registry, task)
            if completed.state == TaskState.COMPLETED and completed.artifacts:
                proposals.append({
                    "perspective": perspective,
                    "argument": completed.artifacts[0].content,
                })
                perspectives_argued.append(perspective)

    langfuse.update_current_span(
        output={
            "perspectives_argued": perspectives_argued,
            "proposal_count": len(proposals),
        },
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
        {"role": "user", "content": (
            f"Debate topic: {topic}\n\n"
            f"Arguments:\n{arguments_text}"
        )},
    ]
    content = traced_llm_call(messages, temperature=0.3)

    # Parse judge evaluation JSON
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

    # Build the synthesis from the judge's raw output plus evaluation
    parts = [f"Debate Topic: {topic}\n"]

    # Summarize each perspective
    for p in proposals:
        parts.append(f"[{p['perspective']}]: {p['argument'][:200]}...")

    # Add judge verdict
    winner = evaluation.get("winner", "tie")
    reasoning = evaluation.get("reasoning", "No reasoning provided")
    parts.append(f"\nJudge's verdict: Winner = {winner}")
    parts.append(f"Reasoning: {reasoning}")

    # Add evaluation details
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
    print_header(14, "A2A Multi-Agent Debate", FRAMEWORK)

    for i, topic_data in enumerate(DEBATE_TOPICS, 1):
        topic = topic_data["topic"]
        print(f"\n{'─' * 60}")
        print(f"  Topic {i}/{len(DEBATE_TOPICS)} [{topic_data.get('difficulty', '?')}]")
        print(f"  Input: {topic}")
        print(f"  Perspectives: {topic_data.get('perspectives', [])}")

        with propagate_attributes(
            tags=["lab-14", "a2a-debate", FRAMEWORK],
            metadata={"pattern": "a2a-debate"},
        ):
            with Timer("debate"):
                result = run_debate(topic_data)

        print(f"  Perspectives argued: {result['perspectives_argued']}")
        print(f"  Coverage: {result['coverage']:.2f} | Judge quality: {result['judge_quality']:.2f}")
        print(f"  Winner: {result['winner']}")
        print_result("Verdict", result["answer"])
        print(f"  Grounded: {result['grounded']}")

    print_footer()
