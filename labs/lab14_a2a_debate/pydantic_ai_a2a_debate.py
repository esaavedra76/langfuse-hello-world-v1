"""
Lab 14 - A2A Multi-Agent Debate (Pydantic AI)

Multiple agents argue different perspectives on a topic, then a judge evaluates:
  1. Propose: Each perspective agent presents argument via remote A2A server
  2. Judge: A judge agent scores all arguments and picks a winner
  3. Synthesize: The judge's verdict becomes the final answer

Perspective agents run on the remote A2A server (Docker container)
which calls the configured model for LLM inference. The judge runs locally.

Uses Pydantic AI Agent with Langfuse tracing.
"""

import sys, os, json, time, re

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from labs._lab_common import (
    langfuse, observe, propagate_attributes, traced_llm_call,
    get_pydantic_model, pydantic_model_settings,
    score_trace, print_header, print_result, print_footer, Timer,
)
from labs._a2a_protocol import A2AClient
from pydantic_ai import Agent
from prompt_loader import load_prompt, load_user_inputs

_lab14_data = load_user_inputs("lab14_a2a_debate.json")
DEBATE_TOPICS = _lab14_data["debate_topics"]
FRAMEWORK = "pydantic-ai"

PROPOSER_PROMPT = load_prompt("lab14_proposer.txt")
JUDGE_PROMPT = load_prompt("lab14_judge.txt")

model = get_pydantic_model()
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
    """Submit a debate argument from a specific perspective. Call this once for each perspective in the debate. The perspective agent will generate a well-reasoned argument for their position.

    Args:
        perspective: The perspective to argue from (e.g., 'advocate', 'critic', 'pragmatist').
        topic: The debate topic to argue about.
    """
    # Register perspective agent on the remote A2A server
    a2a_client.register_agent(
        name=perspective,
        description=f"Debate agent arguing from the {perspective} perspective",
        capabilities=[perspective, "debate", "argumentation"],
        system_prompt=PROPOSER_PROMPT.replace("{perspective}", perspective),
    )

    result = a2a_client.send_task(
        perspective,
        f"{topic}\n\nPresent your argument from the {perspective} perspective.",
        sender="coordinator",
    )

    argument = ""
    if result.get("state") == "completed" and result.get("artifacts"):
        argument = result["artifacts"][0]["content"]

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
    a2a_client.clear_agents()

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
        model_settings=pydantic_model_settings(),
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
