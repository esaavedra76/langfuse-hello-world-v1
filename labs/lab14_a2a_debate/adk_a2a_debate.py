"""
Lab 14 - A2A Multi-Agent Debate (Google ADK)

An ADK LlmAgent coordinator routes debate rounds to perspective agents on the
remote A2A server, then calls a local judge to score all arguments and pick
a winner.
"""

import sys, os, json, re

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from labs._lab_common import (
    langfuse, observe, propagate_attributes, traced_llm_call,
    get_adk_model, run_adk_agent_sync,
    score_trace, print_header, print_result, print_footer, Timer,
)
from labs._a2a_protocol import A2AClient
from google.adk.agents import LlmAgent
from prompt_loader import load_prompt, load_user_inputs

_lab14_data = load_user_inputs("lab14_a2a_debate.json")
DEBATE_TOPICS = _lab14_data["debate_topics"]
FRAMEWORK = "google-adk"

PROPOSER_PROMPT = load_prompt("lab14_proposer.txt")
JUDGE_PROMPT = load_prompt("lab14_judge.txt")

a2a_client = A2AClient()
_debate_arguments: list[dict] = []


def submit_argument(perspective: str, topic: str) -> str:
    """Submit a debate argument from a specific perspective via the A2A server.

    Args:
        perspective: The perspective to argue from (e.g. 'advocate', 'critic').
        topic: The debate topic.
    """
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
    _debate_arguments.append({"perspective": perspective, "argument": argument})
    return f"[{perspective}] argument submitted ({len(argument)} chars). Summary: {argument[:200]}..."


def judge_arguments(arguments_summary: str) -> str:
    """Score all submitted arguments and produce a verdict.

    Args:
        arguments_summary: Note about arguments (tool uses all submitted ones).
    """
    if not _debate_arguments:
        return "No arguments have been submitted yet."
    text = "\n\n".join(f"=== {a['perspective'].upper()} ===\n{a['argument']}" for a in _debate_arguments)
    return traced_llm_call(
        [{"role": "system", "content": JUDGE_PROMPT},
         {"role": "user", "content": f"Arguments:\n{text}"}],
        temperature=0.3,
    )


model = get_adk_model()
agent = LlmAgent(
    name="a2a_debate_coordinator",
    model=model,
    instruction="You coordinate a multi-perspective debate. Submit an argument for each perspective (submit_argument), then call judge_arguments once to evaluate them all and produce the verdict.",
    tools=[submit_argument, judge_arguments],
)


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

    prompt = (f"Conduct a multi-perspective debate. Perspectives: {', '.join(perspectives)}. "
              f"Submit an argument for EACH via submit_argument, then call judge_arguments once.\n\n"
              f"Topic: {topic}")
    answer = run_adk_agent_sync(agent, prompt, app_name="lab14-debate")

    perspectives_argued = [a["perspective"] for a in _debate_arguments]
    evaluation = {}
    try:
        m = re.search(r'\{[\s\S]*\}', answer)
        if m:
            evaluation = json.loads(m.group())
    except (json.JSONDecodeError, TypeError):
        pass

    coverage = (sum(1 for p in perspectives if p in perspectives_argued) / len(perspectives)) if perspectives else 1.0
    score_trace("debate-coverage", coverage)

    evals = evaluation.get("evaluations", [])
    judge_quality = sum(float(e.get("reasoning", 0)) for e in evals) / len(evals) if evals else 0.0
    score_trace("judge-quality", judge_quality)
    score_trace("perspective-count", float(len(perspectives_argued)))

    grounded = all(t.lower() in answer.lower() for t in expected_terms) if expected_terms else True
    score_trace("answer-grounded", grounded, data_type="BOOLEAN")

    langfuse.update_current_span(output=answer, metadata={
        "debate_coverage": coverage, "judge_quality": judge_quality,
        "perspectives_argued": perspectives_argued, "winner": evaluation.get("winner", "unknown"),
    })

    return {"answer": answer, "coverage": coverage, "judge_quality": judge_quality,
            "perspectives_argued": perspectives_argued, "grounded": grounded,
            "winner": evaluation.get("winner", "unknown")}


if __name__ == "__main__":
    print_header(14, "A2A Multi-Agent Debate", FRAMEWORK)

    for i, td in enumerate(DEBATE_TOPICS, 1):
        print(f"\n{'─' * 60}\n  Topic {i}/{len(DEBATE_TOPICS)} [{td.get('difficulty', '?')}]")
        print(f"  Input: {td['topic']}\n  Perspectives: {td.get('perspectives', [])}")
        with propagate_attributes(tags=["lab-14", "a2a-debate", FRAMEWORK], metadata={"pattern": "a2a-debate"}):
            with Timer("debate"):
                r = run_debate(td)
        print(f"  Perspectives argued: {r['perspectives_argued']}")
        print(f"  Coverage: {r['coverage']:.2f} | Judge quality: {r['judge_quality']:.2f}")
        print(f"  Winner: {r['winner']}")
        print_result("Verdict", r["answer"])
        print(f"  Grounded: {r['grounded']}")

    print_footer()
