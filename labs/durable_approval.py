"""Pause a draft for human review and resume it in a new Python process."""

import argparse
import json
from pathlib import Path
from typing import Literal, TypedDict

from dotenv import load_dotenv
from langfuse import get_client, observe, propagate_attributes
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt


class ReviewState(TypedDict, total=False):
    draft: str
    decision: Literal["approve", "reject"]
    status: Literal["published", "rejected"]


def request_review(state: ReviewState) -> dict:
    # LangGraph restarts this node on resume. Keep everything before interrupt pure.
    decision = interrupt({"draft": state["draft"], "choices": ["approve", "reject"]})
    if decision == "approve":
        return {"decision": decision}
    if decision == "reject":
        return {"decision": decision, "status": "rejected"}
    raise ValueError(f"Unknown review decision: {decision!r}")


@observe(name="simulate-publication")
def publish(state: ReviewState) -> dict:
    # Keep the simulated action inside graph state so retrying has no external effect.
    return {"status": "published"}


def build_workflow(checkpointer: SqliteSaver):
    graph = StateGraph(ReviewState)
    graph.add_node("review", request_review)
    graph.add_node("publish", publish)
    graph.add_edge(START, "review")
    graph.add_conditional_edges(
        "review", lambda state: state["decision"], {"approve": "publish", "reject": END}
    )
    graph.add_edge("publish", END)
    return graph.compile(checkpointer=checkpointer)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path(".cache/durable-approval.sqlite3"))
    commands = parser.add_subparsers(dest="command", required=True)
    start = commands.add_parser("start", help="Save a draft and pause for review")
    start.add_argument("thread")
    start.add_argument("draft")
    resume = commands.add_parser("resume", help="Record a decision and finish the workflow")
    resume.add_argument("thread")
    resume.add_argument("decision", choices=("approve", "reject"))
    args = parser.parse_args()

    load_dotenv()
    langfuse = get_client()
    args.db.parent.mkdir(parents=True, exist_ok=True)
    config = {"configurable": {"thread_id": args.thread}}

    try:
        with SqliteSaver.from_conn_string(str(args.db)) as checkpointer:
            workflow = build_workflow(checkpointer)
            snapshot = workflow.get_state(config)
            if args.command == "start":
                if snapshot.values:
                    parser.error("this thread already exists. Use a new thread ID or resume the draft.")
                graph_input = {"draft": args.draft}
            elif snapshot.interrupts:
                graph_input = Command(resume=args.decision)
            elif snapshot.next and snapshot.values.get("decision") == args.decision:
                # Continue from the last checkpoint if publication was interrupted.
                graph_input = None
            elif snapshot.values.get("status") and snapshot.values.get("decision") == args.decision:
                print(json.dumps(snapshot.values))
                return
            else:
                parser.error("this thread has no pending review for that decision")

            with langfuse.start_as_current_observation(
                name=f"durable-approval-{args.command}"
            ) as span:
                with propagate_attributes(session_id=args.thread, tags=["durable-approval", "langgraph"]):
                    result = workflow.invoke(graph_input, config, durability="sync", version="v2")
                    if result.interrupts:
                        output = {"status": "awaiting_review", **result.interrupts[0].value}
                    else:
                        output = result.value
                    span.update(output=output)
            print(json.dumps(output))
    finally:
        langfuse.flush()


if __name__ == "__main__":
    main()
