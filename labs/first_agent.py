"""Walk through a simulated support agent. No model, network or real refunds by default."""

import argparse
from collections import Counter
from contextlib import nullcontext
import time


def solve(ticket, budget, fail_once, emit):
    """A fixed policy substitutes for the model so decisions are repeatable."""
    orders = {"A17": [2500, 2500], "B42": [2500]}
    memory = {}
    for _ in range(budget):
        if "route" not in memory:
            memory["route"] = "billing" if "charge" in ticket.lower() else "technical"
            emit("route", ticket, memory["route"])
        elif memory["route"] == "technical":
            emit("handoff", ticket, "technical support")
            return "escalated"
        elif "charges" not in memory:
            order = ticket.split()[-1]
            if fail_once and "retry" not in memory:
                memory["retry"] = True
                emit("lookup", order, "timeout, retry the read")
                continue
            memory["charges"] = orders.get(order)
            emit("lookup", order, memory["charges"])
        elif memory["charges"] is None:
            emit("ask", ticket, "Please check the order ID.")
            return "missing_order"
        else:
            charges = memory["charges"]
            if len(charges) == 2 and charges[0] == charges[1]:
                emit("request-review", charges, "Possible duplicate. A person must decide.")
                return "awaiting_review"
            emit("reply", charges, "I found one charge.")
            return "answered"
    emit("stop", f"{budget} steps used", "No more actions allowed.")
    return "budget_exhausted"


def verify_trace(client, trace_id, names):
    """Wait for asynchronous ingestion, including repeated lookups."""
    deadline = time.monotonic() + 60
    expected = Counter(["first-agent", *names])
    while True:
        rows = client.api.observations.get_many(trace_id=trace_id, fields="core,basic").data
        missing = expected - Counter(row.name for row in rows)
        if not missing:
            print(f"Found all {expected.total()} observations in Langfuse.")
            return
        if time.monotonic() >= deadline:
            raise SystemExit(f"Trace {trace_id} still missing {dict(missing)}. Check the worker logs.")
        time.sleep(2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ticket", nargs="?", default="Check duplicate charge A17")
    parser.add_argument("--budget", type=int, default=4)
    parser.add_argument("--fail-once", action="store_true", help="Simulate one lookup timeout")
    parser.add_argument("--trace", action="store_true", help="Send this exercise to the configured Langfuse project")
    parser.add_argument("--verify", action="store_true", help="Send and read back the trace and all its steps")
    args = parser.parse_args()
    if args.budget < 1 or not args.ticket.strip():
        parser.error("Use a nonempty ticket and a positive step budget.")

    client = None
    trace_id = None
    if args.trace or args.verify:
        from dotenv import load_dotenv
        from langfuse import get_client

        load_dotenv()
        client = get_client()
        if not client.auth_check():
            raise SystemExit("Check the Langfuse project URL and keys in .env.")

    names = []

    def emit(name, request, result):
        names.append(name)
        print(f"{name}: {request} -> {result}")
        if client:
            with client.start_as_current_observation(name=name, input=request) as event:
                event.update(output=result)

    try:
        root = client.start_as_current_observation(name="first-agent", input=args.ticket) if client else nullcontext()
        with root as run:
            status = solve(args.ticket, args.budget, args.fail_once, emit)
            print(f"status: {status}")
            if run:
                run.update(output=status)
                trace_id = client.get_current_trace_id()
    finally:
        if client:
            client.flush()
    if client:
        if not trace_id:
            raise SystemExit("No trace ID. Check that Langfuse tracing is enabled.")
        print(client.get_trace_url(trace_id=trace_id))
        if args.verify:
            verify_trace(client, trace_id, names)


if __name__ == "__main__":
    main()
