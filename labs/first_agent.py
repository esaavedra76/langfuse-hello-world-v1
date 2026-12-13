"""Walk through a simulated support agent. No model, network or real refunds by default."""

import argparse
from contextlib import nullcontext


def solve(ticket, budget, fail_once, emit):
    """A fixed policy substitutes for the model so decisions are repeatable."""
    orders = {"A17": [2500, 2500], "B42": [2500]}
    memory = {}
    for step in range(1, budget + 1):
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ticket", nargs="?", default="Check duplicate charge A17")
    parser.add_argument("--budget", type=int, default=4)
    parser.add_argument("--fail-once", action="store_true", help="Simulate one lookup timeout")
    parser.add_argument("--trace", action="store_true", help="Send this exercise to the configured Langfuse project")
    args = parser.parse_args()
    if args.budget < 1 or not args.ticket.strip():
        parser.error("Use a nonempty ticket and a positive step budget.")

    client = None
    if args.trace:
        from dotenv import load_dotenv
        from langfuse import get_client

        load_dotenv()
        client = get_client()
        if not client.auth_check():
            raise SystemExit("Check the Langfuse project URL and keys in .env.")

    def emit(name, request, result):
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
    finally:
        if client:
            client.flush()


if __name__ == "__main__":
    main()
