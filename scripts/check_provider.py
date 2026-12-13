"""Run small, sequential live checks against the explicitly selected provider."""

import argparse
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from labs import _lab_common as lab

PROMPT = "What is two plus two? Reply with the digit only."


def raw():
    return lab.traced_llm_call([{"role": "user", "content": PROMPT}], max_tokens=128)


def pydantic():
    from pydantic_ai import Agent

    return Agent(lab.get_pydantic_model()).run_sync(PROMPT).output


def smolagents():
    from smolagents import ChatMessage, MessageRole

    model = lab.get_smolagents_model()
    return model.generate([ChatMessage(role=MessageRole.USER, content=PROMPT)]).content


def adk():
    from google.adk.agents import LlmAgent

    agent = LlmAgent(name="check_provider", model=lab.get_adk_model())
    return lab.run_adk_agent_sync(agent, PROMPT)


def langchain():
    return lab.get_langchain_chat_model(max_tokens=128).invoke(PROMPT).content


def vision():
    import base64
    from io import BytesIO
    from PIL import Image, ImageDraw

    # An in-memory synthetic OCR fixture leaves no dataset or files behind.
    image = Image.new("RGB", (320, 128), "white")
    ImageDraw.Draw(image).text((100, 16), "4", fill="black", font_size=88)
    stream = BytesIO()
    image.save(stream, format="JPEG")
    return lab.traced_llm_call([{"role": "user", "content": "Read the digit. Reply with that digit only.",
                                 "images": [base64.b64encode(stream.getvalue()).decode()]}], max_tokens=128)


def tools():
    client = lab.llm_client
    result = client.chat.completions.create(
        model=lab.MODEL, messages=[{"role": "user", "content": "Call report with the sum of 2 and 2."}],
        tools=[{"type": "function", "function": {"name": "report", "description": "Report a sum",
                "parameters": {"type": "object", "properties": {"total": {"type": "integer"}},
                               "required": ["total"]}}}], tool_choice="required", max_tokens=128)
    import json
    call = result.choices[0].message.tool_calls[0].function
    if call.name != "report":
        raise ValueError("Unexpected tool selected")
    return str(json.loads(call.arguments)["total"])


CHECKS = {fn.__name__: fn for fn in (raw, pydantic, smolagents, adk, langchain, vision, tools)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checks", nargs="*", help=", ".join(CHECKS))
    args = parser.parse_args()
    if set(args.checks) - CHECKS.keys():
        parser.error("Unknown check")
    failed = []
    if not lab.langfuse.auth_check():
        raise SystemExit("Langfuse authentication failed")
    print(lab.get_provider(), lab.MODEL)
    with lab.langfuse.start_as_current_observation(name="check-provider", input=PROMPT) as root:
        trace_id = lab.langfuse.get_current_trace_id()
        for name in args.checks or CHECKS:
            try:
                with lab.langfuse.start_as_current_observation(name=name) as span:
                    reply = CHECKS[name]()
                    span.update(output=reply)
                    if str(reply).strip().rstrip(".") != "4":
                        raise ValueError(f"Unexpected response: {str(reply)[:80]}")
                print(name, "passed")
            except Exception as exc:
                failed.append(name)
                print(name, type(exc).__name__, str(exc)[:240])
        root.update(output={"failed": failed, "model": lab.MODEL})
    lab.langfuse.flush()
    print(lab.langfuse.get_trace_url(trace_id=trace_id))
    deadline = time.monotonic() + 60
    while True:
        rows = lab.langfuse.api.observations.get_many(trace_id=trace_id, fields="core,basic,model").data
        if {"check-provider", *(args.checks or CHECKS)} <= {r.name for r in rows}:
            break
        if time.monotonic() >= deadline:
            raise SystemExit("Missing Langfuse observations")
        time.sleep(2)
    if failed:
        raise SystemExit(f"Failed checks: {failed}")


if __name__ == "__main__":
    main()
