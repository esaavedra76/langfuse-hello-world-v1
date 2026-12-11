"""
Lab 02 - Router Pattern — OCR (Google ADK) [BAREBONE]

Self-contained multimodal document router using Google ADK LlmAgent.
"""

import asyncio
import json
import os
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), "..", "..", ".env"))

from langfuse import get_client, observe, propagate_attributes
langfuse = get_client()


def _load_prompt(name: str, default: str) -> str:
    if os.getenv("PROMPT_SOURCE", "file").lower() == "langfuse":
        try:
            return langfuse.get_prompt(name).prompt
        except Exception:
            pass
    return default


_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").lower()
_PROVIDER_MODEL_VARS = {"ollama": "OLLAMA_MODEL", "azure": "AZURE_MODEL", "gcp": "GEMINI_MODEL", "aws": "BEDROCK_MODEL"}
MODEL = os.getenv(_PROVIDER_MODEL_VARS.get(_PROVIDER, ""), "") or os.getenv("LLM_MODEL", "gemma4:e2b")
OLLAMA_BASE = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

from google.adk.agents import LlmAgent
from google.adk.models.lite_llm import LiteLlm
from google.adk.runners import InMemoryRunner
from google.genai import types

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SYNTHETIC_DIR = PROJECT_ROOT / "synthetic_data" / "ocr_documents"
DATA = json.loads((PROJECT_ROOT / "synthetic_data" / "user_inputs" / "lab02_ocr_router.json").read_text(encoding="utf-8"))
SAMPLES = DATA["samples"]

FRAMEWORK = "google-adk"
CATEGORIES = ["invoice", "receipt", "letter", "form", "report"]

ROUTER_PROMPT = _load_prompt("lab02_ocr_router_classify", "Classify the document image. Reply with exactly one word from: invoice, receipt, letter, form, report.")
HANDLER_PROMPTS = {c: _load_prompt(f"lab02_ocr_handle_{c}", f"Extract structured data from this {c} image as key: value pairs.") for c in CATEGORIES}

model = LiteLlm(model=f"ollama_chat/{MODEL}", api_base=OLLAMA_BASE)
router_agent = LlmAgent(name="router", model=model, instruction=ROUTER_PROMPT)
handlers = {c: LlmAgent(name=f"handle_{c}", model=model, instruction=HANDLER_PROMPTS[c]) for c in CATEGORIES}


def _image_content(prompt_text: str, img_bytes: bytes):
    return types.Content(
        role="user",
        parts=[
            types.Part(text=prompt_text),
            types.Part(inline_data=types.Blob(data=img_bytes, mime_type="image/jpeg")),
        ],
    )


def run_agent(agent, content, *, app: str) -> str:
    runner = InMemoryRunner(agent=agent, app_name=app)
    if isinstance(content, str):
        content = types.Content(role="user", parts=[types.Part(text=content)])

    async def _run():
        session = await runner.session_service.create_session(app_name=app, user_id="lab-user")
        out = ""
        async for event in runner.run_async(
            user_id="lab-user", session_id=session.id, new_message=content,
        ):
            if event.is_final_response() and event.content and event.content.parts:
                out = "".join(p.text for p in event.content.parts if getattr(p, "text", None))
        return out

    return asyncio.run(_run())


def score_trace(name, value, *, data_type="NUMERIC", comment=None):
    kwargs = dict(trace_id=langfuse.get_current_trace_id(), name=name, value=value, data_type=data_type)
    if comment:
        kwargs["comment"] = comment
    langfuse.create_score(**kwargs)


@observe(name="router", as_type="chain")
def route_and_handle(image_name: str, expected: str) -> dict:
    img_bytes = (SYNTHETIC_DIR / image_name).read_bytes()
    langfuse.update_current_span(
        input={"image": image_name},
        metadata={"pattern": "router", "framework": FRAMEWORK, "expected": expected},
    )

    route_raw = run_agent(router_agent, _image_content("Classify this document image.", img_bytes), app="lab02-ocr-router")
    route = route_raw.strip().lower()
    for cat in CATEGORIES:
        if cat in route:
            route = cat
            break
    else:
        route = "invoice"

    handler = handlers.get(route, handlers["invoice"])
    response = run_agent(handler, _image_content("Extract structured data from this document image.", img_bytes), app=f"lab02-ocr-handle-{route}")

    is_correct = route == expected
    score_trace("routing-accuracy", is_correct, data_type="BOOLEAN",
                comment=f"Routed to '{route}', expected '{expected}'")
    langfuse.update_current_span(output=response, metadata={"route": route, "correct": is_correct})
    return {"route": route, "response": response, "correct": is_correct}


if __name__ == "__main__":
    print("=" * 70)
    print("  Lab 02: Router (OCR) — Barebone")
    print(f"  Framework: {FRAMEWORK}  |  Model: {MODEL}")
    print("=" * 70)

    correct = 0
    for i, sample in enumerate(SAMPLES, 1):
        with propagate_attributes(tags=["lab-02", "router", FRAMEWORK, "ocr", "barebone"]):
            result = route_and_handle(sample["image"], sample["expected_route"])
        correct += int(result["correct"])
        print(f"  [{i}] image={sample['image']} route={result['route']} expected={sample['expected_route']}")

    langfuse.flush()
    print(f"\n  Routing accuracy: {correct}/{len(SAMPLES)}")
    print("=" * 70)
