"""
Lab 04 - Evaluator-Optimizer Loop — OCR (Google ADK) [BAREBONE]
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
OCR_SAMPLES = json.loads((PROJECT_ROOT / "synthetic_data" / "user_inputs" / "lab04_ocr_eval_opt.json").read_text(encoding="utf-8"))["samples"]

FRAMEWORK = "google-adk"
MAX_ITERATIONS = 3
QUALITY_THRESHOLD = 0.95

EXT_PROMPT = _load_prompt("lab04_ocr_extractor", "Extract ALL structured data from this document image.")
EVAL_PROMPT = _load_prompt("lab04_ocr_evaluator", "Score extraction on accuracy/completeness. Output 'Overall: <float>'.")
OPT_PROMPT = _load_prompt("lab04_ocr_optimizer", "Re-extract from the image, addressing the feedback.")

model = LiteLlm(model=f"ollama_chat/{MODEL}", api_base=OLLAMA_BASE)
extractor_agent = LlmAgent(name="extractor", model=model, instruction=EXT_PROMPT)
evaluator_agent = LlmAgent(name="evaluator", model=model, instruction=EVAL_PROMPT)
optimizer_agent = LlmAgent(name="optimizer", model=model, instruction=OPT_PROMPT)


def _image_content(text: str, img_bytes: bytes):
    return types.Content(
        role="user",
        parts=[
            types.Part(text=text),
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
        async for event in runner.run_async(user_id="lab-user", session_id=session.id, new_message=content):
            if event.is_final_response() and event.content and event.content.parts:
                out = "".join(p.text for p in event.content.parts if getattr(p, "text", None))
        return out

    return asyncio.run(_run())


def score_trace(name, value, *, data_type="NUMERIC", comment=None):
    kwargs = dict(trace_id=langfuse.get_current_trace_id(), name=name, value=value, data_type=data_type)
    if comment:
        kwargs["comment"] = comment
    langfuse.create_score(**kwargs)


def _parse_overall(text: str) -> float:
    for line in text.split("\n"):
        if "overall" in line.lower():
            try:
                return float(line.split(":")[-1].strip())
            except ValueError:
                pass
    return 0.5


@observe(name="eval-opt-loop", as_type="chain")
def refine_extraction(sample: dict) -> dict:
    img_bytes = (SYNTHETIC_DIR / sample["image"]).read_bytes()
    expected = sample["expected_fields"]
    langfuse.update_current_span(
        input={"image": sample["image"]},
        metadata={"pattern": "evaluator-optimizer", "framework": FRAMEWORK, "use_case": "ocr",
                  "max_iterations": MAX_ITERATIONS},
    )

    extraction = run_agent(extractor_agent, _image_content("Extract ALL structured data from this document image.", img_bytes), app="lab04-ocr-extractor")
    overall = 0.0
    for i in range(MAX_ITERATIONS):
        eval_result = run_agent(evaluator_agent, f"Extraction output:\n{extraction}", app="lab04-ocr-evaluator")
        overall = _parse_overall(eval_result)
        score_trace(f"iteration-{i}-quality", overall)
        found = sum(1 for f in expected if f.lower() in extraction.lower())
        field_acc = found / len(expected)
        score_trace(f"iteration-{i}-fields", field_acc, comment=f"{found}/{len(expected)} fields")
        print(f"    Iteration {i}: score={overall:.2f}, fields={found}/{len(expected)}")

        if overall >= QUALITY_THRESHOLD:
            langfuse.update_current_span(output=extraction, metadata={"iterations": i + 1, "converged": True})
            return {"extraction": extraction, "score": overall, "field_accuracy": field_acc, "iterations": i + 1, "converged": True}

        extraction = run_agent(
            optimizer_agent,
            _image_content(
                f"Current extraction:\n{extraction}\nFeedback:\n{eval_result}\n\nRe-extract from this document image.",
                img_bytes,
            ),
            app="lab04-ocr-optimizer",
        )

    found = sum(1 for f in expected if f.lower() in extraction.lower())
    field_acc = found / len(expected)
    score_trace("final-quality", overall)
    score_trace("final-fields", field_acc)
    langfuse.update_current_span(output=extraction, metadata={"iterations": MAX_ITERATIONS, "converged": False})
    return {"extraction": extraction, "score": overall, "field_accuracy": field_acc, "iterations": MAX_ITERATIONS, "converged": False}


if __name__ == "__main__":
    print("=" * 70)
    print("  Lab 04: Evaluator-Optimizer — OCR (Barebone)")
    print(f"  Framework: {FRAMEWORK}  |  Model: {MODEL}")
    print("=" * 70)

    for i, sample in enumerate(OCR_SAMPLES, 1):
        print(f"\n  Sample {i} ({sample['source_type']}) Image: {sample['image']}")
        with propagate_attributes(tags=["lab-04", "evaluator-optimizer", FRAMEWORK, "ocr", "barebone"]):
            result = refine_extraction(sample)
        print(f"  → score={result['score']:.2f} fields={result['field_accuracy']:.0%} iters={result['iterations']}")

    langfuse.flush()
    print("=" * 70)
