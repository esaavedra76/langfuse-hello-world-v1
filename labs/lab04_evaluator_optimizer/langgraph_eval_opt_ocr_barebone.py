"""
Lab 04 - Evaluator-Optimizer Loop — OCR Extraction Refinement (LangGraph) [BAREBONE]

Multimodal cyclic StateGraph: extract -> evaluate -> [optimize -> evaluate ...] -> END.
Sends actual document IMAGES to the LLM for extraction and optimization:
  1. Extractor  - reads the document IMAGE via base64 `images` field
  2. Evaluator  - scores extraction quality (text-only comparison)
  3. Optimizer  - re-reads the IMAGE with feedback to improve extraction

Self-contained script -- no imports from shared project modules.
Uses LangGraph StateGraph with raw Ollama HTTP calls and Langfuse tracing.
Images are sent as base64 via the Ollama native API `images` field.
"""

import os, sys, time, base64
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8")
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), "..", "..", ".env"))

from langfuse import get_client, observe, propagate_attributes
langfuse = get_client()
# ── Prompt loading (supports PROMPT_SOURCE=langfuse) ─────────────────────

def _load_prompt(name: str, default: str) -> str:
    """Load prompt from Langfuse if PROMPT_SOURCE=langfuse, else use default."""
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

# -- Image data ----------------------------------------------------------------

IMAGES_DIR = Path(__file__).resolve().parent.parent.parent / "synthetic_data" / "images"

OCR_SAMPLES = [
    {"image": "invoice_00_clean.jpg", "source_type": "invoice",
     "expected_fields": ["INV-2026-0042", "April 1, 2026", "Acme Corp.", "Widget A", "Gadget B", "Connector C", "$104.72"]},
    {"image": "form_00_clean.jpg", "source_type": "form",
     "expected_fields": ["Alexandra M. Rivera", "EMP-2026-0384", "Engineering - Backend Team", "April 15, 2026", "Kevin O'Brien", "a.rivera@company.com"]},
    {"image": "receipt_00_scanned.jpg", "source_type": "receipt",
     "expected_fields": ["CORNER MARKET", "04/01/2026", "Organic Milk", "Whole Wheat Bread", "Free Range Eggs", "$23.25", "VISA **** 4821"]},
]
MAX_ITERATIONS = 3
QUALITY_THRESHOLD = 0.95


def load_image_b64(filename):
    return base64.b64encode((IMAGES_DIR / filename).read_bytes()).decode()


# -- Inline prompts ------------------------------------------------------------

EXTRACTOR_PROMPT = _load_prompt("lab04_ocr_extractor", "You extract ALL structured data from document images. Output every field, value, item, and amount you can find. Be thorough — do not miss any data point. Format as structured text with clear labels.")
EVALUATOR_PROMPT = _load_prompt("lab04_ocr_evaluator", "You evaluate OCR data extraction quality. Given the extraction output, score:\nCompleteness: X.X (0-1, were all fields found?)\nAccuracy: X.X (0-1, are extracted values correct?)\nStructure: X.X (0-1, is the output well-organized?)\nOverall: X.X (0-1, average)\nMissing: list any fields that appear to be missing from extraction")
OPTIMIZER_PROMPT = _load_prompt("lab04_ocr_optimizer", "You improve OCR data extraction based on evaluator feedback. Re-extract data from the document image, specifically addressing the missing fields and accuracy issues noted in the feedback. Keep what was correct, fix what was wrong.")

# -- Framework setup -----------------------------------------------------------

FRAMEWORK = "langgraph"

# -- Helpers -------------------------------------------------------------------


def score_trace(name, value, *, data_type="NUMERIC", comment=None):
    kwargs = dict(trace_id=langfuse.get_current_trace_id(), name=name, value=value, data_type=data_type)
    if comment:
        kwargs["comment"] = comment
    langfuse.create_score(**kwargs)


def call_llm(messages, max_tokens=2048, temperature=0.7):
    """Call Ollama native chat API directly (supports `images` field)."""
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
            elif isinstance(c, list):
                for part in c:
                    if part.get("type") == "text":
                        parts.append({"text": part["text"]})
            for img in msg.get("images", []):
                parts.append({"inline_data": {"mime_type": "image/jpeg", "data": img}})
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
    # Default: Ollama native API
    resp = requests.post(
        f"{OLLAMA_BASE}/api/chat",
        json={
            "model": MODEL,
            "messages": messages,
            "think": False,
            "stream": False,
            "options": {"num_predict": max_tokens, "temperature": temperature},
        },
        timeout=300,
    )
    resp.raise_for_status()
    return resp.json().get("message", {}).get("content", "")


@observe(as_type="generation")
def traced_llm_call(messages, *, max_tokens=2048, temperature=0.7):
    """Langfuse-traced LLM call -- logs input, output, model, and token usage."""
    langfuse.update_current_generation(
        input=messages,
        model=MODEL,
        metadata={"provider": "ollama"},
    )
    content = call_llm(messages, max_tokens, temperature)
    langfuse.update_current_generation(output=content)
    return content


def _parse_overall(eval_text):
    for line in eval_text.split("\n"):
        if "overall" in line.lower():
            try: return float(line.split(":")[-1].strip())
            except ValueError: pass
    return 0.5


# -- State & Graph nodes -------------------------------------------------------


class EvalOptState(TypedDict):
    image: str              # image filename
    expected_fields: list[str]
    extraction: str
    evaluation: str
    score: float
    field_accuracy: float
    iteration: int
    converged: bool


@observe(name="extract")
def extract_node(state: EvalOptState) -> dict:
    img_b64 = load_image_b64(state["image"])
    return {"extraction": traced_llm_call([
        {"role": "system", "content": EXTRACTOR_PROMPT},
        {"role": "user", "content": "Extract ALL structured data from this document image.", "images": [img_b64]},
    ])}


@observe(name="evaluate", as_type="evaluator")
def evaluate_node(state: EvalOptState) -> dict:
    # Evaluator is text-only — compares extraction against expected content
    eval_text = traced_llm_call([
        {"role": "system", "content": EVALUATOR_PROMPT},
        {"role": "user", "content": f"Extraction output:\n{state['extraction']}"},
    ])
    overall = _parse_overall(eval_text)
    it = state["iteration"]

    score_trace(f"iteration-{it}-quality", overall, comment=f"Iteration {it} evaluation")

    # Field-level accuracy
    output_lower = state["extraction"].lower()
    expected = state["expected_fields"]
    found = sum(1 for f in expected if f.lower() in output_lower)
    field_accuracy = found / len(expected)
    score_trace(f"iteration-{it}-fields", field_accuracy,
                comment=f"{found}/{len(expected)} fields found")

    print(f"    Iteration {it}: score={overall:.2f}, fields={found}/{len(expected)}")

    return {"evaluation": eval_text, "score": overall,
            "field_accuracy": field_accuracy,
            "iteration": it + 1, "converged": overall >= QUALITY_THRESHOLD}


@observe(name="optimize")
def optimize_node(state: EvalOptState) -> dict:
    # Optimizer re-reads the image with feedback
    img_b64 = load_image_b64(state["image"])
    return {"extraction": traced_llm_call([
        {"role": "system", "content": OPTIMIZER_PROMPT},
        {"role": "user", "content": (
            f"Current extraction:\n{state['extraction']}\n"
            f"Feedback:\n{state['evaluation']}\n\n"
            f"Re-extract data from this document image, addressing the issues above."
        ), "images": [img_b64]},
    ])}


@observe(name="should_continue")
def should_continue(state: EvalOptState) -> str:
    if state["converged"] or state["iteration"] >= MAX_ITERATIONS:
        result = "done"
    else:
        result = "optimize"
    langfuse.update_current_span(
        output=result,
        metadata={"score": state["score"], "iteration": state["iteration"], "converged": state["converged"]},
    )
    return result


# Build the cyclic graph
graph = StateGraph(EvalOptState)
graph.add_node("extract", extract_node)
graph.add_node("evaluate", evaluate_node)
graph.add_node("optimize", optimize_node)
graph.add_edge(START, "extract")
graph.add_edge("extract", "evaluate")
graph.add_conditional_edges("evaluate", should_continue, {"optimize": "optimize", "done": END})
graph.add_edge("optimize", "evaluate")  # Loop back!
loop = graph.compile()


# -- Evaluator-Optimizer Loop --------------------------------------------------


@observe(name="eval-opt-loop", as_type="chain")
def refine_extraction(sample: dict) -> dict:
    image_name = sample["image"]
    expected_fields = sample["expected_fields"]

    langfuse.update_current_span(input={"image": image_name}, metadata={
        "pattern": "evaluator-optimizer", "framework": FRAMEWORK,
        "use_case": "ocr", "source_type": sample["source_type"],
        "max_iterations": MAX_ITERATIONS,
    })

    result = loop.invoke({
        "image": image_name,
        "expected_fields": expected_fields,
        "extraction": "",
        "evaluation": "",
        "score": 0.0,
        "field_accuracy": 0.0,
        "iteration": 0,
        "converged": False,
    })

    score_trace("final-quality", result["score"])
    score_trace("final-fields", result["field_accuracy"],
                comment=f"Final field accuracy")

    langfuse.update_current_span(output=result["extraction"], metadata={
        "iterations": result["iteration"], "final_score": result["score"],
        "field_accuracy": result["field_accuracy"],
        "converged": result["converged"],
    })
    return {"extraction": result["extraction"], "score": result["score"],
            "field_accuracy": result["field_accuracy"],
            "iterations": result["iteration"], "converged": result["converged"]}


# -- Main ----------------------------------------------------------------------

if __name__ == "__main__":
    print("=" * 70)
    print(f"  Lab 04: Evaluator-Optimizer Loop — OCR Multimodal (Barebone)")
    print(f"  Framework: {FRAMEWORK}  |  Model: {MODEL}")
    print("=" * 70)

    for i, sample in enumerate(OCR_SAMPLES, 1):
        print(f"\n{'---' * 20}")
        print(f"  Sample {i}/{len(OCR_SAMPLES)} ({sample['source_type']})")
        print(f"  Image: {sample['image']}")

        with propagate_attributes(tags=["lab-04", "evaluator-optimizer", FRAMEWORK, "ocr", "barebone"]):
            t0 = time.perf_counter()
            result = refine_extraction(sample)
            elapsed = time.perf_counter() - t0

        status = "CONVERGED" if result["converged"] else "MAX ITERATIONS"
        print(f"  Result: score={result['score']:.2f}, "
              f"fields={result['field_accuracy']:.0%}, "
              f"iterations={result['iterations']}, [{status}] ({elapsed:.2f}s)")
        display = result["extraction"][:300] + ("..." if len(result["extraction"]) > 300 else "")
        print(f"\n  [Extraction] {display}")

    langfuse.flush()
    print("\n" + "=" * 70)
    print("  Done! Open http://localhost:3000 -> Tracing to see results.")
    print("=" * 70)
