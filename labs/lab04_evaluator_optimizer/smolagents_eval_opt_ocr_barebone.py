"""
Lab 04 - Evaluator-Optimizer Loop — OCR Extraction Refinement (smolagents) [BAREBONE]

Multimodal ToolCallingAgent with extract/evaluate/optimize tools.
Sends actual document IMAGES to the LLM for extraction and optimization:
  1. extract_data     - reads the document IMAGE and extracts all structured data
  2. evaluate_extraction - scores extraction quality (text-only comparison)
  3. optimize_extraction - re-reads the IMAGE with feedback to improve extraction

Self-contained script -- no imports from shared project modules.
Uses smolagents ToolCallingAgent with Langfuse tracing.
Image loading happens inside the tools via Ollama native API `images` field.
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

from smolagents import ToolCallingAgent, OpenAIServerModel, tool
import requests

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

AGENT_PROMPT = (
    "Extract all structured data from this document image using the evaluator-optimizer loop.\n"
    "Image filename: {image}\n\nProcess:\n"
    "1. extract_data with the image filename to produce an initial extraction\n"
    "2. evaluate_extraction to score it\n"
    "3. If Overall < 0.7, optimize_extraction with image filename, extraction, and feedback, then evaluate again\n"
    "4. Max {max_iter} evaluation cycles. Return the FINAL extraction text."
)

# -- Framework setup -----------------------------------------------------------

FRAMEWORK = "smolagents"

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


# -- Tools ---------------------------------------------------------------------


@tool
def extract_data(image_filename: str) -> str:
    """Extract ALL structured data from a document image. Use this first.
    Args:
        image_filename: The filename of the image to process (e.g. invoice_00_clean.jpg).
    Returns:
        Structured extraction of all fields, values, items, and amounts.
    """
    img_b64 = load_image_b64(image_filename)
    return traced_llm_call([
        {"role": "system", "content": EXTRACTOR_PROMPT},
        {"role": "user", "content": "Extract ALL structured data from this document image.", "images": [img_b64]},
    ])


@tool
def evaluate_extraction(extraction: str) -> str:
    """Score an extraction on Completeness, Accuracy, Structure, Overall (0-1). Use after extracting or optimizing.
    Args:
        extraction: The extraction output to evaluate.
    Returns:
        Scores and list of missing fields.
    """
    return traced_llm_call([
        {"role": "system", "content": EVALUATOR_PROMPT},
        {"role": "user", "content": f"Extraction output:\n{extraction}"},
    ])


@tool
def optimize_extraction(image_filename: str, extraction: str, feedback: str) -> str:
    """Improve data extraction by re-reading the document image with evaluator feedback. Use when Overall score < 0.7.
    Args:
        image_filename: The filename of the image to re-process.
        extraction: The current extraction to improve.
        feedback: The evaluator's feedback and scores.
    Returns:
        An improved extraction addressing missing fields and accuracy issues.
    """
    img_b64 = load_image_b64(image_filename)
    return traced_llm_call([
        {"role": "system", "content": OPTIMIZER_PROMPT},
        {"role": "user", "content": (
            f"Current extraction:\n{extraction}\n"
            f"Feedback:\n{feedback}\n\n"
            f"Re-extract data from this document image, addressing the issues above."
        ), "images": [img_b64]},
    ])


smolagents_model = OpenAIServerModel(
    model_id=MODEL,
    api_base=f"{OLLAMA_BASE}/v1",
    api_key="ollama",
)
agent = ToolCallingAgent(
    tools=[extract_data, evaluate_extraction, optimize_extraction],
    model=smolagents_model,
    max_steps=10,
)


# -- Score extraction ----------------------------------------------------------


def _extract_eval_scores(agent_obj) -> list[float]:
    """Walk the agent step log to find evaluation scores from tool observations."""
    scores = []
    for step in agent_obj.memory.steps:
        if hasattr(step, "observations") and step.observations:
            obs = step.observations if isinstance(step.observations, str) else str(step.observations)
            if "overall" in obs.lower():
                scores.append(_parse_overall(obs))
    return scores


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

    response = str(agent.run(
        AGENT_PROMPT.format(image=image_name, max_iter=MAX_ITERATIONS)
    ))

    scores = _extract_eval_scores(agent)
    final_score = scores[-1] if scores else 0.5
    converged = final_score >= QUALITY_THRESHOLD

    # Field-level accuracy on the final response
    output_lower = response.lower()
    found = sum(1 for f in expected_fields if f.lower() in output_lower)
    field_accuracy = found / len(expected_fields)

    for idx, s in enumerate(scores):
        score_trace(f"iteration-{idx}-quality", s, comment=f"Iteration {idx} evaluation")
        print(f"    Iteration {idx}: score={s:.2f}")

    score_trace("final-quality", final_score, comment=f"Final after {len(scores)} evaluation(s)")
    score_trace("final-fields", field_accuracy,
                comment=f"{found}/{len(expected_fields)} fields found")

    langfuse.update_current_span(output=response, metadata={
        "iterations": len(scores), "final_score": final_score,
        "field_accuracy": field_accuracy, "converged": converged,
    })
    return {"extraction": response, "score": final_score,
            "field_accuracy": field_accuracy,
            "iterations": len(scores), "converged": converged}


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
