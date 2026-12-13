"""
Lab 03 - Parallelization — OCR Document Multi-Analysis (smolagents)

Three parallel multimodal analyses on document IMAGES + aggregation:
  1. Entity Extraction     (PERSON, ORG, DATE, MONEY, ID)
  2. Key-Value Extraction  (labelled fields as Key: Value pairs)
  3. Anomaly Detection     (math errors, missing fields, inconsistencies)
  4. Agent aggregates      (unified document profile)

Each @tool function loads the document image and sends it to traced_llm_call
via OpenAI vision format (base64 image_url). smolagents does not natively
support parallel tool execution, so the agent orchestrates the 3 tool calls
sequentially and then synthesises a summary.
Uses Langfuse tracing throughout.
"""

import sys
import os
import base64

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from labs._lab_common import (
    langfuse, observe, propagate_attributes,
    get_smolagents_model, traced_llm_call,
    score_trace, print_header, print_result, print_footer, Timer,
)
from smolagents import ToolCallingAgent, tool
from prompt_loader import load_prompt, load_user_inputs, get_synthetic_image_path

OCR_DATA = load_user_inputs("lab03_ocr_parallel.json")
OCR_SAMPLES = OCR_DATA["samples"]

FRAMEWORK = "smolagents"

model = get_smolagents_model()

# Pre-load prompts
ENTITIES_PROMPT = load_prompt("lab03_ocr_extract_entities.txt")
KVPAIRS_PROMPT = load_prompt("lab03_ocr_extract_kvpairs.txt")
ANOMALIES_PROMPT = load_prompt("lab03_ocr_detect_anomalies.txt")


def _load_image_b64(image_name: str) -> str:
    """Load an image from synthetic_data/images and return base64 string."""
    img_path = get_synthetic_image_path(image_name)
    return base64.b64encode(img_path.read_bytes()).decode("utf-8")


def _llm_with_image(system_prompt: str, user_text: str, image_b64: str) -> str:
    """Call traced_llm_call with an image via configured vision adapter."""
    return traced_llm_call([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_text, "images": [image_b64]},
    ])


@tool
def extract_entities(image_name: str) -> str:
    """Extract all named entities (PERSON, ORG, DATE, MONEY, ID) from a document image. Pass the image filename.

    Args:
        image_name: The filename of the document image.
    """
    image_b64 = _load_image_b64(image_name)
    return _llm_with_image(
        ENTITIES_PROMPT,
        "Extract all named entities from this document image.",
        image_b64,
    )


@tool
def extract_key_value_pairs(image_name: str) -> str:
    """Extract all key-value pairs (dates, amounts, names, IDs, labelled fields) from a document image. Pass the image filename.

    Args:
        image_name: The filename of the document image.
    """
    image_b64 = _load_image_b64(image_name)
    return _llm_with_image(
        KVPAIRS_PROMPT,
        "Extract all key-value pairs from this document image.",
        image_b64,
    )


@tool
def detect_anomalies(image_name: str) -> str:
    """Analyze a document image for anomalies: math errors, missing fields, formatting issues, suspicious values. Pass the image filename.

    Args:
        image_name: The filename of the document image.
    """
    image_b64 = _load_image_b64(image_name)
    return _llm_with_image(
        ANOMALIES_PROMPT,
        "Analyze this document image for anomalies.",
        image_b64,
    )


agent = ToolCallingAgent(
    tools=[extract_entities, extract_key_value_pairs, detect_anomalies],
    model=model,
    max_steps=6,
)


@observe(name="parallel-analysis", as_type="chain")
def analyze_document(sample: dict) -> str:
    image_name = sample["image"]
    langfuse.update_current_span(
        input={"image": image_name},
        metadata={
            "pattern": "parallelization",
            "framework": FRAMEWORK,
            "use_case": "ocr",
            "source_type": sample.get("source_type", "unknown"),
        },
    )

    with Timer("agent-execution") as t:
        result = agent.run(
            f"Analyze this document image from three perspectives, then combine "
            f"the results into a unified document profile.\n"
            f"1. Call extract_entities with the image filename\n"
            f"2. Call extract_key_value_pairs with the image filename\n"
            f"3. Call detect_anomalies with the image filename\n"
            f"After getting all three results, produce a final profile with sections: "
            f"## Entities, ## Extracted Fields, ## Anomalies, ## Summary.\n\n"
            f"Image filename: {image_name}"
        )

    result_str = str(result)

    # Score: analysis-completeness
    result_lower = result_str.lower()
    has_entities = any(w in result_lower for w in ["person", "org", "date", "money", "id:"])
    has_fields = "key" in result_lower or "value" in result_lower or ":" in result_str
    has_anomalies = "anomal" in result_lower or "error" in result_lower or "no anomalies" in result_lower or "clean" in result_lower
    all_present = has_entities and has_fields and has_anomalies
    score_trace(
        "analysis-completeness",
        1.0 if all_present else 0.5,
        comment="All 3 analyses reflected in output" if all_present else "Some analyses missing",
    )

    langfuse.update_current_span(
        output=result_str,
        metadata={"total_time_s": round(t.elapsed, 2)},
    )
    return result_str


if __name__ == "__main__":
    print_header(3, "Parallelization — OCR Multi-Analysis (Multimodal)", FRAMEWORK)

    for i, sample in enumerate(OCR_SAMPLES, 1):
        print(f"\n{'─' * 60}")
        print(f"  Sample {i}/{len(OCR_SAMPLES)} ({sample.get('source_type', 'unknown')})")
        print(f"  Image: {sample['image']}")

        with propagate_attributes(
            tags=["lab-03", "parallelization", FRAMEWORK, "ocr"],
            metadata={"pattern": "parallelization", "use_case": "ocr"},
        ):
            result = analyze_document(sample)

        print_result("Result", result)

    print_footer()
