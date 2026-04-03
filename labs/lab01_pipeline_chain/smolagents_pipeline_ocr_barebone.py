"""
Lab 01 - Pipeline / Prompt Chain — OCR Document Processing (smolagents) [BAREBONE]

Three-stage OCR document processing pipeline:
  1. Extract key fields (dates, names, amounts, IDs) from OCR text
  2. Classify document type (invoice/receipt/letter/form/report)
  3. Generate a structured data record

Self-contained script — no imports from shared project modules.
Uses smolagents ToolCallingAgent with Langfuse tracing.
Pipeline stages are implemented as tools; sub-LLM calls use raw Ollama HTTP.
"""

import os, sys, time
sys.stdout.reconfigure(encoding="utf-8")
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), "..", "..", ".env"))

from langfuse import get_client, observe, propagate_attributes
langfuse = get_client()
MODEL = os.getenv("LLM_MODEL", "gemma4:e2b")
OLLAMA_BASE = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

import requests
from smolagents import ToolCallingAgent, OpenAIServerModel, tool

# ── Test data ──────────────────────────────────────────────────────────────

OCR_SAMPLES = [
    {
        "source_type": "invoice",
        "ocr_text": "INVOICE INV-2026-0042\nDate: April 1, 2026\nCustomer: Acme Corp.\n\nItem              Qty    Unit Price    Total\nWidget A           3      $12.99       $38.97\nGadget B           1      $49.50       $49.50\nConnector C        5      $3.25        $16.25\n\nTOTAL: $104.72",
        "expected_fields": {"document_number": "INV-2026-0042", "date": "April 1, 2026", "customer": "Acme Corp.", "total": "$104.72"},
    },
    {
        "source_type": "receipt",
        "ocr_text": "CORNER MARKET\n123 Main St, Springfield\nDate: 04/01/2026 14:32\n\nOrganic Milk 1L         $4.99\nWhole Wheat Bread       $3.49\nFree Range Eggs (12)    $6.99\nBananas (bunch)         $2.29\nCheddar Cheese 200g     $5.49\n\nTOTAL  $23.25\nPaid: VISA **** 4821\nThank you for your purchase!",
        "expected_fields": {"store": "CORNER MARKET", "date": "04/01/2026", "total": "$23.25", "payment": "VISA **** 4821"},
    },
    {
        "source_type": "form",
        "ocr_text": "EMPLOYEE ONBOARDING FORM\n\nFull Name: Alexandra M. Rivera\nEmployee ID: EMP-2026-0384\nDepartment: Engineering - Backend Team\nStart Date: April 15, 2026\nManager: Kevin O'Brien\nOffice Location: Building C, Floor 3, Desk 42\nEmail: a.rivera@company.com\nEmergency Contact: Miguel Rivera - (555) 012-3456",
        "expected_fields": {"name": "Alexandra M. Rivera", "employee_id": "EMP-2026-0384", "department": "Engineering - Backend Team", "start_date": "April 15, 2026"},
    },
]

# ── Inline prompts ─────────────────────────────────────────────────────────

EXTRACT_PROMPT = "You extract structured fields from OCR document text. Output each field as:\nField: value\nBe precise — extract exactly what appears in the text. Include: dates, names, IDs, amounts, totals."
CLASSIFY_PROMPT = "You classify OCR document text into exactly one type: invoice, receipt, letter, form, or report. Reply with ONLY the document type, nothing else."
GENERATE_PROMPT = "You generate a structured data record from OCR document text. Given the extracted fields and document type, output a clean JSON-like record with labeled fields. Be concise."

# ── Framework setup ────────────────────────────────────────────────────────

FRAMEWORK = "smolagents"

sm_model = OpenAIServerModel(model_id=MODEL, api_base=f"{OLLAMA_BASE}/v1", api_key="ollama")


def call_llm(messages, max_tokens=2048, temperature=0.7):
    resp = requests.post(f"{OLLAMA_BASE}/api/chat", json={
        "model": MODEL, "messages": messages, "think": False, "stream": False,
        "options": {"num_predict": max_tokens, "temperature": temperature},
    }, timeout=300)
    resp.raise_for_status()
    return resp.json().get("message", {}).get("content", "")


@observe(as_type="generation")
def traced_llm_call(messages, *, max_tokens=2048, temperature=0.7):
    """Langfuse-traced LLM call — logs input, output, model, and token usage."""
    langfuse.update_current_generation(
        input=messages,
        model=MODEL,
        metadata={"provider": "ollama"},
    )
    content = call_llm(messages, max_tokens, temperature)
    langfuse.update_current_generation(output=content)
    return content


# ── Scoring ────────────────────────────────────────────────────────────────

def score_trace(name, value, *, data_type="NUMERIC", comment=None):
    kwargs = dict(trace_id=langfuse.get_current_trace_id(), name=name, value=value, data_type=data_type)
    if comment:
        kwargs["comment"] = comment
    langfuse.create_score(**kwargs)


# ── Tools ──────────────────────────────────────────────────────────────────

@tool
def extract_fields(ocr_text: str) -> str:
    """Extract key fields (dates, names, amounts, IDs) from OCR document text. Call this tool first with the raw OCR text."""
    return traced_llm_call([
        {"role": "system", "content": EXTRACT_PROMPT},
        {"role": "user", "content": ocr_text},
    ])


@tool
def classify_doctype(ocr_text: str) -> str:
    """Classify the OCR document into one type: invoice, receipt, letter, form, or report. Call this after extract_fields."""
    return traced_llm_call([
        {"role": "system", "content": CLASSIFY_PROMPT},
        {"role": "user", "content": ocr_text},
    ])


@tool
def generate_record(ocr_text: str, fields: str, doc_type: str) -> str:
    """Generate a structured data record from OCR text. Call this last after extract_fields and classify_doctype with all previous outputs."""
    return traced_llm_call([
        {"role": "system", "content": GENERATE_PROMPT},
        {"role": "user", "content": f"Document type: {doc_type}\nExtracted fields:\n{fields}\n\nOriginal OCR text:\n{ocr_text}"},
    ])


agent = ToolCallingAgent(
    tools=[extract_fields, classify_doctype, generate_record],
    model=sm_model,
    max_steps=6,
)


# ── Pipeline ───────────────────────────────────────────────────────────────

@observe(name="pipeline-chain")
def run_pipeline(sample: dict) -> str:
    ocr_text = sample["ocr_text"]
    langfuse.update_current_span(
        input=ocr_text,
        metadata={"pattern": "pipeline-chain", "framework": FRAMEWORK, "use_case": "ocr"},
    )

    result = agent.run(
        f"Process this OCR document through the pipeline: "
        f"first call extract_fields, then classify_doctype, then generate_record. "
        f"Pass the original OCR text and each previous output to the next tool. "
        f"OCR text: {ocr_text}"
    )

    result_str = str(result)

    # Score: field-extraction-accuracy
    expected = sample["expected_fields"]
    output_lower = result_str.lower()
    found = sum(1 for v in expected.values() if v.lower() in output_lower)
    accuracy = found / len(expected)
    score_trace(
        "field-extraction-accuracy",
        accuracy,
        comment=f"{found}/{len(expected)} fields found",
    )

    # Score: doc-type-correct (BOOLEAN)
    result_lower_stripped = result_str.strip().lower()
    doc_type = sample["source_type"]
    type_found = doc_type in result_lower_stripped
    score_trace(
        "doc-type-correct",
        type_found,
        data_type="BOOLEAN",
        comment=f"Expected '{doc_type}', present in output: {type_found}",
    )

    langfuse.update_current_span(output=result_str)
    return result_str


# ── Main ───────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 70)
    print(f"  Lab 01: Pipeline / Prompt Chain — OCR (Barebone)")
    print(f"  Framework: {FRAMEWORK}  |  Model: {MODEL}")
    print("=" * 70)

    for i, sample in enumerate(OCR_SAMPLES, 1):
        print(f"\n{'─' * 60}")
        print(f"  Sample {i}/{len(OCR_SAMPLES)} ({sample['source_type']})")
        print(f"  OCR text: {sample['ocr_text'][:80]}...")

        with propagate_attributes(tags=["lab-01", "pipeline", FRAMEWORK, "ocr", "barebone"]):
            result = run_pipeline(sample)

        # smolagents returns a single string result from the agent
        display = result[:300] + ("..." if len(result) > 300 else "")
        print(f"  [result] {display}")

    langfuse.flush()
    print("\n" + "=" * 70)
    print("  Done! Open http://localhost:3000 -> Tracing to see results.")
    print("=" * 70)
