"""
Lab 01 - Pipeline / Prompt Chain — OCR Document Processing (LangGraph) [BAREBONE]

Three-stage OCR document processing pipeline:
  1. Extract key fields (dates, names, amounts, IDs) from OCR text
  2. Classify document type (invoice/receipt/letter/form/report)
  3. Generate a structured data record

Self-contained script — no imports from shared project modules.
Uses LangGraph StateGraph with raw Ollama HTTP calls and Langfuse tracing.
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
from langgraph.graph import StateGraph, START, END
from typing import TypedDict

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

FRAMEWORK = "langgraph"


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


# ── Graph state & nodes ───────────────────────────────────────────────────

class PipelineState(TypedDict):
    ocr_text: str
    fields: str
    doc_type: str
    record: str


@observe(name="extract-fields")
def extract_node(state: PipelineState) -> dict:
    content = traced_llm_call([
        {"role": "system", "content": EXTRACT_PROMPT},
        {"role": "user", "content": state["ocr_text"]},
    ])
    langfuse.update_current_span(output=content)
    return {"fields": content}


@observe(name="classify-doctype")
def classify_node(state: PipelineState) -> dict:
    content = traced_llm_call([
        {"role": "system", "content": CLASSIFY_PROMPT},
        {"role": "user", "content": state["ocr_text"]},
    ])
    langfuse.update_current_span(output=content)
    return {"doc_type": content.strip().lower()}


@observe(name="generate-record")
def generate_node(state: PipelineState) -> dict:
    content = traced_llm_call([
        {"role": "system", "content": GENERATE_PROMPT},
        {"role": "user", "content": f"Document type: {state['doc_type']}\nExtracted fields:\n{state['fields']}\n\nOriginal OCR text:\n{state['ocr_text']}"},
    ])
    langfuse.update_current_span(output=content)
    return {"record": content}


# ── Build graph: extract -> classify -> generate ──────────────────────────

graph = StateGraph(PipelineState)
graph.add_node("extract", extract_node)
graph.add_node("classify", classify_node)
graph.add_node("generate", generate_node)
graph.add_edge(START, "extract")
graph.add_edge("extract", "classify")
graph.add_edge("classify", "generate")
graph.add_edge("generate", END)
pipeline = graph.compile()


# ── Pipeline ───────────────────────────────────────────────────────────────

@observe(name="pipeline-chain")
def run_pipeline(sample: dict) -> dict:
    ocr_text = sample["ocr_text"]
    langfuse.update_current_span(
        input=ocr_text,
        metadata={"pattern": "pipeline-chain", "framework": FRAMEWORK, "use_case": "ocr"},
    )

    result = pipeline.invoke(
        {"ocr_text": ocr_text, "fields": "", "doc_type": "", "record": ""}
    )

    doc_type = result["doc_type"]

    # Score: field-extraction-accuracy
    expected = sample["expected_fields"]
    output_lower = result["record"].lower()
    found = sum(1 for v in expected.values() if v.lower() in output_lower)
    accuracy = found / len(expected)
    score_trace(
        "field-extraction-accuracy",
        accuracy,
        comment=f"{found}/{len(expected)} fields found",
    )

    # Score: doc-type-correct (BOOLEAN)
    score_trace(
        "doc-type-correct",
        doc_type == sample["source_type"],
        data_type="BOOLEAN",
        comment=f"Classified as '{doc_type}', expected '{sample['source_type']}'",
    )

    langfuse.update_current_span(output=result["record"])
    return {
        "fields": result["fields"],
        "doc_type": doc_type,
        "record": result["record"],
    }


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

        for key, val in result.items():
            display = val[:300] + ("..." if len(val) > 300 else "")
            print(f"  [{key}] {display}")

    langfuse.flush()
    print("\n" + "=" * 70)
    print("  Done! Open http://localhost:3000 -> Tracing to see results.")
    print("=" * 70)
