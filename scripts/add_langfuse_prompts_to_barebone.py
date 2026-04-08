#!/usr/bin/env python3
"""Add Langfuse prompt loading support to all barebone lab scripts.

When PROMPT_SOURCE=langfuse is set in .env, barebone scripts will fetch
prompts from Langfuse Prompt Management instead of using inline defaults.
Falls back to inline defaults if the prompt isn't found in Langfuse.

This script patches all *_barebone.py files by:
1. Adding a _load_prompt() helper function after the Langfuse init
2. Wrapping each inline prompt constant with _load_prompt(name, default)
"""

import re
from pathlib import Path

LABS_DIR = Path(__file__).resolve().parent.parent / "labs"

# Map of prompt variable names to their Langfuse prompt names (without .txt)
# This covers ALL barebone scripts across all labs.
PROMPT_MAP = {
    # Lab 01 Pipeline
    "EXTRACT_PROMPT": "lab01_extract_issues",
    "CLASSIFY_PROMPT": "lab01_classify_feedback",
    "SUMMARIZE_PROMPT": "lab01_summarize_actions",
    # Lab 01 OCR Pipeline
    "EXTRACT_FIELDS_PROMPT": "lab01_ocr_extract_fields",
    "CLASSIFY_DOCTYPE_PROMPT": "lab01_ocr_classify_doctype",
    "GENERATE_RECORD_PROMPT": "lab01_ocr_generate_record",
    # Lab 02 Router
    "ROUTER_PROMPT": "lab02_router_classify",
    "TECHNICAL_PROMPT": "lab02_handle_technical",
    "BILLING_PROMPT": "lab02_handle_billing",
    "GENERAL_PROMPT": "lab02_handle_general",
    # Lab 02 OCR Router
    "ROUTER_CLASSIFY_PROMPT": "lab02_ocr_router_classify",
    "INVOICE_PROMPT": "lab02_ocr_handle_invoice",
    "RECEIPT_PROMPT": "lab02_ocr_handle_receipt",
    "LETTER_PROMPT": "lab02_ocr_handle_letter",
    "FORM_PROMPT": "lab02_ocr_handle_form",
    "REPORT_PROMPT": "lab02_ocr_handle_report",
    # Lab 03 Parallelization
    "SENTIMENT_PROMPT": "lab03_analyze_sentiment",
    "FEATURE_PROMPT": "lab03_extract_features",
    "RECOMMEND_PROMPT": "lab03_recommend_improvements",
    "AGGREGATE_PROMPT": "lab03_aggregate_summary",
    # Lab 03 OCR Parallel
    "ENTITIES_PROMPT": "lab03_ocr_extract_entities",
    "KVPAIRS_PROMPT": "lab03_ocr_extract_kvpairs",
    "ANOMALIES_PROMPT": "lab03_ocr_detect_anomalies",
    "AGGREGATE_OCR_PROMPT": "lab03_ocr_aggregate",
    # Lab 04 Eval-Opt
    "GENERATOR_PROMPT": "lab04_generator",
    "EVALUATOR_PROMPT": "lab04_evaluator",
    "OPTIMIZER_PROMPT": "lab04_optimizer",
    # Lab 04 OCR Eval-Opt
    "EXTRACTOR_PROMPT": "lab04_ocr_extractor",
    # (EVALUATOR_PROMPT and OPTIMIZER_PROMPT reused with OCR variants)
    "OCR_EVALUATOR_PROMPT": "lab04_ocr_evaluator",
    "OCR_OPTIMIZER_PROMPT": "lab04_ocr_optimizer",
    # Lab 05 Tool Use
    "SYSTEM_PROMPT": "lab05_research_assistant_tools",
    "ASSISTANT_PROMPT": "lab05_research_assistant",
    # Lab 06 ReAct
    "FACTCHECK_PROMPT": "lab06_react_factcheck",
    "THINK_PROMPT": "lab06_react_think",
    "VERIFY_PROMPT": "lab06_verify_claim",
    # Lab 07 Planning
    "PLANNER_PROMPT": "lab07_planner",
    "EXECUTOR_PROMPT": "lab07_executor",
    "SUMMARY_PROMPT": "lab07_write_summary",
    "SYNTHESIZE_PROMPT": "lab07_summarizer",
}

HELPER_CODE = '''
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

'''


def patch_file(filepath: Path) -> tuple[bool, list[str]]:
    """Patch a barebone script to support Langfuse prompts.

    Returns (changed, changes_list).
    """
    text = filepath.read_text(encoding="utf-8")
    changes = []

    # Skip if already patched
    if "_load_prompt(" in text:
        return False, ["already patched"]

    # 1. Insert helper after langfuse = get_client()
    if "langfuse = get_client()" in text:
        text = text.replace(
            "langfuse = get_client()",
            "langfuse = get_client()" + HELPER_CODE,
            1,
        )
        changes.append("added _load_prompt helper")
    else:
        return False, ["no 'langfuse = get_client()' found"]

    # 2. Wrap each prompt constant with _load_prompt
    for var_name, lf_name in PROMPT_MAP.items():
        # Match: VAR_NAME = "..." or VAR_NAME = '...' (including multiline with \n)
        pattern = rf'^({var_name}\s*=\s*)("(?:[^"\\]|\\.)*"|\'(?:[^\'\\]|\\.)*\')(\s*$)'
        match = re.search(pattern, text, re.MULTILINE)
        if match:
            old_value = match.group(2)
            new_line = f'{match.group(1)}_load_prompt("{lf_name}", {old_value}){match.group(3)}'
            text = text[:match.start()] + new_line + text[match.end():]
            changes.append(f"wrapped {var_name}")

    if len(changes) > 1:  # more than just the helper
        filepath.write_text(text, encoding="utf-8")
        return True, changes
    else:
        # Revert helper if no prompts were found to wrap
        # (shouldn't happen, but safety check)
        return False, ["no matching prompt constants found"]


def main():
    barebone_files = sorted(LABS_DIR.rglob("*_barebone.py"))
    print(f"Found {len(barebone_files)} barebone scripts\n")

    patched = 0
    for f in barebone_files:
        changed, changes = patch_file(f)
        status = "PATCHED" if changed else "SKIP"
        print(f"  [{status:7s}] {f.relative_to(LABS_DIR)}")
        for c in changes:
            print(f"            {c}")
        if changed:
            patched += 1

    print(f"\nPatched {patched}/{len(barebone_files)} files")


if __name__ == "__main__":
    main()
