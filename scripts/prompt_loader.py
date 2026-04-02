"""
prompt_loader.py — Utility for loading prompt templates and JSON data files.

Supports two sources controlled by the ``PROMPT_SOURCE`` environment variable:

  - ``file`` (default): Load from the ``prompts/`` directory on disk.
  - ``langfuse``: Fetch from Langfuse Prompt Management (requires prompts to be
    uploaded first — see ``scripts/upload_prompts.py``).

Convention:
  - Prompt templates:  prompts/NN_description.txt  (e.g., 01_rag_system.txt)
  - JSON data files:   prompts/NN_description.json (e.g., 01_knowledge_base.json)
  - Langfuse names:    filename without extension   (e.g., lab01_extract_issues)

Usage:
    from prompt_loader import load_prompt, load_json

    system_msg = load_prompt("01_rag_system.txt")       # file or langfuse
    test_cases = load_json("05_test_cases.json")        # always from file
"""

import json
import os
from pathlib import Path

# Resolve the prompts/ directory relative to this file's location.
PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"

# Prompt source: "file" (default) or "langfuse"
PROMPT_SOURCE = os.getenv("PROMPT_SOURCE", "file").lower()

# Langfuse client — lazy-initialized only when needed
_langfuse = None


def _get_langfuse():
    """Lazy-initialize the Langfuse client for prompt fetching."""
    global _langfuse
    if _langfuse is None:
        from langfuse import get_client
        _langfuse = get_client()
    return _langfuse


def load_prompt(filename: str, *, label: str = "production") -> str:
    """Load a prompt template.

    When ``PROMPT_SOURCE=file`` (default):
        Reads from ``prompts/<filename>``. Returns the file contents stripped.

    When ``PROMPT_SOURCE=langfuse``:
        Fetches from Langfuse Prompt Management by name (filename without
        extension) and label (default: ``production``). Falls back to file
        if the prompt is not found in Langfuse.

    Parameters:
        filename: The prompt filename (e.g., ``lab01_extract_issues.txt``).
        label: Langfuse prompt label (default: ``production``). Ignored when
               source is ``file``.

    Returns:
        The prompt text as a string.
    """
    if PROMPT_SOURCE == "langfuse":
        name = Path(filename).stem  # lab01_extract_issues.txt → lab01_extract_issues
        try:
            lf = _get_langfuse()
            prompt = lf.get_prompt(name, label=label)
            return prompt.prompt
        except Exception:
            # Fall back to file if not found in Langfuse
            pass

    return (PROMPTS_DIR / filename).read_text(encoding="utf-8").strip()


def load_json(filename: str):
    """Read a JSON file from ``prompts/`` and return the parsed data.

    JSON files are always loaded from disk (not from Langfuse).
    """
    return json.loads((PROMPTS_DIR / filename).read_text(encoding="utf-8"))
