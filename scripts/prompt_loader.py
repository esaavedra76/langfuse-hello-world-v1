"""
prompt_loader.py — Utility for loading prompt templates, JSON data, and
synthetic test data files.

Supports two sources controlled by the ``PROMPT_SOURCE`` environment variable:

  - ``file`` (default): Load from the ``prompts/`` directory on disk.
  - ``langfuse``: Fetch from Langfuse Prompt Management (requires prompts to be
    uploaded first — see ``scripts/upload_prompts.py``).

Convention:
  - Prompt templates:  prompts/NN_description.txt  (e.g., 01_rag_system.txt)
  - JSON data files:   prompts/NN_description.json (e.g., 01_knowledge_base.json)
  - User inputs:       synthetic_data/user_inputs/labNN_name.json
  - Langfuse names:    filename without extension   (e.g., lab01_extract_issues)

Usage:
    from prompt_loader import load_prompt, load_json, load_user_inputs

    system_msg = load_prompt("01_rag_system.txt")       # file or langfuse
    test_cases = load_json("05_test_cases.json")        # always from file
    samples    = load_user_inputs("lab01_feedback_samples.json")  # synthetic data
"""

import json
import os
from pathlib import Path

# Resolve directories relative to this file's location (scripts/).
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROMPTS_DIR = _PROJECT_ROOT / "prompts"
SYNTHETIC_DATA_DIR = _PROJECT_ROOT / "synthetic_data"
USER_INPUTS_DIR = SYNTHETIC_DATA_DIR / "user_inputs"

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


def load_user_inputs(filename: str):
    """Read a JSON file from ``synthetic_data/user_inputs/`` and return the parsed data.

    Parameters:
        filename: The JSON filename (e.g., ``lab01_feedback_samples.json``).

    Returns:
        The parsed JSON data (list, dict, etc.).
    """
    return json.loads((USER_INPUTS_DIR / filename).read_text(encoding="utf-8"))


def get_synthetic_image_path(image_name: str) -> Path:
    """Return the absolute path to a synthetic image in ``synthetic_data/images/``.

    Parameters:
        image_name: The image filename (e.g., ``invoice_00_clean.jpg``).

    Returns:
        Path object pointing to the image file.
    """
    return SYNTHETIC_DATA_DIR / "images" / image_name
