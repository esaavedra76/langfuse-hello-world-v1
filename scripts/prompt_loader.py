"""
prompt_loader.py — Utility for loading prompt templates and JSON data files.

All demo scripts store prompts and test data as external files in the
``prompts/`` directory (project root). This module provides two helpers
that resolve the path automatically so scripts don't need to know the
directory layout.

Convention:
  - Prompt templates:  prompts/NN_description.txt  (e.g., 01_rag_system.txt)
  - JSON data files:   prompts/NN_description.json (e.g., 01_knowledge_base.json)

Usage:
    from prompt_loader import load_prompt, load_json

    system_msg = load_prompt("01_rag_system.txt")
    test_cases = load_json("05_test_cases.json")
"""

import json
from pathlib import Path

# Resolve the prompts/ directory relative to this file's location.
# This works regardless of the caller's working directory.
PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"


def load_prompt(filename: str) -> str:
    """Read a prompt text file from ``prompts/`` and return its contents.

    Leading/trailing whitespace is stripped. Files are read as UTF-8.
    Raises FileNotFoundError if the file does not exist.
    """
    return (PROMPTS_DIR / filename).read_text(encoding="utf-8").strip()


def load_json(filename: str):
    """Read a JSON file from ``prompts/`` and return the parsed data.

    Returns the parsed Python object (dict or list, depending on the file).
    Raises FileNotFoundError if the file does not exist.
    """
    return json.loads((PROMPTS_DIR / filename).read_text(encoding="utf-8"))
