"""Load prompt text and JSON data files from the prompts/ directory."""

import json
from pathlib import Path

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"


def load_prompt(filename: str) -> str:
    """Read a prompt file and return its contents as a string."""
    return (PROMPTS_DIR / filename).read_text(encoding="utf-8").strip()


def load_json(filename: str):
    """Read a JSON file and return the parsed data."""
    return json.loads((PROMPTS_DIR / filename).read_text(encoding="utf-8"))
