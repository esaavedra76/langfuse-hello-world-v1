"""Load prompt text files from the prompts/ directory."""

from pathlib import Path

PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"


def load_prompt(filename: str) -> str:
    """Read a prompt file and return its contents as a string."""
    return (PROMPTS_DIR / filename).read_text(encoding="utf-8").strip()
