"""One-time cleanup of duplicated model and UI defaults in the original exercises."""
from pathlib import Path
import re

root = Path(__file__).resolve().parents[1]
for path in [*root.glob("labs/lab*/*.py"), *root.glob("scripts/0[1-7]_*.py")]:
    source = path.read_text(encoding="utf-8")
    new = source
    if 'print("  ' in source and "http://localhost:3000" in source:
        new = re.sub(r'print\("([^"\n]*)http://localhost:3000', r'print(f"\1{workshop_ui()}', new)
        if "workshop_ui()" in new:
            location = "from labs._lab_common import " if "barebone" in path.name else "from llm_client import "
            new = new.replace(location, location + "workshop_ui, ", 1)
    if "ModelSettings(max_tokens=2048, temperature=0.7)" in new:
        new = new.replace("ModelSettings(max_tokens=2048, temperature=0.7)", "pydantic_model_settings()")
        new = new.replace("from labs._lab_common import ", "from labs._lab_common import pydantic_model_settings, ", 1)
        if "ModelSettings(" not in new:
            new = new.replace(", ModelSettings", "")
    new = new.replace("Self-contained — no imports\nfrom shared project modules.", "Uses the shared provider settings.")
    new = new.replace("Self-contained — no imports from shared project modules.", "Uses the shared provider settings.")
    new = new.replace("Self-contained.", "Uses the shared provider settings.")
    new = new.replace("Self-contained ", "Inline ").replace("(self-contained)", "(inline)")
    new = new.replace("via the Ollama native API " + chr(96) + "images" + chr(96) + " field", "via the configured vision adapter")
    new = new.replace("the Ollama native /api/chat endpoint", "the configured vision adapter")
    new = new.replace("Ollama native /api/chat endpoint", "configured vision adapter")
    new = new.replace("Ollama native API", "configured vision adapter")
    new = new.replace("Ollama REST API", "the shared client")
    new = new.replace("raw HTTP requests to Ollama", "the shared client")
    new = new.replace("raw Ollama HTTP", "shared model").replace("Ollama HTTP", "shared model")
    new = new.replace("calls Ollama", "calls the configured model").replace("Ollama LLM inference", "configured model inference")
    if new != source:
        with path.open("w", encoding="utf-8", newline="\n") as out:
            out.write(new)
