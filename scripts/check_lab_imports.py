"""Load every lab with offline fixtures to catch framework API changes before inference."""
import os
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    # Fake endpoints and keys keep this check independent of the local GPU and project.
    os.environ.update(LLM_PROVIDER="openai", LLM_MODEL="offline", LLM_BASE_URL="http://127.0.0.1:1/v1",
                      LLM_API_KEY="offline", LANGFUSE_TRACING_ENABLED="false", PROMPT_SOURCE="file",
                      LANGFUSE_BASE_URL="http://127.0.0.1:1", LANGFUSE_PUBLIC_KEY="offline",
                      LANGFUSE_SECRET_KEY="offline", LITELLM_LOCAL_MODEL_COST_MAP="True",
                      PYDANTIC_AI_NO_BANNER="1", PYDANTIC_AI_NO_VERSION_CHECK="1")
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "scripts"))
    failures = []
    count = 0
    for path in sorted(ROOT.glob("labs/lab*/*.py")):
        if path.name.startswith("_") or path.name == "mcp_server.py":
            continue
        count += 1
        try:
            runpy.run_path(str(path), run_name=path.stem)
        except (Exception, SystemExit) as exc:
            failures.append(path.name)
            print(f"{path.name}: {type(exc).__name__} {str(exc)[:160]}")
    print(f"Loaded {count - len(failures)}/{count} lab scripts")
    if failures or not count:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
