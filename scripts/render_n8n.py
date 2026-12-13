"""Render importable workflows without writing model keys or Langfuse secrets."""
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from model_config import endpoint

ROOT = Path(__file__).resolve().parents[1]


def model_url(config):
    if config.provider == "openai":
        return os.getenv("DOCKER_LLM_BASE_URL") or config.url
    if config.provider == "ollama":
        return os.getenv("DOCKER_OLLAMA_BASE_URL", "http://ollama:11434").rstrip("/") + "/v1"
    return config.url


def render(template, config):
    graph = json.loads(template.read_text(encoding="utf-8"))
    host = os.getenv("DOCKER_LANGFUSE_URL", "http://langfuse-web:3000").rstrip("/")
    for node in graph["nodes"]:
        params = node["parameters"]
        auth = None
        if node["type"].endswith(".lmChatOpenAi"):
            node["typeVersion"] = 1.3
            params["responsesApiEnabled"] = False
            params["model"]["value"] = config.model
            params["options"]["baseURL"] = model_url(config)
            params["options"]["temperature"] = float(os.getenv("LLM_TEMPERATURE", "0.7"))
            params["options"]["timeout"] = int(config.timeout * 1000)
            params["options"]["maxRetries"] = config.retries
            params["options"]["maxTokens"] = int(os.getenv("LLM_MAX_TOKENS", "2048"))
            auth = ("openAiApi", "N8N_OPENAI_CREDENTIAL_ID")
        elif params.get("url", "").startswith("__LANGFUSE_URL__"):
            params["url"] = params["url"].replace("__LANGFUSE_URL__", host)
            auth = ("httpBasicAuth", "N8N_LANGFUSE_CREDENTIAL_ID")
        if auth and os.getenv(auth[1]):
            node["credentials"] = {auth[0]: {"id": os.environ[auth[1]], "name": auth[0]}}
        if "jsCode" in params:
            params["jsCode"] = params["jsCode"].replace("'__WORKSHOP_MODEL__'", json.dumps(config.model))
    return graph


def main():
    load_dotenv(ROOT / ".env")
    config = endpoint()
    target = ROOT / ".cache" / "n8n"
    target.mkdir(parents=True, exist_ok=True)
    for path in sorted((ROOT / "n8n" / "workflows").glob("lab*.json")):
        graph = render(path, config)
        with (target / path.name).open("w", encoding="utf-8", newline="\n") as out:
            json.dump(graph, out, ensure_ascii=False, indent=2)
    print(f"Import from {target}. Select an OpenAI-compatible credential for {model_url(config)} ({config.model}).")
    print("Assign Langfuse Basic Auth to both export nodes.")


if __name__ == "__main__":
    main()
