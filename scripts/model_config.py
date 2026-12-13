"""Provider selection shared by the host exercises and the A2A container."""

from dataclasses import dataclass, field
import os
from urllib.parse import urlsplit


MODEL_KEYS = {"openai": "OPENAI_MODEL", "gcp": "GEMINI_MODEL", "ollama": "OLLAMA_MODEL",
              "azure": "AZURE_MODEL", "aws": "BEDROCK_MODEL"}


def required(name):
    value = os.getenv(name, "").strip()
    if not value:
        raise ValueError(f"Set {name} in .env for this exercise")
    return value


def get_provider(name=None):
    value = (name or required("LLM_PROVIDER")).strip().lower()
    if value == "gemini":
        return "gcp"
    if value not in MODEL_KEYS:
        raise ValueError(f"Unknown LLM_PROVIDER {value!r}. Choose {', '.join(MODEL_KEYS)} or gemini.")
    return value


def get_model(provider=None):
    key = get_provider(provider)
    override = os.getenv("LLM_MODEL", "").strip() if key == get_provider() else ""
    return override or required(MODEL_KEYS[key])


@dataclass(frozen=True)
class Endpoint:
    provider: str
    url: str
    model: str
    key: str = field(repr=False)
    timeout: float
    retries: int
    extra_body: dict

    @property
    def client_options(self):
        return dict(base_url=self.url, api_key=self.key, timeout=self.timeout, max_retries=self.retries)

    @property
    def request_options(self):
        return {"extra_body": self.extra_body} if self.extra_body else {}


def endpoint(provider=None):
    """Never infer a provider from an installed key or silently fall back to a cloud API."""
    selected = get_provider(provider)
    extra = {}
    if selected == "openai":
        url, key = required("LLM_BASE_URL"), required("LLM_API_KEY")
        think = os.getenv("LLM_THINK", "").strip().lower()
        if think:
            if think not in {"true", "false"}:
                raise ValueError("LLM_THINK must be true, false or blank")
            extra["chat_template_kwargs"] = {"enable_thinking": think == "true"}
    elif selected == "gcp":
        url, key = required("GEMINI_BASE_URL"), required("GEMINI_API_KEY")
    elif selected == "ollama":
        url, key = required("OLLAMA_BASE_URL").rstrip("/") + "/v1", os.getenv("OLLAMA_API_KEY", "ollama")
    else:
        raise ValueError(f"This OpenAI-compatible integration cannot use {selected}.")
    parsed = urlsplit(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username or parsed.query or parsed.fragment:
        raise ValueError("Use a full model API base URL without credentials, query or fragment.")
    if selected == "gcp" and parsed.scheme != "https":
        raise ValueError("Use HTTPS for Gemini.")
    return Endpoint(selected, url.rstrip("/"), get_model(selected), key,
                    float(os.getenv("LLM_TIMEOUT", "300")), int(os.getenv("LLM_RETRIES", "1")), extra)


def vision_messages(messages):
    """Normalize the lab's base64 JPEG fixtures without mutating shared graph state."""
    result = []
    for item in messages:
        msg = item.copy()
        images = msg.pop("images", None)
        if images:
            content = msg.get("content", "")
            parts = list(content) if isinstance(content, list) else [{"type": "text", "text": content}]
            for image in images:
                url = image if image.startswith("data:") else f"data:image/jpeg;base64,{image}"
                parts.append({"type": "image_url", "image_url": {"url": url}})
            msg["content"] = parts
        result.append(msg)
    return result
