# Implementation Notes

Non-obvious findings, workarounds, and compatibility constraints discovered during development. This is the document to read before debugging a "why doesn't this work?" issue.

---

## Pydantic AI Cannot Use Vertex AI with API Keys

Pydantic AI requires an OpenAI-compatible endpoint. Vertex AI's OpenAI-compatible layer (`/v1beta1/openai/`) requires OAuth2 tokens, not API keys. Account-bound GCP keys (the kind created in Cloud Console) are rejected with 401.

**Impact:** Pydantic AI labs only work with GCP when using an AI Studio key (`AIza...`). LangGraph and smolagents work with any key type via the `VertexGeminiClient` wrapper.

**Workaround:** Use an AI Studio key from [aistudio.google.com/apikey](https://aistudio.google.com/apikey), or use `gcloud auth print-access-token` for short-lived OAuth tokens.

---

## Ollama's OllamaProvider Does Not Support Multimodal

Pydantic AI's `OllamaProvider` uses an internal Ollama endpoint that does not accept `image_url` content parts. Multimodal calls fail with `404 page not found`.

**Impact:** All OCR/vision scripts that use Pydantic AI must use `OpenAIProvider(base_url=".../v1", api_key="ollama")` instead of `OllamaProvider()`. This is why `_lab_common.py` has both `get_pydantic_model()` (text-only, uses `OllamaProvider`) and `get_pydantic_model_multimodal()` (vision, uses `OpenAIProvider`).

---

## smolagents Removed `step_log` in Recent Versions

The `agent.step_log` attribute was replaced by `agent.memory.steps`. The step objects retain the same structure (`tool_calls`, `observations`, `model_output`), but any code referencing `step_log` raises `AttributeError`.

**Impact:** All smolagents scripts that inspect tool call history after `agent.run()` must use `agent.memory.steps` instead.

---

## Duplicate `LLM_MODEL` Lines in .env Cause Silent Failures

Python's `dotenv` loads all lines sequentially — the last `LLM_MODEL=` wins. Having both `LLM_MODEL=gemma4:e2b` (for Ollama) and `LLM_MODEL=gemini-2.5-flash` (for Gemini) uncommented means Ollama always receives the Gemini model name, returning `404 model not found`.

**Fix:** Per-provider env vars (`OLLAMA_MODEL`, `GEMINI_MODEL`, `AZURE_MODEL`, `BEDROCK_MODEL`). Resolution order: provider-specific var → `LLM_MODEL` global override → built-in default. Multiple providers can be configured simultaneously without collision.

---

## Vertex AI API Keys Are Restricted by Default

Account-bound API keys created in Google Cloud Console are restricted to the Vertex AI API only. They cannot access the Generative Language API (`generativelanguage.googleapis.com`) even if that API is enabled at the project level. The key restriction lives on the credential, not the project.

**Symptom:** `403 PERMISSION_DENIED: Requests to this API are blocked` despite the API being enabled.

**Fix:** The `VertexGeminiClient` wrapper routes to `aiplatform.googleapis.com` (Vertex AI) instead of `generativelanguage.googleapis.com` (AI Studio). This respects the key restriction.

---

## svglib Does Not Render SVG Markers (Arrows)

svglib ignores `<marker>` elements and `marker-end` attributes. Lines and paths render without arrowheads.

**Fix:** `generate_pptx_images.py` has an `expand_markers()` pre-processor that parses marker definitions, computes endpoint directions from `<line>` and `<path>` elements, and injects explicit `<polygon>` arrowhead shapes before rendering.

---

## svglib Renders White Backgrounds on Dark Slides

SVGs rendered via svglib/reportlab get an opaque white background. On dark PPTX slides this creates a visible white rectangle.

**Fix:** Chroma-key technique — render with magenta (`#FF00FF`) background, then replace magenta pixels with `alpha=0` using PIL. Content is preserved, background becomes transparent.

---

## Langfuse Only Shows Media Preview for OpenAI Image Format

Langfuse renders image previews when the logged input uses `{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}}`. The Ollama-native `"images": [base64]` format is logged as raw JSON without media rendering.

**Fix:** `_lab_common.py`'s `traced_llm_call` converts `"images"` to `image_url` format for Langfuse logging only. The actual API call retains the native format.

---

## Gemma 4 Thinking Mode Exhausts Token Budget

Gemma 4 and Qwen 3.5 have a thinking/reasoning mode enabled by default. With `max_tokens=200`, the model spends all tokens on internal reasoning and returns empty content.

**Fix:** `OllamaClient` uses the native `/api/chat` endpoint with `think: false` (controlled by `OLLAMA_THINK` env var). Default `max_tokens` is 2048 across all labs. For Langfuse server-side evaluators, set output token limit to 4096+ in the UI.

---

## Google ADK Has No `run_sync` — Runner Is Async-Only

ADK's `InMemoryRunner.run_async()` returns an async event generator (`AsyncIterator[Event]`). There is no synchronous counterpart, so calling ADK from sync lab scripts requires wrapping the coroutine in `asyncio.run()` (or `nest_asyncio` inside Jupyter).

**Impact:** Every ADK lab invokes the runner via a helper `run_adk_agent_sync(agent, text, *, app_name)` in `labs/_lab_common.py`. The helper creates a fresh session per call, iterates events until `ev.is_final_response()`, and concatenates final text parts. Barebone variants inline the same pattern locally.

**Fix:** Use the shared helper — do not try to `await` directly from a sync function.

---

## ADK Tools Use Plain Python Functions, Not Decorators

Unlike smolagents (`@tool`) or Pydantic AI (`@agent.tool_plain`), Google ADK accepts naked Python functions with Google-style docstrings as tools. An `Args:` section in the docstring is still required so ADK can extract parameter descriptions — but there is no decorator to remember.

**Impact:** Copying a tool from a smolagents script to an ADK script means removing `@tool`, not keeping it. Keeping the decorator does not crash ADK but produces a wrapper object that ADK cannot introspect for parameters.

---

## ADK Multimodal Needs `types.Content` with Mixed Parts

ADK sends multimodal input as a `google.genai.types.Content` object containing one or more `Part` objects. A text part is `types.Part(text=...)`; an image part is `types.Part(inline_data=types.Blob(data=<bytes>, mime_type="image/jpeg"))`. Passing an OpenAI-style `image_url` payload silently produces text-only calls.

**Fix:** `_lab_common.py` exposes `adk_image_content(prompt_text, img_bytes, mime_type="image/jpeg")` which builds the correct `Content` object. OCR labs use this helper to pair the prompt with the raw image bytes.

---

## ADK + LiteLlm Model String Format Is Provider-Prefixed

`LiteLlm(model="ollama_chat/gemma4:e2b", api_base="http://localhost:11434")` — the provider prefix (`ollama_chat/`, `gemini/`, `azure/`, `bedrock/`) is mandatory. Omitting the prefix causes LiteLLM to default to OpenAI routing and fail with auth errors.

**Fix:** `get_adk_model()` in `_lab_common.py` builds the correct `LiteLlm` instance for the active `LLM_PROVIDER`. Barebone scripts hardcode `ollama_chat/{MODEL}` since they are Ollama-only by convention.
