# Optional Gemini connection

The [workshop provider](model-provider.md) defaults to the configured GPU endpoint. Switching to Gemini sends the exercise inputs and any attached images to Google and can incur charges. Use synthetic examples and a separate project key.

1. Choose an available model from [Google's model catalog](https://ai.google.dev/gemini-api/docs/models) with the capabilities the lesson uses. Create an [API key](https://ai.google.dev/gemini-api/docs/api-key).
2. Set these entries once in the ignored `.env`. Leave the local model entries intact and clear any `LLM_MODEL` override.

```dotenv
LLM_PROVIDER=gemini
GEMINI_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
GEMINI_MODEL=<model-id>
GEMINI_API_KEY=<private-key>
```

3. Run `uv run --locked scripts/hello_world.py`. Check the generation model in Tracing before running larger examples. The adapter uses [Google's OpenAI compatibility API](https://ai.google.dev/gemini-api/docs/openai). It omits the local thinking extension. The alias `gcp` selects the same adapter. Vertex credentials require a different integration.
4. To test tool or image support, run `uv run --locked scripts/check_provider.py tools vision`. To include Google ADK, add `--extra google-adk` immediately after `--locked` and add `adk` to the checks.
5. Switch back with `LLM_PROVIDER=openai`. Leave `LLM_MONITOR_PROVIDERS` unset. Remove unused cloud credentials and update any running A2A container with `docker compose up -d a2a-server`. Run setup again.

The older Gemini and Bedrock hello-world filenames invoke the selected provider. Their names alone never activate a cloud account.
