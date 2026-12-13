# Optional Azure OpenAI connection

The default workshop uses the [GPU server](model-provider.md). Switching to Azure sends example inputs to your Azure resource and can incur charges. Use a separate synthetic test project.

1. Create or select a deployment that supports chat completions. Copy its deployment name and resource endpoint from Microsoft Foundry. Confirm the available models and quota in your subscription.
2. For a deployment that supports [Microsoft's v1 API](https://learn.microsoft.com/en-us/azure/foundry/openai/api-version-lifecycle), use the shared chat adapter. Save your previous LAN settings privately before changing these entries in `.env`.

```dotenv
LLM_PROVIDER=openai
LLM_BASE_URL=https://<resource>.openai.azure.com/openai/v1/
LLM_API_KEY=<resource-key>
OPENAI_MODEL=<deployment-name>
LLM_THINK=
```

3. Clear any `LLM_MODEL` override. Run `uv run --locked scripts/hello_world.py` to test a single generation. Check the deployment name and token counts in Tracing. Discovery checks also need permission to list models. Some deployments restrict generation parameters such as temperature.
4. For a **versioned** deployment, the workshop retains a Python adapter. Set `LLM_PROVIDER=azure`, `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_API_VERSION` and `AZURE_MODEL` from the resource configuration. Use this route for compatible demos only. Keep the full API version in configuration.
5. Restore the original GPU URL, model ID, key, thinking setting and `LLM_PROVIDER=openai`. Recheck with `uv run --locked scripts/00_setup.py`.
