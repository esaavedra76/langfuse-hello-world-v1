# Optional Amazon Bedrock connection

The [GPU endpoint](model-provider.md) is the default. The Bedrock adapter is for the text demos. It sends inputs to AWS and can incur charges.

1. In your AWS account, choose a region and an available model or inference profile that supports [Converse](https://docs.aws.amazon.com/bedrock/latest/userguide/conversation-inference.html). Confirm access in the Bedrock playground with a synthetic question. Copy the exact model or inference profile ID.
2. Use your normal AWS profile or role with permission to invoke that model. The adapter uses the boto3 credential chain. Keep access keys out of the repository.
3. Edit `.env`. Clear any global `LLM_MODEL` override.

```dotenv
LLM_PROVIDER=aws
AWS_REGION=<region>
BEDROCK_MODEL=<model-or-inference-profile-id>
```

4. Run `uv run --locked --extra aws scripts/hello_world.py`. Check the displayed provider and the generation in Langfuse. For a failed invocation, check the selected region, model access and profile permissions.
5. Run `uv run --locked --extra aws scripts/01_tracing_basics.py` and compare usage across the three examples.
6. Restore `LLM_PROVIDER=openai` and run `uv run --locked scripts/00_setup.py` before continuing the LAN exercises. Keep `LLM_MONITOR_PROVIDERS` unset to avoid additional cloud requests.
