# Framework upgrade

Versions checked on December 13, 2026. `uv.lock` records the Python environment. Each service image installs its own pinned direct requirements.

The checked-in PowerPoint decks reflect the earlier workshop release. Use the current lab scripts and Markdown guides for runnable examples.

| Component | Workshop version |
| --- | --- |
| Langfuse server / Python SDK | 4.97.0 / 5.3.0 |
| Pydantic AI / LangGraph / smolagents | 2.81.0 / 1.3.3 / 1.26.0 |
| Google ADK / LiteLLM / Deep Agents | 2.16.1 / 1.113.4 / 0.7.49 |
| OpenAI Python SDK | 3.68.0 |
| FastMCP lab client / MCP servers | 4.2.5 / 4.2.9 |
| FastAPI / Uvicorn / PyMongo | 0.168.0 / 0.56.0 / 4.20.3 |
| LangChain OpenAI / Pillow | 1.8.9 / 13.0.0 |
| Langflow / n8n / optional Ollama | 1.14.0 / 3.5.6 / 0.40.22 |
| Alloy / Alertmanager | 1.22.1 / 0.35.1 |
| Blackbox Exporter / Prometheus / Loki / Grafana | 0.30.0 / 3.17.0 / 3.7.11 / 13.4.0 |

The labs install `pydantic-ai-slim[mcp,openai]` for the two integrations they use. Pydantic AI 2.81.0 requires `fastmcp-slim[client]<4.2.6`, so the lockfile uses 4.2.5 for clients. The server images can use 4.2.9 independently. The Pydantic AI MCP labs use `MCPToolset` and `async with agent`. LangGraph reads tool schemas via the Python SDK's `input_schema` attribute. [Pydantic AI migration map](https://pydantic.dev/docs/ai/overview/migration/) · [MCP Python SDK migration guide](https://py.sdk.modelcontextprotocol.io/migration/)

Demo 04 records experiment results and word-overlap scores with `dataset.run_experiment()`. Demo 07 registers model pricing through `langfuse.api.models`. [Langfuse Python SDK v5 migration guide](https://langfuse.com/docs/observability/sdk/upgrade-path/python-v4-to-v5)

## Release checks

Run `uv tree --locked --outdated --depth 1` to compare direct dependencies. Run `uv run --locked --extra google-adk scripts/check_lab_imports.py` to load the 146 exercises with offline settings. The live [provider checks](model-provider.md#2-verify-the-route) cover generation and trace readback.

The [4.98.0 release](https://github.com/langfuse/langfuse/releases/tag/v4.98.0) was listed when these versions were checked. Both Docker image manifests returned `not found`. Keep web and worker on the same available tag. Check both manifests before changing `LANGFUSE_IMAGE_TAG`.

## Model adapters

The [provider guide](model-provider.md) shows how to use the same OpenAI-compatible endpoint across all five Python integrations. Pydantic AI uses `output_type` and `result.output`. smolagents uses `OpenAIModel`. Google ADK uses LiteLLM with explicit routing. LangChain uses chat completions for the Deep Agents harness.

## Fresh installs

Start from the [README Quick Start](../README.md#quick-start). Langfuse v4 creates its ClickHouse schema during startup. To rebuild the workshop servers after pulling the changes, use `docker compose up -d --build`. Compose uses the ClickHouse release from the upstream Langfuse example and keeps its PostgreSQL 17 and Redis 7 series. MongoDB follows the 8 series. These image choices keep the workshop on its existing data-service major versions. [Upstream Langfuse Compose at v4.97.0](https://github.com/langfuse/langfuse/blob/v4.97.0/docker-compose.yml)

## Existing Langfuse v3 volumes

1. On your current deployment, upgrade to the latest v3 release and wait for every background migration to finish. Back up PostgreSQL and ClickHouse before starting v4.
2. Verify ClickHouse compatibility and grants using the upstream migration guide. Compose defaults to ClickHouse `26.3.62.3`. If the existing volume already runs a newer compatible version, set `CLICKHOUSE_VERSION` to that version before bringing up Compose. Upgrade ClickHouse on v3 first if it is below the upstream minimum.
3. Follow the upstream guide for your chosen migration mode. Compose defaults to `events_only` with historic backfill enabled and accepts the documented write mode, OTel behavior, preview, and backfill variables from `.env`. Keep the older clients on a compatible SDK while the server is on v3. The v5 SDK in this checkout requires a v4 server and the supported v4 API routes.
4. After the upgrade, check web and worker logs, verify recent and historical data in the UI, and run Demo 01 and Demo 04 against the server. For rollback requirements, consult the upstream guide before choosing the initial v4 release. Compose uses a single `LANGFUSE_IMAGE_TAG` for web and worker, so both can be staged on the same release.

[Langfuse v3-to-v4 migration and rollback](https://langfuse.com/self-hosting/upgrade/upgrade-guides/upgrade-v3-to-v4) · [Server and SDK compatibility](https://langfuse.com/self-hosting/upgrade/versioning)

The legacy `fix_clickhouse_events_tables` scripts document a v3 preview workaround. Use upstream migrations and backfill for v4 volumes.

## Architecture coverage

The workshop already teaches human approval, memory, and multi-agent coordination in its architecture reference. The [durable approval exercise](labs-guide.md#durable-approval-with-langgraph) puts one missing behavior into practice. A workflow can persist its state, let the process exit while a human reviews a draft, then resume by thread ID in a later process. It uses LangGraph's interrupts and a SQLite checkpointer. [LangGraph persistence](https://docs.langchain.com/oss/python/langgraph/persistence) · [LangGraph interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts)

Agent harnesses package planning, context management, memory, and recovery around an agent loop. Lab 15 uses Deep Agents to demonstrate planning, a virtual filesystem, and subagent delegation. The durable approval exercise isolates checkpointing and restart behavior. [Pydantic AI Harness](https://pydantic.dev/docs/ai/harness/)

MCP's July 2026 revision adds a stateless protocol core and a formal extensions framework. Labs 05 and 09 focus on discovery and synchronous tool calls. Labs 12–14 use the repository's small A2A-inspired service to demonstrate routing, orchestration, and debate. Integrating standards-compliant remote agents would require a separate migration of that service and its clients to A2A 1.0. [MCP 2026-07-28 specification announcement](https://blog.modelcontextprotocol.io/posts/2026-07-28/) · [A2A specification](https://a2a-protocol.org/latest/specification/)
