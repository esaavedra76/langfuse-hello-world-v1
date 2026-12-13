# From a support ticket to a team of agents

Start in the repository root. The first example runs with Python 3.12+ alone. For the remaining steps install [uv](https://docs.astral.sh/uv/getting-started/installation/). Use synthetic data throughout. A trace can contain your entire prompt, tool arguments and answer.

## 1. Watch one decision at a time

A **workflow** fixes the order of operations. An **agent** selects its next action from the goal, the information it has kept (its **state**) and the results of previous actions (**observations**). A **tool** is a function it can call. In [this simulation](../labs/first_agent.py) ordinary Python rules stand in for model decisions. Nothing is charged or refunded.

1. Run the default case.

```console
python labs/first_agent.py
```

```text
route: Check duplicate charge A17 -> billing
lookup: A17 -> [2500, 2500]
request-review: [2500, 2500] -> Possible duplicate. A person must decide.
status: awaiting_review
```

2. Predict which step will change. Run each ticket and explain the first difference.

```console
python labs/first_agent.py "Check charge B42"
python labs/first_agent.py "Check charge X"
python labs/first_agent.py "Cannot log in"
```

B42 has one payment in cents and ends in `answered`. X has no matching order and ends in `missing_order`. The login ticket goes straight to `escalated`. The router chose which capabilities the ticket needed.

3. Give the agent limited autonomy. Force a failed read and then change only the step budget.

```console
python labs/first_agent.py --fail-once --budget 3
python labs/first_agent.py --fail-once --budget 4
```

Routing costs one step. The timeout costs another. The third step retrieves the charges. Only the second run has a fourth step available to request review. Look at `memory` in `solve`. It remembers the failure so it can retry once. Every new invocation starts empty. Repeating a read is cheap here. Repeating a payment could charge a customer twice.

## 2. See those decisions in Langfuse

A **trace** groups one execution. Each **span** records an operation inside it. A **generation** records a model call. A **score** measures a particular property, such as whether a route matched the expected department.

1. For local Docker, start the Linux engine and run the following commands. The first command validates configuration without starting services. The second starts web, worker, PostgreSQL, ClickHouse, Redis and MinIO. It creates a private `.env` only when missing. No model or GPU is involved.

```console
python scripts/install_langfuse.py --check
python scripts/install_langfuse.py
```

Keep `.env` with your backups. An existing file keeps its values, including any demo passwords. Restore matching credentials if volumes already exist. See [migration instructions](framework-upgrade.md#existing-langfuse-v3-volumes) before starting older volumes. Use `--existing-v4` only for confirmed, manually configured v4 data. The installer binds the six services to loopback. See the [upstream deployment guide](https://langfuse.com/self-hosting/deployment/docker-compose) and [readiness checks](https://langfuse.com/self-hosting/configuration/health-readiness-endpoints).

**Using a shared server instead?** Skip the installer. Confirm the operator's v4 URL with `GET /api/public/ready`. Create a dedicated workshop project. Copy `.env.example` to `.env` if absent, set `LANGFUSE_HOST` to the web URL and use that project's `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY`. Clear conflicting shell variables, especially `LANGFUSE_BASE_URL`. Never use an S3 storage endpoint as the web URL. Demos create prompts, datasets and scores. Use an isolated instance for pricing changes. The optional Docker services below assume a local Langfuse web container for their own telemetry.

2. Install the locked Python environment. Send one synthetic trace. The `--verify` option reads back the trace and checks every step, including both lookups. Use `--trace` to send without waiting for the readback.

```console
uv sync --locked
uv run --locked labs/first_agent.py --verify --fail-once
```

3. Open [local Langfuse](http://localhost:3000) or your shared URL. The local first-boot email and password are `LANGFUSE_INIT_USER_EMAIL` and `LANGFUSE_INIT_USER_PASSWORD` in `.env`. Open **Tracing**, select `first-agent` and expand the children. Find two `lookup` events and read both outputs. These events record the simulated decisions. Their durations measure recording overhead. The model labs below time actual work.
4. If the UI opens but the project is empty, check both API keys and the selected project. For local startup issues run `docker compose ps` and `docker compose logs --tail 60 langfuse-web langfuse-worker`. A 404 on the readiness URL means you have not reached a ready Langfuse API. Check the host, port and reverse proxy path.

## 3. Pause for a real decision

The first exercise only printed a request. Now [save a draft](../labs/durable_approval.py) in SQLite, exit Python, and continue in another process. A **checkpoint** saves execution state. A **session** groups related traces for inspection.

```console
uv run --locked labs/durable_approval.py start ticket-A17 "Review duplicate charge"
uv run --locked labs/durable_approval.py resume ticket-A17 reject
uv run --locked labs/durable_approval.py start ticket-B42 "Publish receipt summary"
uv run --locked labs/durable_approval.py resume ticket-B42 approve
```

1. Stop after the first command. Read `awaiting_review` and the two choices.
2. Resume A17. Expect `rejected`. Approve B42 and expect `published`. Publication is simulated.
3. Find the session for each thread ID. Only the approved path should contain `simulate-publication`. Repeat the last command with the same ID. It returns the saved result. Use fresh IDs for new drafts. Durable state survives the process. A session ID alone cannot resume execution.

## 4. Add a model and learn to read a trace

Use the default Ollama settings in `.env`. Start the Compose service on a machine with NVIDIA container support, or use an existing host Ollama at `http://localhost:11434` and skip the first line. Setup downloads the selected model. Allow room for its weights and the Docker images. A cloud provider can incur charges.

```console
docker compose up -d ollama
uv run --locked scripts/00_setup.py
uv run --locked scripts/01_tracing_basics.py
```

Find `qa-pipeline`. Read `retrieve-context`, then `generate-answer`. Which part supplied the facts? Which part wrote the sentence? Compare the generation's token count and duration with the parent. A plausible answer can still lack supporting evidence.

Run each command separately. Inspect the indicated result before continuing.

| Demo | Command | What to compare |
|---|---|---|
| 02 · Prompts | `uv run --locked scripts/02_prompt_management.py` | Open `summarizer` and compare its two versions. Identify which instruction changed. |
| 03 · Memory | `uv run --locked scripts/03_sessions_and_users.py` | Follow one user's turns within a session. Find the earlier message that makes a follow-up understandable. |
| 04 · Experiments | `uv run --locked scripts/04_datasets_and_experiments.py` | Open the same dataset item across two runs. Can an accurate paraphrase have a low `word-overlap` score? |
| 05 · Feedback | `uv run --locked scripts/05_scores_and_feedback.py` | Compare `user-feedback`, `quality-label` and `response-length`. Which is a measurement of length alone? |
| 06 · Judge | `uv run --locked scripts/06_llm_as_judge_evals.py` | Read the answer before the judge. Record your rating, then compare it with one `judge-evaluation`. |
| 07 · Cost | `uv run --locked scripts/07_cost_tracking.py` | Compare input and output tokens. The pricing example registers model prices. Treat the estimate separately from an actual bill. |

## 5. Work through the 15 architectures

Use the LangGraph versions for a consistent view of state until Lab 15. Each script runs multiple cases. Read the first relevant case in [the fixtures](../synthetic_data/user_inputs), predict the next action, run the command and open the matching trace by input or `lab-01` through `lab-15` tag. Model choices can vary. Record the first unexpected decision and the evidence available at that step.

### Fixed order, branching and feedback

| Lab and prediction | Run | Inspect and try |
|---|---|---|
| 01 · Chain. A mobile checkout loses the cart twice. Which fact must survive all three stages? | `uv run --locked labs/lab01_pipeline_chain/langgraph_pipeline.py` | Follow `extract-issues` → `classify-feedback` → `summarize-actions`. Locate the first step that loses the mobile detail, if any. |
| 02 · Router. Predict technical for HTTP 500 and billing for the double charge. | `uv run --locked labs/lab02_router/langgraph_router.py` | Compare `classify-route` with the selected `handle-…` child and `routing-accuracy`. A fluent reply can still go to the wrong team. |
| 03 · Parallel work. The laptop review praises the battery and criticizes the webcam. | `uv run --locked labs/lab03_parallelization/langgraph_parallel.py` | Find sentiment, features and recommendations before `aggregate-results`. Compare overlapping spans with elapsed time. A busy model server may serialize requests. |
| 04 · Evaluation and reflection. Write one criterion for a useful REST vs GraphQL answer. | `uv run --locked labs/lab04_evaluator_optimizer/langgraph_eval_opt.py` | Read `generate` and `evaluate`. If `optimize` runs, find a change tied to the critique. Check for a 0.95 score or the three-iteration limit. A separate evaluator and self-critique can share the same blind spots. |

### Tools, feedback and planning

Start the research tool server before Lab 05 with `docker compose up -d --build mcp-tools-server`. **MCP** lets a client discover tools and call them using their declared inputs. The model proposes a call. The program executes it and returns the observation.

| Lab and prediction | Run | Inspect and try |
|---|---|---|
| 05 · Tools. How many characters are in the description of Python? | `uv run --locked labs/lab05_tool_use/langgraph_tools.py` | Look for `knowledge_lookup` followed by `text_analyzer` under `execute-tool`. Compare the exact text passed between them. For the second case check that 15% of 2500 is 375. |
| 06 · ReAct. Check the claim about Python's creator and release year. | `uv run --locked labs/lab06_react_agent/langgraph_react.py` | Follow `think` → `act` → next decision. Identify the fact that changed the verdict. Compare `verification-accuracy` and `efficiency`. The loop has a five-iteration cap. |
| 07 · Planning. List three database technologies before running. | `uv run --locked labs/lab07_planning_agent/langgraph_planning.py` | Match `create-plan` items to `execute-step` and `summarize-results`. Check whether a completed plan actually covers PostgreSQL, MongoDB and Redis. |

### Finding evidence

**Retrieval-augmented generation (RAG)** supplies documents to a model before it answers. Retrieval quality and answer quality are separate questions. Start the sensor service for Lab 09 with `docker compose up -d --build mcp-server`. Its MongoDB dependency seeds synthetic measurements.

| Lab and prediction | Run | Inspect and try |
|---|---|---|
| 08 · Corrective RAG. Contrast “Who created Python?” with “What is the capital of Mars?” | `uv run --locked labs/lab08_rag/langgraph_rag.py` | Read `retrieve` and `evaluate-relevance`. Look for `refine-query` on weak evidence. Check whether the answer admits missing support. A citation alone cannot establish accuracy. |
| 09 · Live tools. Which greenhouse sensors exist, and what are their latest readings? | `uv run --locked labs/lab09_tool_calling_mcp/langgraph_mcp.py` | Match the sensor IDs returned by discovery to subsequent reading requests. Compare `tool-selection-accuracy` with the values quoted in the answer. |
| 10 · Reranking. The BM25 question needs `doc16` and `doc17`. | `uv run --locked labs/lab10_rag_rerank/langgraph_rag_rerank.py` | Compare `broad-retrieve`, `llm-rerank` and `rank-fusion`. If the first expected document is second, its reciprocal rank is 1/2. Check `mrr` and whether both documents survived. |
| 11 · GraphRAG. Which relationships connect retrieval and knowledge graphs? | `uv run --locked labs/lab11_graphrag/langgraph_graphrag.py` | Pick one extracted entity and follow `graph-traverse` to a source. Check that the final answer uses that connection. Consider what a missing edge would hide. |

### Delegation and coordination

For Labs 12–14 start `docker compose up -d --build a2a-server`. The service expects Compose Ollama at `http://ollama:11434` with `OLLAMA_MODEL` pulled. These examples use a teaching API inspired by agent-to-agent communication. An agent receives a goal and decides how to fulfill it. A tool receives a specific operation.

| Lab and prediction | Run | Inspect and try |
|---|---|---|
| 12 · Specialist handoff. Research FastAPI and asyncio, then draft an endpoint. | `uv run --locked labs/lab12_a2a_communication/langgraph_a2a.py` | Compare `discover-agents` and `route-tasks`. Which capability justified each handoff? Review the generated endpoint as text. Sketch a test for the response before trusting any generated code. |
| 13 · Orchestrator. Sketch work packages for an API, database, authentication and deployment. | `uv run --locked labs/lab13_a2a_orchestrator/langgraph_a2a_orchestrator.py` | Compare `decompose` with `dispatch-workers`. Mark one worker contribution in `synthesize`. What would be missing if that worker failed? |
| 14 · Debate. Make a case for and against default static typing in Python. | `uv run --locked labs/lab14_a2a_debate/langgraph_a2a_debate.py` | Compare `propose-arguments` with `judge-debate`. Check `perspective-count` and find a counterargument the judge addressed or missed. |
| 15 · Deep Agents. Which database fits a real-time leaderboard? | `uv run --locked labs/lab15_deep_agent/deepagents_research.py` | Follow the [Lab 15 walkthrough](labs-guide.md#lab-15-deep-agent). Check what was delegated to the critic, whether `final.md` exists in virtual state and whether the recommendation uses evidence. |

**Try a different team structure on paper.** Take Lab 13's API task. First draw one supervisor assigning all work. Next give the database specialist permission to ask the API specialist directly. Finally group two workers under a lead. Count the handoffs for a schema change in each design. The three arrangements illustrate centralized, peer and hierarchical coordination.

## 6. Evaluate and extend

1. Run `uv run --locked scripts/08_online_evals.py` after generating traces. Find a sampled answer, its original trace and its new judge score. Use only synthetic data in a dedicated project.
2. Run `uv run --locked scripts/09_guardrail_evals.py`. Read a flagged item or a clean result. These checks evaluate recorded data after the fact. Decide which checks would have to run before sending an answer.
3. With both MCP servers and A2A running, run `uv run --locked scripts/10_synthetic_probes.py`. Distinguish a failed connection from a poor answer. Then `uv run --locked scripts/11_provider_monitor.py` checks configured providers, potentially including paid cloud accounts. Compare response correctness with latency.
4. **Change frameworks.** Repeat Lab 01 with `uv run --locked labs/lab01_pipeline_chain/pydantic_ai_pipeline.py`, `uv run --locked labs/lab01_pipeline_chain/smolagents_pipeline.py` and `uv run --locked --extra google-adk labs/lab01_pipeline_chain/adk_pipeline.py`. Compare the same input and child spans. Read `labs/lab01_pipeline_chain/langgraph_pipeline_barebone.py` to see the setup inline.
5. **Change inputs.** With a vision model, run `uv run --locked synthetic_data/generate_images.py` and `uv run --locked labs/lab01_pipeline_chain/langgraph_pipeline_ocr.py`. Compare an extracted total to the source image. Follow the [OCR variants](labs-guide.md#ocr-variants) through routing, parallel checks and iterative correction.
6. **Build visually.** Use the [Langflow setup](langflow-guide.md#setup) or [n8n guide](guide-n8n.md) on your private workshop stack. Recreate Lab 01, run the same checkout complaint, and compare stage boundaries with Python. For monitoring, follow one request through the [observability stack](observability-stack-guide.md).

For your own project, start with the smallest workflow that can answer one test case. Add a decision only if you can name the input that should take the other path. Keep a successful example and a failure case in your dataset.

Stop the six local services with `docker compose stop langfuse-web langfuse-worker postgres redis clickhouse minio` when no other workshop services need them. To stop the entire workshop and retain named volumes, run `docker compose down`. Keep `.env` for the next start.
