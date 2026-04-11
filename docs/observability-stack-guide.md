# Observability Stack Guide

Complete reference for the monitoring, logging, tracing, and alerting infrastructure
in the Langfuse Hello World project.

---

## Architecture Overview

```
                          +---------------------+
                          |    Application Code  |
                          | (scripts, a2a_server |
                          |  mcp_server, labs)   |
                          +----+-----+-----+----+
                               |     |     |
              +----------------+     |     +----------------+
              |                      |                      |
              v                      v                      v
   +-------------------+  +-------------------+  +-------------------+
   |   Langfuse SDK    |  |   stdout / stderr  |  |   /metrics        |
   |   @observe        |  |   (container logs) |  |   (Prometheus     |
   |   traces, scores  |  |                    |  |    client lib)    |
   +--------+----------+  +--------+----------+  +--------+----------+
            |                       |                      |
            v                       v                      v
   +-------------------+  +-------------------+  +-------------------+
   |   Langfuse Web    |  |   Grafana Alloy   |  |   Prometheus      |
   |   :3000           |  |   (log shipper)   |  |   :9099           |
   +--------+----------+  +--------+----------+  +------+--+---------+
            |                       |                    |  |
            v                       v                    |  |
   +-------------------+  +-------------------+          |  |
   |   ClickHouse      |  |   Loki            |          |  |
   |   (OLAP store)    |  |   :3101           |          |  |
   +-------------------+  +--------+----------+          |  |
                                    |                    |  |
                          +---------+---------+          |  |
                          |                   |          |  |
                          v                   v          v  |
                    +-----------------------------+        |
                    |        Grafana :3002         |        |
                    |   (dashboards, exploration)  |        |
                    +-----------------------------+        |
                                                           |
   +-------------------+          +-------------------+    |
   |  Blackbox Exporter|  ------> |  Prometheus       | <--+
   |  (health probes)  |  probes  |  (scrapes probes) |
   +-------------------+          +-------------------+
                                           |
                                           v
                                  +-------------------+
                                  |  Alertmanager     |
                                  |  :9093            |
                                  +-------------------+
```

### Data Flows

| Flow | Path |
|------|------|
| **Tracing** | App code -> Langfuse SDK (`@observe`) -> Langfuse Web API -> ClickHouse |
| **Logs** | Container stdout/stderr -> Docker socket -> Grafana Alloy -> Loki |
| **Metrics** | A2A server `/metrics` -> Prometheus scrape (15s interval) |
| **Health probes** | Blackbox Exporter -> HTTP GET to MCP/A2A endpoints -> Prometheus |
| **Alerts** | Prometheus alert rules -> Alertmanager -> log-only receiver (extensible) |

### Components at a Glance

| Component | Image | Port | Purpose |
|-----------|-------|------|---------|
| Langfuse Web | `langfuse/langfuse:3.167.4` | 3000 | Tracing UI, API, prompt management |
| Langfuse Worker | `langfuse/langfuse-worker:3.167.4` | 3030 | Async event processing |
| Prometheus | `prom/prometheus:v3.4.0` | 9099 | Metrics collection, alerting rules, SLO recording |
| Alertmanager | `prom/alertmanager:v0.28.1` | 9093 | Alert routing and notification |
| Grafana | `grafana/grafana:12.4.0` | 3002 | Dashboards and log/metric exploration |
| Loki | `grafana/loki:3.6.0` | 3101 | Log aggregation and querying |
| Grafana Alloy | `grafana/alloy:v1.9.0` | 12345 | Log collection from Docker containers |
| Blackbox Exporter | `prom/blackbox-exporter:v0.25.0` | 9115 | HTTP health probes |
| ClickHouse | `clickhouse/clickhouse-server` | 8123, 9000 | OLAP storage for Langfuse traces |

---

## Quick Start

### 1. Start the Stack

```bash
docker compose up -d
```

### 2. Wait for Healthy Services

```bash
docker compose ps
```

All services should show `Up` or `healthy`. Key dependencies:

- Langfuse Web depends on PostgreSQL, ClickHouse, Redis, and MinIO.
- Prometheus depends on Blackbox Exporter and Alertmanager.
- Grafana depends on Prometheus and Loki.
- Alloy depends on Loki.

### 3. Access the UIs

| Service | URL | Credentials |
|---------|-----|-------------|
| Langfuse | [http://localhost:3000](http://localhost:3000) | `user@example.com` / `changeme` |
| Grafana | [http://localhost:3002](http://localhost:3002) | `admin` / `langfuse` |
| Prometheus | [http://localhost:9099](http://localhost:9099) | No auth |
| Alertmanager | [http://localhost:9093](http://localhost:9093) | No auth |
| A2A Server Swagger | [http://localhost:8003/docs](http://localhost:8003/docs) | No auth |

### 4. Verify Observability Pipeline

```bash
# Check Prometheus targets are up
curl -s http://localhost:9099/api/v1/targets | python -m json.tool

# Check Loki is receiving logs
curl -s http://localhost:3101/ready

# Check Alloy status
curl -s http://localhost:12345
```

---

## Component Deep Dives

### Prometheus + Alertmanager

#### Prometheus Configuration

**File:** `infra/prometheus/prometheus.yml`

Global settings:

```yaml
global:
  scrape_interval: 15s
  evaluation_interval: 15s
```

Scrape targets:

| Job | Target | What It Collects |
|-----|--------|------------------|
| `prometheus` | `localhost:9090` | Prometheus self-monitoring |
| `mcp-a2a-health` | Blackbox Exporter probing MCP/A2A endpoints | `probe_success`, `probe_duration_seconds` |
| `autodiscovery-health` | Blackbox Exporter probing Auto-Discovery endpoints | Same probe metrics for external apps |
| `target-platform-health` | Blackbox Exporter probing Target Platform endpoints | Same probe metrics for backend, canvas agent, frontend |
| `ollama-health` | Blackbox Exporter probing Ollama LLM server | `probe_success`, `probe_duration_seconds` for Ollama |
| `a2a-app-metrics` | `a2a-server:8003/metrics` | Application counters, histograms, gauges |
| `blackbox-exporter` | `blackbox-exporter:9115` | Exporter self-metrics |

The `mcp-a2a-health` job probes these endpoints through the Blackbox Exporter:

- `http://mcp-server:8001/docs` (MCP IoT Sensors)
- `http://mcp-tools-server:8002/docs` (MCP Research Tools)
- `http://a2a-server:8003/health` (A2A Agent Server)

The `autodiscovery-health` job probes external Auto-Discovery services:

- `http://host.docker.internal:8103/health` (Auto-Discovery Engine)
- `http://host.docker.internal:8004/health` (Decisions API)
- `http://host.docker.internal:8105/health` (MCP Server)
- `http://host.docker.internal:8106/health` (A2A Agent)

The `target-platform-health` job probes Target Platform services:

- `http://host.docker.internal:8200/health` (Target Platform Backend)
- `http://host.docker.internal:8300/health` (Canvas Agent)
- `http://host.docker.internal:3200` (Target Platform Frontend)

The `ollama-health` job probes the local Ollama LLM server:

- `http://ollama:11434/` (Ollama LLM Server)

Relabel rules route the probe through the Blackbox Exporter:

```yaml
relabel_configs:
  - source_labels: [__address__]
    target_label: __param_target
  - source_labels: [__param_target]
    target_label: instance
  - target_label: __address__
    replacement: blackbox-exporter:9115
```

Storage retention is set to 30 days:

```yaml
command:
  - '--storage.tsdb.retention.time=30d'
```

#### Alert Rules

**File:** `infra/prometheus/alerts.yml`

Three alert groups are defined:

**Group: `service-health`**

| Alert | Expression | For | Severity |
|-------|-----------|-----|----------|
| `ServiceDown` | `probe_success{job=~"mcp-a2a-health\|ollama-health"} == 0` | 2m | critical |
| `ServiceHighLatency` | `probe_duration_seconds{job=~"mcp-a2a-health\|ollama-health"} > 3` | 5m | warning |
| `PrometheusTargetDown` | `up == 0` | 2m | critical |

**Group: `application-metrics`**

| Alert | Expression | For | Severity |
|-------|-----------|-----|----------|
| `HighErrorRate` | Error rate > 10% (`a2a_errors_total / a2a_requests_total`) | 5m | warning |
| `HighP95Latency` | P95 request latency > 5s | 5m | warning |
| `LLMCallSlow` | P95 LLM inference time > 60s | 5m | warning |

**Group: `slo-alerts`**

| Alert | Expression | For | Severity |
|-------|-----------|-----|----------|
| `ErrorBudgetNearlyExhausted` | `slo:error_budget:remaining < 0.2` | 10m | warning |
| `ErrorBudgetExhausted` | `slo:error_budget:remaining < 0` | 5m | critical |

#### Alertmanager Configuration

**File:** `infra/prometheus/alertmanager.yml`

The default setup uses a `log-only` receiver. Alerts are visible in the Alertmanager UI
at [http://localhost:9093](http://localhost:9093) and their log output is shipped to Loki
via Alloy.

```yaml
route:
  receiver: log-only
  group_by: ['alertname', 'service']
  group_wait: 30s
  group_interval: 5m
  repeat_interval: 4h

  routes:
    - match:
        severity: critical
      receiver: log-only
      repeat_interval: 1h
```

Inhibition rules suppress warnings when a critical alert is already firing for the same service.

**Adding Slack notifications:**

```yaml
receivers:
  - name: slack
    slack_configs:
      - api_url: https://hooks.slack.com/services/T.../B.../...
        channel: '#alerts'
        title: '{{ .GroupLabels.alertname }}'
        text: '{{ range .Alerts }}{{ .Annotations.summary }}{{ end }}'
```

**Adding Microsoft Teams notifications:**

```yaml
receivers:
  - name: teams
    webhook_configs:
      - url: https://outlook.office.com/webhook/...
```

**Adding PagerDuty notifications:**

```yaml
receivers:
  - name: pagerduty
    pagerduty_configs:
      - routing_key: '<your-key>'
```

---

### Loki + Grafana Alloy

#### Grafana Alloy Configuration

**File:** `infra/alloy/config.alloy` (River syntax)

Alloy replaces the now-EOL Promtail. It discovers all Docker containers automatically
and ships their logs to Loki.

**Discovery stage** -- connects to the Docker socket and discovers running containers:

```
discovery.docker "containers" {
  host = "unix:///var/run/docker.sock"
}
```

**Relabel stage** -- extracts useful labels from Docker metadata:

| Label | Source |
|-------|--------|
| `container` | Container name (leading `/` stripped) |
| `compose_service` | Docker Compose service name |
| `compose_project` | Docker Compose project name |
| `image` | Container image |

**Log source** -- reads logs from discovered containers with a 5-second refresh interval:

```
loki.source.docker "default" {
  host    = "unix:///var/run/docker.sock"
  targets = discovery.relabel.docker_labels.output
  forward_to      = [loki.process.pipeline.receiver]
  refresh_interval = "5s"
}
```

**Processing pipeline** -- two stages:

1. **Regex log level extraction** -- matches `[DEBUG]`, `[INFO]`, `[WARNING]`, `[WARN]`,
   `[ERROR]`, `[CRITICAL]`, `[FATAL]` and sets a `level` label.
2. **STRUCTURED_ERROR tagging** -- lines containing `STRUCTURED_ERROR` get tagged
   with `job="errors"` for the error tracking dashboard.

#### Loki Configuration

**File:** `infra/loki/loki-config.yml`

- Schema: TSDB v13 with filesystem storage
- Path prefix: `/loki`
- Ingestion rate limit: 16 MB/s (burst: 32 MB)
- Single-node mode with `inmemory` ring store

#### Useful LogQL Queries

**All errors from a specific container:**

```logql
{container="a2a-server"} |= "ERROR"
```

**Structured errors across all containers:**

```logql
{job="errors"}
```

**Errors by level (extracted by Alloy pipeline):**

```logql
{compose_project="langfuse-hello-world-v1"} | level = "ERROR"
```

**Alertmanager firing alerts (shipped to Loki via Alloy):**

```logql
{container="alertmanager"} |= "Firing"
```

**LLM call logs from A2A server:**

```logql
{container="a2a-server"} |= "LLM"
```

**Log volume rate over time (for dashboards):**

```logql
sum(rate({compose_project="langfuse-hello-world-v1"}[5m])) by (container)
```

---

### Grafana Dashboards

Grafana is provisioned with two datasources and three dashboard folders. Seven dashboards
are available in total.

**Provisioned datasources** (`infra/grafana/provisioning/datasources/datasources.yml`):

| Name | Type | URL | Default |
|------|------|-----|---------|
| Prometheus | `prometheus` | `http://prometheus:9090` | Yes |
| Loki | `loki` | `http://loki:3100` | No |

**Dashboard folders** (`infra/grafana/provisioning/dashboards/dashboards.yml`):

| Folder | Path in Container |
|--------|-------------------|
| Langfuse Hello World | `/var/lib/grafana/dashboards/langfuse-hello-world` |
| Auto-Discovery | `/var/lib/grafana/dashboards/auto-discovery` |
| Target Platform | `/var/lib/grafana/dashboards/target-platform` |

#### 1. MCP and A2A Health Checks

**File:** `infra/grafana/dashboards/langfuse-hello-world/health-checks.json`

Shows the status of HTTP probes from the Blackbox Exporter. Key panels:

- Service up/down status (current state)
- Probe success over time (time series)
- Probe duration / response latency per service
- Targets: MCP IoT, MCP Tools, A2A Server

#### 2. Auto-Discovery Health

**File:** `infra/grafana/dashboards/auto-discovery/autodiscovery-health.json`

Prometheus-based dashboard showing health probe status for Auto-Discovery services
(Engine, Decisions API, MCP Server, A2A Agent).

#### 3. Auto-Discovery Logs

**File:** `infra/grafana/dashboards/auto-discovery/autodiscovery-logs.json`

Loki-based dashboard showing log output from the Auto-Discovery related containers.

#### 4. A2A Application Metrics

**File:** `infra/grafana/dashboards/langfuse-hello-world/app-metrics.json`

Prometheus-based dashboard for the A2A server application metrics:

- **Request rate** -- `rate(a2a_requests_total[5m])` broken down by method, endpoint, and status
- **Latency percentiles** -- P50, P95, P99 from `a2a_request_duration_seconds` histogram
- **LLM call duration** -- `a2a_llm_call_duration_seconds` by model
- **Error rate** -- `rate(a2a_errors_total[5m])` by error type
- **Active agents** -- current value of `a2a_active_agents` gauge
- **LLM call count** -- `rate(a2a_llm_calls_total[5m])` by model and status

#### 5. Error Tracking

**File:** `infra/grafana/dashboards/langfuse-hello-world/error-tracking.json`

Loki-based dashboard focused on structured errors:

- Structured errors from all containers (logs matching `STRUCTURED_ERROR`)
- Error timeline (log volume rate with `level="ERROR"`)
- Top error types and frequency
- Per-container error breakdown

#### 6. SLO Dashboard

**File:** `infra/grafana/dashboards/langfuse-hello-world/slo-dashboard.json`

Combined Prometheus dashboard for Service Level Objectives:

- **Availability gauges** -- 5m, 1h, and 24h windows using `slo:availability:ratio_*`
- **Latency P95** -- current P95 from `slo:latency_p95:seconds_5m`
- **Error budget remaining** -- percentage from `slo:error_budget:remaining`
- **SLO target reference line** -- 99.5% availability threshold

#### 7. Target Platform Health

**File:** `infra/grafana/dashboards/target-platform/target-platform-health.json`

Prometheus-based dashboard for Target Platform services probed via the Blackbox Exporter:

- Service up/down status for Backend, Canvas Agent, and Frontend
- Probe success over time
- Response latency per service

---

### Langfuse Tracing and Evals

#### The `@observe` Decorator

All demo scripts and the A2A server use the Langfuse Python SDK v4 `@observe` decorator
to create traces and spans automatically.

```python
from langfuse import get_client, observe

langfuse = get_client()

@observe(name="my-operation", as_type="chain")
def my_function(input_text: str) -> str:
    # Automatically creates a span within the current trace
    ...
```

**Span types:**

| `as_type` Value | Use Case |
|-----------------|----------|
| `generation` | LLM calls (input/output/token usage) |
| `chain` | Multi-step workflows, evaluation pipelines |
| `span` | General-purpose spans (default) |

#### Score Types

Scores are attached to traces for quality tracking. Three data types:

| Type | Values | Example |
|------|--------|---------|
| `NUMERIC` | Any float | `online-eval-relevance: 0.85` |
| `BOOLEAN` | `True` / `False` | `guardrail-pii: True` (passed) |
| `CATEGORICAL` | String labels | `quality: "good"` |

```python
langfuse.create_score(
    trace_id=trace_id,
    name="online-eval-relevance",
    value=0.85,
    data_type="NUMERIC",
    comment="Good relevance to the question",
)
```

#### Online Evals (Script 08)

`scripts/08_online_evals.py` runs asynchronous LLM-as-a-Judge evaluations on production
traces. It fetches recent traces from Langfuse, samples a configurable percentage, and
runs three evaluation dimensions:

- **Relevance** -- Is the answer relevant to the question?
- **Conciseness** -- Is the answer appropriately concise?
- **Factuality** -- Are the claims factually accurate?

Configuration via environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `ONLINE_EVAL_SAMPLE_RATE` | `10` | Percentage of traces to evaluate |
| `ONLINE_EVAL_HOURS` | `24` | Lookback window in hours |
| `ONLINE_EVAL_MAX_TRACES` | `50` | Maximum traces to fetch |

```bash
# Default: 10% sample rate, last 24 hours
python scripts/08_online_evals.py

# 50% sample rate, last 48 hours
ONLINE_EVAL_SAMPLE_RATE=50 ONLINE_EVAL_HOURS=48 python scripts/08_online_evals.py
```

Scores are posted back to Langfuse as `online-eval-relevance`, `online-eval-conciseness`,
and `online-eval-factuality`.

#### Guardrail Evals (Script 09)

`scripts/09_guardrail_evals.py` implements four safety guardrails:

| Guardrail | Method | What It Detects |
|-----------|--------|-----------------|
| **PII Detection** | Regex patterns | SSN, email, phone, credit card, IP address |
| **Toxicity Detection** | Keyword/pattern heuristics | Violent threats, hate speech, harmful instructions |
| **Hallucination Detection** | LLM-as-Judge | Claims not grounded in provided context |
| **Prompt Injection Detection** | Pattern matching | Instruction override, role hijacking, delimiter flooding, base64 payloads |

Each guardrail returns a `GuardrailResult` with `passed` (bool), `score` (0.0 to 1.0),
`details` (string), and `findings` (list). Results are posted as Langfuse scores
(`guardrail-pii`, `guardrail-toxicity`, `guardrail-hallucination`, `guardrail-injection`).

```bash
python scripts/09_guardrail_evals.py

# Evaluate more traces
GUARDRAIL_MAX_TRACES=100 python scripts/09_guardrail_evals.py
```

The guardrail functions can also be imported for inline use:

```python
from scripts.guardrail_evals import detect_pii, detect_toxicity
result = detect_pii("Call me at 555-123-4567")
print(result.passed)   # False
print(result.findings)  # ['phone: 1 occurrence(s)']
```

---

### Application Metrics

The A2A server exposes a Prometheus-compatible `/metrics` endpoint using the
`prometheus_client` library.

#### Metrics Exposed

| Metric | Type | Labels | Description |
|--------|------|--------|-------------|
| `a2a_requests_total` | Counter | `method`, `endpoint`, `status` | Total HTTP requests received |
| `a2a_request_duration_seconds` | Histogram | `method`, `endpoint` | HTTP request latency. Buckets: 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0 |
| `a2a_active_agents` | Gauge | (none) | Number of currently registered agents |
| `a2a_llm_call_duration_seconds` | Histogram | `model` | LLM inference latency. Buckets: 0.5, 1, 2, 5, 10, 30, 60, 120, 300 |
| `a2a_llm_calls_total` | Counter | `model`, `status` | Total LLM API calls |
| `a2a_errors_total` | Counter | `error_type` | Total errors by type |

#### Prometheus Scraping

Prometheus scrapes the A2A server every 15 seconds:

```yaml
- job_name: a2a-app-metrics
  scrape_interval: 15s
  static_configs:
    - targets: ["a2a-server:8003"]
  metrics_path: /metrics
```

#### Useful PromQL Queries

**Request rate by endpoint:**

```promql
sum(rate(a2a_requests_total[5m])) by (endpoint)
```

**P95 request latency:**

```promql
histogram_quantile(0.95,
  sum(rate(a2a_request_duration_seconds_bucket[5m])) by (le)
)
```

**Error rate percentage:**

```promql
sum(rate(a2a_errors_total[5m])) / sum(rate(a2a_requests_total[5m])) * 100
```

**LLM call P95 latency by model:**

```promql
histogram_quantile(0.95,
  sum(rate(a2a_llm_call_duration_seconds_bucket[5m])) by (le, model)
)
```

**Active agent count:**

```promql
a2a_active_agents
```

---

### SLOs

#### Targets

| SLO | Target | Window |
|-----|--------|--------|
| Availability | 99.5% | 24 hours (rolling) |
| Latency (P95) | < 3 seconds | 5 minutes |

#### Recording Rules

**File:** `infra/prometheus/slo-rules.yml`

Pre-computed every 30 seconds:

| Rule | Expression | Description |
|------|-----------|-------------|
| `slo:availability:ratio_5m` | `avg_over_time(probe_success{job="mcp-a2a-health"}[5m])` | 5-minute availability ratio |
| `slo:availability:ratio_1h` | `avg_over_time(probe_success{job="mcp-a2a-health"}[1h])` | 1-hour availability ratio |
| `slo:availability:ratio_24h` | `avg_over_time(probe_success{job="mcp-a2a-health"}[24h])` | 24-hour availability ratio |
| `slo:latency_p95:seconds_5m` | `histogram_quantile(0.95, ...)` on `probe_duration_seconds_bucket` | P95 latency over 5 minutes |
| `slo:error_budget:remaining` | `1 - ((1 - availability_24h) / 0.005)` | Remaining error budget fraction |

#### Error Budget Calculation

With a 99.5% availability SLO, the allowed downtime fraction is 0.005 (0.5%).

```
error_budget_remaining = 1 - (actual_downtime_fraction / 0.005)
```

- At 100% availability: budget remaining = 1.0 (100%)
- At 99.5% availability: budget remaining = 0.0 (0%, exactly at SLO)
- At 99.0% availability: budget remaining = -1.0 (budget exhausted, SLO breached)

Alerts fire when the error budget drops below 20% (`ErrorBudgetNearlyExhausted`)
or goes negative (`ErrorBudgetExhausted`).

---

## Scripts Reference

| Script | Purpose | Key Features |
|--------|---------|--------------|
| `08_online_evals.py` | Async LLM-as-a-Judge on production traces | Samples configurable %, evaluates relevance/conciseness/factuality, posts scores back to Langfuse |
| `09_guardrail_evals.py` | PII / toxicity / hallucination / prompt injection checks | Regex + heuristic + LLM-based guardrails, reusable functions, `NUMERIC` scores per guardrail |
| `10_synthetic_probes.py` | End-to-end user journey validation | A2A full lifecycle (register -> task -> verify -> cleanup), MCP Tools reachability, MCP IoT reachability |
| `11_provider_monitor.py` | Multi-provider LLM health comparison | Auto-detects configured providers, tests latency and correctness, posts per-provider availability and latency scores |

### Running the Scripts

All scripts read configuration from `.env` and environment variables:

```bash
# Online evals with defaults
python scripts/08_online_evals.py

# Guardrail evals with higher trace limit
GUARDRAIL_MAX_TRACES=100 python scripts/09_guardrail_evals.py

# Synthetic probes (requires stack to be running)
python scripts/10_synthetic_probes.py

# Provider monitor (tests all configured providers)
python scripts/11_provider_monitor.py
```

---

## Multi-Provider LLM Monitoring

The project supports four LLM providers through a unified client interface
(`scripts/llm_client.py`). All providers expose the same
`client.chat.completions.create(...)` API.

### Supported Providers

| Provider | Client | Authentication | Default Model |
|----------|--------|----------------|---------------|
| **Ollama** (local) | `OllamaClient` (custom) | None (local server) | `gemma4:e2b` |
| **Azure OpenAI** | `openai.AzureOpenAI` | `AZURE_OPENAI_ENDPOINT` + `AZURE_OPENAI_API_KEY` | `gpt-4o` |
| **Google Gemini** | OpenAI-compat or `VertexGeminiClient` | `GEMINI_API_KEY` | `gemini-2.5-flash` |
| **AWS Bedrock** | `BedrockClient` (boto3 wrapper) | AWS credential chain (`AWS_ACCESS_KEY_ID` / `AWS_PROFILE`) | `anthropic.claude-sonnet-4-5-20250929-v1:0` |

### Configuration

Select the active provider with the `LLM_PROVIDER` environment variable:

```bash
# Use Ollama (default)
LLM_PROVIDER=ollama python scripts/08_online_evals.py

# Use Azure OpenAI
LLM_PROVIDER=azure python scripts/08_online_evals.py

# Use Google Gemini
LLM_PROVIDER=gcp python scripts/08_online_evals.py

# Use AWS Bedrock
LLM_PROVIDER=aws python scripts/08_online_evals.py
```

### Model Selection

Model resolution order (highest priority first):

1. **Provider-specific env var** -- avoids collisions when multiple providers are configured

   | Provider | Variable |
   |----------|----------|
   | Ollama | `OLLAMA_MODEL` |
   | Azure | `AZURE_MODEL` |
   | Gemini | `GEMINI_MODEL` |
   | Bedrock | `BEDROCK_MODEL` |

2. **Global override** -- `LLM_MODEL` env var
3. **Built-in default** -- per-provider defaults (see table above)

### Provider Monitor Script

`scripts/11_provider_monitor.py` automatically detects which providers have credentials
configured and runs a simple test prompt (`"What is 2 + 2?"`) against each one.

For each provider it records:

- **Availability** -- `provider-{name}-available` score (1.0 or 0.0)
- **Latency** -- `provider-{name}-latency` score (response time in seconds)
- **Correctness** -- whether the response contains "4"

Detection logic:

- **Ollama**: always tested (assumed available at `OLLAMA_BASE_URL`)
- **Azure**: tested when `AZURE_OPENAI_ENDPOINT` and `AZURE_OPENAI_API_KEY` are set
- **GCP**: tested when `GEMINI_API_KEY` is set
- **AWS**: tested when `AWS_ACCESS_KEY_ID` or `AWS_PROFILE` is set

---

## Troubleshooting

### Alloy Cannot Connect to Docker Socket

**Symptom:** Alloy container logs show `connection refused` or `permission denied`
errors referencing `/var/run/docker.sock`.

**Cause:** The Docker socket is not mounted or the Alloy process lacks read permissions.

**Solutions:**

1. Verify the socket mount in `docker-compose.yml`:
   ```yaml
   volumes:
     - /var/run/docker.sock:/var/run/docker.sock:ro
   ```

2. On Linux, ensure the Docker socket is readable:
   ```bash
   sudo chmod 666 /var/run/docker.sock
   ```

3. On Windows with Docker Desktop, the socket path is handled automatically by Docker
   Desktop. If using WSL2, ensure Docker Desktop's WSL integration is enabled for your
   distro.

### Prometheus Rules Not Loading

**Symptom:** Alerts do not fire. The Prometheus UI at `/rules` shows no rules or errors.

**Cause:** Rule files are not mounted correctly or contain syntax errors.

**Solutions:**

1. Check the Prometheus container logs:
   ```bash
   docker logs prometheus
   ```

2. Verify the rule file mounts in `docker-compose.yml`:
   ```yaml
   volumes:
     - ./infra/prometheus/alerts.yml:/etc/prometheus/alerts.yml:ro
     - ./infra/prometheus/slo-rules.yml:/etc/prometheus/slo-rules.yml:ro
   ```

3. Validate rule syntax locally:
   ```bash
   docker run --rm -v ./infra/prometheus:/rules prom/prometheus:v3.4.0 \
     promtool check rules /rules/alerts.yml /rules/slo-rules.yml
   ```

4. After fixing, reload Prometheus config:
   ```bash
   docker compose restart prometheus
   ```

### Grafana Dashboards Empty

**Symptom:** Dashboards load but show "No data" for all panels.

**Cause:** Datasources are not connected, or services have not been running long enough
to produce data.

**Solutions:**

1. Verify datasources are provisioned correctly. In Grafana, go to
   **Administration > Data sources** and click **Test** on each datasource.

2. Check that Prometheus has active targets. Visit
   [http://localhost:9099/targets](http://localhost:9099/targets) and confirm targets
   show `UP`.

3. For Loki dashboards, verify Alloy is shipping logs:
   ```bash
   docker logs alloy 2>&1 | tail -20
   ```

4. Ensure services have been running for at least 1-2 minutes so metrics have been
   scraped and logs have been ingested.

5. Check the time range selector in Grafana -- it may be set to a range with no data.

### Blackbox Exporter Probe Failures

**Symptom:** `probe_success` is 0 for a target even though the service is running.

**Cause:** The Blackbox Exporter cannot reach the target via the Docker network.

**Solutions:**

1. Verify the target service is healthy:
   ```bash
   docker compose ps mcp-server a2a-server mcp-tools-server
   ```

2. Test connectivity from inside the Blackbox Exporter container:
   ```bash
   docker exec blackbox-exporter wget -q -O- http://a2a-server:8003/health
   ```

3. Check that the target URL in `prometheus.yml` matches the actual endpoint path.

### Prometheus Cannot Reach Alertmanager

**Symptom:** Alerts show as `FIRING` in Prometheus but do not appear in Alertmanager.

**Solutions:**

1. Check the Alertmanager target in Prometheus config:
   ```yaml
   alerting:
     alertmanagers:
       - static_configs:
           - targets: ["alertmanager:9093"]
   ```

2. Verify Alertmanager is running:
   ```bash
   docker compose ps alertmanager
   ```

3. Check Alertmanager logs for errors:
   ```bash
   docker logs alertmanager
   ```

### Loki Ingestion Errors

**Symptom:** Logs are missing in Grafana/Loki. Alloy logs show `429` or `500` errors.

**Cause:** Loki ingestion rate limit exceeded.

**Solutions:**

1. Check Loki's current rate limits in `infra/loki/loki-config.yml`:
   ```yaml
   limits_config:
     ingestion_rate_mb: 16
     ingestion_burst_size_mb: 32
   ```

2. Increase the limits if needed and restart:
   ```bash
   docker compose restart loki
   ```

3. Reduce log verbosity in noisy containers by adjusting their log levels.

### A2A Server `/metrics` Endpoint Returns Empty or 404

**Symptom:** Prometheus shows the `a2a-app-metrics` target as down.

**Solutions:**

1. Verify the endpoint is reachable:
   ```bash
   curl http://localhost:8003/metrics
   ```

2. Check the A2A server container is running and healthy:
   ```bash
   docker compose ps a2a-server
   docker logs a2a-server --tail 20
   ```

3. If the server starts but metrics are empty, ensure the `prometheus_client` library
   is installed in the A2A server's Docker image.
