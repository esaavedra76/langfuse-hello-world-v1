---
name: observability-setup
description: Guide for connecting a new project to a Prometheus + Grafana + Loki + Alertmanager monitoring stack. Covers adding /metrics endpoints, log shipping via Grafana Alloy, alert rules, SLOs, and Grafana dashboards. Use when setting up observability for a new service.
allowed-tools: Read, Grep, Glob, Bash(docker compose *, curl *, pip *)
---

# Observability Setup Guide

Use this skill when adding a new service to the Prometheus + Grafana + Loki + Alertmanager monitoring stack. This guide covers instrumentation, log shipping, alerting, SLOs, and dashboards using the patterns established in this project.

---

## 1. Architecture Overview

The monitoring stack consists of:

| Component | Port | Role |
|---|---|---|
| **Prometheus** | 9090 | Metrics collection and alerting rules |
| **Grafana** | 3001 | Dashboards and visualization |
| **Loki** | 3100 | Log aggregation |
| **Grafana Alloy** | 12345 | Container log discovery and shipping (replaces Promtail) |
| **Blackbox Exporter** | 9115 | HTTP health probes |
| **Alertmanager** | 9093 | Alert routing and notification |

Reference: `docker-compose.yml` for the full stack definition.

---

## 2. Adding a /metrics Endpoint to a Python Service

### FastAPI

```bash
pip install prometheus-client
```

```python
from fastapi import FastAPI
from prometheus_client import (
    Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST,
)
from starlette.responses import Response

app = FastAPI()

# -- Define metrics --
REQUEST_COUNT = Counter(
    "myservice_requests_total",
    "Total HTTP requests",
    ["method", "endpoint", "status"],
)
REQUEST_LATENCY = Histogram(
    "myservice_request_duration_seconds",
    "Request latency in seconds",
    ["method", "endpoint"],
    buckets=[0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0],
)
ERROR_COUNT = Counter(
    "myservice_errors_total",
    "Total errors",
    ["error_type"],
)

# -- Metrics endpoint --
@app.get("/metrics")
def metrics():
    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST,
    )

# -- Instrument request handlers --
@app.middleware("http")
async def track_requests(request, call_next):
    import time
    start = time.perf_counter()
    response = await call_next(request)
    elapsed = time.perf_counter() - start

    REQUEST_COUNT.labels(
        method=request.method,
        endpoint=request.url.path,
        status=response.status_code,
    ).inc()
    REQUEST_LATENCY.labels(
        method=request.method,
        endpoint=request.url.path,
    ).observe(elapsed)

    return response
```

### Flask

```python
from flask import Flask, Response
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST

app = Flask(__name__)

REQUEST_COUNT = Counter("myservice_requests_total", "Total requests", ["method", "endpoint", "status"])
REQUEST_LATENCY = Histogram("myservice_request_duration_seconds", "Latency", ["method", "endpoint"])

@app.route("/metrics")
def metrics():
    return Response(generate_latest(), mimetype=CONTENT_TYPE_LATEST)

@app.before_request
def start_timer():
    import time
    from flask import g
    g.start_time = time.perf_counter()

@app.after_request
def track_metrics(response):
    from flask import request, g
    elapsed = time.perf_counter() - g.start_time
    REQUEST_COUNT.labels(method=request.method, endpoint=request.path, status=response.status_code).inc()
    REQUEST_LATENCY.labels(method=request.method, endpoint=request.path).observe(elapsed)
    return response
```

### Metric Naming Conventions

Follow Prometheus naming best practices:

- Use a **prefix** matching your service name: `myservice_`
- Use **suffixes** indicating the unit: `_seconds`, `_bytes`, `_total`
- Counters MUST end in `_total`
- Histograms use `_seconds` or `_bytes` (Prometheus auto-appends `_bucket`, `_sum`, `_count`)

---

## 3. Configuring Grafana Alloy for Log Shipping

Grafana Alloy automatically discovers all Docker containers and ships their logs to Loki. No per-service configuration is needed for containerized services.

**Reference:** `infra/alloy/config.alloy`

### How It Works

1. **Discovery:** `discovery.docker` connects to the Docker socket and finds all running containers.
2. **Relabeling:** `discovery.relabel` extracts labels from Docker metadata:
   - `container` -- container name (leading slash stripped)
   - `compose_service` -- the Docker Compose service name
   - `compose_project` -- the Docker Compose project name
   - `image` -- container image
3. **Log reading:** `loki.source.docker` reads stdout/stderr from discovered containers.
4. **Processing pipeline:** `loki.process` extracts log levels via regex and tags structured errors.
5. **Shipping:** `loki.write` pushes logs to `http://loki:3100/loki/api/v1/push`.

### Adding a New Container to the Stack

If your service runs as a Docker container in the same Compose project, Alloy discovers it automatically. No configuration changes needed.

### Querying Logs in Grafana

Use the Loki data source in Grafana with LogQL:

```logql
# All logs from a specific service
{compose_service="my-new-service"}

# Filter by log level
{compose_service="my-new-service"} | level="ERROR"

# Search for specific text
{compose_service="my-new-service"} |= "connection refused"

# Structured error logs
{job="errors"} | json
```

### Adding Custom Log Labels

To add custom labels based on log content, extend the processing pipeline in `infra/alloy/config.alloy`:

```hcl
// Inside loki.process "pipeline" { ... }

// Example: extract a custom field from JSON logs
stage.json {
  expressions = {
    request_id = "request_id",
  }
}

stage.labels {
  values = {
    request_id = "",
  }
}
```

---

## 4. Adding Prometheus Scrape Targets

To have Prometheus collect metrics from a new service, add a scrape job to `infra/prometheus/prometheus.yml`.

### For a /metrics Endpoint (Application Metrics)

```yaml
scrape_configs:
  # ... existing jobs ...

  # -- New service application metrics --
  - job_name: my-new-service-metrics
    scrape_interval: 15s
    static_configs:
      - targets: ["my-new-service:8080"]
    metrics_path: /metrics
```

### For Health Probes via Blackbox Exporter

Use this pattern when you want to check HTTP availability (the service does not need a `/metrics` endpoint):

```yaml
scrape_configs:
  # ... existing jobs ...

  # -- New service health probes --
  - job_name: my-new-service-health
    metrics_path: /probe
    params:
      module: [http_2xx]
    scrape_interval: 15s
    static_configs:
      - targets: ["http://my-new-service:8080/health"]
        labels:
          service: my-new-service
          display_name: "My New Service"
          port: "8080"
    relabel_configs:
      - source_labels: [__address__]
        target_label: __param_target
      - source_labels: [__param_target]
        target_label: instance
      - target_label: __address__
        replacement: blackbox-exporter:9115
```

The `relabel_configs` block redirects the scrape through the Blackbox Exporter, which probes the target URL and reports `probe_success` and `probe_duration_seconds`.

### For Services Outside Docker (Host Network)

Use `host.docker.internal` to reach services running on the host machine:

```yaml
static_configs:
  - targets: ["http://host.docker.internal:8103/health"]
    labels:
      service: my-host-service
      display_name: "My Host Service"
      port: "8103"
```

### Verifying the Scrape Target

After adding the target and restarting Prometheus:

```bash
# Reload Prometheus config (if using --web.enable-lifecycle)
curl -X POST http://localhost:9090/-/reload

# Or restart the container
docker compose restart prometheus

# Check targets in Prometheus UI
curl -s http://localhost:9090/api/v1/targets | python -m json.tool
```

**Reference:** `infra/prometheus/prometheus.yml` for the full scrape configuration with existing patterns.

---

## 5. Creating Alert Rules

Alert rules live in `infra/prometheus/alerts.yml`. Prometheus loads them via the `rule_files` directive in `prometheus.yml`.

### Alert Rule Patterns

**ServiceDown** -- fires when a health probe fails for 2+ minutes:

```yaml
groups:
  - name: my-service-health
    rules:
      - alert: MyServiceDown
        expr: probe_success{service="my-new-service"} == 0
        for: 2m
        labels:
          severity: critical
        annotations:
          summary: "{{ $labels.display_name }} is DOWN"
          description: "{{ $labels.display_name }} (port {{ $labels.port }}) has been unreachable for more than 2 minutes."
```

**HighErrorRate** -- fires when error rate exceeds a threshold:

```yaml
      - alert: MyServiceHighErrorRate
        expr: >
          (
            sum(rate(myservice_errors_total[5m])) /
            clamp_min(sum(rate(myservice_requests_total[5m])), 1)
          ) > 0.1
        for: 5m
        labels:
          severity: warning
        annotations:
          summary: "My Service error rate above 10%"
          description: "Error rate is {{ $value | humanizePercentage }} over the last 5 minutes."
```

**HighLatency** -- fires when P95 latency exceeds a threshold:

```yaml
      - alert: MyServiceHighLatency
        expr: >
          histogram_quantile(0.95,
            sum(rate(myservice_request_duration_seconds_bucket[5m])) by (le)
          ) > 5
        for: 5m
        labels:
          severity: warning
        annotations:
          summary: "My Service P95 latency above 5s"
          description: "95th percentile request latency is {{ $value | humanizeDuration }}."
```

**LLM Call Slow** -- fires when LLM inference latency is too high:

```yaml
      - alert: MyServiceLLMCallSlow
        expr: >
          histogram_quantile(0.95,
            sum(rate(myservice_llm_call_duration_seconds_bucket[5m])) by (le)
          ) > 60
        for: 5m
        labels:
          severity: warning
        annotations:
          summary: "LLM call P95 latency above 60s"
          description: "95th percentile LLM inference time is {{ $value | humanizeDuration }}."
```

### Severity Levels

| Severity | Use Case | Alertmanager Behavior |
|---|---|---|
| `critical` | Service down, data loss risk | 1h repeat interval |
| `warning` | Degraded performance, elevated errors | 4h repeat interval |

### Validating Alert Rules

```bash
# Check rule syntax (requires promtool, included in Prometheus image)
docker compose exec prometheus promtool check rules /etc/prometheus/alerts.yml

# Or test locally
promtool check rules infra/prometheus/alerts.yml
```

**Reference:** `infra/prometheus/alerts.yml` for existing alert rules.

---

## 6. Defining SLO Recording Rules

SLO recording rules pre-compute availability and latency metrics for dashboards and error budget alerts. They live in `infra/prometheus/slo-rules.yml`.

### Availability SLO (99.5% target)

```yaml
groups:
  - name: my-service-slo
    interval: 30s
    rules:
      # Availability over 5-minute, 1-hour, and 24-hour windows
      - record: slo:availability:ratio_5m
        expr: avg_over_time(probe_success{service="my-new-service"}[5m])
        labels:
          slo: availability
          service: my-new-service

      - record: slo:availability:ratio_1h
        expr: avg_over_time(probe_success{service="my-new-service"}[1h])
        labels:
          slo: availability
          service: my-new-service

      - record: slo:availability:ratio_24h
        expr: avg_over_time(probe_success{service="my-new-service"}[24h])
        labels:
          slo: availability
          service: my-new-service
```

### Latency SLO (P95 under threshold)

```yaml
      # P95 latency over 5-minute window
      - record: slo:latency_p95:seconds_5m
        expr: >
          histogram_quantile(0.95,
            sum(rate(probe_duration_seconds_bucket{service="my-new-service"}[5m])) by (le, service, display_name)
          )
        labels:
          slo: latency
```

### Error Budget (remaining fraction)

```yaml
      # Error budget: 1 - (actual_downtime / allowed_downtime)
      # At 99.5% SLO, allowed downtime fraction = 0.005
      - record: slo:error_budget:remaining
        expr: >
          1 - (
            (1 - avg_over_time(probe_success{service="my-new-service"}[24h]))
            / 0.005
          )
        labels:
          slo: error_budget
          service: my-new-service
```

### Error Budget Alerts

Add these to `infra/prometheus/alerts.yml`:

```yaml
  - name: slo-alerts
    rules:
      - alert: ErrorBudgetNearlyExhausted
        expr: slo:error_budget:remaining{service="my-new-service"} < 0.2
        for: 10m
        labels:
          severity: warning
        annotations:
          summary: "Error budget for {{ $labels.service }} below 20%"

      - alert: ErrorBudgetExhausted
        expr: slo:error_budget:remaining{service="my-new-service"} < 0
        for: 5m
        labels:
          severity: critical
        annotations:
          summary: "Error budget for {{ $labels.service }} exhausted"
```

**Reference:** `infra/prometheus/slo-rules.yml` for the full SLO rule set.

---

## 7. Creating a Grafana Dashboard

Dashboards are provisioned as JSON files from `infra/grafana/dashboards/`. The provisioning configuration at `infra/grafana/provisioning/dashboards/dashboards.yml` maps folders to file paths.

### Dashboard JSON Structure

```json
{
  "uid": "my-service-dashboard",
  "title": "My Service Dashboard",
  "tags": ["my-service", "metrics"],
  "timezone": "browser",
  "refresh": "15s",
  "time": { "from": "now-1h", "to": "now" },
  "panels": [
    {
      "id": 1,
      "title": "Total Requests",
      "type": "stat",
      "gridPos": { "h": 5, "w": 3, "x": 0, "y": 0 },
      "datasource": { "uid": "prometheus" },
      "targets": [
        {
          "expr": "sum(myservice_requests_total)",
          "legendFormat": "Total"
        }
      ],
      "fieldConfig": {
        "defaults": {
          "thresholds": {
            "steps": [
              { "color": "blue", "value": null }
            ]
          }
        }
      }
    }
  ]
}
```

### Common Panel Types

| Type | Use Case | Example Expression |
|---|---|---|
| `stat` | Single value (total, current) | `sum(myservice_requests_total)` |
| `timeseries` | Time series graph | `rate(myservice_requests_total[5m])` |
| `gauge` | Percentage / bounded value | `slo:availability:ratio_1h{service="my-service"}` |
| `table` | Tabular data | Multiple targets with `instant: true` |
| `logs` | Log panel (Loki) | `{compose_service="my-service"}` |

### Adding a Dashboard Folder

1. Create the JSON file: `infra/grafana/dashboards/<folder-name>/<dashboard-name>.json`
2. Add a provisioning entry to `infra/grafana/provisioning/dashboards/dashboards.yml`:

```yaml
providers:
  # ... existing providers ...

  - name: My Service
    orgId: 1
    folder: My Service
    type: file
    disableDeletion: false
    editable: true
    options:
      path: /var/lib/grafana/dashboards/<folder-name>
```

3. Mount the dashboard directory in `docker-compose.yml`:

```yaml
grafana:
  volumes:
    - ./infra/grafana/dashboards/<folder-name>:/var/lib/grafana/dashboards/<folder-name>:ro
```

### Datasource UIDs

Use these UIDs when referencing datasources in dashboard JSON:

| Datasource | UID |
|---|---|
| Prometheus | `prometheus` |
| Loki | `loki` |

These are defined in `infra/grafana/provisioning/datasources/datasources.yml`.

**Reference:** `infra/grafana/dashboards/langfuse-hello-world/app-metrics.json` for a complete dashboard example with stat, timeseries, gauge, and table panels.

---

## 8. Alertmanager Configuration

Alert routing is configured in `infra/prometheus/alertmanager.yml`. The default receiver is `log-only` (alerts are visible in the Alertmanager UI and shipped to Loki via Alloy).

### Adding a Notification Receiver

```yaml
# Slack
receivers:
  - name: slack
    slack_configs:
      - api_url: https://hooks.slack.com/services/T.../B.../...
        channel: '#alerts'
        title: '{{ .GroupLabels.alertname }}'
        text: '{{ range .Alerts }}{{ .Annotations.summary }}{{ end }}'

# Microsoft Teams (via webhook)
  - name: teams
    webhook_configs:
      - url: https://outlook.office.com/webhook/...

# PagerDuty
  - name: pagerduty
    pagerduty_configs:
      - routing_key: '<your-key>'
```

### Alert Routing

```yaml
route:
  receiver: log-only          # default receiver
  group_by: ['alertname', 'service']
  group_wait: 30s             # wait before sending first notification
  group_interval: 5m          # wait between notifications for same group
  repeat_interval: 4h         # re-notify interval

  routes:
    # Critical alerts get shorter repeat interval
    - match:
        severity: critical
      receiver: slack
      repeat_interval: 1h
```

### Inhibition Rules

Suppress lower-severity alerts when a critical alert is already firing for the same service:

```yaml
inhibit_rules:
  - source_match:
      severity: critical
    target_match:
      severity: warning
    equal: ['service']
```

**Reference:** `infra/prometheus/alertmanager.yml` for the full routing configuration.

---

## 9. Quick-Start Checklist for a New Service

1. **Instrument the service** -- add `prometheus_client` and expose a `/metrics` endpoint (Section 2)
2. **Add a health endpoint** -- `GET /health` returning 200 OK
3. **Add Prometheus scrape target** -- edit `infra/prometheus/prometheus.yml` (Section 4)
4. **Add health probe** -- add Blackbox Exporter target in `prometheus.yml` (Section 4)
5. **Create alert rules** -- add ServiceDown, HighErrorRate, HighLatency to `infra/prometheus/alerts.yml` (Section 5)
6. **Create SLO rules** -- add availability and error budget rules to `infra/prometheus/slo-rules.yml` (Section 6)
7. **Create Grafana dashboard** -- add JSON to `infra/grafana/dashboards/` (Section 7)
8. **Verify** -- restart the stack and check:
   - Prometheus targets: `http://localhost:9090/targets`
   - Grafana dashboards: `http://localhost:3001`
   - Alertmanager: `http://localhost:9093`
   - Logs in Grafana Explore (Loki datasource)

```bash
docker compose restart prometheus grafana
```

---

## 10. Reference Files

| File | Purpose |
|---|---|
| `infra/prometheus/prometheus.yml` | Scrape targets and global config |
| `infra/prometheus/alerts.yml` | Alert rules (ServiceDown, HighErrorRate, HighLatency, SLO) |
| `infra/prometheus/slo-rules.yml` | SLO recording rules (availability, latency, error budget) |
| `infra/prometheus/alertmanager.yml` | Alert routing and notification config |
| `infra/alloy/config.alloy` | Grafana Alloy log collection config |
| `infra/loki/loki-config.yml` | Loki server configuration |
| `infra/blackbox/blackbox.yml` | Blackbox Exporter probe modules |
| `infra/grafana/provisioning/datasources/datasources.yml` | Grafana datasource definitions |
| `infra/grafana/provisioning/dashboards/dashboards.yml` | Dashboard provisioning config |
| `infra/grafana/dashboards/langfuse-hello-world/app-metrics.json` | Example: application metrics dashboard |
| `infra/grafana/dashboards/langfuse-hello-world/health-checks.json` | Example: health check dashboard |
| `infra/grafana/dashboards/langfuse-hello-world/slo-dashboard.json` | Example: SLO dashboard |
| `infra/grafana/dashboards/langfuse-hello-world/error-tracking.json` | Example: error tracking dashboard |
