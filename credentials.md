# Local Docker Stack — URLs & Credentials

For a fresh local install, run `python scripts/install_langfuse.py`. Keep the generated `.env` private. The account values apply on first boot. Other services below require the optional workshop stack.

## Landing Page (Stack Dashboard)

| Field    | Value                          |
|----------|--------------------------------|
| URL      | http://localhost:8080           |
| Note     | Start here — links to all services |

## Langfuse (UI + API)

| Field    | Value                          |
|----------|--------------------------------|
| URL      | http://localhost:3000          |
| Email | `LANGFUSE_INIT_USER_EMAIL` |
| Password | `LANGFUSE_INIT_USER_PASSWORD` |
| Public Key | `LANGFUSE_PUBLIC_KEY` |
| Secret Key | `LANGFUSE_SECRET_KEY` |

## Grafana (Dashboards)

| Field    | Value                          |
|----------|--------------------------------|
| URL      | http://localhost:3002           |
| User     | admin                          |
| Password | langfuse                       |

## Ollama (LLM)

| Field    | Value                          |
|----------|--------------------------------|
| URL      | http://localhost:11434          |
| OpenAI-compat | http://localhost:11434/v1 |
| API Key  | ollama                         |

## MCP Server — IoT Sensors

| Field    | Value                          |
|----------|--------------------------------|
| URL      | http://localhost:8001/mcp      |

## MCP Tools Server — Research Tools

| Field    | Value                          |
|----------|--------------------------------|
| URL      | http://localhost:8002/mcp      |

## A2A Agent Server

| Field    | Value                          |
|----------|--------------------------------|
| URL      | http://localhost:8003           |
| Swagger  | http://localhost:8003/docs      |

## PostgreSQL

| Field    | Value                          |
|----------|--------------------------------|
| Host     | localhost:5432                  |
| User     | postgres                       |
| Password | `WORKSHOP_POSTGRES_PASSWORD` |
| Database | postgres                       |
| JDBC     | postgresql://postgres@localhost:5432/postgres |

## ClickHouse

| Field    | Value                          |
|----------|--------------------------------|
| HTTP     | http://localhost:8123           |
| Native   | localhost:9000                  |
| User     | clickhouse                     |
| Password | `WORKSHOP_CLICKHOUSE_PASSWORD` |

## Redis

| Field    | Value                          |
|----------|--------------------------------|
| Host     | localhost:6380                  |
| Password | `WORKSHOP_REDIS_PASSWORD` |

## MinIO (S3-compatible storage)

| Field    | Value                          |
|----------|--------------------------------|
| API      | http://localhost:9090           |
| Console  | http://localhost:9091           |
| User     | minio                          |
| Password | `WORKSHOP_MINIO_PASSWORD` |
| Bucket   | langfuse                       |

## MongoDB

| Field    | Value                          |
|----------|--------------------------------|
| URL      | mongodb://localhost:27017       |
| Database | iot_sensors                    |

## Prometheus

| Field    | Value                          |
|----------|--------------------------------|
| URL      | http://localhost:9099           |

## Loki

| Field    | Value                          |
|----------|--------------------------------|
| URL      | http://localhost:3101           |

## Blackbox Exporter

| Field    | Value                          |
|----------|--------------------------------|
| URL      | http://localhost:9115           |

## Alertmanager

| Field    | Value                          |
|----------|--------------------------------|
| URL      | http://localhost:9093           |

## Grafana Alloy (Log Collector)

| Field    | Value                          |
|----------|--------------------------------|
| URL      | http://localhost:12345          |
| Note     | No UI — ships logs to Loki     |
