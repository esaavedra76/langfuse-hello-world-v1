#!/bin/bash
# =============================================================================
# fix_clickhouse_events_tables.sh
#
# Workaround for Langfuse self-hosted bug #11924:
#   https://github.com/langfuse/langfuse/issues/11924
#
# The Langfuse v3 Dashboard feature queries the `events_core` ClickHouse table,
# but no production migration creates it. The schema exists only in the Langfuse
# dev-tables script. This script creates the missing tables and backfills data
# from existing observations and traces.
#
# Usage:
#   bash scripts/fix_clickhouse_events_tables.sh
#
# Prerequisites:
#   - docker compose stack running (docker compose up -d)
#   - curl installed
#
# Safe to re-run: all CREATE statements use IF NOT EXISTS.
# =============================================================================

set -euo pipefail

# ClickHouse connection (matches docker-compose.yml defaults)
CH_HOST="${CLICKHOUSE_HOST:-localhost}"
CH_PORT="${CLICKHOUSE_HTTP_PORT:-8123}"
CH_USER="${CLICKHOUSE_USER:-clickhouse}"
CH_PASS="${CLICKHOUSE_PASSWORD:-clickhouse}"

ch_query() {
  curl -sf -u "${CH_USER}:${CH_PASS}" "http://${CH_HOST}:${CH_PORT}/?type_json_skip_duplicated_paths=1" --data-binary "$1"
}

echo "=== Langfuse ClickHouse events tables fix (issue #11924) ==="
echo ""

# ---------------------------------------------------------------------------
# Step 1: Check if tables already exist
# ---------------------------------------------------------------------------
EXISTING=$(ch_query "SELECT name FROM system.tables WHERE database = 'default' AND name IN ('events_full', 'events_core') ORDER BY name FORMAT TSV")

if echo "$EXISTING" | grep -q "events_core"; then
  echo "[OK] events_core already exists."
  echo "[OK] events_full already exists."
  echo ""
  echo "Tables already present. To force re-backfill, run:"
  echo "  bash $0 --backfill"
  if [[ "${1:-}" != "--backfill" ]]; then
    exit 0
  fi
  echo ""
  echo "Re-running backfill..."
fi

# ---------------------------------------------------------------------------
# Step 2: Create tables
# ---------------------------------------------------------------------------
echo "[1/4] Creating events_full table..."
ch_query "
CREATE TABLE IF NOT EXISTS events_full
(
    project_id String,
    trace_id String,
    span_id String,
    parent_span_id String,
    start_time DateTime64(6),
    end_time Nullable(DateTime64(6)),
    name String,
    type LowCardinality(String),
    environment LowCardinality(String) DEFAULT 'default',
    version String,
    release String,
    trace_name String,
    user_id String,
    session_id String,
    tags Array(String),
    level LowCardinality(String),
    status_message String,
    completion_start_time Nullable(DateTime64(6)),
    bookmarked Bool DEFAULT false,
    public Bool DEFAULT false,
    prompt_id String,
    prompt_name String,
    prompt_version Nullable(UInt16),
    model_id String,
    provided_model_name String,
    model_parameters String,
    provided_usage_details Map(LowCardinality(String), UInt64),
    usage_details Map(LowCardinality(String), UInt64),
    provided_cost_details Map(LowCardinality(String), Decimal(18,12)),
    cost_details Map(LowCardinality(String), Decimal(18,12)),
    calculated_input_cost Decimal(18, 12) MATERIALIZED arraySum(mapValues(mapFilter(x -> positionCaseInsensitive(x.1, 'input') > 0, cost_details))),
    calculated_output_cost Decimal(18, 12) MATERIALIZED arraySum(mapValues(mapFilter(x -> positionCaseInsensitive(x.1, 'output') > 0, cost_details))),
    calculated_total_cost Decimal(18, 12) MATERIALIZED arraySum(mapValues(mapFilter(x -> positionCaseInsensitive(x.1, 'input') > 0 OR positionCaseInsensitive(x.1, 'output') > 0, cost_details))),
    total_cost Decimal(18, 12) ALIAS cost_details['total'],
    usage_pricing_tier_id Nullable(String),
    usage_pricing_tier_name Nullable(String),
    tool_definitions Map(String, String),
    tool_calls Array(String),
    tool_call_names Array(String),
    input String CODEC(ZSTD(3)),
    input_length UInt64 MATERIALIZED lengthUTF8(input),
    output String CODEC(ZSTD(3)),
    output_length UInt64 MATERIALIZED lengthUTF8(output),
    metadata_names Array(String),
    metadata_values Array(String),
    experiment_id String,
    experiment_name String,
    experiment_metadata_names Array(String),
    experiment_metadata_values Array(String),
    experiment_description String,
    experiment_dataset_id String,
    experiment_item_id String,
    experiment_item_version Nullable(DateTime64(6)),
    experiment_item_expected_output String,
    experiment_item_metadata_names Array(String),
    experiment_item_metadata_values Array(String),
    experiment_item_root_span_id String,
    source LowCardinality(String),
    service_name String,
    service_version String,
    scope_name String,
    scope_version String,
    telemetry_sdk_language LowCardinality(String),
    telemetry_sdk_name String,
    telemetry_sdk_version String,
    blob_storage_file_path String,
    event_bytes UInt64,
    created_at DateTime64(6) DEFAULT now(),
    updated_at DateTime64(6) DEFAULT now(),
    event_ts DateTime64(6),
    is_deleted UInt8,
    INDEX idx_span_id span_id TYPE bloom_filter(0.01) GRANULARITY 1,
    INDEX idx_trace_id trace_id TYPE bloom_filter(0.01) GRANULARITY 1,
    INDEX idx_user_id user_id TYPE bloom_filter(0.01) GRANULARITY 1,
    INDEX idx_session_id session_id TYPE bloom_filter(0.01) GRANULARITY 1,
    INDEX idx_created_at created_at TYPE minmax GRANULARITY 1,
    INDEX idx_updated_at updated_at TYPE minmax GRANULARITY 1
)
ENGINE = ReplacingMergeTree(event_ts, is_deleted)
PARTITION BY toYYYYMM(start_time)
PRIMARY KEY (project_id, toStartOfMinute(start_time), xxHash32(trace_id))
ORDER BY (project_id, toStartOfMinute(start_time), xxHash32(trace_id), span_id, start_time)
SAMPLE BY xxHash32(trace_id)
SETTINGS
    index_granularity_bytes = '64Mi',
    merge_max_block_size_bytes = '64Mi',
    enable_block_number_column = 1,
    enable_block_offset_column = 1,
    prewarm_mark_cache = 1,
    prewarm_primary_key_cache = 1
"
echo "       Done."

echo "[2/4] Creating events_core table..."
ch_query "
CREATE TABLE IF NOT EXISTS events_core
(
    project_id String,
    trace_id String,
    span_id String,
    parent_span_id String,
    start_time DateTime64(6),
    end_time Nullable(DateTime64(6)),
    name String,
    type LowCardinality(String),
    environment LowCardinality(String) DEFAULT 'default',
    version String,
    release String,
    trace_name String,
    user_id String,
    session_id String,
    tags Array(String),
    level LowCardinality(String),
    status_message String,
    completion_start_time Nullable(DateTime64(6)),
    bookmarked Bool DEFAULT false,
    public Bool DEFAULT false,
    prompt_id String,
    prompt_name String,
    prompt_version Nullable(UInt16),
    model_id String,
    provided_model_name String,
    model_parameters String,
    provided_usage_details Map(LowCardinality(String), UInt64),
    usage_details Map(LowCardinality(String), UInt64),
    provided_cost_details Map(LowCardinality(String), Decimal(18,12)),
    cost_details Map(LowCardinality(String), Decimal(18,12)),
    calculated_input_cost Decimal(18, 12) MATERIALIZED arraySum(mapValues(mapFilter(x -> positionCaseInsensitive(x.1, 'input') > 0, cost_details))),
    calculated_output_cost Decimal(18, 12) MATERIALIZED arraySum(mapValues(mapFilter(x -> positionCaseInsensitive(x.1, 'output') > 0, cost_details))),
    calculated_total_cost Decimal(18, 12) MATERIALIZED arraySum(mapValues(mapFilter(x -> positionCaseInsensitive(x.1, 'input') > 0 OR positionCaseInsensitive(x.1, 'output') > 0, cost_details))),
    total_cost Decimal(18, 12) ALIAS cost_details['total'],
    usage_pricing_tier_id Nullable(String),
    usage_pricing_tier_name Nullable(String),
    tool_definitions Map(String, String),
    tool_calls Array(String),
    tool_call_names Array(String),
    input String,
    input_length UInt64 MATERIALIZED lengthUTF8(input),
    output String,
    output_length UInt64 MATERIALIZED lengthUTF8(output),
    metadata_names Array(String),
    metadata_values Array(String),
    experiment_id String,
    experiment_name String,
    experiment_metadata_names Array(String),
    experiment_metadata_values Array(String),
    experiment_description String,
    experiment_dataset_id String,
    experiment_item_id String,
    experiment_item_version Nullable(DateTime64(6)),
    experiment_item_expected_output String,
    experiment_item_metadata_names Array(String),
    experiment_item_metadata_values Array(String),
    experiment_item_root_span_id String,
    source LowCardinality(String),
    service_name String,
    service_version String,
    scope_name String,
    scope_version String,
    telemetry_sdk_language LowCardinality(String),
    telemetry_sdk_name String,
    telemetry_sdk_version String,
    blob_storage_file_path String,
    event_bytes UInt64,
    created_at DateTime64(6) DEFAULT now(),
    updated_at DateTime64(6) DEFAULT now(),
    event_ts DateTime64(6),
    is_deleted UInt8,
    INDEX idx_span_id span_id TYPE bloom_filter(0.01) GRANULARITY 1,
    INDEX idx_trace_id trace_id TYPE bloom_filter(0.01) GRANULARITY 1,
    INDEX idx_user_id user_id TYPE bloom_filter(0.01) GRANULARITY 1,
    INDEX idx_session_id session_id TYPE bloom_filter(0.01) GRANULARITY 1,
    INDEX idx_created_at created_at TYPE minmax GRANULARITY 1,
    INDEX idx_updated_at updated_at TYPE minmax GRANULARITY 1,
    INDEX idx_provided_model_name provided_model_name TYPE bloom_filter(0.01) GRANULARITY 2
)
ENGINE = ReplacingMergeTree(event_ts, is_deleted)
PARTITION BY toYYYYMM(start_time)
PRIMARY KEY (project_id, toStartOfMinute(start_time), xxHash32(trace_id))
ORDER BY (project_id, toStartOfMinute(start_time), xxHash32(trace_id), span_id, start_time)
SAMPLE BY xxHash32(trace_id)
SETTINGS
    enable_block_number_column = 1,
    enable_block_offset_column = 1,
    prewarm_mark_cache = 1,
    prewarm_primary_key_cache = 1
"
echo "       Done."

echo "[3/4] Creating materialized view (events_core_mv)..."
ch_query "
CREATE MATERIALIZED VIEW IF NOT EXISTS events_core_mv TO events_core AS
SELECT
    project_id, trace_id, span_id, parent_span_id, start_time, end_time,
    name, type, environment, version, release, trace_name, user_id, session_id,
    tags, level, status_message, completion_start_time, bookmarked, public,
    prompt_id, prompt_name, prompt_version, model_id, provided_model_name, model_parameters,
    provided_usage_details, usage_details, provided_cost_details, cost_details,
    usage_pricing_tier_id, usage_pricing_tier_name,
    tool_definitions, tool_calls, tool_call_names,
    leftUTF8(input, 200) as input,
    leftUTF8(output, 200) as output,
    metadata_names,
    arrayMap(v -> leftUTF8(v, 200), metadata_values) as metadata_values,
    experiment_id, experiment_name, experiment_metadata_names, experiment_metadata_values,
    experiment_description, experiment_dataset_id, experiment_item_id, experiment_item_version,
    experiment_item_expected_output, experiment_item_metadata_names, experiment_item_metadata_values,
    experiment_item_root_span_id,
    source, service_name, service_version, scope_name, scope_version,
    telemetry_sdk_language, telemetry_sdk_name, telemetry_sdk_version,
    blob_storage_file_path, event_bytes, created_at, updated_at, event_ts, is_deleted
FROM events_full
"
echo "       Done."

# ---------------------------------------------------------------------------
# Step 3: Backfill from existing observations and traces
# ---------------------------------------------------------------------------
echo "[4/4] Backfilling data from observations + traces..."

echo "       Backfilling observations..."
ch_query "
INSERT INTO events_full (
    project_id, trace_id, span_id, parent_span_id, start_time, end_time,
    name, type, environment, version, release, tags, trace_name, user_id, session_id,
    public, bookmarked, level, status_message, completion_start_time,
    prompt_id, prompt_name, prompt_version, model_id, provided_model_name, model_parameters,
    provided_usage_details, usage_details, provided_cost_details, cost_details,
    usage_pricing_tier_id, usage_pricing_tier_name,
    tool_definitions, tool_calls, tool_call_names,
    input, output, metadata_names, metadata_values,
    experiment_id, experiment_name, experiment_description, experiment_dataset_id,
    experiment_item_id, experiment_item_expected_output,
    experiment_metadata_names, experiment_metadata_values,
    experiment_item_metadata_names, experiment_item_metadata_values,
    experiment_item_root_span_id,
    source, blob_storage_file_path, event_bytes,
    created_at, updated_at, event_ts, is_deleted
)
SELECT
    o.project_id,
    o.trace_id,
    o.id AS span_id,
    CASE
        WHEN o.id = concat('t-', o.trace_id) THEN ''
        ELSE coalesce(o.parent_observation_id, concat('t-', o.trace_id))
    END AS parent_span_id,
    o.start_time, o.end_time, o.name, o.type, o.environment,
    coalesce(o.version, t.version) AS version,
    coalesce(t.release, '') AS release,
    t.tags AS tags,
    t.name AS trace_name,
    coalesce(t.user_id, '') AS user_id,
    coalesce(t.session_id, '') AS session_id,
    t.public AS public,
    t.bookmarked AND (o.parent_observation_id IS NULL OR o.parent_observation_id = '') AS bookmarked,
    o.level,
    coalesce(o.status_message, '') AS status_message,
    o.completion_start_time,
    o.prompt_id, o.prompt_name, o.prompt_version,
    o.internal_model_id AS model_id,
    o.provided_model_name,
    coalesce(o.model_parameters, '{}'),
    o.provided_usage_details, o.usage_details, o.provided_cost_details, o.cost_details,
    o.usage_pricing_tier_id, o.usage_pricing_tier_name,
    o.tool_definitions, o.tool_calls, o.tool_call_names,
    coalesce(o.input, '') AS input,
    coalesce(o.output, '') AS output,
    mapKeys(mapConcat(o.metadata, coalesce(t.metadata, map()))) AS metadata_names,
    mapValues(mapConcat(o.metadata, coalesce(t.metadata, map()))) AS metadata_values,
    coalesce(dri.dataset_run_id, '') AS experiment_id,
    coalesce(dri.dataset_run_name, '') AS experiment_name,
    coalesce(dri.dataset_run_description, '') AS experiment_description,
    coalesce(dri.dataset_id, '') AS experiment_dataset_id,
    coalesce(dri.dataset_item_id, '') AS experiment_item_id,
    coalesce(dri.dataset_item_expected_output, '') AS experiment_item_expected_output,
    if(dri.dataset_run_id != '', mapKeys(dri.dataset_run_metadata), []) AS experiment_metadata_names,
    if(dri.dataset_run_id != '', mapValues(dri.dataset_run_metadata), []) AS experiment_metadata_values,
    if(dri.dataset_run_id != '', mapKeys(dri.dataset_item_metadata), []) AS experiment_item_metadata_names,
    if(dri.dataset_run_id != '', mapValues(dri.dataset_item_metadata), []) AS experiment_item_metadata_values,
    if(dri.dataset_run_id != '', o.id, '') AS experiment_item_root_span_id,
    multiIf(dri.dataset_run_id != '', 'ingestion-api-dual-write-experiments', mapContains(o.metadata, 'resourceAttributes'), 'otel-dual-write', 'ingestion-api-dual-write') AS source,
    '' AS blob_storage_file_path,
    byteSize(*) AS event_bytes,
    o.created_at, o.updated_at, o.event_ts, o.is_deleted
FROM observations o FINAL
LEFT JOIN traces t ON o.project_id = t.project_id AND o.trace_id = t.id
LEFT JOIN dataset_run_items_rmt dri ON o.project_id = dri.project_id AND o.trace_id = dri.trace_id
WHERE o.is_deleted = 0
"

echo "       Backfilling traces..."
ch_query "
INSERT INTO events_full (
    project_id, trace_id, span_id, parent_span_id, start_time,
    name, type, environment, version, release, tags, trace_name, user_id, session_id,
    public, bookmarked, level, model_parameters,
    provided_usage_details, usage_details, provided_cost_details, cost_details,
    usage_pricing_tier_id, usage_pricing_tier_name,
    tool_definitions, tool_calls, tool_call_names,
    input, output, metadata_names, metadata_values,
    experiment_id, experiment_name, experiment_description, experiment_dataset_id,
    experiment_item_id, experiment_item_expected_output,
    experiment_metadata_names, experiment_metadata_values,
    experiment_item_metadata_names, experiment_item_metadata_values,
    experiment_item_root_span_id,
    source, blob_storage_file_path, event_bytes,
    created_at, updated_at, event_ts, is_deleted
)
SELECT
    t.project_id,
    t.id,
    concat('t-', t.id) AS span_id,
    '' AS parent_span_id,
    t.timestamp,
    t.name, 'SPAN', t.environment, t.version,
    coalesce(t.release, '') AS release,
    t.tags AS tags,
    t.name AS trace_name,
    coalesce(t.user_id, '') AS user_id,
    coalesce(t.session_id, '') AS session_id,
    t.public AS public,
    t.bookmarked AS bookmarked,
    'DEFAULT' AS level,
    '{}' AS model_parameters,
    map(), map(), map(), map(),
    NULL, NULL,
    map(), [], [],
    coalesce(t.input, '') AS input,
    coalesce(t.output, '') AS output,
    mapKeys(t.metadata) AS metadata_names,
    mapValues(t.metadata) AS metadata_values,
    coalesce(dri.dataset_run_id, '') AS experiment_id,
    coalesce(dri.dataset_run_name, '') AS experiment_name,
    coalesce(dri.dataset_run_description, '') AS experiment_description,
    coalesce(dri.dataset_id, '') AS experiment_dataset_id,
    coalesce(dri.dataset_item_id, '') AS experiment_item_id,
    coalesce(dri.dataset_item_expected_output, '') AS experiment_item_expected_output,
    if(dri.dataset_run_id != '', mapKeys(dri.dataset_run_metadata), []) AS experiment_metadata_names,
    if(dri.dataset_run_id != '', mapValues(dri.dataset_run_metadata), []) AS experiment_metadata_values,
    if(dri.dataset_run_id != '', mapKeys(dri.dataset_item_metadata), []) AS experiment_item_metadata_names,
    if(dri.dataset_run_id != '', mapValues(dri.dataset_item_metadata), []) AS experiment_item_metadata_values,
    if(dri.dataset_run_id != '', concat('t-', t.id), '') AS experiment_item_root_span_id,
    multiIf(dri.dataset_run_id != '', 'ingestion-api-dual-write-experiments', mapContains(t.metadata, 'resourceAttributes'), 'otel-dual-write', 'ingestion-api-dual-write') AS source,
    '' AS blob_storage_file_path,
    byteSize(*) AS event_bytes,
    t.created_at, t.updated_at, t.event_ts, t.is_deleted
FROM traces t FINAL
LEFT JOIN dataset_run_items_rmt dri ON t.project_id = dri.project_id AND t.id = dri.trace_id
WHERE t.is_deleted = 0
"
echo "       Done."

# ---------------------------------------------------------------------------
# Verify
# ---------------------------------------------------------------------------
echo ""
echo "=== Verification ==="
TABLES=$(ch_query "SELECT name FROM system.tables WHERE database = 'default' AND name LIKE 'events%' ORDER BY name FORMAT TSV")
echo "Tables created: ${TABLES//$'\n'/, }"

EVENTS_COUNT=$(ch_query "SELECT count() FROM events_core")
echo "Rows in events_core: ${EVENTS_COUNT}"

FULL_COUNT=$(ch_query "SELECT count() FROM events_full")
echo "Rows in events_full: ${FULL_COUNT}"

echo ""
echo "=== Done! ==="
echo "Reload the Dashboards page in Langfuse (http://localhost:3000)."
echo "If you need to re-backfill later, run: bash $0 --backfill"
