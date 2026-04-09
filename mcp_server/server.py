"""
MCP Server — IoT Sensor Data (FastMCP + MongoDB)

Exposes tools for querying IoT sensor measurements stored in MongoDB.
On startup, seeds MongoDB with synthetic data if the collection is empty.

Run locally:  python server.py
Docker:       Built and started via docker-compose (mcp-server service)
Transport:    Streamable HTTP on port 8001
"""

import os
import json
import random
import math
import time
import logging
import datetime
from pymongo import MongoClient
from fastmcp import FastMCP

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("mcp-iot")

MONGO_URI = os.getenv("MONGO_URI", "mongodb://mongodb:27017")
MONGO_DB = os.getenv("MONGO_DB", "iot_sensors")

client = MongoClient(MONGO_URI)
db = client[MONGO_DB]
sensors_col = db["sensors"]
measurements_col = db["measurements"]

# =============================================================================
# Synthetic data seeding
# =============================================================================

SENSOR_DEFINITIONS = [
    {"sensor_id": "greenhouse-temp-01",     "name": "Greenhouse Temperature A",   "type": "temperature",    "unit": "celsius",  "location": "greenhouse",  "min_val": 15.0,  "max_val": 35.0},
    {"sensor_id": "greenhouse-humidity-01",  "name": "Greenhouse Humidity",        "type": "humidity",       "unit": "percent",  "location": "greenhouse",  "min_val": 40.0,  "max_val": 95.0},
    {"sensor_id": "greenhouse-soil-01",      "name": "Greenhouse Soil Moisture",   "type": "soil_moisture",  "unit": "percent",  "location": "greenhouse",  "min_val": 20.0,  "max_val": 80.0},
    {"sensor_id": "greenhouse-light-01",     "name": "Greenhouse Light Sensor",    "type": "light",          "unit": "lux",      "location": "greenhouse",  "min_val": 0.0,   "max_val": 80000.0},
    {"sensor_id": "warehouse-temp-01",       "name": "Warehouse Temperature",      "type": "temperature",    "unit": "celsius",  "location": "warehouse",   "min_val": 10.0,  "max_val": 28.0},
    {"sensor_id": "warehouse-humidity-01",   "name": "Warehouse Humidity",         "type": "humidity",       "unit": "percent",  "location": "warehouse",   "min_val": 30.0,  "max_val": 70.0},
    {"sensor_id": "warehouse-co2-01",        "name": "Warehouse CO2 Sensor",       "type": "co2",            "unit": "ppm",      "location": "warehouse",   "min_val": 350.0, "max_val": 1200.0},
    {"sensor_id": "rooftop-wind-01",         "name": "Rooftop Wind Speed",         "type": "wind_speed",     "unit": "km/h",     "location": "rooftop",     "min_val": 0.0,   "max_val": 60.0},
    {"sensor_id": "rooftop-pressure-01",     "name": "Rooftop Barometric Pressure","type": "pressure",       "unit": "hPa",      "location": "rooftop",     "min_val": 990.0, "max_val": 1035.0},
    {"sensor_id": "serverroom-temp-01",      "name": "Server Room Temp Rack A",    "type": "temperature",    "unit": "celsius",  "location": "server_room", "min_val": 18.0,  "max_val": 32.0},
    {"sensor_id": "serverroom-temp-02",      "name": "Server Room Temp Rack B",    "type": "temperature",    "unit": "celsius",  "location": "server_room", "min_val": 18.0,  "max_val": 32.0},
    {"sensor_id": "serverroom-humidity-01",  "name": "Server Room Humidity",       "type": "humidity",       "unit": "percent",  "location": "server_room", "min_val": 20.0,  "max_val": 60.0},
]


def _generate_value(sensor: dict, timestamp: datetime.datetime) -> float:
    """Generate a realistic sensor value with daily cycle and noise."""
    hour = timestamp.hour + timestamp.minute / 60.0
    min_val, max_val = sensor["min_val"], sensor["max_val"]
    mid = (min_val + max_val) / 2.0
    amplitude = (max_val - min_val) / 4.0

    # Daily cycle: peak around 14:00, trough around 04:00
    cycle = math.sin((hour - 4) / 24.0 * 2 * math.pi)

    if sensor["type"] == "light":
        # Light is zero at night, peaks midday
        if hour < 6 or hour > 20:
            base = min_val
        else:
            day_progress = (hour - 6) / 14.0
            base = min_val + (max_val - min_val) * math.sin(day_progress * math.pi)
        noise = random.gauss(0, (max_val - min_val) * 0.05)
        return max(min_val, min(max_val, base + noise))

    base = mid + amplitude * cycle
    noise = random.gauss(0, (max_val - min_val) * 0.03)
    return round(max(min_val, min(max_val, base + noise)), 2)


def _inject_anomalies(measurements: list[dict]) -> list[dict]:
    """Inject a few anomalies into the dataset for detection exercises."""
    anomaly_indices = random.sample(range(len(measurements)), min(15, len(measurements)))
    for idx in anomaly_indices:
        m = measurements[idx]
        sensor = next((s for s in SENSOR_DEFINITIONS if s["sensor_id"] == m["sensor_id"]), None)
        if sensor:
            span = sensor["max_val"] - sensor["min_val"]
            # Spike or drop beyond normal range
            if random.random() > 0.5:
                m["value"] = round(sensor["max_val"] + span * random.uniform(0.1, 0.3), 2)
            else:
                m["value"] = round(sensor["min_val"] - span * random.uniform(0.1, 0.3), 2)
            m["anomaly"] = True
    return measurements


def seed_database():
    """Seed MongoDB with synthetic IoT sensor data if collections are empty."""
    if sensors_col.count_documents({}) > 0:
        print("[seed] Data already exists, skipping.")
        return

    print("[seed] Seeding MongoDB with synthetic IoT data...")

    # Insert sensor metadata
    sensor_docs = []
    for s in SENSOR_DEFINITIONS:
        sensor_docs.append({
            "sensor_id": s["sensor_id"],
            "name": s["name"],
            "type": s["type"],
            "unit": s["unit"],
            "location": s["location"],
            "installed_date": "2025-01-15",
            "status": "active",
        })
    sensors_col.insert_many(sensor_docs)
    print(f"[seed] Inserted {len(sensor_docs)} sensors.")

    # Generate measurements: every 15 minutes for the last 30 days
    random.seed(42)
    now = datetime.datetime.now(datetime.UTC).replace(second=0, microsecond=0)
    start = now - datetime.timedelta(days=30)
    interval = datetime.timedelta(minutes=15)

    all_measurements = []
    for sensor_def in SENSOR_DEFINITIONS:
        t = start
        while t <= now:
            all_measurements.append({
                "sensor_id": sensor_def["sensor_id"],
                "timestamp": t,
                "value": _generate_value(sensor_def, t),
                "anomaly": False,
            })
            t += interval

    all_measurements = _inject_anomalies(all_measurements)

    # Batch insert
    batch_size = 5000
    for i in range(0, len(all_measurements), batch_size):
        measurements_col.insert_many(all_measurements[i:i + batch_size])
    print(f"[seed] Inserted {len(all_measurements)} measurements.")

    # Create indexes for query performance
    measurements_col.create_index([("sensor_id", 1), ("timestamp", -1)])
    measurements_col.create_index([("timestamp", -1)])
    measurements_col.create_index([("anomaly", 1)])
    print("[seed] Indexes created.")


# =============================================================================
# FastMCP server + tools
# =============================================================================

mcp = FastMCP("iot-sensor-server")


def _serialize_doc(doc: dict) -> dict:
    """Convert MongoDB doc to JSON-safe dict."""
    doc.pop("_id", None)
    for k, v in doc.items():
        if isinstance(v, datetime.datetime):
            doc[k] = v.isoformat() + "Z"
    return doc


# ── Tool 1: list_sensors ────────────────────────────────────────────────

@mcp.tool()
def list_sensors(location: str = "") -> str:
    """List all available IoT sensors, optionally filtered by location.

    Args:
        location: Filter by location (greenhouse, warehouse, rooftop, server_room). Empty string for all.

    Returns:
        JSON array of sensor metadata.
    """
    t0 = time.perf_counter()
    log.info("list_sensors | location=%r", location or "(all)")
    query = {}
    if location.strip():
        query["location"] = location.strip().lower()
    docs = list(sensors_col.find(query, {"_id": 0}))
    if not docs:
        locations = sensors_col.distinct("location")
        log.info("list_sensors | no results | %.1fms", (time.perf_counter() - t0) * 1000)
        return f"No sensors found. Available locations: {', '.join(locations)}"
    log.info("list_sensors | %d sensors returned | %.1fms", len(docs), (time.perf_counter() - t0) * 1000)
    return json.dumps(docs, indent=2)


# ── Tool 2: get_sensor_info ─────────────────────────────────────────────

@mcp.tool()
def get_sensor_info(sensor_id: str) -> str:
    """Get detailed metadata for a specific sensor.

    Args:
        sensor_id: The sensor identifier (e.g. 'greenhouse-temp-01').

    Returns:
        JSON object with sensor details, or an error if not found.
    """
    t0 = time.perf_counter()
    log.info("get_sensor_info | sensor_id=%r", sensor_id)
    doc = sensors_col.find_one({"sensor_id": sensor_id.strip()}, {"_id": 0})
    if not doc:
        ids = sensors_col.distinct("sensor_id")
        log.warning("get_sensor_info | not found: %r | %.1fms", sensor_id, (time.perf_counter() - t0) * 1000)
        return f"Sensor '{sensor_id}' not found. Available: {', '.join(ids)}"
    log.info("get_sensor_info | found %r (%s) | %.1fms", doc["name"], doc["type"], (time.perf_counter() - t0) * 1000)
    return json.dumps(doc, indent=2)


# ── Tool 3: get_latest_reading ──────────────────────────────────────────

@mcp.tool()
def get_latest_reading(sensor_id: str) -> str:
    """Get the most recent measurement for a sensor.

    Args:
        sensor_id: The sensor identifier.

    Returns:
        JSON object with the latest reading (timestamp, value, unit).
    """
    t0 = time.perf_counter()
    log.info("get_latest_reading | sensor_id=%r", sensor_id)
    doc = measurements_col.find_one(
        {"sensor_id": sensor_id.strip()},
        {"_id": 0},
        sort=[("timestamp", -1)],
    )
    if not doc:
        log.warning("get_latest_reading | no readings for %r | %.1fms", sensor_id, (time.perf_counter() - t0) * 1000)
        return f"No readings found for sensor '{sensor_id}'."
    sensor = sensors_col.find_one({"sensor_id": sensor_id.strip()}, {"_id": 0})
    doc["unit"] = sensor["unit"] if sensor else "unknown"
    log.info("get_latest_reading | %r = %s %s @ %s | %.1fms", sensor_id, doc["value"], doc["unit"], doc["timestamp"], (time.perf_counter() - t0) * 1000)
    return json.dumps(_serialize_doc(doc), indent=2)


# ── Tool 4: query_measurements ──────────────────────────────────────────

@mcp.tool()
def query_measurements(sensor_id: str, hours_back: int = 24, limit: int = 50) -> str:
    """Query historical measurements for a sensor within a time window.

    Args:
        sensor_id: The sensor identifier.
        hours_back: How many hours back to query (default 24, max 720).
        limit: Maximum number of results to return (default 50, max 200).

    Returns:
        JSON array of measurements sorted by time descending.
    """
    t0 = time.perf_counter()
    hours_back = max(1, min(int(hours_back), 720))
    limit = max(1, min(int(limit), 200))
    log.info("query_measurements | sensor_id=%r hours_back=%d limit=%d", sensor_id, hours_back, limit)
    cutoff = datetime.datetime.now(datetime.UTC) - datetime.timedelta(hours=hours_back)
    docs = list(measurements_col.find(
        {"sensor_id": sensor_id.strip(), "timestamp": {"$gte": cutoff}},
        {"_id": 0},
    ).sort("timestamp", -1).limit(limit))
    if not docs:
        log.info("query_measurements | no results for %r | %.1fms", sensor_id, (time.perf_counter() - t0) * 1000)
        return f"No measurements found for '{sensor_id}' in the last {hours_back} hours."
    log.info("query_measurements | %d rows returned | %.1fms", len(docs), (time.perf_counter() - t0) * 1000)
    return json.dumps([_serialize_doc(d) for d in docs], indent=2)


# ── Tool 5: aggregate_measurements ──────────────────────────────────────

@mcp.tool()
def aggregate_measurements(sensor_id: str, hours_back: int = 24) -> str:
    """Get aggregated statistics (min, max, avg, count) for a sensor over a time window.

    Args:
        sensor_id: The sensor identifier.
        hours_back: How many hours back to aggregate (default 24, max 720).

    Returns:
        JSON object with min, max, avg, count, and the sensor's unit.
    """
    t0 = time.perf_counter()
    hours_back = max(1, min(int(hours_back), 720))
    log.info("aggregate_measurements | sensor_id=%r hours_back=%d", sensor_id, hours_back)
    cutoff = datetime.datetime.now(datetime.UTC) - datetime.timedelta(hours=hours_back)
    pipeline = [
        {"$match": {"sensor_id": sensor_id.strip(), "timestamp": {"$gte": cutoff}}},
        {"$group": {
            "_id": None,
            "min": {"$min": "$value"},
            "max": {"$max": "$value"},
            "avg": {"$avg": "$value"},
            "count": {"$sum": 1},
            "first_ts": {"$min": "$timestamp"},
            "last_ts": {"$max": "$timestamp"},
        }},
    ]
    results = list(measurements_col.aggregate(pipeline))
    if not results:
        log.info("aggregate_measurements | no data for %r | %.1fms", sensor_id, (time.perf_counter() - t0) * 1000)
        return f"No measurements found for '{sensor_id}' in the last {hours_back} hours."
    r = results[0]
    r.pop("_id", None)
    r["sensor_id"] = sensor_id.strip()
    sensor = sensors_col.find_one({"sensor_id": sensor_id.strip()}, {"_id": 0})
    r["unit"] = sensor["unit"] if sensor else "unknown"
    r["avg"] = round(r["avg"], 2)
    r["first_ts"] = r["first_ts"].isoformat() + "Z"
    r["last_ts"] = r["last_ts"].isoformat() + "Z"
    log.info("aggregate_measurements | %r: avg=%.2f min=%.2f max=%.2f count=%d | %.1fms",
             sensor_id, r["avg"], r["min"], r["max"], r["count"], (time.perf_counter() - t0) * 1000)
    return json.dumps(r, indent=2)


# ── Tool 6: compare_sensors ─────────────────────────────────────────────

@mcp.tool()
def compare_sensors(sensor_ids: str, hours_back: int = 24) -> str:
    """Compare aggregated statistics across multiple sensors.

    Args:
        sensor_ids: Comma-separated sensor IDs (e.g. 'greenhouse-temp-01,warehouse-temp-01').
        hours_back: How many hours back to compare (default 24, max 720).

    Returns:
        JSON array with aggregated stats for each sensor.
    """
    t0 = time.perf_counter()
    hours_back = max(1, min(int(hours_back), 720))
    ids = [s.strip() for s in sensor_ids.split(",") if s.strip()]
    log.info("compare_sensors | sensors=%s hours_back=%d", ids, hours_back)
    if not ids:
        return "Error: provide at least one sensor_id."
    cutoff = datetime.datetime.now(datetime.UTC) - datetime.timedelta(hours=hours_back)
    results = []
    for sid in ids:
        pipeline = [
            {"$match": {"sensor_id": sid, "timestamp": {"$gte": cutoff}}},
            {"$group": {
                "_id": None,
                "min": {"$min": "$value"},
                "max": {"$max": "$value"},
                "avg": {"$avg": "$value"},
                "count": {"$sum": 1},
            }},
        ]
        agg = list(measurements_col.aggregate(pipeline))
        sensor = sensors_col.find_one({"sensor_id": sid}, {"_id": 0})
        if agg:
            r = agg[0]
            r.pop("_id", None)
            r["sensor_id"] = sid
            r["unit"] = sensor["unit"] if sensor else "unknown"
            r["avg"] = round(r["avg"], 2)
            results.append(r)
        else:
            results.append({"sensor_id": sid, "error": "no data"})
    log.info("compare_sensors | %d sensors compared | %.1fms", len(ids), (time.perf_counter() - t0) * 1000)
    return json.dumps(results, indent=2)


# ── Tool 7: detect_anomalies ────────────────────────────────────────────

@mcp.tool()
def detect_anomalies(sensor_id: str, hours_back: int = 168) -> str:
    """Find anomalous readings for a sensor (flagged measurements outside normal range).

    Args:
        sensor_id: The sensor identifier.
        hours_back: How many hours back to search (default 168 = 7 days, max 720).

    Returns:
        JSON array of anomalous readings with timestamps and values.
    """
    t0 = time.perf_counter()
    hours_back = max(1, min(int(hours_back), 720))
    log.info("detect_anomalies | sensor_id=%r hours_back=%d", sensor_id, hours_back)
    cutoff = datetime.datetime.now(datetime.UTC) - datetime.timedelta(hours=hours_back)
    docs = list(measurements_col.find(
        {"sensor_id": sensor_id.strip(), "timestamp": {"$gte": cutoff}, "anomaly": True},
        {"_id": 0},
    ).sort("timestamp", -1))
    sensor = sensors_col.find_one({"sensor_id": sensor_id.strip()}, {"_id": 0})
    unit = sensor["unit"] if sensor else "unknown"
    if not docs:
        log.info("detect_anomalies | no anomalies for %r | %.1fms", sensor_id, (time.perf_counter() - t0) * 1000)
        return f"No anomalies found for '{sensor_id}' in the last {hours_back} hours."
    for d in docs:
        d["unit"] = unit
    log.info("detect_anomalies | %d anomalies found for %r | %.1fms", len(docs), sensor_id, (time.perf_counter() - t0) * 1000)
    return json.dumps([_serialize_doc(d) for d in docs], indent=2)


# ── Tool 8: get_sensor_summary ──────────────────────────────────────────

@mcp.tool()
def get_sensor_summary(location: str = "") -> str:
    """Get a summary of all sensor activity: latest reading + 24h stats per sensor.

    Args:
        location: Filter by location (empty for all).

    Returns:
        JSON array with each sensor's latest value and 24h aggregated stats.
    """
    t0 = time.perf_counter()
    log.info("get_sensor_summary | location=%r", location or "(all)")
    sensor_query = {}
    if location.strip():
        sensor_query["location"] = location.strip().lower()
    sensor_docs = list(sensors_col.find(sensor_query, {"_id": 0}))
    if not sensor_docs:
        log.info("get_sensor_summary | no sensors found | %.1fms", (time.perf_counter() - t0) * 1000)
        return "No sensors found."

    cutoff = datetime.datetime.now(datetime.UTC) - datetime.timedelta(hours=24)
    summaries = []
    for s in sensor_docs:
        sid = s["sensor_id"]
        # Latest reading
        latest = measurements_col.find_one(
            {"sensor_id": sid}, {"_id": 0}, sort=[("timestamp", -1)]
        )
        # 24h aggregation
        pipeline = [
            {"$match": {"sensor_id": sid, "timestamp": {"$gte": cutoff}}},
            {"$group": {
                "_id": None,
                "min_24h": {"$min": "$value"},
                "max_24h": {"$max": "$value"},
                "avg_24h": {"$avg": "$value"},
                "count_24h": {"$sum": 1},
            }},
        ]
        agg = list(measurements_col.aggregate(pipeline))
        entry = {
            "sensor_id": sid,
            "name": s["name"],
            "type": s["type"],
            "unit": s["unit"],
            "location": s["location"],
        }
        if latest:
            entry["latest_value"] = latest["value"]
            entry["latest_timestamp"] = latest["timestamp"].isoformat() + "Z"
        if agg:
            a = agg[0]
            entry["avg_24h"] = round(a["avg_24h"], 2)
            entry["min_24h"] = a["min_24h"]
            entry["max_24h"] = a["max_24h"]
            entry["readings_24h"] = a["count_24h"]
        summaries.append(entry)
    log.info("get_sensor_summary | %d sensors summarized | %.1fms", len(summaries), (time.perf_counter() - t0) * 1000)
    return json.dumps(summaries, indent=2)


# =============================================================================
# OpenAPI spec (served at /openapi.json and /docs)
# =============================================================================

from starlette.requests import Request
from starlette.responses import JSONResponse, HTMLResponse

OPENAPI_SPEC = {
    "openapi": "3.1.0",
    "info": {
        "title": "IoT Sensor MCP Server",
        "version": "1.0.0",
        "description": (
            "MCP server exposing IoT sensor monitoring tools backed by MongoDB.\n\n"
            "**Transport:** MCP Streamable HTTP at `/mcp`\n\n"
            "This spec documents the tools available via the Model Context Protocol. "
            "Clients connect using an MCP SDK (e.g. `fastmcp.Client`, `pydantic-ai "
            "MCPServerStreamableHTTP`) -- the paths below describe each tool's semantics, "
            "not REST endpoints."
        ),
    },
    "servers": [
        {"url": "http://localhost:8001", "description": "Local Docker"},
    ],
    "tags": [
        {"name": "Sensor Discovery", "description": "List and inspect sensor metadata"},
        {"name": "Readings", "description": "Retrieve live and historical measurements"},
        {"name": "Analytics", "description": "Aggregation, comparison, and anomaly detection"},
    ],
    "paths": {
        "/tool/list_sensors": {
            "post": {
                "operationId": "list_sensors",
                "tags": ["Sensor Discovery"],
                "summary": "List all available IoT sensors",
                "description": "List all IoT sensors, optionally filtered by location. Returns sensor metadata including sensor_id, name, type, unit, and location.",
                "requestBody": {
                    "required": True,
                    "content": {"application/json": {"schema": {"$ref": "#/components/schemas/ListSensorsInput"}}},
                },
                "responses": {
                    "200": {
                        "description": "JSON array of sensor metadata",
                        "content": {"application/json": {"schema": {"type": "array", "items": {"$ref": "#/components/schemas/Sensor"}}}},
                    },
                },
            },
        },
        "/tool/get_sensor_info": {
            "post": {
                "operationId": "get_sensor_info",
                "tags": ["Sensor Discovery"],
                "summary": "Get detailed metadata for a specific sensor",
                "description": "Returns full metadata for a single sensor identified by sensor_id.",
                "requestBody": {
                    "required": True,
                    "content": {"application/json": {"schema": {"$ref": "#/components/schemas/SensorIdInput"}}},
                },
                "responses": {
                    "200": {
                        "description": "Sensor metadata object",
                        "content": {"application/json": {"schema": {"$ref": "#/components/schemas/Sensor"}}},
                    },
                },
            },
        },
        "/tool/get_latest_reading": {
            "post": {
                "operationId": "get_latest_reading",
                "tags": ["Readings"],
                "summary": "Get the most recent measurement for a sensor",
                "description": "Returns the single most recent measurement for the given sensor, including timestamp, value, and unit.",
                "requestBody": {
                    "required": True,
                    "content": {"application/json": {"schema": {"$ref": "#/components/schemas/SensorIdInput"}}},
                },
                "responses": {
                    "200": {
                        "description": "Latest measurement",
                        "content": {"application/json": {"schema": {"$ref": "#/components/schemas/Measurement"}}},
                    },
                },
            },
        },
        "/tool/query_measurements": {
            "post": {
                "operationId": "query_measurements",
                "tags": ["Readings"],
                "summary": "Query historical measurements for a sensor",
                "description": "Returns up to `limit` measurements within the last `hours_back` hours, sorted by time descending.",
                "requestBody": {
                    "required": True,
                    "content": {"application/json": {"schema": {"$ref": "#/components/schemas/QueryMeasurementsInput"}}},
                },
                "responses": {
                    "200": {
                        "description": "Array of measurements",
                        "content": {"application/json": {"schema": {"type": "array", "items": {"$ref": "#/components/schemas/Measurement"}}}},
                    },
                },
            },
        },
        "/tool/aggregate_measurements": {
            "post": {
                "operationId": "aggregate_measurements",
                "tags": ["Analytics"],
                "summary": "Get aggregated statistics for a sensor",
                "description": "Computes min, max, average, and count over the last `hours_back` hours for the given sensor.",
                "requestBody": {
                    "required": True,
                    "content": {"application/json": {"schema": {"$ref": "#/components/schemas/AggregateInput"}}},
                },
                "responses": {
                    "200": {
                        "description": "Aggregated statistics",
                        "content": {"application/json": {"schema": {"$ref": "#/components/schemas/AggregateResult"}}},
                    },
                },
            },
        },
        "/tool/compare_sensors": {
            "post": {
                "operationId": "compare_sensors",
                "tags": ["Analytics"],
                "summary": "Compare aggregated statistics across multiple sensors",
                "description": "Returns side-by-side min/max/avg stats for each sensor in the comma-separated list.",
                "requestBody": {
                    "required": True,
                    "content": {"application/json": {"schema": {"$ref": "#/components/schemas/CompareSensorsInput"}}},
                },
                "responses": {
                    "200": {
                        "description": "Array of per-sensor aggregated stats",
                        "content": {"application/json": {"schema": {"type": "array", "items": {"$ref": "#/components/schemas/AggregateResult"}}}},
                    },
                },
            },
        },
        "/tool/detect_anomalies": {
            "post": {
                "operationId": "detect_anomalies",
                "tags": ["Analytics"],
                "summary": "Find anomalous readings for a sensor",
                "description": "Returns measurements flagged as anomalous (outside normal range) within the last `hours_back` hours.",
                "requestBody": {
                    "required": True,
                    "content": {"application/json": {"schema": {"$ref": "#/components/schemas/DetectAnomaliesInput"}}},
                },
                "responses": {
                    "200": {
                        "description": "Array of anomalous readings",
                        "content": {"application/json": {"schema": {"type": "array", "items": {"$ref": "#/components/schemas/Measurement"}}}},
                    },
                },
            },
        },
        "/tool/get_sensor_summary": {
            "post": {
                "operationId": "get_sensor_summary",
                "tags": ["Analytics"],
                "summary": "Get activity summary for all sensors",
                "description": "Returns each sensor's latest reading and 24-hour aggregated stats, optionally filtered by location.",
                "requestBody": {
                    "required": True,
                    "content": {"application/json": {"schema": {"$ref": "#/components/schemas/ListSensorsInput"}}},
                },
                "responses": {
                    "200": {
                        "description": "Array of per-sensor summaries",
                        "content": {"application/json": {"schema": {"type": "array", "items": {"$ref": "#/components/schemas/SensorSummary"}}}},
                    },
                },
            },
        },
    },
    "components": {
        "schemas": {
            "ListSensorsInput": {
                "type": "object",
                "properties": {
                    "location": {
                        "type": "string",
                        "description": "Filter by location (greenhouse, warehouse, rooftop, server_room). Empty for all.",
                        "default": "",
                        "enum": ["", "greenhouse", "warehouse", "rooftop", "server_room"],
                    },
                },
            },
            "SensorIdInput": {
                "type": "object",
                "required": ["sensor_id"],
                "properties": {
                    "sensor_id": {
                        "type": "string",
                        "description": "The sensor identifier",
                        "example": "greenhouse-temp-01",
                    },
                },
            },
            "QueryMeasurementsInput": {
                "type": "object",
                "required": ["sensor_id"],
                "properties": {
                    "sensor_id": {"type": "string", "description": "The sensor identifier", "example": "greenhouse-temp-01"},
                    "hours_back": {"type": "integer", "description": "How many hours back to query", "default": 24, "minimum": 1, "maximum": 720},
                    "limit": {"type": "integer", "description": "Maximum number of results", "default": 50, "minimum": 1, "maximum": 200},
                },
            },
            "AggregateInput": {
                "type": "object",
                "required": ["sensor_id"],
                "properties": {
                    "sensor_id": {"type": "string", "description": "The sensor identifier", "example": "serverroom-temp-01"},
                    "hours_back": {"type": "integer", "description": "How many hours back to aggregate", "default": 24, "minimum": 1, "maximum": 720},
                },
            },
            "CompareSensorsInput": {
                "type": "object",
                "required": ["sensor_ids"],
                "properties": {
                    "sensor_ids": {"type": "string", "description": "Comma-separated sensor IDs", "example": "greenhouse-humidity-01,warehouse-humidity-01"},
                    "hours_back": {"type": "integer", "description": "How many hours back to compare", "default": 24, "minimum": 1, "maximum": 720},
                },
            },
            "DetectAnomaliesInput": {
                "type": "object",
                "required": ["sensor_id"],
                "properties": {
                    "sensor_id": {"type": "string", "description": "The sensor identifier", "example": "greenhouse-temp-01"},
                    "hours_back": {"type": "integer", "description": "How many hours back to search", "default": 168, "minimum": 1, "maximum": 720},
                },
            },
            "Sensor": {
                "type": "object",
                "properties": {
                    "sensor_id": {"type": "string", "example": "greenhouse-temp-01"},
                    "name": {"type": "string", "example": "Greenhouse Temperature A"},
                    "type": {"type": "string", "example": "temperature"},
                    "unit": {"type": "string", "example": "celsius"},
                    "location": {"type": "string", "example": "greenhouse"},
                    "installed_date": {"type": "string", "example": "2025-01-15"},
                    "status": {"type": "string", "example": "active"},
                },
            },
            "Measurement": {
                "type": "object",
                "properties": {
                    "sensor_id": {"type": "string", "example": "greenhouse-temp-01"},
                    "timestamp": {"type": "string", "format": "date-time", "example": "2026-04-09T12:30:00Z"},
                    "value": {"type": "number", "example": 24.5},
                    "unit": {"type": "string", "example": "celsius"},
                    "anomaly": {"type": "boolean", "example": False},
                },
            },
            "AggregateResult": {
                "type": "object",
                "properties": {
                    "sensor_id": {"type": "string", "example": "greenhouse-temp-01"},
                    "min": {"type": "number", "example": 18.3},
                    "max": {"type": "number", "example": 31.7},
                    "avg": {"type": "number", "example": 24.52},
                    "count": {"type": "integer", "example": 96},
                    "unit": {"type": "string", "example": "celsius"},
                    "first_ts": {"type": "string", "format": "date-time"},
                    "last_ts": {"type": "string", "format": "date-time"},
                },
            },
            "SensorSummary": {
                "type": "object",
                "properties": {
                    "sensor_id": {"type": "string"},
                    "name": {"type": "string"},
                    "type": {"type": "string"},
                    "unit": {"type": "string"},
                    "location": {"type": "string"},
                    "latest_value": {"type": "number"},
                    "latest_timestamp": {"type": "string", "format": "date-time"},
                    "avg_24h": {"type": "number"},
                    "min_24h": {"type": "number"},
                    "max_24h": {"type": "number"},
                    "readings_24h": {"type": "integer"},
                },
            },
        },
    },
}


@mcp.custom_route("/openapi.json", methods=["GET"])
async def openapi_json(request: Request) -> JSONResponse:
    """Serve the OpenAPI 3.1 specification."""
    return JSONResponse(OPENAPI_SPEC)


@mcp.custom_route("/docs", methods=["GET"])
async def swagger_ui(request: Request) -> HTMLResponse:
    """Serve Swagger UI for interactive API documentation."""
    return HTMLResponse("""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <title>IoT Sensor MCP Server — API Docs</title>
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/swagger-ui-dist@5/swagger-ui.css">
</head>
<body>
  <div id="swagger-ui"></div>
  <script src="https://cdn.jsdelivr.net/npm/swagger-ui-dist@5/swagger-ui-bundle.js"></script>
  <script>
    SwaggerUIBundle({
      url: '/openapi.json',
      dom_id: '#swagger-ui',
      presets: [SwaggerUIBundle.presets.apis, SwaggerUIBundle.SwaggerUIStandalonePreset],
      layout: 'BaseLayout',
    });
  </script>
</body>
</html>""")


# =============================================================================
# Entrypoint
# =============================================================================

if __name__ == "__main__":
    seed_database()
    port = int(os.getenv("MCP_PORT", "8001"))
    print(f"[mcp] Starting IoT Sensor MCP server on port {port}...")
    mcp.run(transport="streamable-http", host="0.0.0.0", port=port)
