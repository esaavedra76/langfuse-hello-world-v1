"""
Lab 09 - MCP Server (IoT Sensor Data)

The MCP server now runs as a Docker container backed by MongoDB.

Server code:     ../../mcp_server/server.py
Dockerfile:      ../../mcp_server/Dockerfile
Docker Compose:  ../../docker-compose.yml  (mcp-server + mongodb services)

Start with:      docker compose up -d mcp-server mongodb
Endpoint:        http://localhost:8001/mcp  (streamable HTTP)

Tools exposed:
  - list_sensors        — list IoT sensors by location
  - get_sensor_info     — get metadata for a sensor
  - get_latest_reading  — most recent measurement
  - query_measurements  — historical measurements over a time window
  - aggregate_measurements — min/max/avg stats over a time window
  - compare_sensors     — compare stats across multiple sensors
  - detect_anomalies    — find flagged anomalous readings
  - get_sensor_summary  — location-wide activity summary

To run locally without Docker (requires MongoDB on localhost:27017):
    cd ../../mcp_server && python server.py
"""
