#!/bin/bash
# Create the n8n database if it doesn't exist.
# This script runs automatically on first PostgreSQL startup via
# docker-entrypoint-initdb.d/.
set -e
psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" <<-EOSQL
    SELECT 'CREATE DATABASE n8n'
    WHERE NOT EXISTS (SELECT FROM pg_database WHERE datname = 'n8n')\gexec
EOSQL
