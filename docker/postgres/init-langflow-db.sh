#!/bin/bash
# Creates the "langflow" database alongside the default "postgres" database.
# Mounted into /docker-entrypoint-initdb.d/ so it runs on first boot only.
set -e

psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" <<-EOSQL
    CREATE DATABASE langflow;
EOSQL
