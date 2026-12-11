#!/bin/bash
# =============================================================================
# n8n Credential Setup Script
# Creates Ollama credential automatically via n8n's REST API.
# Run this ONCE after first n8n login.
#
# Prerequisites:
#   1. n8n is running (docker compose up -d)
#   2. You've created an n8n account at http://localhost:5678
#   3. Get your n8n API key: Settings > API > Create API Key
#
# Usage:
#   ./n8n/setup_credentials.sh <your-n8n-api-key>
# =============================================================================

set -e

N8N_URL="http://localhost:5678"
API_KEY="${1:?Usage: $0 <n8n-api-key>}"

echo "Creating Ollama credential in n8n..."
curl -s -X POST "$N8N_URL/api/v1/credentials" \
  -H "Content-Type: application/json" \
  -H "X-N8N-API-KEY: $API_KEY" \
  -d '{
    "name": "Ollama (http://ollama:11434)",
    "type": "ollamaApi",
    "data": {
      "baseUrl": "http://ollama:11434"
    }
  }' | python -m json.tool 2>/dev/null || echo "(raw response above)"

echo ""
echo "Done! Now import workflows from n8n/workflows/ and select this credential on Ollama nodes."
