#!/usr/bin/env bash
set -euo pipefail

: "${ORACLE_API_KEY:?Set ORACLE_API_KEY before starting the oracle service}"
python -m uvicorn verl.services.gemini_service:app --host 127.0.0.1 --port "${ORACLE_SERVICE_PORT:-8888}"
