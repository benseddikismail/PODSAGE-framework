#!/usr/bin/env bash
# Start PODSAGE on http://localhost:8000
set -euo pipefail
cd "$(dirname "$0")"
if [ ! -d .venv ]; then
  if command -v uv >/dev/null; then uv venv --python 3.11 .venv; else python3 -m venv .venv; fi
  if command -v uv >/dev/null; then
    uv pip install --python .venv/bin/python -r requirements.txt -r requirements-audio.txt
  else
    .venv/bin/pip install -r requirements.txt -r requirements-audio.txt
  fi
fi
[ -f .env ] && set -a && . ./.env && set +a
exec .venv/bin/uvicorn podsage.api:app --host 127.0.0.1 --port "${PORT:-8000}"
