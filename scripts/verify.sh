#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
uv run --frozen --extra dev pytest -q
uv run --frozen pulsegate eval --check --output-dir "${1:-eval_outputs/verified}"
uv build
