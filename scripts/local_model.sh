#!/bin/sh
set -eu
if [ "$(uname -s)" != Darwin ] || [ "$(uname -m)" != arm64 ]; then
  echo 'This optional launcher is for Apple Silicon. Use an OpenAI-compatible Ollama/llama.cpp server elsewhere.' >&2
  exit 1
fi
model_env="${PULSEGATE_LOCAL_ENV:-$HOME/.cache/pulsegate/local-llm-env}"
if [ ! -x "$model_env/bin/mlx_lm.server" ]; then
  uv venv "$model_env" --python 3.12
  uv pip install --python "$model_env/bin/python" 'mlx-lm==0.32.2'
fi
# MLX downloads this public model to its normal external cache on first use.
exec "$model_env/bin/mlx_lm.server" --model "${PULSEGATE_LOCAL_MODEL:-mlx-community/Qwen2.5-0.5B-Instruct-4bit}" \
  --host 127.0.0.1 --port 8081 --decode-concurrency 1 --prompt-concurrency 1 \
  --prompt-cache-size 1 --max-tokens 256 --log-level WARNING
