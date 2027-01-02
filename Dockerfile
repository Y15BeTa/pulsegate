# ModelScope Studio / Docker deployment image for PulseGate interactive demo
FROM python:3.11-slim

WORKDIR /app
ENV PULSEGATE_PUBLIC_DEMO=1 MPLCONFIGDIR=/tmp/matplotlib PYTHONDONTWRITEBYTECODE=1 PATH="/app/.venv/bin:$PATH"

COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src ./src

RUN pip install --no-cache-dir uv && uv sync --frozen --no-dev
RUN useradd --create-home --uid 1000 demo && chown -R demo:demo /app
USER demo

EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/healthz')"

CMD ["uvicorn", "pulsegate.web:app", "--host", "0.0.0.0", "--port", "7860", "--proxy-headers", "--forwarded-allow-ips=*"]
