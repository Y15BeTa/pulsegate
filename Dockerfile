# ModelScope Studio / Docker deployment image for PulseGate interactive demo
FROM python:3.11-slim

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY src ./src

RUN pip install --no-cache-dir .

EXPOSE 7860

CMD ["uvicorn", "pulsegate.web:app", "--host", "0.0.0.0", "--port", "7860"]
