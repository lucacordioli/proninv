# Depends on services/memory (which depends on libs/text-similarity), so
# this build's context is the repo root (see docker-compose.yml:
# build.context: ../..).
FROM python:3.12-slim

WORKDIR /app

COPY libs/text-similarity ./libs/text-similarity
COPY services/memory/pyproject.toml ./services/memory/pyproject.toml
COPY services/memory/memory ./services/memory/memory
COPY services/memory-api/pyproject.toml ./services/memory-api/pyproject.toml
COPY services/memory-api/constraints.txt ./services/memory-api/constraints.txt
COPY services/memory-api/memory_api ./services/memory-api/memory_api
COPY services/memory-api/tests ./services/memory-api/tests

RUN pip install --no-cache-dir -c ./services/memory-api/constraints.txt -e ./libs/text-similarity \
    && pip install --no-cache-dir -c ./services/memory-api/constraints.txt -e ./services/memory \
    && pip install --no-cache-dir -c ./services/memory-api/constraints.txt -e "./services/memory-api[dev]"

WORKDIR /app/services/memory-api
CMD ["pytest", "-v"]
