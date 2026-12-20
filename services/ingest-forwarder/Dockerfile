# Ingest forwarder imports window_buffer (which imports turn_assembler
# AND libs/text-similarity), so this build's context is the repo root
# (see docker-compose.yml: build.context: ../..), not just services/.
FROM python:3.12-slim

WORKDIR /app

COPY libs/text-similarity ./libs/text-similarity
COPY services/turn-assembler ./services/turn-assembler
COPY services/window-buffer/pyproject.toml ./services/window-buffer/pyproject.toml
COPY services/window-buffer/window_buffer ./services/window-buffer/window_buffer
COPY services/ingest-forwarder/pyproject.toml ./services/ingest-forwarder/pyproject.toml
COPY services/ingest-forwarder/constraints.txt ./services/ingest-forwarder/constraints.txt
COPY services/ingest-forwarder/forwarder ./services/ingest-forwarder/forwarder
COPY services/ingest-forwarder/tests ./services/ingest-forwarder/tests

RUN pip install --no-cache-dir -c ./services/ingest-forwarder/constraints.txt -e ./libs/text-similarity \
    && pip install --no-cache-dir -c ./services/ingest-forwarder/constraints.txt -e ./services/turn-assembler \
    && pip install --no-cache-dir -c ./services/ingest-forwarder/constraints.txt -e ./services/window-buffer \
    && pip install --no-cache-dir -c ./services/ingest-forwarder/constraints.txt -e "./services/ingest-forwarder[dev]"

WORKDIR /app/services/ingest-forwarder
CMD ["pytest", "-v"]
