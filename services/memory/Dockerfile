# Depends on libs/text-similarity (shared with services/window-buffer),
# so the build context is the repo root, not this directory alone.
FROM python:3.12-slim

# Without this, stdout is fully buffered whenever it isn't a real
# terminal (e.g. piped through `docker compose run ... | tail`, or
# `docker logs` on a detached container) -- found the hard way, running
# a real ~30-minute batch evaluation with zero visible progress output
# until the process exited. Applies to every command this image runs.
ENV PYTHONUNBUFFERED=1

WORKDIR /app

COPY libs/text-similarity ./libs/text-similarity
COPY services/memory/pyproject.toml ./services/memory/pyproject.toml
COPY services/memory/constraints.txt ./services/memory/constraints.txt
COPY services/memory/memory ./services/memory/memory
COPY services/memory/tests ./services/memory/tests
# tests/test_ledger.py loads the cost script by path.
COPY scripts/cost.py ./scripts/cost.py

RUN pip install --no-cache-dir -c ./services/memory/constraints.txt -e ./libs/text-similarity \
    && pip install --no-cache-dir -c ./services/memory/constraints.txt -e "./services/memory[dev]"

WORKDIR /app/services/memory
CMD ["pytest", "-v"]
