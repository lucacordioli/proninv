# The freeze check (test_core_freeze.py) hashes the frozen core, which spans
# several packages, so its build context is the repo root. It imports nothing
# from any package -- it only reads files -- so no package is installed here,
# which is also what keeps it fast.
FROM python:3.12-slim

WORKDIR /app

COPY libs ./libs
COPY services ./services
COPY tests ./tests
# The core is more than services/: the app's sources and UI, its view
# contract, and the manifest tool with the manifest.
COPY apps/proninv/src ./apps/proninv/src
COPY apps/proninv/ui ./apps/proninv/ui
COPY apps/proninv/tests/ui ./apps/proninv/tests/ui
COPY experiments/architectural-validation ./experiments/architectural-validation

RUN pip install --no-cache-dir -c tests/constraints.txt pytest

WORKDIR /app/tests
ENV PYTHONPATH=/app/tests
CMD ["pytest", "-v"]
