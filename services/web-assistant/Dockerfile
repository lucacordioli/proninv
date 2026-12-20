# The web instance imports the frozen core of ProNInv (services/assistant) and,
# in its tests, the lifecycle rules of the first validation
# (services/assistant/validation) and the card of the desktop app
# (apps/proninv/ui). So the build context is the repository root (AGENTS.md,
# "cross-package dependencies").
FROM python:3.12-slim

WORKDIR /app

# The core, installed as the package it is (its own Dockerfile does the same).
COPY services/web-assistant/constraints.txt /constraints.txt
COPY services/assistant/pyproject.toml /core/pyproject.toml
COPY services/assistant/assistant /core/assistant
RUN pip install --no-cache-dir -c /constraints.txt -e "/core[dev]"

COPY services/web-assistant/pyproject.toml ./pyproject.toml
COPY services/web-assistant/web_assistant ./web_assistant
RUN pip install --no-cache-dir -c /constraints.txt -e ".[dev]"
# A real browser for the scenario tests: Chromium and what it needs, nothing else.
RUN apt-get update && apt-get install -y --no-install-recommends libatomic1 && rm -rf /var/lib/apt/lists/* \
    && python -m playwright install --with-deps chromium

COPY services/web-assistant/fixture_site ./fixture_site
COPY services/web-assistant/tests ./tests
COPY services/web-assistant/web_validation ./web_validation

ENV PYTHONPATH=/app:/core
ENV PYTHONUNBUFFERED=1

CMD ["python", "-m", "pytest", "-q"]
