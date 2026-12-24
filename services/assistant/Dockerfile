# The assistant depends on no other package in this repo -- it reaches
# memory only over HTTP through the Memory API (architecture.md section 6:
# "the only way in or out"). So unlike window-buffer/memory-api, this
# build's context is the service's own directory, not the repo root.
FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml ./pyproject.toml
COPY constraints.txt ./constraints.txt
COPY assistant ./assistant
COPY tests ./tests
# Extensions (capabilities and initiative policies from outside the package,
# assistant/extension_api.py): named in ASSISTANT_EXTENSIONS as
# `extensions.<module>`, so the folder that holds them is on the import path.
COPY extensions ./extensions
ENV PYTHONPATH=/app

RUN pip install --no-cache-dir -c constraints.txt -e ".[dev]"

# A real run with no output until the end is indistinguishable from a
# hang -- learned in services/memory, applies just as much to a daemon.
ENV PYTHONUNBUFFERED=1

CMD ["pytest", "-v"]
