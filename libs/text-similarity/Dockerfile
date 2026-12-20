FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml ./
COPY text_similarity ./text_similarity
COPY tests ./tests

RUN pip install --no-cache-dir -e ".[dev]"

CMD ["pytest", "-v"]
