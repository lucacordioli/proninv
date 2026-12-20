FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml constraints.txt ./
COPY text_similarity ./text_similarity
COPY tests ./tests

RUN pip install --no-cache-dir -c constraints.txt -e ".[dev]"

CMD ["pytest", "-v"]
