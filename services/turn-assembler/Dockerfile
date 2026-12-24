# Turn assembler: talks to screenpipe's HTTP API only. No Rust toolchain,
# no database driver — just an HTTP client and pydantic models.
FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml constraints.txt ./
COPY turn_assembler ./turn_assembler
COPY tests ./tests

RUN pip install --no-cache-dir -c constraints.txt -e ".[dev]"

CMD ["pytest", "-v"]
