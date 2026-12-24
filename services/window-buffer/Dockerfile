# Window buffer imports turn_assembler AND text_similarity (shared with
# services/memory) as libraries, so this build's context is the repo
# root (see docker-compose.yml: build.context: ../..), not just
# services/ — libs/ is a sibling of services/, not inside it.
FROM python:3.12-slim

WORKDIR /app

COPY libs/text-similarity ./libs/text-similarity
COPY services/turn-assembler ./services/turn-assembler
COPY services/window-buffer/pyproject.toml ./services/window-buffer/pyproject.toml
COPY services/window-buffer/constraints.txt ./services/window-buffer/constraints.txt
COPY services/window-buffer/window_buffer ./services/window-buffer/window_buffer
COPY services/window-buffer/tests ./services/window-buffer/tests

RUN pip install --no-cache-dir -c ./services/window-buffer/constraints.txt -e ./libs/text-similarity \
    && pip install --no-cache-dir -c ./services/window-buffer/constraints.txt -e ./services/turn-assembler \
    && pip install --no-cache-dir -c ./services/window-buffer/constraints.txt -e "./services/window-buffer[dev]"

WORKDIR /app/services/window-buffer
CMD ["pytest", "-v"]
