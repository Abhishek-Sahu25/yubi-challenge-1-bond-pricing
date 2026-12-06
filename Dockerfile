# Reproducible image: exact interpreter tag + a fully pinned dependency closure (no ranges, no extras).
# If the tag is unavailable on your registry mirror, override it:  docker build --build-arg PY_IMAGE=python:3.12-slim .
ARG PY_IMAGE=python:3.12.8-slim-bookworm
FROM ${PY_IMAGE}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src

WORKDIR /app

# Dependencies first (better layer caching). --no-deps makes an incomplete pin list fail the BUILD,
# and `pip check` verifies the pinned set is mutually consistent.
COPY requirements.txt requirements-dev.txt ./
RUN pip install --no-deps -r requirements-dev.txt && pip check

COPY pyproject.toml Makefile Dockerfile ./
COPY src ./src
COPY tests ./tests
COPY data ./data

# Run as an unprivileged user; /app must be writable for out/, .pytest_cache and .hypothesis.
RUN useradd --create-home --uid 10001 app && mkdir -p /app/out && chown -R app:app /app
USER app

# Default: the end-to-end demo on the bundled sample data (a few seconds).
#   docker run --rm IMAGE                         -> end-to-end run with invariant checks
#   docker run --rm IMAGE python -m pytest        -> full test suite
#   docker run --rm IMAGE python -m bondpricer.bench  -> benchmark on the host machine
CMD ["python", "-m", "bondpricer.demo", "--out-dir", "out"]
