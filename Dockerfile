# --- build stage: resolve and build wheels once, with compilers available -----------------
FROM python:3.12-slim AS build
ENV PIP_NO_CACHE_DIR=1
WORKDIR /build
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip wheel --wheel-dir /wheels torch --index-url https://download.pytorch.org/whl/cpu \
 && pip wheel --wheel-dir /wheels ".[tracking]"

# --- runtime stage: no build tooling, non-root, models cached in a volume -----------------
FROM python:3.12-slim
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 HF_HOME=/models
COPY --from=build /wheels /wheels
RUN pip install --no-index --find-links /wheels icdcoder[tracking] && rm -rf /wheels \
 && useradd -m app && mkdir -p /models /srv/artifacts && chown -R app /models /srv
WORKDIR /srv
COPY --chown=app artifacts ./artifacts
USER app
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "icdcoder.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
