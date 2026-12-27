FROM python:3.13-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HOME=/tmp

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 1000 phase2 \
    && useradd --uid 1000 --gid phase2 --no-create-home phase2

# Install the same Torch version as the local app, using the CPU-only wheel.
COPY simulation/pipeline/requirements.txt /tmp/requirements.txt
RUN torch_requirement="$(sed -n '/^torch==/p' /tmp/requirements.txt | tr -d '\r')" \
    && test -n "$torch_requirement" \
    && python -m pip install --no-cache-dir "$torch_requirement" --index-url https://download.pytorch.org/whl/cpu \
    && python -m pip install --no-cache-dir --only-binary=:all: -r /tmp/requirements.txt \
    && python -m pip check

# .dockerignore admits only application source and the required static assets.
COPY --chown=1000:1000 simulation/pipeline/ /app/simulation/pipeline/

ARG PHASE2_VERSION=development
ENV PHASE2_VERSION=${PHASE2_VERSION}
LABEL org.opencontainers.image.revision=${PHASE2_VERSION}

USER 1000:1000
EXPOSE 18765

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:18765/api/health', timeout=3).close()"

ENTRYPOINT ["python", "-B", "simulation/pipeline/run.py", "serve"]
CMD ["--host", "0.0.0.0", "--port", "18765", "--real-data", "/data/instrument", "--output", "/data/results"]
