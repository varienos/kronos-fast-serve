# kronos-fast-serve — Offline FastAPI + CPU PyTorch microservice for Kronos.
# Weights are baked at build time (download_models.py) so the running container
# needs zero network access. Pass --build-arg KRONOS_DOWNLOAD_MODELS=mini,small
# to bake a smaller subset of models.

FROM python:3.12-slim AS runtime

ARG KRONOS_DOWNLOAD_MODELS=mini,small,base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/models

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends tini \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY validation.py download_models.py ./
RUN KRONOS_DOWNLOAD_MODELS="${KRONOS_DOWNLOAD_MODELS}" python download_models.py

# Offline from here on: any missing weight fails loudly instead of hitting the network.
# KRONOS_AVAILABLE_MODELS matches the baked subset (also written to /models/available_models.json).
ENV HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    KRONOS_AVAILABLE_MODELS=${KRONOS_DOWNLOAD_MODELS}

COPY model ./model
COPY gate.py forecaster.py fast_inference.py main.py parity_check.py benchmark.py test_fast_inference.py test_main.py ./

# Verify KV-cache parity and contract invariants on this exact torch build.
RUN python test_fast_inference.py --require-torch && python test_main.py --require-forecaster

RUN groupadd -r kronos \
    && useradd -r -m -d /home/kronos -g kronos kronos \
    && chown -R kronos:kronos /home/kronos \
    && chmod -R a+rX /models
ENV HOME=/home/kronos

USER kronos

EXPOSE 8000

HEALTHCHECK --interval=20s --timeout=5s --start-period=30s --retries=3 \
  CMD ["python", "-c", "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"]

ENTRYPOINT ["tini", "--"]
CMD ["uvicorn", "main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
