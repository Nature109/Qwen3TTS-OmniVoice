# Orchestrator container — CPU only, no ML dependencies.
#
# This service is pure FastAPI + httpx + redis, so the image is a
# thin python-slim layer and builds in seconds.
#
# Build context: the repo root (voice-design-research/), not docker/.
#     docker build -f docker/orchestrator.Dockerfile -t vdr-orchestrator .

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY services/orchestrator/requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt

COPY shared/ /app/shared/
COPY services/__init__.py /app/services/__init__.py
COPY services/orchestrator/ /app/services/orchestrator/

# Defaults point at the docker-compose service names so the happy
# path is a single `docker compose up`. Override any of these at
# runtime (-e or compose environment:) for other deployments.
ENV PYTHONPATH=/app \
    QWEN_TTS_URL=http://qwen_tts:8001 \
    OMNIVOICE_URL=http://omnivoice:8002 \
    SESSION_STORE=redis \
    REDIS_URL=redis://redis:6379/0 \
    SESSION_TTL_SECONDS=86400

EXPOSE 8000

CMD ["uvicorn", "services.orchestrator.main:app", \
     "--host", "0.0.0.0", "--port", "8000"]
