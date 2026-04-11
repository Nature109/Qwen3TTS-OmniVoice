# Gradio UI container — CPU only, no ML dependencies.
#
# A thin Python image that hosts the Gradio front-end on port 7860.
# It talks to the orchestrator over HTTP via ORCHESTRATOR_URL and
# never loads any model itself, so it starts in seconds.
#
# Build context: the repo root (voice-design-research/), not docker/.
#     docker build -f docker/gradio_ui.Dockerfile -t vdr-gradio-ui .

FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# libsndfile1 is required by soundfile (used for the WAV I/O helpers).
RUN apt-get update \
    && apt-get install -y --no-install-recommends libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

COPY services/gradio_ui/requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt

COPY services/__init__.py /app/services/__init__.py
COPY services/gradio_ui/ /app/services/gradio_ui/

ENV PYTHONPATH=/app \
    ORCHESTRATOR_URL=http://orchestrator:8000 \
    GRADIO_UI_HOST=0.0.0.0 \
    GRADIO_UI_PORT=7860

EXPOSE 7860

CMD ["python", "-m", "services.gradio_ui.app"]
