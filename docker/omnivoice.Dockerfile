# OmniVoice service container.
#
# Isolated from the Qwen3-TTS container because `omnivoice` requires
# `transformers>=5.3.0` while `qwen-tts` pins `transformers==4.57.3`.
#
# Build context: the repo root (voice-design-research/), not docker/.
#     docker build -f docker/omnivoice.Dockerfile -t vdr-omnivoice .

FROM pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/cache/huggingface

WORKDIR /app

# Framework deps first — these rarely change.
COPY services/omnivoice/requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt

# Model deps separately so framework-only updates don't re-download
# the heavier transformers / omnivoice wheels.
COPY services/omnivoice/requirements-model.txt /tmp/requirements-model.txt
RUN pip install -r /tmp/requirements-model.txt

# Application code last.
COPY shared/ /app/shared/
COPY services/__init__.py /app/services/__init__.py
COPY services/omnivoice/ /app/services/omnivoice/

ENV PYTHONPATH=/app \
    OMNIVOICE_SKELETON=0 \
    OMNIVOICE_MODEL_PATH=k2-fsa/OmniVoice \
    OMNIVOICE_DEVICE=cuda:0 \
    OMNIVOICE_DTYPE=float16

EXPOSE 8002

CMD ["uvicorn", "services.omnivoice.main:app", \
     "--host", "0.0.0.0", "--port", "8002"]
