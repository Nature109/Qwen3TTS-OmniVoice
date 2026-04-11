# Qwen3-TTS service container.
#
# Lives in its own image because `qwen-tts` pins `transformers==4.57.3`
# and `accelerate==1.12.0`, both of which are incompatible with the
# OmniVoice container's `transformers>=5.3.0` requirement. See
# ../docs/ARCHITECTURE.md for the full conflict analysis.
#
# Build context: the repo root (voice-design-research/), not docker/.
#     docker build -f docker/qwen_tts.Dockerfile -t vdr-qwen-tts .

FROM pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/cache/huggingface

WORKDIR /app

# Install framework deps first so code changes don't invalidate the
# expensive model-deps layer.
COPY services/qwen_tts/requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt

COPY services/qwen_tts/requirements-model.txt /tmp/requirements-model.txt
RUN pip install -r /tmp/requirements-model.txt

# FlashAttention 2 is optional and requires nvcc + build-essential to
# compile. Keeping it out of the default image makes builds portable;
# set QWEN_TTS_ATTN_IMPL=flash_attention_2 and uncomment below to use it.
# RUN apt-get update && apt-get install -y --no-install-recommends \
#         build-essential \
#  && rm -rf /var/lib/apt/lists/* \
#  && pip install flash-attn --no-build-isolation

# Application code last: edits here rebuild only this cheap layer.
COPY shared/ /app/shared/
COPY services/__init__.py /app/services/__init__.py
COPY services/qwen_tts/ /app/services/qwen_tts/

ENV PYTHONPATH=/app \
    QWEN_TTS_SKELETON=0 \
    QWEN_TTS_MODEL_PATH=Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign \
    QWEN_TTS_DEVICE=cuda:0 \
    QWEN_TTS_DTYPE=bfloat16 \
    QWEN_TTS_ATTN_IMPL=sdpa

EXPOSE 8001

CMD ["uvicorn", "services.qwen_tts.main:app", \
     "--host", "0.0.0.0", "--port", "8001"]
