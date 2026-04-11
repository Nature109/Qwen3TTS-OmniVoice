# docker/ — containerized voice-design-research stack

Full-stack Docker setup for running four services plus Redis with
one command. Each service lives in its own image because the
Qwen3-TTS and OmniVoice containers cannot share a Python environment
(see [`../docs/ARCHITECTURE.md`](../docs/ARCHITECTURE.md)).

## Files

| File | Purpose |
|---|---|
| `qwen_tts.Dockerfile` | Qwen3-TTS service image (GPU, `transformers==4.57.3`). VoiceDesign always, Base+CustomVoice opt-in via `QWEN_TTS_CLONE_REFINE_ENABLED=1` |
| `omnivoice.Dockerfile` | OmniVoice service image (GPU, `transformers>=5.3.0`) |
| `orchestrator.Dockerfile` | Orchestrator image (CPU only, `python:3.11-slim`) |
| `gradio_ui.Dockerfile` | Gradio UI front-end image (CPU only, `python:3.11-slim` + libsndfile1) |
| `docker-compose.yml` | Production stack (GPU + Redis + 4 services) |
| `docker-compose.cpu.yml` | Override that runs the stack without GPUs (skeleton mode) |

The `.dockerignore` at the repo root applies to all builds.

## Quick start (GPU host)

```bash
cd voice-design-research
docker compose -f docker/docker-compose.yml up --build
```

This will:

1. Build `vdr-qwen-tts`, `vdr-omnivoice`, `vdr-orchestrator`, and
   `vdr-gradio-ui` from the Dockerfiles in this directory.
2. Start `redis`, `qwen_tts`, and `omnivoice` in parallel.
3. Wait for the backends' healthchecks to pass.
4. Start `orchestrator` once the backends are healthy.
5. Start `gradio_ui` once the orchestrator is healthy.

Once the stack reports healthy:

```bash
curl http://localhost:8000/healthz          # orchestrator
curl http://localhost:8001/healthz          # qwen_tts
curl http://localhost:8002/healthz          # omnivoice
open  http://localhost:7860                 # Gradio UI in a browser
```

For the end-to-end smoke test walkthroughs see
[`../docs/DEPLOYMENT.md`](../docs/DEPLOYMENT.md) § 6.2 (Design
session via curl), § 6.3 (Upload → Refine / Option E) and § 6.4
(Gradio UI workflow).

### Upload → Refine (Option E)

The Upload flow is opt-in because it loads two extra Qwen3-TTS
checkpoints (Base for the speaker encoder, CustomVoice for
instruct-conditioned synthesis). In `docker-compose.yml`, flip the
`qwen_tts` service environment:

```yaml
environment:
  QWEN_TTS_CLONE_REFINE_ENABLED: "1"
```

…and expect the qwen_tts container to need an additional ~8 GB of
VRAM. The Gradio UI's **Upload (reference audio)** source mode
depends on this flag; without it the orchestrator's
`POST /voice/sessions/upload` returns 503 and the UI shows the
error in its status panel.

## Quick start (CPU smoke test, no GPU)

```bash
cd voice-design-research
docker compose -f docker/docker-compose.yml \
               -f docker/docker-compose.cpu.yml \
               up --build
```

The CPU override:

- Sets `QWEN_TTS_SKELETON=1` and `OMNIVOICE_SKELETON=1` so neither
  ML service tries to load a model.
- Removes the NVIDIA device reservation so the stack boots on hosts
  without GPUs or `nvidia-container-toolkit`.

Inference endpoints return 503 in this mode, but `/healthz` works on
all three services, and the orchestrator's session CRUD endpoints
are wired up identically to the GPU mode.

## GPU allocation

By default both ML services request `count: 1` NVIDIA GPU and point
at `cuda:0`. With a single-GPU host they share that GPU, which works
but serializes inference. On a multi-GPU host, pin each service to a
dedicated card:

```yaml
# docker-compose.override.yml
services:
  qwen_tts:
    environment:
      QWEN_TTS_DEVICE: "cuda:0"
  omnivoice:
    environment:
      OMNIVOICE_DEVICE: "cuda:1"
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              device_ids: ["1"]
              capabilities: [gpu]
```

## Model weight caching

Both ML containers mount the same named volume `hf_cache` at
`/cache/huggingface`, and point `HF_HOME` there. First run downloads
~5 GB of weights into the volume; subsequent runs reuse them.

To wipe the cache (e.g. to upgrade to a new checkpoint):

```bash
docker compose -f docker/docker-compose.yml down
docker volume rm voice-design-research_hf_cache
```

## FlashAttention 2

`qwen_tts.Dockerfile` ships with `QWEN_TTS_ATTN_IMPL=sdpa` because
building `flash-attn` requires `nvcc` + `build-essential` and roughly
doubles image size and build time. To enable it:

1. Uncomment the `apt-get install build-essential` + `pip install
   flash-attn` block in `qwen_tts.Dockerfile`.
2. Rebuild: `docker compose -f docker/docker-compose.yml build qwen_tts`.
3. Override the env var in your compose invocation:
   `QWEN_TTS_ATTN_IMPL=flash_attention_2 docker compose up`.

## Stopping the stack

```bash
docker compose -f docker/docker-compose.yml down
```

Add `-v` to also drop `redis_data` and `hf_cache` volumes. Omit it
if you want sessions / model weights to survive across restarts.
