# Deployment Guide (GPU Environment)

This document covers how to take the Phase 2 skeleton from a CPU-only
development host and run it against real Qwen3-TTS and OmniVoice
models on a GPU host. See [`ARCHITECTURE.md`](ARCHITECTURE.md) for the
service layout and [`SPECS.md`](SPECS.md) for model-level details.

## 0. TL;DR — Docker Compose

If your host has Docker 24+ and `nvidia-container-toolkit`:

```bash
cd voice-design-research
docker compose -f docker/docker-compose.yml up --build
```

This brings up Redis, both ML services, and the orchestrator. Once
all four healthchecks pass:

```bash
curl http://localhost:8000/healthz
```

For a CPU-only smoke test (no GPU, both ML services skeletoned):

```bash
docker compose -f docker/docker-compose.yml \
               -f docker/docker-compose.cpu.yml up --build
```

See [`../docker/README.md`](../docker/README.md) for the full Docker
workflow. The rest of this document covers the manual venv setup
which is useful when you want to iterate on a single service
without rebuilding images.

## 1. Hardware & OS requirements

| Resource | Minimum | Recommended |
|---|---|---|
| GPU (CUDA) | 1× 16 GB VRAM | 1× 24 GB VRAM or 2× GPUs |
| GPU compute capability | Ampere (sm_80) | Ada/Hopper (sm_89+) |
| System RAM | 32 GB | 64 GB |
| Disk (model weights + caches) | 40 GB | 80 GB |
| CUDA Toolkit | 12.1 | 12.8 |
| OS | Ubuntu 22.04 / Debian 12 | Ubuntu 24.04 |
| Python | 3.10 | 3.11 or 3.12 |

Both models can share a single 24 GB GPU if you load Qwen3-TTS at
`bfloat16` and OmniVoice at `float16`. For production, splitting onto
two GPUs (`cuda:0` and `cuda:1`) eliminates contention and halves
per-request latency.

## 2. Why three environments

The orchestrator, the Qwen3-TTS service, and the OmniVoice service
must be installed into **three separate Python environments** because
of an irreconcilable pin on `transformers`:

| Service | `transformers` | Source |
|---|---|---|
| `services/qwen_tts` | `==4.57.3` | pinned by `qwen-tts` |
| `services/omnivoice` | `>=5.3.0` | required by `omnivoice` |
| `services/orchestrator` | any (not used) | orchestrator has no ML deps |

`pip install`-ing both in the same venv silently upgrades or
downgrades one side, which bricks the other. Use `venv`, `conda`, or
Docker to isolate them.

## 3. Per-service installation

> All paths below are relative to the repo root,
> `voice-design-research/`.

### 3.1 Qwen3-TTS service

```bash
python -m venv .venv-qwen
source .venv-qwen/bin/activate

pip install -U pip
pip install -r services/qwen_tts/requirements.txt
pip install -r services/qwen_tts/requirements-model.txt

# Optional but recommended on Ampere+ GPUs.
pip install flash-attn --no-build-isolation

# Smoke test: the module must import cleanly.
python -c "from services.qwen_tts.main import app; print('OK')"
```

Model weights are downloaded on first inference. To pre-fetch them:

```bash
python -c "from huggingface_hub import snapshot_download; \
snapshot_download('Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign')"
```

### 3.2 OmniVoice service

```bash
deactivate  # leave the qwen venv first
python -m venv .venv-omni
source .venv-omni/bin/activate

pip install -U pip
pip install -r services/omnivoice/requirements.txt
pip install -r services/omnivoice/requirements-model.txt

python -c "from services.omnivoice.main import app; print('OK')"
```

Pre-fetch:

```bash
python -c "from huggingface_hub import snapshot_download; \
snapshot_download('k2-fsa/OmniVoice')"
```

### 3.3 Orchestrator

The orchestrator has **no ML dependencies** and runs equally well on
CPU. It only needs `fastapi`, `uvicorn`, `pydantic`, and `httpx`.

```bash
deactivate
python -m venv .venv-orch
source .venv-orch/bin/activate

pip install -U pip
pip install -r services/orchestrator/requirements.txt
```

## 4. Environment variables

### Qwen3-TTS service

| Variable | Default | Meaning |
|---|---|---|
| `QWEN_TTS_SKELETON` | `1` | `0` to load the model; `1` returns 503 |
| `QWEN_TTS_MODEL_PATH` | `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign` | HF repo id or local path |
| `QWEN_TTS_DEVICE` | `cuda:0` | `device_map` target |
| `QWEN_TTS_DTYPE` | `bfloat16` | `bfloat16` / `float16` / `float32` |
| `QWEN_TTS_ATTN_IMPL` | `flash_attention_2` | Use `sdpa` if FlashAttention unavailable |

### OmniVoice service

| Variable | Default | Meaning |
|---|---|---|
| `OMNIVOICE_SKELETON` | `1` | `0` to load the model; `1` returns 503 |
| `OMNIVOICE_MODEL_PATH` | `k2-fsa/OmniVoice` | HF repo id or local path |
| `OMNIVOICE_DEVICE` | `cuda:0` | `device_map` target |
| `OMNIVOICE_DTYPE` | `float16` | `bfloat16` / `float16` / `float32` |

### Orchestrator

| Variable | Default | Meaning |
|---|---|---|
| `QWEN_TTS_URL` | `http://qwen_tts:8001` | URL of the Qwen3-TTS service |
| `OMNIVOICE_URL` | `http://omnivoice:8002` | URL of the OmniVoice service |
| `SESSION_STORE` | `memory` | `memory` (default) or `redis` |
| `REDIS_URL` | `redis://redis:6379/0` | Only used when `SESSION_STORE=redis` |
| `SESSION_TTL_SECONDS` | `86400` (1 day) | TTL for session + ref-audio keys; `0` disables expiry |

Set `SESSION_STORE=redis` in production so state survives restarts
and can be shared across multiple orchestrator replicas behind a
load balancer. The `redis-py` client is already declared in
`services/orchestrator/requirements.txt`, so no extra install step
is needed — just provide a reachable Redis instance.

Example single-replica deployment with Redis:

```bash
# Run Redis somewhere reachable from the orchestrator.
docker run -d --name redis -p 6379:6379 redis:7-alpine

# Start the orchestrator against it.
SESSION_STORE=redis \
REDIS_URL=redis://localhost:6379/0 \
SESSION_TTL_SECONDS=86400 \
QWEN_TTS_URL=http://localhost:8001 \
OMNIVOICE_URL=http://localhost:8002 \
uvicorn services.orchestrator.main:app --host 0.0.0.0 --port 8000
```

Example multi-replica (two orchestrator instances, same Redis):

```bash
# Replica 1
SESSION_STORE=redis REDIS_URL=redis://localhost:6379/0 \
uvicorn services.orchestrator.main:app --port 8000

# Replica 2
SESSION_STORE=redis REDIS_URL=redis://localhost:6379/0 \
uvicorn services.orchestrator.main:app --port 8010
```

Either replica can serve a session regardless of which one created
it. Refinement uses optimistic locking (`WATCH`/`MULTI`/`EXEC`) so
concurrent refines on the same session don't clobber each other.

## 5. Starting the services

Run each in its own terminal or under a process manager. The
`PYTHONPATH=.` prefix ensures the `shared` and `services` packages
resolve from the repo root.

### Terminal 1 — Qwen3-TTS

```bash
source .venv-qwen/bin/activate
cd voice-design-research

PYTHONPATH=. \
QWEN_TTS_SKELETON=0 \
QWEN_TTS_MODEL_PATH=Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign \
QWEN_TTS_DEVICE=cuda:0 \
QWEN_TTS_DTYPE=bfloat16 \
uvicorn services.qwen_tts.main:app --host 0.0.0.0 --port 8001
```

First startup takes 30–90 s while weights download and load.
Subsequent starts should finish in <15 s.

### Terminal 2 — OmniVoice

```bash
source .venv-omni/bin/activate
cd voice-design-research

PYTHONPATH=. \
OMNIVOICE_SKELETON=0 \
OMNIVOICE_MODEL_PATH=k2-fsa/OmniVoice \
OMNIVOICE_DEVICE=cuda:1 \
OMNIVOICE_DTYPE=float16 \
uvicorn services.omnivoice.main:app --host 0.0.0.0 --port 8002
```

If you only have one GPU, set `OMNIVOICE_DEVICE=cuda:0` and expect
VRAM contention.

### Terminal 3 — Orchestrator

```bash
source .venv-orch/bin/activate
cd voice-design-research

PYTHONPATH=. \
QWEN_TTS_URL=http://localhost:8001 \
OMNIVOICE_URL=http://localhost:8002 \
uvicorn services.orchestrator.main:app --host 0.0.0.0 --port 8000
```

## 6. Verifying the deployment

### 6.1 Health checks

```bash
curl -s http://localhost:8001/healthz | jq
curl -s http://localhost:8002/healthz | jq
curl -s http://localhost:8000/healthz | jq
```

Expected:

- `qwen_tts` → `"backend_loaded": true`, supported languages listed.
- `omnivoice` → `"backend_loaded": true`.
- `orchestrator` → URLs for both backends.

### 6.2 End-to-end smoke test

```bash
# 1. Create a session (invokes Qwen3-TTS once).
SESSION=$(curl -s -X POST http://localhost:8000/voice/sessions \
  -H 'content-type: application/json' \
  -d '{
    "instruct": "Male, 17 years old, tenor range, gaining confidence",
    "bridge_language": "English",
    "bridge_sample_text": "Hello, this is a sample of my voice."
  }' | jq -r '.session.session_id')
echo "Session: $SESSION"

# 2. Synthesize in Swahili (invokes OmniVoice, reuses the cached ref).
curl -s -X POST "http://localhost:8000/voice/sessions/${SESSION}/synthesize" \
  -H 'content-type: application/json' \
  -d '{"text": "Jambo, habari yako?", "language": "sw"}' \
  | jq -r '.audio.wav_base64' \
  | base64 -d > out_sw.wav

file out_sw.wav  # should report a RIFF WAVE file

# 3. Apply a refinement and synthesize again.
curl -s -X POST "http://localhost:8000/voice/sessions/${SESSION}/refine" \
  -H 'content-type: application/json' \
  -d '{"modifier": "make it more energetic"}' | jq '.session.modifier_stack'

curl -s -X POST "http://localhost:8000/voice/sessions/${SESSION}/synthesize" \
  -H 'content-type: application/json' \
  -d '{"text": "Hola mundo", "language": "es"}' \
  | jq -r '.audio.wav_base64' \
  | base64 -d > out_es_energetic.wav
```

## 7. Troubleshooting

### 7.1 `ImportError: cannot import name 'Qwen3TTSModel'`

You're running the Qwen3-TTS service from the OmniVoice venv (or
vice versa). Activate the correct virtualenv and re-run. The
`transformers` version conflict makes this the single most common
failure mode.

### 7.2 `CUDA out of memory`

- Drop to `dtype=float16` instead of `bfloat16`.
- Split services across two GPUs.
- Lower `max_new_tokens` in the orchestrator client (Phase 4 work).
- Reduce concurrent request count at the orchestrator.

### 7.3 `FlashAttention not found`

Set `QWEN_TTS_ATTN_IMPL=sdpa` to fall back to PyTorch's built-in
scaled-dot-product attention. Performance drops ~20 %, but everything
still works.

### 7.4 Whisper can't auto-transcribe the reference audio

If you omit `ref_text` in an `/voice/sessions/{id}/synthesize` call,
OmniVoice falls back to Whisper. On very short (<0.5 s) reference
audio, Whisper sometimes returns an empty transcript. The
orchestrator currently passes `bridge_sample_text` as the explicit
`ref_text` to avoid this; do not change that call-site without
adding a fallback.

### 7.5 Services start in skeleton mode despite `*_SKELETON=0`

`*_SKELETON=0` is read at lifespan time, not at import time. Make
sure the variable is in the environment when you run `uvicorn`, not
just in the shell that built the venv.

### 7.6 `Address already in use`

```bash
lsof -i :8001  # find whoever is holding the port
kill -9 <pid>
```

## 8. Reference: file layout

```
voice-design-research/
├── services/
│   ├── qwen_tts/       # install in .venv-qwen  (GPU)
│   ├── omnivoice/      # install in .venv-omni  (GPU)
│   └── orchestrator/   # install in .venv-orch  (CPU)
├── shared/             # imported by all three
└── tests/              # run with pytest -q tests/
```

The three services share `shared/schemas.py` for Pydantic contracts
but **must not** share a Python environment.
