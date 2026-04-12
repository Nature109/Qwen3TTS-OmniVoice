# Deployment Guide (GPU Environment)

This document covers how to take the CPU-only skeleton from a
development host and run it against real Qwen3-TTS and OmniVoice
models on a GPU host. See [`ARCHITECTURE.md`](ARCHITECTURE.md) for
the service layout (Design / Upload flows, source-aware refine,
Gradio UI) and [`SPECS.md`](SPECS.md) for model-level details.

The stack consists of five containers:

| Container | Purpose | GPU |
|---|---|---|
| `redis` | Session store + ref-audio cache | — |
| `qwen_tts` | Qwen3-TTS (VoiceDesign; optionally Base+CustomVoice) | ✅ |
| `omnivoice` | OmniVoice multilingual clone | ✅ |
| `orchestrator` | FastAPI bridge, session lifecycle | — |
| `gradio_ui` | Web front-end on port 7860 | — |

## 0. TL;DR — Docker Compose

If your host has Docker 24+ and `nvidia-container-toolkit`:

```bash
cd voice-design-research
docker compose -f docker/docker-compose.yml up --build
```

This brings up Redis, both ML services, the orchestrator, and the
Gradio UI. Once all healthchecks pass:

```bash
curl http://localhost:8000/healthz          # orchestrator
curl http://localhost:8001/healthz          # qwen_tts
curl http://localhost:8002/healthz          # omnivoice
open  http://localhost:7860                 # Gradio UI in a browser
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

**With the Upload → Refine path enabled** (`QWEN_TTS_CLONE_REFINE_ENABLED=1`),
the Qwen3-TTS service additionally loads the Base model (for its speaker
encoder) and the CustomVoice model (for instruct-conditioned synthesis).

**Measured VRAM** from the first real bring-up on an RTX 6000 Ada
(bfloat16 / float16, `QWEN_TTS_ATTN_IMPL=sdpa`, no FlashAttention):

| Config | VRAM after all models warm | Notes |
|---|---|---|
| Phase 2 only (VoiceDesign + OmniVoice) | **~7 GB** | Initial SPECS estimate was 12–14 GB |
| Option E enabled (+ Base + CustomVoice) | **~16 GB** | +~9 GB for the two extra checkpoints |

Both configurations fit comfortably on a single 24 GB GPU; the earlier
"needs 2 GPUs for Option E" guidance was pessimistic. Expect the
footprint to grow if you enable FlashAttention (it pre-allocates
workspace) or crank up batch / concurrency. For production with
sustained parallel load, splitting onto two GPUs (`cuda:0` and
`cuda:1`) still halves per-request latency by removing contention.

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
| `QWEN_TTS_CLONE_REFINE_ENABLED` | `0` | `1` loads Base + CustomVoice alongside VoiceDesign so the Upload → Refine flow (Option E) works. Adds roughly 8 GB VRAM. Skeleton mode ignores the flag. |
| `QWEN_TTS_BASE_MODEL_PATH` | `Qwen/Qwen3-TTS-12Hz-1.7B-Base` | HF repo id for the Base model (speaker encoder only). Only used when clone-refine is enabled. |
| `QWEN_TTS_CUSTOM_VOICE_MODEL_PATH` | `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` | HF repo id for the CustomVoice model. Only used when clone-refine is enabled. |
| `QWEN_TTS_CLONE_REFINE_SLOT_POOL_START` | `3000` | First speaker slot used for runtime embedding injection. Must not collide with CustomVoice's preset speaker slots (1–9 + dialects). |
| `QWEN_TTS_CLONE_REFINE_SLOT_POOL_SIZE` | `100` | Maximum number of concurrent Upload-source clone_refine calls. |

### OmniVoice service

| Variable | Default | Meaning |
|---|---|---|
| `OMNIVOICE_SKELETON` | `1` | `0` to load the model; `1` returns 503 |
| `OMNIVOICE_MODEL_PATH` | `k2-fsa/OmniVoice` | HF repo id or local path |
| `OMNIVOICE_DEVICE` | `cuda:0` | `device_map` target |
| `OMNIVOICE_DTYPE` | `float16` | `bfloat16` / `float16` / `float32` |

### Gradio UI service

| Variable | Default | Meaning |
|---|---|---|
| `ORCHESTRATOR_URL` | `http://orchestrator:8000` | URL of the orchestrator service. The UI only talks to the orchestrator. |
| `GRADIO_UI_HOST` | `0.0.0.0` | Bind address passed to `gradio.Blocks.launch(server_name=...)` |
| `GRADIO_UI_PORT` | `7860` | Listen port |
| `GRADIO_UI_TIMEOUT` | `180` | httpx timeout (seconds) for orchestrator calls |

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

### 6.3 End-to-end smoke test — Upload → Refine (Option E)

Requires `QWEN_TTS_CLONE_REFINE_ENABLED=1` at service start and a
real GPU host. Tests that the runtime speaker-embedding injection
into the CustomVoice model actually produces intelligible speech.

```bash
# 1. Record or prepare a 5–10 s 24 kHz mono WAV of the target voice.
#    (sox example: sox my_voice.wav -r 24000 -c 1 my_voice_24k.wav)
SPK_B64=$(base64 -w0 my_voice_24k.wav)

SESSION=$(curl -s -X POST http://localhost:8000/voice/sessions/upload \
  -H 'content-type: application/json' \
  -d "{
    \"ref_audio\": {\"wav_base64\": \"$SPK_B64\", \"sample_rate\": 24000},
    \"base_instruct\": \"\",
    \"bridge_language\": \"English\",
    \"bridge_sample_text\": \"Hello, this is a sample of my voice.\"
  }" | jq -r '.session.session_id')
echo "Upload session: $SESSION"

# 2. Baseline synthesis — should sound like the uploaded speaker.
curl -s -X POST "http://localhost:8000/voice/sessions/${SESSION}/synthesize" \
  -H 'content-type: application/json' \
  -d '{"text": "Hello, this is a test.", "language": "English"}' \
  | jq -r '.audio.wav_base64' \
  | base64 -d > out_upload_baseline.wav

# 3. Apply a free-form refinement ("more husky") and re-synthesize.
curl -s -X POST "http://localhost:8000/voice/sessions/${SESSION}/refine" \
  -H 'content-type: application/json' \
  -d '{"modifier": "more husky, slightly lower pitch"}' \
  | jq '.session.modifier_stack'

curl -s -X POST "http://localhost:8000/voice/sessions/${SESSION}/synthesize" \
  -H 'content-type: application/json' \
  -d '{"text": "Hello, this is a test.", "language": "English"}' \
  | jq -r '.audio.wav_base64' \
  | base64 -d > out_upload_husky.wav

# 4. Cross-language — same refined voice, Swahili output.
curl -s -X POST "http://localhost:8000/voice/sessions/${SESSION}/synthesize" \
  -H 'content-type: application/json' \
  -d '{"text": "Jambo, habari yako?", "language": "sw"}' \
  | jq -r '.audio.wav_base64' \
  | base64 -d > out_upload_husky_sw.wav
```

Evaluation checklist:

- `out_upload_baseline.wav` sounds like the speaker in `my_voice_24k.wav`
  (identity preservation).
- `out_upload_husky.wav` audibly matches the instruct (style control).
- `out_upload_husky_sw.wav` is recognisably the same person as the baseline,
  in Swahili (cross-language identity preservation via OmniVoice).

If identity is lost on step 2, the zero-shot ECAPA-TDNN embedding →
CustomVoice generalisation is insufficient for your speaker; the
feature falls back to the Design → Refine path and the Upload flow
should be marked experimental until finetuning can adapt the
CustomVoice model to out-of-distribution speakers.

### 6.4 Gradio UI smoke test

The Gradio service is part of the default compose stack. Once
`docker compose up` reports all containers healthy, open
<http://localhost:7860> in a browser.

Workflow:

1. **Source mode** — pick **Design (zero-shot)** or
   **Upload (reference audio)**. For upload mode, drop a 5–10 s
   clip or record one from the browser.
2. **Design inputs** (only visible in Design mode): type the
   free-form voice description, optionally set a seed for
   reproducibility.
3. **Upload inputs** (only visible in Upload mode): attach the
   reference audio and optionally type a base instruct.
4. **Bridge language / sample text** — picks which of the 10
   Qwen3-TTS languages the reference audio will be spoken in.
5. **Output mode** — either stop at the Qwen reference audio
   (**Qwen only**) or continue through OmniVoice for multilingual
   synthesis (**Full pipeline**).
6. (Full pipeline only) — enter the target text and pick the final
   language from the dropdown. Select **Other (free input)** to
   type any of OmniVoice's 646 language codes directly.
7. Click **Generate**. The output audio player appears on the
   right-hand side along with session metadata.

Notes:

- The Upload → Refine path also requires
  `QWEN_TTS_CLONE_REFINE_ENABLED=1` on the `qwen_tts` service; the
  Gradio UI itself doesn't need any extra flags.
- The UI never loads any ML model — it's pure CPU. Environment:
  `ORCHESTRATOR_URL` (default `http://orchestrator:8000`),
  `GRADIO_UI_PORT` (default `7860`).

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

Some managed GPU hosts (e.g. RunPod) run an nginx reverse proxy on
`8000–8002` out of the box and silently return unrelated content on
those ports. If `/healthz` for one service returns JSON that looks
like another service, the proxy is shadowing you. Pick alternate
ports (e.g. `8100/8101/8102`) and set `QWEN_TTS_URL` / `OMNIVOICE_URL`
on the orchestrator accordingly.

### 7.7 `sox: not found` (qwen_tts service)

`qwen-tts` shells out to `sox` during backend init; the process
prints a banner and the `RealQwen3TTSBackend` constructor fails if
the binary is missing. Install it at the OS level:

```bash
apt-get install -y sox libsox-fmt-all
```

The Docker images bundle this already; only affects manual venv
installs on minimal base images.

### 7.8 `OSError: Can't load feature extractor for '.../speech_tokenizer'`

Do **not** set both `HF_HOME` and `TRANSFORMERS_CACHE` to the same
directory. `transformers` writes to `$TRANSFORMERS_CACHE/models--*`
while `huggingface_hub.snapshot_download` writes to
`$HF_HOME/hub/models--*`, and qwen-tts internally triggers a
secondary `snapshot_download(allow_patterns="speech_tokenizer/*")`
after the main `from_pretrained`. The two caches land in different
directories, so the second load looks in the wrong place and reports
a missing `preprocessor_config.json`.

**Fix:** set only `HF_HOME=/some/big/disk` and leave
`TRANSFORMERS_CACHE` unset. Both libraries will converge on
`$HF_HOME/hub/`.

### 7.9 `RuntimeError: cuDNN error: CUDNN_STATUS_NOT_INITIALIZED` (omnivoice)

Symptom: OmniVoice `/clone` returns HTTP 500 and the service log
shows the traceback bottoming out in
`torchaudio.functional.resample` → `torch.nn.functional.conv1d` →
`CUDNN_STATUS_NOT_INITIALIZED`. The PyTorch runtime test reproduces
it with a 1-line `conv1d` on a CUDA tensor.

Happens when the torch wheel installed in `.venv-omni` ships a
cuDNN 9.x bundle that cannot initialise against the system CUDA
driver (typically a mismatch between the wheel's linked cuDNN and
the driver version, or interference from system torch libraries
under `--system-site-packages`). Upgrading torch doesn't always
help — the resample code path is the only place OmniVoice hits
cuDNN, so disabling cuDNN globally is a zero-impact workaround.

**Fix:** launch the OmniVoice service via a tiny wrapper that
disables cuDNN before `uvicorn.run`:

```python
# start_omni.py
import torch
torch.backends.cudnn.enabled = False
import uvicorn
uvicorn.run("services.omnivoice.main:app", host="0.0.0.0", port=8002)
```

```bash
python start_omni.py    # instead of `uvicorn services.omnivoice.main:app`
```

`torch.backends.cudnn.enabled = False` must run *before* anything
else touches a CUDA tensor, which is why a wrapper beats setting it
from inside `services.omnivoice.main` (the `transformers` /
`omnivoice` imports happen at module load, before FastAPI lifespan).

### 7.10 `ModuleNotFoundError: No module named 'torch.nn.attention.flex_attention'` (omnivoice)

OmniVoice imports `torch.nn.attention.flex_attention`, which only
exists in **PyTorch 2.5 or newer**. If the host system has an older
torch (e.g. 2.4.x) and `.venv-omni` was created with
`--system-site-packages`, the venv inherits the old torch and
fails to import `omnivoice`.

**Fix:** explicitly pin a matching torch/torchvision/torchaudio
triple in the venv, picking the `cu12x` index that matches your
driver's CUDA runtime:

```bash
source .venv-omni/bin/activate
pip install 'torch==2.6.0+cu124' 'torchvision==0.21.0+cu124' \
            'torchaudio==2.6.0+cu124' \
            --index-url https://download.pytorch.org/whl/cu124
```

Mismatched versions will surface as a *different* error at import
time: `RuntimeError: operator torchvision::nms does not exist`
(torchvision was linked against the wrong torch ABI).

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
