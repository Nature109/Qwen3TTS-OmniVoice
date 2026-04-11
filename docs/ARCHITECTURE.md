# Architecture

This document describes the service layout of the full stack
(Phase 1–4 + Option E + Gradio UI). It complements
[`SPECS.md`](SPECS.md), which covers licensing and model APIs, and
[`DEPLOYMENT.md`](DEPLOYMENT.md), which covers how to run everything
on a GPU host.

## Service boundary

```
┌───────────────────────────────────────────────────────────────┐
│                 client (browser or CLI / curl)                │
└──────────────────────────┬────────────────────────────────────┘
                           │ HTTP
                           v
┌───────────────────────────────────────────────────────────────┐
│                   services/gradio_ui (7860)                   │
│                                                               │
│  • Single-page Gradio Blocks UI                               │
│  • Source mode: Design (zero-shot) / Upload (Option E)        │
│  • Output mode: Qwen only / Full pipeline (→ OmniVoice)       │
│  • Language dropdowns (10 Qwen bridge + 34 OmniVoice target)  │
│  • CPU only; talks exclusively to the orchestrator            │
└──────────────────────────┬────────────────────────────────────┘
                           │ HTTP (JSON)
                           v
┌───────────────────────────────────────────────────────────────┐
│                    services/orchestrator (8000)               │
│                                                               │
│  • VoiceSession lifecycle                                     │
│      POST /voice/sessions         (design session)            │
│      POST /voice/sessions/upload  (upload session, Option E)  │
│      GET  /voice/sessions/{id}                                │
│      GET  /voice/sessions/{id}/ref_audio  (Qwen stage only)   │
│      POST /voice/sessions/{id}/refine                         │
│      POST /voice/sessions/{id}/synthesize                     │
│      DELETE /voice/sessions/{id}                              │
│  • source-aware refine dispatch: design → /design,            │
│    upload → /clone_refine                                     │
│  • InMemorySessionStore or RedisSessionStore (Protocol-based) │
│  • Thin httpx clients for the two backends                    │
│  • No ML dependencies — runs on CPU only                      │
└────────────┬─────────────────────────────────┬────────────────┘
             │                                 │
             │ POST /design                    │ POST /clone
             │ POST /extract_speaker_embedding │
             │ POST /clone_refine              │
             v                                 v
┌──────────────────────────────┐   ┌────────────────────────────┐
│ services/qwen_tts (8001)     │   │ services/omnivoice (8002)  │
│                              │   │                            │
│ env: transformers==4.57.3    │   │ env: transformers>=5.3.0   │
│ models: VoiceDesign (always) │   │ model: k2-fsa/OmniVoice    │
│   + Base + CustomVoice       │   │                            │
│   (opt-in via                │   │ 646-language clone output  │
│    QWEN_TTS_CLONE_REFINE_    │   │                            │
│    ENABLED=1)                │   │                            │
│                              │   │                            │
│ GPU: ~8-12 GB (VoiceDesign   │   │ GPU: ~6-10 GB              │
│   only) / ~16-20 GB (all 3)  │   │                            │
└──────────────────────────────┘   └────────────────────────────┘
```

Process isolation is not optional: `transformers==4.57.3` (Qwen3-TTS)
and `transformers>=5.3.0` (OmniVoice) cannot coexist in the same Python
environment. The orchestrator is deliberately kept free of ML deps so
it can run on any machine.

## Data flow: design → synthesize → refine

```
create_session(instruct="Male, 17, tenor, gaining confidence",
               bridge_language="English")
    │
    ├──▶ qwen_tts.design(text="Hello, sample.",
    │                    instruct=..., language="English")
    │        │
    │        ▼ ref.wav (24 kHz, ~2 s)
    │
    └──▶ store.create(...) → VoiceSession{ref_audio_id: "ref_…"}

synthesize(session, text="Jambo, habari yako?", language="sw")
    │
    ├──▶ store.get_ref_audio(session.ref_audio_id)
    │
    └──▶ omnivoice.clone(text=..., language="sw",
                          ref_audio=<cached>, ref_text=<bridge_sample>)
             │
             ▼ out.wav (24 kHz, Swahili)

refine(session, modifier="make it more energetic")
    │
    ├── effective_instruct = "Male, 17, ... make it more energetic"
    │
    ├──▶ qwen_tts.design(text=bridge_sample,
    │                    instruct=effective_instruct,
    │                    language=bridge_language,
    │                    seed=session.seed)   ← preserved for identity
    │        │
    │        ▼ new_ref.wav
    │
    └──▶ store.push_modifier(...) → new VoiceSession{ref_audio_id: "ref_…"}
```

Key properties:

- **Qwen is only invoked on create and refine**, not on each synthesize.
  The reference audio is cached in the session store, so bursts of
  per-language synthesis only pay the OmniVoice cost.
- **Seed is preserved across refines** to keep the speaker identity
  stable under modifier accumulation.
- **Modifier stack is append-only** and joined with whitespace to form
  the effective instruct. This matches the deterministic behaviour tested
  in `tests/test_orchestrator_mock.py::test_effective_instruct_concatenation`.

## Data flow: upload → synthesize → refine (Option E)

A parallel flow for sessions that start from a user-uploaded reference
audio. The orchestrator never runs OmniVoice's `instruct` path for
these sessions — refinement happens inside the Qwen3-TTS CustomVoice
model via runtime speaker-embedding injection.

```
create_upload_session(ref_audio=user_wav, base_instruct="calm narrator")
    │
    ├──▶ qwen_tts.extract_speaker_embedding(ref_audio=user_wav)
    │        │
    │        ▼ spk_emb (192-d float32, from Base model's ECAPA-TDNN encoder)
    │
    ├──▶ qwen_tts.clone_refine(
    │        text=bridge_sample_text,
    │        language=bridge_language,     ← one of Qwen's 10 supported langs
    │        instruct="calm narrator",     ← free-form, never rejected here
    │        speaker_embedding=spk_emb,
    │    )
    │        │
    │        ▼ styled reference audio (Qwen CustomVoice output)
    │
    └──▶ store.create(..., source="upload", speaker_embedding_b64=spk_emb)

synthesize(session, text, language)           ← identical to design sessions
    │
    ├──▶ store.get_ref_audio(session.ref_audio_id)    ← cached Qwen output
    │
    └──▶ omnivoice.clone(..., ref_audio=<cached>, language=<any of 646>)

refine(session, modifier="more husky")
    │
    ├── effective_instruct = "calm narrator more husky"
    │
    ├──▶ qwen_tts.clone_refine(
    │        text=bridge_sample_text,
    │        language=bridge_language,
    │        instruct=effective_instruct,
    │        speaker_embedding=session.speaker_embedding_b64,
    │    )
    │        │
    │        ▼ new styled ref audio
    │
    └──▶ store.push_modifier(...)    ← replaces cached ref audio; embedding unchanged
```

Why it works: Qwen3-TTS's Base, VoiceDesign, and CustomVoice models
share a single `codec_embedding` table (`upstream/Qwen3-TTS/qwen_tts/
core/models/modeling_qwen3_tts.py:1441, 2095`), and the finetuning
script (`upstream/Qwen3-TTS/finetuning/sft_12hz.py:82, 155-156`) shows
that the Base encoder's ECAPA-TDNN output is written directly into
that table at a custom speaker slot. `RealQwen3TTSBackend.clone_refine`
does the same write **in memory, per request**, holds a global
`threading.Lock()` around the mutate+generate step, and releases the
slot afterward. A small deque-based slot pool keeps allocations stable
across ~100 concurrent sessions (configurable).

Key properties of the upload flow:

- **User voice identity is carried by the stored speaker embedding**, not
  by the cached audio. Every refine re-runs CustomVoice with the same
  embedding + a fresh instruct, so the persona stays consistent even
  though the audio bytes change.
- **Free-form instruct** — CustomVoice accepts the same natural-language
  instruct as VoiceDesign (`upstream/Qwen3-TTS/qwen_tts/inference/
  qwen3_tts_model.py:732`), unlike OmniVoice's attribute-based
  `/design` whitelist.
- **646-language output is unchanged** — the orchestrator's
  `synthesize` path is the same as design sessions; OmniVoice just
  clones whatever styled reference audio the session is currently
  holding.
- **Experimental path, GPU-gated** — set
  `QWEN_TTS_CLONE_REFINE_ENABLED=1` to load the Base + CustomVoice
  checkpoints alongside VoiceDesign. Skeleton mode ignores the flag
  and returns 503 on the new endpoints.

## Module layout

```
voice-design-research/
├── shared/
│   ├── __init__.py
│   └── schemas.py            ← Pydantic contracts (imported by every service)
│                               VoiceSession (source=design|upload, spk_emb),
│                               QwenDesign/CloneRefine/ExtractEmbedding,
│                               VoiceSessionUploadRequest, OmniClone*.
├── services/
│   ├── qwen_tts/
│   │   ├── main.py                 ← FastAPI app; /healthz, /design,
│   │   │                             /extract_speaker_embedding, /clone_refine
│   │   ├── backend.py              ← Qwen3TTSBackend Protocol +
│   │   │                             RealQwen3TTSBackend (loads VoiceDesign
│   │   │                             always; Base+CustomVoice opt-in) +
│   │   │                             _SlotPool for runtime speaker injection
│   │   ├── requirements.txt        ← framework deps (CPU-safe)
│   │   └── requirements-model.txt  ← model deps (GPU, transformers 4.57)
│   ├── omnivoice/
│   │   ├── main.py                 ← FastAPI app; /healthz, /clone, /design
│   │   ├── backend.py              ← Protocol + RealOmniVoiceBackend (Phase 2)
│   │   ├── requirements.txt        ← framework deps (CPU-safe)
│   │   └── requirements-model.txt  ← model deps (GPU, transformers 5.3+)
│   ├── orchestrator/
│   │   ├── main.py           ← FastAPI app; session endpoints
│   │   │                       (Design + Upload, source-aware refine)
│   │   ├── clients.py        ← httpx-based backend clients + Protocols
│   │   │                       (QwenTTSClient: design / extract_speaker_embedding
│   │   │                        / clone_refine; OmniVoiceClient: clone)
│   │   ├── session_store.py  ← InMemorySessionStore + RedisSessionStore
│   │   │                       + SessionStore Protocol (both accept
│   │   │                        source, speaker_embedding_b64 kwargs)
│   │   └── requirements.txt
│   └── gradio_ui/
│       ├── __init__.py
│       ├── app.py                  ← gr.Blocks layout (imports client.py)
│       ├── client.py               ← OrchestratorClient + generate() handler
│       │                             + language tables (pure-Python, no gradio
│       │                             import, unit-testable)
│       └── requirements.txt        ← gradio, httpx, numpy, soundfile
├── tests/                           77 tests total, all CPU-only
│   ├── test_gradio_ui_client.py    17 tests — client.py pure logic +
│   │                                  FakeOrchestratorClient dispatch matrix
│   ├── test_omnivoice_service.py   13 tests
│   ├── test_orchestrator_mock.py   17 tests — Design + Upload + ref_audio
│   ├── test_qwen_tts_service.py    14 tests — Design + clone_refine +
│   │                                  extract_speaker_embedding
│   └── test_redis_session_store.py 16 tests — Upload source round-trip
├── docker/
│   ├── qwen_tts.Dockerfile
│   ├── omnivoice.Dockerfile
│   ├── orchestrator.Dockerfile
│   ├── gradio_ui.Dockerfile
│   ├── docker-compose.yml          ← 4 services + Redis
│   └── docker-compose.cpu.yml      ← GPU-less skeleton override
├── docs/
│   ├── SPECS.md
│   ├── ARCHITECTURE.md       ← this file
│   ├── DEPLOYMENT.md
│   └── HANDOFF.md            ← handoff for new Claude Code / Codex sessions
└── upstream/
    ├── Qwen3-TTS/            ← upstream snapshot
    └── OmniVoice/            ← upstream snapshot
```

## Skeleton vs. real inference

Each model service ships with a `Backend` Protocol plus two
implementations:

| Service | Protocol | Real backend | Test backend |
|---|---|---|---|
| `qwen_tts` | `Qwen3TTSBackend` | `RealQwen3TTSBackend` — VoiceDesign always, Base+CustomVoice opt-in via `QWEN_TTS_CLONE_REFINE_ENABLED=1` | `FakeQwen3TTSBackend` in `tests/test_qwen_tts_service.py` |
| `omnivoice` | `OmniVoiceBackend` | `RealOmniVoiceBackend` | `FakeOmniVoiceBackend` in `tests/test_omnivoice_service.py` |
| `gradio_ui` | `OrchestratorClient` (duck-typed) | httpx-backed `OrchestratorClient` in `services/gradio_ui/client.py` | `FakeOrchestratorClient` in `tests/test_gradio_ui_client.py` |

The FastAPI handlers only depend on the Protocol, so:

- **CPU-only hosts** (including this CI environment) install just
  `requirements.txt`, which pulls fastapi/uvicorn/numpy/soundfile.
  The real backend's `__init__` imports torch / qwen-tts lazily so the
  module loads cleanly.
- **GPU hosts** additionally install `requirements-model.txt`
  (`qwen-tts`, optional `flash-attn`) and start the service with
  `QWEN_TTS_SKELETON=0` to trigger the real backend in lifespan.
- **Unit tests** call `set_backend(FakeQwen3TTSBackend())` before
  constructing the TestClient so lifespan leaves the injected fake
  alone.

### Start the Qwen3-TTS service for real inference

```bash
cd voice-design-research/services/qwen_tts
pip install -r requirements.txt
pip install -r requirements-model.txt
pip install flash-attn --no-build-isolation   # optional but recommended

QWEN_TTS_SKELETON=0 \
QWEN_TTS_MODEL_PATH=Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign \
QWEN_TTS_DEVICE=cuda:0 \
uvicorn services.qwen_tts.main:app --host 0.0.0.0 --port 8001
```

Environment variables read by the service:

| Variable | Default | Meaning |
|---|---|---|
| `QWEN_TTS_SKELETON` | `1` | Skip model loading; /design returns 503 |
| `QWEN_TTS_MODEL_PATH` | `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign` | HF repo id or local path |
| `QWEN_TTS_DEVICE` | `cuda:0` | Torch `device_map` target |
| `QWEN_TTS_DTYPE` | `bfloat16` | One of `bfloat16`, `float16`, `float32` |
| `QWEN_TTS_ATTN_IMPL` | `flash_attention_2` | Passed through to `from_pretrained` |

### Start the OmniVoice service for real inference

```bash
cd voice-design-research/services/omnivoice
pip install -r requirements.txt
pip install -r requirements-model.txt

OMNIVOICE_SKELETON=0 \
OMNIVOICE_MODEL_PATH=k2-fsa/OmniVoice \
OMNIVOICE_DEVICE=cuda:0 \
uvicorn services.omnivoice.main:app --host 0.0.0.0 --port 8002
```

**This must run in a separate environment from the Qwen3-TTS service**
because `omnivoice` requires `transformers>=5.3.0` while `qwen-tts`
pins `transformers==4.57.3`.

Environment variables read by the service:

| Variable | Default | Meaning |
|---|---|---|
| `OMNIVOICE_SKELETON` | `1` | Skip model loading; endpoints return 503 |
| `OMNIVOICE_MODEL_PATH` | `k2-fsa/OmniVoice` | HF repo id or local path |
| `OMNIVOICE_DEVICE` | `cuda:0` | Torch `device_map` target |
| `OMNIVOICE_DTYPE` | `float16` | One of `bfloat16`, `float16`, `float32` |

Unlike the Qwen3-TTS service, `/clone` does **not** apply a language
whitelist — OmniVoice supports 646 languages and the service forwards
whatever `language` string the orchestrator passes. The orchestrator
itself is responsible for only restricting the `bridge_language` used
during reference-audio generation (which must be one of Qwen3-TTS's
10 supported languages).

For the full end-to-end GPU startup procedure (venv isolation,
environment variables, health checks, curl-based smoke test, and
troubleshooting), see [`DEPLOYMENT.md`](DEPLOYMENT.md).

## Running the tests

```bash
cd voice-design-research
pip install -r services/orchestrator/requirements.txt \
            -r services/qwen_tts/requirements.txt \
            -r services/omnivoice/requirements.txt \
            -r services/gradio_ui/requirements.txt \
            pytest pytest-asyncio
python -m pytest tests/ -v
```

Expected: `77 passed` (as of the Gradio UI + Option E merge). None of
the tests require a GPU; every real ML call is intercepted via the
`*Backend` / `OrchestratorClient` fakes. See individual test files
for the test-count breakdown in the "Module layout" tree above.

Note: the Gradio client tests (`tests/test_gradio_ui_client.py`)
deliberately import only from `services/gradio_ui/client.py`, not
from `app.py`, so they run without `gradio` installed. Only install
`services/gradio_ui/requirements.txt` if you want to actually launch
the UI in a browser.

## Session store (Phase 3)

Two implementations live behind the `SessionStore` Protocol:

| Implementation | Use case | Persistence | Multi-replica |
|---|---|---|---|
| `InMemorySessionStore` | unit tests, single-node dev | ❌ lost on restart | ❌ |
| `RedisSessionStore` | production, horizontal scaling | ✅ TTL-bounded | ✅ WATCH/MULTI/EXEC |

The HTTP handlers see neither — they go through `SessionStore.create`
/ `get` / `push_modifier` / `delete` identically. Selection is driven
by env vars read by `_build_session_store()`:

| Variable | Default | Meaning |
|---|---|---|
| `SESSION_STORE` | `memory` | `memory` or `redis` |
| `REDIS_URL` | `redis://redis:6379/0` | Only used when `SESSION_STORE=redis` |
| `SESSION_TTL_SECONDS` | `86400` (1 day) | Applied to both session and ref-audio keys; `0` disables expiry |

### Redis key layout

```
voice_session:{session_id}  → JSON of VoiceSession
voice_ref:{ref_audio_id}    → JSON of AudioPayload (base64 WAV inline)
```

Both keys share the same TTL, which is refreshed on every
`push_modifier` call so active sessions don't age out during long
refinement sequences.

### Concurrency

`push_modifier` uses optimistic locking via `WATCH`/`MULTI`/`EXEC`:
if two orchestrator replicas try to refine the same session at the
same time, one commits and the other retries the transaction (up
to 10 attempts). This is the only place where multi-writer
contention is possible — `create` is key-unique by construction
(UUID-derived session IDs) and `synthesize` is read-only.

### Horizontal scaling

A Redis-backed orchestrator is stateless from its own perspective,
so any number of replicas can serve traffic behind a round-robin
load balancer. A session created on replica A can be refined or
synthesized against on replica B — verified by
`tests/test_redis_session_store.py::test_session_survives_orchestrator_replica_switch`.

## Pluggability points for later phases

| Component | Current choice | Swap-out path |
|---|---|---|
| Session store | `InMemory` / `Redis` | Implement `SessionStore` Protocol (Postgres, DynamoDB, etc.) |
| Backend transport | HTTP/JSON via `httpx` | Replace `HttpQwenTTSClient` / `HttpOmniVoiceClient` with gRPC |
| Ref audio storage | Redis value (base64 JSON) | Split into Redis metadata + S3 blob to halve memory |
| Authentication | None | Add FastAPI middleware at the orchestrator edge |
