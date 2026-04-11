# Architecture (Phase 1)

This document describes the service layout introduced in Phase 1.
It complements [`SPECS.md`](SPECS.md), which covers licensing and model APIs.

## Service boundary

```
┌───────────────────────────────────────────────────────────────┐
│                       client (CLI / web UI)                   │
└──────────────────────────────┬────────────────────────────────┘
                               │ HTTP (JSON)
                               v
┌───────────────────────────────────────────────────────────────┐
│                    services/orchestrator                      │
│                                                               │
│  • VoiceSession lifecycle (create / refine / synthesize)      │
│  • InMemorySessionStore (pluggable via SessionStore Protocol) │
│  • Thin httpx clients for the two backends                    │
│  • No ML dependencies — runs on CPU only                      │
└────────────┬─────────────────────────────────┬────────────────┘
             │                                 │
             │ POST /design                    │ POST /clone
             v                                 v
┌──────────────────────────┐      ┌────────────────────────────┐
│ services/qwen_tts        │      │ services/omnivoice         │
│                          │      │                            │
│ env: transformers==4.57.3│      │ env: transformers>=5.3.0   │
│ model: Qwen3-TTS-12Hz    │      │ model: k2-fsa/OmniVoice    │
│        -1.7B-VoiceDesign │      │                            │
│                          │      │                            │
│ GPU: ~8-12 GB            │      │ GPU: ~6-10 GB              │
└──────────────────────────┘      └────────────────────────────┘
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

## Module layout

```
voice-design-research/
├── shared/
│   ├── __init__.py
│   └── schemas.py            ← Pydantic contracts (imported by every service)
├── services/
│   ├── qwen_tts/
│   │   ├── main.py           ← FastAPI app; /healthz, /design
│   │   └── requirements.txt
│   ├── omnivoice/
│   │   ├── main.py           ← FastAPI app; /healthz, /clone, /design
│   │   └── requirements.txt
│   └── orchestrator/
│       ├── main.py           ← FastAPI app; session endpoints
│       ├── clients.py        ← httpx-based backend clients + Protocols
│       ├── session_store.py  ← InMemorySessionStore + SessionStore Protocol
│       └── requirements.txt
├── tests/
│   └── test_orchestrator_mock.py   ← 8 passing tests, no GPU needed
├── docs/
│   ├── SPECS.md
│   └── ARCHITECTURE.md       ← this file
└── upstream/
    ├── Qwen3-TTS/            ← upstream snapshot
    └── OmniVoice/            ← upstream snapshot
```

## Skeleton-mode vs. Phase 2 inference

Both model services default to `*_SKELETON=1`, in which they start
without loading any model and return `503` / `501` for inference
endpoints. This is what allows the test suite to run without a GPU or
ML dependencies.

To enable real inference (Phase 2):

```bash
# In the qwen_tts container:
pip install qwen-tts                     # pins transformers==4.57.3
pip install flash-attn --no-build-isolation
export QWEN_TTS_SKELETON=0
uvicorn services.qwen_tts.main:app --port 8001

# In a SEPARATE omnivoice container:
pip install omnivoice                    # needs transformers>=5.3.0
export OMNIVOICE_SKELETON=0
uvicorn services.omnivoice.main:app --port 8002
```

Phase 2 will uncomment the real `from_pretrained(...)` / `generate(...)`
calls that currently live inside the docstrings of each service's
`lifespan` and handler functions.

## Running the tests

```bash
cd voice-design-research
pip install -r services/orchestrator/requirements.txt pytest pytest-asyncio
python -m pytest tests/ -v
```

Expected: `8 passed`.

## Pluggability points for later phases

| Component | Phase 1 choice | Swap-out path |
|---|---|---|
| Session store | `InMemorySessionStore` | Implement `SessionStore` Protocol with Redis / Postgres |
| Backend transport | HTTP/JSON via `httpx` | Replace `HttpQwenTTSClient` / `HttpOmniVoiceClient` with gRPC |
| Ref audio storage | In-memory dict | Move to object storage (S3) for multi-replica orchestrators |
| Authentication | None | Add FastAPI middleware at the orchestrator edge |
