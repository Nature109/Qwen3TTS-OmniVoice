# HANDOFF — voice-design-research

> **Audience:** A new Claude Code, Codex, or human engineer picking
> up this repository cold. Read this first. It's self-contained — you
> shouldn't need any prior context from a previous chat.
>
> **Last updated:** 2026-04-11 (after the Gradio UI + Option E merge).
> Current branch: `claude/voice-design-evaluation-RFIjp`.

## 1. What this project is, in 90 seconds

**Goal.** Combine **Qwen3-TTS** (free-form natural-language voice
design, 10 languages) with **OmniVoice** (zero-shot cloning, 646
languages) into one integrated system that lets a user:

1. Describe a voice in free text (e.g. "Male, 17, tenor, gaining
   confidence") *or* upload their own reference audio.
2. Refine it iteratively with natural-language modifiers like
   "もっとハスキーに" / "more energetic".
3. Synthesize arbitrary text in any of ~646 languages while
   preserving that voice identity.

**The core problem it solves.** Qwen3-TTS has the good prompt
interface but hard-fails outside its 10 languages. OmniVoice has
the language coverage but its `instruct` channel only accepts a
closed attribute vocabulary (gender/age/pitch/style/accent/dialect).
This repo wires them together via a **participating-reference-audio
bridge**: Qwen3-TTS generates a short styled reference clip, then
OmniVoice clones it into the target language.

**The non-obvious second discovery (Option E).** The same bridge
works for *user-uploaded* reference audio if you bypass OmniVoice's
`instruct` channel and do the styling *inside* Qwen3-TTS CustomVoice
via runtime speaker-embedding injection. The canonical proof is
`upstream/Qwen3-TTS/finetuning/sft_12hz.py:82, 155-156` — the Base
model's ECAPA-TDNN output is dimension-identical to CustomVoice's
`codec_embedding.weight[slot]` and the finetuning script writes
directly between them. We do the same mutation in memory, per
request, and release the slot afterward. See [`SPECS.md`](SPECS.md)
§ "追補: Option E" for the full rationale and
[`ARCHITECTURE.md`](ARCHITECTURE.md) for the data-flow diagram.

## 2. Repository map — where to look first

```
voice-design-research/
├── README.md                ← project overview (JP)
├── docs/
│   ├── SPECS.md             ← research: licensing, model APIs, Option E postscript
│   ├── ARCHITECTURE.md      ← service boundary, data flows, module layout
│   ├── DEPLOYMENT.md        ← how to run the full stack on GPU (or CPU skeleton)
│   └── HANDOFF.md           ← this file
├── shared/schemas.py        ← every Pydantic contract flowing over the wire
├── services/
│   ├── qwen_tts/            ← FastAPI wrapper for Qwen3-TTS (design + Option E)
│   ├── omnivoice/           ← FastAPI wrapper for OmniVoice
│   ├── orchestrator/        ← FastAPI bridge, session lifecycle, Redis store
│   └── gradio_ui/           ← Gradio web UI, CPU only, talks to orchestrator
├── docker/                  ← Dockerfiles + docker-compose.yml (4 services + Redis)
├── tests/                   ← 77 passing tests, all CPU-only
└── upstream/
    ├── Qwen3-TTS/           ← upstream snapshot (read-only, shallow clone)
    └── OmniVoice/           ← upstream snapshot (read-only, shallow clone)
```

**If you have 20 minutes**, read in this order:

1. This file (HANDOFF.md), sections 1-6.
2. `README.md` — project overview and current status.
3. `docs/ARCHITECTURE.md` — service boundary diagram and the two
   data flows (design, upload).
4. `shared/schemas.py` — all request/response shapes. Every cross-
   service call is one of these.
5. `services/orchestrator/main.py` — the "glue" layer. Reading
   this tells you what the system can actually do end-to-end.

**If you have an hour**, additionally:

6. `services/qwen_tts/backend.py` — the Option E slot-injection
   mechanism in `RealQwen3TTSBackend.clone_refine`.
7. `services/gradio_ui/client.py` — the Gradio-independent client
   logic; `generate()` is the one-stop dispatch function.
8. `docs/DEPLOYMENT.md` § 6.2 / 6.3 / 6.4 — three smoke-test recipes
   (Design via curl, Option E via curl, Gradio UI in browser).
9. `tests/test_orchestrator_mock.py` + `tests/test_qwen_tts_service.py`
   — behavioral contracts in executable form; read the test names
   alone and you'll know what's supported.

## 3. What's implemented and what's not

| Item | Status | Notes |
|---|---|---|
| Qwen3-TTS FastAPI wrapper (`/design`) | ✅ | `RealQwen3TTSBackend.generate_voice_design`. Validates `language ∈ QWEN_SUPPORTED_LANGUAGES` up front. |
| OmniVoice FastAPI wrapper (`/clone`) | ✅ | `RealOmniVoiceBackend.generate_clone`. Forwards any language string to the model; no orchestrator-side whitelist (OmniVoice validates internally). |
| Orchestrator session lifecycle | ✅ | create / get / refine / synthesize / delete + new `GET /voice/sessions/{id}/ref_audio`. |
| Design → Refine flow | ✅ | Each refine re-runs `/design` with the accumulated instruct. Seed preserved across refines. |
| **Upload → Refine flow (Option E)** | ✅ (merged, experimental) | Speaker embedding extracted once at upload, reused on every refine. Runtime slot injection into CustomVoice. See § 4 for caveats. |
| InMemorySessionStore | ✅ | Unit-test default. |
| RedisSessionStore | ✅ | Optimistic locking via WATCH/MULTI/EXEC, TTL-refreshing push_modifier. |
| Docker compose stack (4 services + Redis) | ✅ | GPU prod compose + CPU override for skeleton smoke tests. |
| Gradio UI | ✅ | Design/Upload toggle, Qwen-only/Full-pipeline toggle, 10 Qwen + 34 OmniVoice (with Japanese labels) + free-input. |
| **77 CPU-only tests** | ✅ | `python -m pytest tests/` finishes in <3 s. |
| Authentication / rate-limiting | ❌ | No auth on any endpoint. Add FastAPI middleware at the orchestrator edge if needed. |
| Per-user / multi-tenant isolation | ❌ | Session store is flat; any caller that knows a session_id can refine it. |
| Batch generation | ❌ | All backends accept single-example inputs; batch support would require changes in the backends and in the HTTP envelope. |
| Streaming output | ❌ | Qwen3-TTS supports streaming but the current wrapper materialises the full WAV before returning. |
| GPU validation of Option E (wire-level) | ✅ | First bring-up on an RTX 6000 Ada completed 2026-04-11. All `/extract_speaker_embedding` + `/clone_refine` + orchestrator Upload-session flows return 200 with valid audio. See § 3a for the recorded numbers. |
| GPU validation of Option E **audio quality** | ✅ | Human listen-through completed 2026-04-12 with a real OOD recording. Identity preservation ✅, most styles ✅, 4/5 cross-lang ✅. See § 4 for the full matrix. |

## 3a. First GPU bring-up — recorded numbers (2026-04-11)

These came from a single-GPU run on an RTX 6000 Ada (48 GB VRAM),
driver 550.127, CUDA 12.4, `QWEN_TTS_ATTN_IMPL=sdpa`, no FlashAttention,
services under bare venvs (not Docker). They replace several guesses
that were carrying over from the PoC phase.

| Metric | Prior estimate | Measured |
|---|---|---|
| Phase 2 VRAM (VoiceDesign + OmniVoice) | 12–14 GB | **~7 GB** |
| Option E VRAM (+ Base + CustomVoice) | 20–24 GB | **~16 GB** |
| Speaker embedding dim (ECAPA-TDNN → CustomVoice slot) | 192 or 512 | **2048** |
| `/design` latency (warm) | 2–5 s | ~1 s (first call ~5.6 s including warmup) |
| `/clone` latency | 3–8 s | ~1.8 s |
| `/clone_refine` latency | 3–8 s | ~3 s |
| N=4 parallel synthesize total time | single × N or less | **≈ single × N** (see § 8 open question) |

Notes:

- The speaker-embedding dim correction is the most important one —
  any doc referring to "192 or 512" is stale. The CustomVoice slot
  table is 2048-wide.
- The VRAM numbers were measured without FlashAttention and without
  sustained parallel load; expect the footprint to grow under both.
  The point is that Option E is no longer a "2-GPU feature" — it
  comfortably fits on a single 24 GB card with the sdpa kernel.
- The `/clone_refine` first call is a warmup; subsequent calls are
  closer to `/clone`.

## 4. Experimental: Option E GPU validation

**Risk.** The runtime slot-injection trick writes an arbitrary
ECAPA-TDNN embedding into `cvoice.model.talker.model.codec_embedding
.weight[slot]`. CustomVoice was trained on 9 preset speakers, not
on arbitrary out-of-distribution embeddings.

**What the first GPU bring-up proved.** The forward pass runs end
to end for arbitrary speaker embeddings — no `NotImplementedError:
Speaker ... not implemented`, no `KeyError: spk_is_dialect` in the
Chinese/auto language path, no numerical NaNs, and the returned
audio is a well-formed 24 kHz WAV of the expected duration. The
orchestrator Upload flow (create → synthesize → refine → cross-
language synth in ja/sw/zu) also returns 200 for every step. So
the mechanism is wired correctly and does not fail-open into
silence or noise.

**Human listen-through (2026-04-12).** A real out-of-distribution
human recording (6.5 s, 24 kHz mono) was used as the reference
audio for Option E. Results:

| Category | Verdict | Detail |
|---|---|---|
| **D-1 Identity preservation** | ✅ | Clone output with `instruct=None` is recognisably the same person. Stable across seeds. **Option E baseline is viable.** |
| D-2 Style: cheerful | ⚠️ | Single-seed: observed ✅. Cross-seed: **unstable**. See § 4d. |
| D-2 Style: whispered | ⚠️ | Single-seed: observed ✅. Cross-seed: **unstable**. |
| D-2 Style: gentle | ⚠️ | Single-seed: observed ✅. Cross-seed: **unstable**. |
| D-2 Style: angry | ❌ | Unstable across seeds. Articulatory descriptions no more stable than raw labels under controlled evaluation. |
| D-2 Style: husky | ⚠️ | Single-seed: observed ✅. Cross-seed: **unstable**. |
| D-3 OmniVoice clone (base) | ✅ | Identity preserved through OmniVoice re-clone. |
| D-3 OmniVoice clone (husky refine) | ⚠️ | Depends on upstream instruct stability. |
| D-4 Cross-lang: ja, sw, zu, es | ✅ | Same speaker identity in four non-English languages. |
| D-4 Cross-lang: fr | ❌ | Identity degraded in French. Follow-up: French with `instruct=None` preserves identity (✅); the failure is in OmniVoice's French clone when the reference has non-neutral prosody. |
| D-5 Long-form (32 s) | ✅ | No identity drift across the passage. |

> **Important caveat (2026-04-12):** The D-2 style results above were
> initially evaluated without seed control and reported as flat ✅/❌.
> After adding seed to `clone_refine` and re-evaluating with fixed
> seeds, all styles showed **significant cross-seed variance**. See § 4d
> for the full seed-aware analysis and revised production recommendations.

**Conclusion.** Identity preservation with `instruct=None` is solid
and production-ready. Styled Upload clones (any instruct) are
**unstable across seeds** — the instruct path on runtime-injected
OOD embeddings is not production-grade as a deterministic control.
The specific failure modes are:

1. **CustomVoice's instruct channel ignores emotion labels.**
   "angry", "shouting", "aggressive", and acoustic adjectives like
   "loud, sharp articulation, fast pace" all had no effect. The one
   variant that *did* work was a **physical articulatory description**:
   "tense jaw, clipped consonants, high energy, forceful projection".
   Meanwhile, VoiceDesign handles all angry variants correctly — so
   this is a CustomVoice-specific limitation, not a Qwen3-TTS-wide
   one.  **Workaround:** for Upload sessions, guide users toward
   articulatory descriptions. For Design sessions, no constraint.

2. **OmniVoice's French clone is fragile with styled references.**
   Follow-up experiments showed: French with `instruct=None`
   preserves identity fine (C-1 ✅). But French with *any* instruct
   (husky ❌, cheerful ❌) collapses identity. A Design-session
   French clone also failed, suggesting OmniVoice's French cloning
   itself is weak when the reference audio has non-neutral prosody.
   **Workaround:** for French output, skip the instruct refinement
   step (synthesize from the un-refined baseline reference) or
   accept degraded identity.

These are non-blocking for an initial release — the core value
proposition (free-form voice design → multilingual synthesis with
identity preservation) is validated for the majority of styles and
languages. Both issues have documented workarounds.

## 4a. Instruct expressivity guide

Follow-up testing (2026-04-12) mapped which instruct styles work
in each model path. This is useful for Gradio UI help text and for
prompt-engineering guidance.

| Instruct type | Upload / Option E (CustomVoice) | Design (VoiceDesign) |
|---|---|---|
| Register: husky, whispered | ✅ | ✅ |
| Energy: cheerful, gentle | ✅ | ✅ |
| Emotion label: angry, aggressive | ❌ (ignored) | ✅ |
| Acoustic adjective: loud, sharp, fast | ❌ (ignored) | ✅ |
| Articulatory: tense jaw, clipped consonants | ✅ | ✅ |

**Rule of thumb for Upload sessions:** describe *how the mouth
moves and what the body does*, not *how the voice sounds* or
*what emotion is being expressed*. CustomVoice's instruct decoder
appears to have been trained on a narrower style vocabulary than
VoiceDesign's.

## 4b. Embedding-space style transfer — 試行と失敗 (2026-04-12)

Branch `experiment/style-strength-control` で、CustomVoice の
instruct 表現力の制約を embedding 空間操作で突破する 2 つの
アプローチを実装・検証した。**どちらも知覚的に失敗した。**

### 試行 1: 線形補間 (Linear Interpolation)

```
blended = (1 - α) * user_emb + α * styled_emb
```

VoiceDesign で angry な音声を生成し、その ECAPA-TDNN embedding
を抽出。user embedding と線形補間して CustomVoice に注入。

**結果:** α=0.3 で既に別人の声に聞こえる。α を上げるほど identity
が完全に失われ、angry の度合いが上がるのではなく単に VoiceDesign
の話者に置き換わるだけ。**identity と style のトレードオフ曲線が
存在しない** — identity が先に壊れる。

**原因:** ECAPA-TDNN embedding は話者の identity を全体的にエン
コードしている。2 人の話者の embedding の中間点は「A っぽくて
B っぽい声」ではなく**第三の無関係な話者 C** になる。

### 試行 2: Style-Delta (摂動ベース)

```
blended = user_emb + α * (styled_emb - neutral_emb)
```

VoiceDesign で angry と neutral の embedding をそれぞれ生成し、
差分 (style delta) を user embedding に加算。user の位置から
style の方向にだけ移動させる。

**Cosine 類似度分析は有望だった:**

| α | cosine(result, user) |
|---|---|
| 0.3 | 0.9965 |
| 0.5 | 0.9904 |
| 1.0 | 0.9636 |

**しかし知覚的結果はほぼ同じだった:** α=0.3 で別人に聞こえる。
embedding 空間での cosine similarity が高くても、CustomVoice の
生成器 (codec_embedding → talker) は微小な摂動にも敏感で、人間の
知覚上の identity が維持されない。**Embedding 空間での距離と知覚
上の identity は非線形に対応している。**

### guidance_scale (OmniVoice CFG) の検証

OmniVoice に `guidance_scale` パラメータを露出し、0.5〜8.0 の
範囲でスイープ。**知覚上の変化はほぼゼロ。** Clone モードでは
conditional と unconditional の出力差が元から小さいため、CFG
スケールを変えても効果が出ない。

### 結論と今後のアプローチ

Embedding 空間での操作は identity 保持と style 付与を両立する
のに適していない。CustomVoice の codec_embedding → talker の
パスが embedding の微小な変化に対して非線形に反応するため、
embedding level での介入は知覚上の identity を破壊する。

**次に試すべきアプローチ** (上から優先度順):

1. **Instruct 自動リライト (方針 4):** 感情ラベルを調音的記述に
   自動変換。CustomVoice は "tense jaw, clipped consonants" には
   反応するので、LLM / ルールベースで変換層を挟む。embedding 操作
   を完全に回避でき、最も低リスク。
2. **Latent-space 操作:** codec_embedding ではなく talker の中間
   活性化 (hidden states) レベルで style 情報を注入。embedding
   より高次元かつ生成器に近い表現空間で操作するため、identity と
   style の分離がしやすい可能性がある。ただし upstream のモデル
   内部を深く理解する必要がある。
3. **Few-shot fine-tuning:** `sft_12hz.py` で user 音声 + 感情
   ラベルのペアを少数ショットで学習。最も確実だが per-user の
   コストが高い。

実験コードと 25 件の生成 WAV は `/workspace/audio_out/eval_new/`
および `/workspace/audio_out/eval_delta/` に残っている。

## 4d. Seed-aware re-evaluation (2026-04-12)

After adding `seed` to `clone_refine` (same mechanism as VoiceDesign's
`generate_voice_design`), we ran 7 styles × 2 seeds, all direct to
`/clone_refine` with no orchestrator in the path.

### Findings

1. **Seed determinism works perfectly.** Same seed + same inputs →
   byte-identical output (md5 verified across 3 repeats).

2. **`instruct=None` (baseline) is stable across seeds.** Both seed=42
   and seed=123 produce recognisable clones of the original speaker.

3. **All instruct styles are unstable across seeds.** cheerful,
   whispered, husky, gentle — all show significant variance when seed
   changes. A style that sounds right on one seed may lose identity
   or expressiveness on another.

4. **The previous ✅/❌ matrix was single-seed anecdotal.** What we
   reported as "cheerful ✅" was a lucky seed. Under controlled
   evaluation, no style is robustly ✅ across seeds.

### Revised production recommendations

| Path | Stability | Recommendation |
|---|---|---|
| Upload, `instruct=None` | ✅ stable | **Production-ready.** Recommended default. |
| Upload, any instruct | ⚠️ seed-dependent | **Experimental.** Requires decode stabilization or generate-rerank. |
| Design, any instruct | ✅ stable (seed-controlled) | **Production-ready.** VoiceDesign handles all styles. |

### Root cause hypothesis

CustomVoice was trained on 9 preset speakers. Runtime-injected OOD
embeddings are off-manifold for the instruct conditioning path. The
speaker slot strongly constrains the generation, and the instruct
signal is a weak secondary condition that gets amplified or suppressed
depending on the sampling trajectory. High-entropy decoding
(temperature=0.9, top_k=50) exposes this instability.

### Next steps (Codex-reviewed priority order)

1. **Decode policy sweep**: Try `do_sample=False`, `temperature` at
   0.2/0.4/0.6, tighter `top_k`/`top_p` — if lower entropy stabilizes
   the instruct path, this is the cheapest fix.
2. **Best-of-N + quality gate**: Generate N candidates, reject by
   source-embedding cosine, present top survivors.
3. **Compiler redesign**: Deferred — now positioned as "if instruct
   path becomes stable, compiler improves semantic resolution" rather
   than the primary fix.

## 4e. Phase 1b: Best-of-N pipeline validation (2026-04-13)

Full end-to-end orchestrator integration of Best-of-N + low-entropy
decode + cosine gate, tested on GPU with a real human recording.

### Implementation

- Upload create: always generates baseline neutral clone first
  (instruct=None, low_entropy) as immutable identity anchor
- Upload refine: generates N=3 candidates from curated seed bank
  [42, 7, 99] with low_entropy profile (T=0.3, k=20, p=0.9)
- Cosine gate: source_cos < 0.95 → hard reject
- Winner: highest source_cos among passing candidates
- Fallback: if all candidates rejected, use baseline neutral clone
- Response includes per-candidate metadata (scores, accept/reject)

### Results

| Test | Qwen reference | OmniVoice synth |
|---|---|---|
| Cheerful | ✅ identity + style | ✅ English preserved; ⚠️ Japanese slightly attenuated |
| Angry articulatory | ⚠️ identity OK but sounds cheerful, not angry | ✅ OmniVoice synth actually sounds angrier |
| Raw angry label | ✅ identity, ❌ no anger | ❌ no anger |
| Baseline | ✅ identity stable | — |

Cosine gate worked: Test 3 seed=7 (source_cos=0.9461) was correctly
rejected.

### Key findings

1. **Cheerful is production-candidate.** End-to-end success with
   identity + style preservation through OmniVoice.

2. **OmniVoice does NOT stably amplify style cues.** A single-shot
   observation suggested OmniVoice might amplify subtle anger from
   the reference, but follow-up reproduction (3 repeats) showed 0/3
   success. The original observation was OmniVoice sampling variance.
   However, **target text prosodic affordance is real**: anger-
   affording text ("Stop right there...") produced angry-sounding
   output 2/2, while neutral text did not. Final OmniVoice output
   emotion depends on reference cue × target text semantics, not
   reference alone.

3. **Angry is speaker-dependent, not model-broken.** The test
   speaker's recording is a subdued/downbeat voice. The prosodic
   distance from this baseline to "angry" is large. CustomVoice's
   instruct cannot overcome the embedding's prosodic constraint.
   Cheerful (upward energy shift) works because it's a shorter
   distance from the speaker's natural range.

4. **Low-entropy baseline has slightly drawn-out pronunciation.**
   Not a blocker (baseline is primarily an identity anchor), but
   user-facing neutral output might benefit from a default-profile
   variant.

### Revised product strategy (Codex-confirmed)

| Upload path | Stability | Recommendation |
|---|---|---|
| Neutral clone (`instruct=None`) | ✅ stable | **Production default.** |
| Near-field style (cheerful, gentle, whispered, husky) | ✅ practical with Best-of-N | **Production-candidate.** Speaker-dependent. |
| Far-field style (angry, shouting, forceful) | ⚠️ speaker-dependent | **Experimental.** Recommend Design session for strong emotion shifts. |
| Design session (any style) | ✅ stable | **Production-ready.** Full natural-language control. |

### Speaker prosodic range constraint

Upload styled refine success depends on the distance between the
reference speaker's natural prosodic range and the target style.
Styles that align with the speaker's habitual register (e.g.
cheerful for an energetic speaker, gentle for a calm speaker) are
more likely to succeed. Styles that require a large prosodic shift
(e.g. angry for a subdued speaker) may not pass the identity gate.

This should be surfaced in UX:
- "Upload styled refine works best for styles near your natural voice"
- "For dramatic emotion changes, use Design session"

## 4f. Bridge text + target text affordance (2026-04-13)

Follow-up experiment to determine whether anger-affording
`bridge_sample_text` helps embed anger cues in the Qwen reference.

### Setup
Fixed: speaker embedding, seed bank [42,7,99], low_entropy decode,
angry articulatory instruct. Variable: bridge_sample_text only.

4 bridge texts tested:
- neutral: "Hello, this is a sample of my voice..."
- imperative: "Stop right there. I told you not to do that again."
- clipped: "No. Listen to me. Stop that right now."
- tense: "Enough. I said stop. Right now. Do you hear me?"

Each winner synthesized with both neutral and anger-affording target
text via OmniVoice.

### Results

1. **Bridge text does help Qwen reference sound angrier.** ✅
   Anger-affording bridge text produces Qwen references with more
   anger cues than neutral bridge text.

2. **Target text effect >> bridge text effect.** The anger-
   affording target text ("Stop right there...") consistently
   produces angry-sounding OmniVoice output regardless of which
   bridge text was used. Bridge text differences, while audible
   on the Qwen reference, are largely washed out by the target
   text's prosodic influence on OmniVoice.

3. **Combination (angry bridge + angry target) is not notably
   stronger than angry target alone.** The target text is the
   dominant factor for final OmniVoice output emotion.

### Implications

- **For final output quality:** target text content matters more
  than reference style cues. OmniVoice's prosody generation is
  heavily driven by the target text semantics/structure.
- **bridge_sample_text optimization is useful but secondary.**
  It helps Qwen produce better references, but OmniVoice's
  target-text-driven prosody is the dominant factor.
- **This is a fundamental characteristic of the OmniVoice clone
  architecture**, not a bug. Clone models transfer identity from
  reference but derive prosody primarily from target text.

### Two-layer style model (confirmed)

| Layer | Controls | Dominant for |
|---|---|---|
| Qwen reference (instruct + bridge text) | Speaker identity + style cues | Identity |
| OmniVoice target text | Prosody, pacing, emotion expression | Final emotion |

The system has two independent style levers. Upload refine controls
the first; the user's input text naturally controls the second.

## 4c. 確定方針 — Codex レビュー (2026-04-12)

§ 4b の実験結果を Codex に相談し、以下の方針が確定した。

### 構造的な理解

CustomVoice は speaker_embedding を主条件、instruct を弱い
補助条件として扱う。embedding を動かすと style より先に identity
が壊れるのは偶然ではなく**構造的**。逆に言えば、speaker embedding
に触らず instruct 側を CustomVoice が理解できる言語に翻訳するのが
モデルに最も素直な戦略。

### 実装方針 (優先度順)

**1. Instruct 自動リライト (本命、プロダクト路線)**

感情ラベルを調音的記述に自動変換する 2 層構成:
- **ルールベース辞書**: 高頻度の感情ラベルを確定変換
- **LLM fallback**: 辞書にない入力のみ LLM で調音的記述に正規化

`style_strength` はリライトの強度段階に接続する:

| style_strength | angry の変換例 |
|---|---|
| weak (0.3) | "slightly tenser jaw, a bit more clipped consonants" |
| medium (0.6) | "tense jaw, clipped consonants, forceful projection" |
| strong (1.0) | "very tense jaw, sharply clipped consonants, strong projection, high physical energy" |

同様に `bridge_sample_text` の設計も効果がある可能性:
破裂音・短い句切りを含む文は怒り/強さが出やすい。

**2. Instruct prefix 強度スケーリング (研究スパイク)**

upstream の `text_projection` 後の instruct 由来埋め込みに
スケール係数 β を掛ける。identity 主条件 (speaker slot) を
壊さず、補助条件だけ強化できる可能性。最小改変で数日で試せる。

注意: instruct 部分が早い段階で speaker 条件に埋もれるなら
効きが弱い。

**3. Per-user LoRA fine-tuning (保険、別トラック)**

最も確実だが per-user コスト (学習時間・保存・versioning) が重い。
今のフェーズでは後回し。

### 打ち止め

- **Embedding 空間操作 (線形補間 / style-delta)**: 原則打ち止め。
  § 4b で知覚的に失敗することが確定。
- **OmniVoice guidance_scale**: clone モードで効果なしと確認。

**Fallback options** (retained for reference):

- **F0: ship Design → Refine only.** Keep Option E code-gated behind
  `QWEN_TTS_CLONE_REFINE_ENABLED=0` and document it as experimental.
  Zero regression vs the pre-Option-E architecture.
- **F1: OmniVoice attribute-based refine.** Route Upload sessions
  through `omnivoice.design(..., instruct="...")` with the closed
  attribute vocabulary (`gender, age, pitch, …`). Identity comes
  from the clone path, style from the attribute instruct. Refinement
  is coarse but works without Option E. Roughly 1 day of work in
  `services/orchestrator/main.py::refine_session`.
- **F2: Per-user LoRA finetune of CustomVoice.** Adapts CustomVoice
  to new speaker embeddings during enrollment using
  `upstream/Qwen3-TTS/finetuning/sft_12hz.py`. Accurate but needs
  per-user training time and infrastructure.

## 5. Running things

### Tests (CPU, no GPU, no model downloads)

```bash
cd voice-design-research
pip install -r services/orchestrator/requirements.txt \
            -r services/qwen_tts/requirements.txt \
            -r services/omnivoice/requirements.txt \
            -r services/gradio_ui/requirements.txt \
            pytest pytest-asyncio
python -m pytest tests/ -v
```

Expected: **77 passed in ~2.5 s.** Every test uses either
`InMemorySessionStore`, `fakeredis`, or an in-process fake backend,
so no network or GPU is involved.

### Full stack (CPU skeleton — for wiring validation only)

```bash
docker compose -f docker/docker-compose.yml \
               -f docker/docker-compose.cpu.yml up --build
# → /healthz endpoints OK, inference endpoints 503 (no models loaded)
```

### Full stack (GPU — real inference)

```bash
docker compose -f docker/docker-compose.yml up --build
# Then open http://localhost:7860 for the Gradio UI
```

For Option E (Upload → Refine), additionally set
`QWEN_TTS_CLONE_REFINE_ENABLED=1` on the `qwen_tts` service before
bringing up the stack. Expect ~8 GB of extra VRAM for the Base +
CustomVoice checkpoints.

### Single service (iterating on one file)

```bash
# Qwen3-TTS only
QWEN_TTS_SKELETON=0 \
QWEN_TTS_MODEL_PATH=Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign \
uvicorn services.qwen_tts.main:app --host 0.0.0.0 --port 8001

# Gradio UI only (orchestrator running elsewhere)
ORCHESTRATOR_URL=http://localhost:8000 \
python -m services.gradio_ui.app
```

## 6. Invariants you must not break

These are design decisions the codebase encodes. Changing them
requires a deliberate refactor, not a drive-by edit.

1. **The three ML environments cannot coexist.**
   `transformers==4.57.3` (Qwen3-TTS) and `transformers>=5.3.0`
   (OmniVoice) are a hard pin conflict. Keep the three services
   in separate images / venvs / processes.

2. **The orchestrator never imports torch.** Its entire
   `requirements.txt` is `fastapi + httpx + redis + pydantic`.
   Anything ML-ish goes in one of the model services.

3. **Backend protocols are the seam for testability.** Every
   real model call lives behind a `Protocol` (`Qwen3TTSBackend`,
   `OmniVoiceBackend`, `OrchestratorClient` for the UI). Tests
   inject fakes via `set_backend(...)` or dependency overrides.
   Do not add hardcoded `import qwen_tts` in handler code.

4. **Lazy imports in real backends.** `RealQwen3TTSBackend.__init__`
   imports `torch` / `qwen_tts` inside the function body so the
   module stays importable on CPU-only hosts. Follow the same
   pattern if you add a new real backend.

5. **Session store is the single source of truth for cached audio.**
   Handlers never hold audio in process memory between requests.
   Redis (or InMemorySessionStore) owns everything; the orchestrator
   reads it back via `store.get_ref_audio(session.ref_audio_id)`.

6. **Bridge language must be one of Qwen3-TTS's 10.** Validated in
   `shared.schemas.QWEN_SUPPORTED_LANGUAGES` and checked at the
   orchestrator edge. Qwen3-TTS hard-fails with `ValueError` on
   anything else, so don't relax the whitelist.

7. **Option E is opt-in and gated on an env var.** Don't change
   the default to `QWEN_TTS_CLONE_REFINE_ENABLED=1` until GPU
   validation (§ 4) passes, because the extra model loads consume
   ~8 GB of VRAM and existing Phase 2 deployments shouldn't
   regress silently.

8. **`VoiceSession.source` has a default of `"design"`.** Old
   Redis-stored sessions from before the Option E merge round-trip
   cleanly as design sessions — don't remove the default.

9. **The Gradio UI's `client.py` must not import `gradio`.** The
   pure-Python helpers (OrchestratorClient, WAV codec, `generate()`)
   live there precisely so `tests/test_gradio_ui_client.py` can
   run without the `gradio` package installed. Anything that needs
   `import gradio as gr` belongs in `app.py`.

10. **Runtime slot injection is locked.** `RealQwen3TTSBackend.
    clone_refine` holds `self._cvoice_lock` across the
    write-to-`codec_embedding.weight[slot]` and the subsequent
    `generate_custom_voice` call. Concurrent writers to the same
    slot would race, so the lock is load-bearing, not a perf
    mistake. If you want to parallelize, allocate slot-per-request
    from the pool *and* keep the lock per slot.

## 7. Common tasks and where they live

| Task | Start here |
|---|---|
| Add a new Qwen3-TTS endpoint | `services/qwen_tts/main.py` + extend `Qwen3TTSBackend` Protocol in `backend.py` + `FakeQwen3TTSBackend` in `tests/test_qwen_tts_service.py` |
| Add a new orchestrator session operation | `services/orchestrator/main.py` (handler) + `services/orchestrator/clients.py` (if it calls a backend) + `shared/schemas.py` (request/response) + `tests/test_orchestrator_mock.py` |
| Add a new language to the Gradio Target dropdown | `services/gradio_ui/client.py` → `OMNI_COMMON_LANGUAGES` list. The ISO code on the right side is what OmniVoice receives. The test `test_omni_common_languages_have_japanese_annotations` pins the Japanese-label invariant. |
| Make the session store persist for longer | `SESSION_TTL_SECONDS` env var on the orchestrator service. Both InMemory and Redis stores read it. |
| Change Qwen3-TTS model path | `QWEN_TTS_MODEL_PATH` env var. For Option E: `QWEN_TTS_BASE_MODEL_PATH` + `QWEN_TTS_CUSTOM_VOICE_MODEL_PATH`. |
| Debug why tests pass but real stack fails | Check the fake backend in the test file. If the fake returns something the real backend wouldn't, the contract is wrong. Then check `main.py` for missing input validation (e.g. did the test skip a `raise HTTPException` path?). |

## 4g. OmniVoice deterministic decode (2026-04-13)

`position_temperature` and `class_temperature` exposed on
`OmniCloneRequest` schema, OmniVoice backend, and endpoint.

### Determinism test results

| Condition | position_temp | class_temp | Deterministic |
|---|---|---|---|
| default | 5.0 | 0.0 | ❌ (3/3 different md5) |
| **pos=0, cls=0** | **0.0** | **0.0** | **✅ (3/3 identical md5)** |
| **pos=0 only** | **0.0** | (default) | **✅ (3/3 identical md5)** |
| pos=1, cls=0 | 1.0 | 0.0 | ❌ (3/3 different) |

**`position_temperature=0` alone is sufficient for full determinism.**
`class_temperature` is already 0 by default and has no additional
effect. Any `position_temperature > 0` introduces non-determinism.

The md5 for `pos=0` and `pos=0,cls=0` was identical, confirming
that `class_temperature` contributes nothing when already at default.

This resolves the OmniVoice evaluation reliability issue: all future
A/B comparisons of OmniVoice output can use `position_temperature=0`
to eliminate sampling variance.

## 8. Open questions / where fresh eyes would help

- **Speaker-dependent angry validation.** The tested speaker
  (subdued female) cannot produce angry. Need to test with an
  energetic/assertive speaker to confirm the prosodic range
  hypothesis. If angry works with a different speaker, the
  limitation is speaker-dependent, not model-wide.
- **Upload → Design fallback UX.** When Upload styled refine
  fails for a hard style, how to guide the user to Design session?
- **Concurrency under real load.** The `_SlotPool` + lock design
  serializes all clone_refine calls. Is that OK for a 10-req/s
  workload? A benchmark on a 2-GPU host would tell us. First data
  point from 2026-04-11 on a single GPU: **N=4 parallel synthesize
  calls ran in ≈ N × single-call time**, i.e. no observable parallelism.
  Likely causes: single-worker uvicorn (`--workers 1` default), or
  the OmniVoice `_cvoice_lock` holding across the full `generate`.
  Worth distinguishing before concluding anything about the slot
  pool design — it may never have been the bottleneck.
- **OmniVoice language coverage past the 34 UI presets.** The
  Gradio dropdown exposes 34 of 646. The "Other (free input)" path
  lets power users type any of the rest, but there's no autocomplete
  or validation. Do we want to ship the full 646-entry dropdown? A
  searchable combo box? Both have UX trade-offs.
- **Redis schema migration.** If we add more `VoiceSession` fields,
  old records must still deserialize. The current code uses Pydantic
  defaults which works for additive changes. If we ever rename or
  remove a field, we need an explicit migration path.
- **Observability.** No structured logging, no request tracing, no
  metrics. Fine for a PoC, insufficient for production.
- **Security model.** No auth, no rate limiting, no input size caps
  on uploaded audio. A `gradio` handler that accepts arbitrary WAV
  uploads is a soft attack surface; we should cap duration + file
  size before base64-encoding into the payload.

## 9. Commit and branch hygiene

- **Branch:** `claude/voice-design-evaluation-RFIjp`. All work so
  far has landed here. The upstream has not asked for a PR yet;
  check with the operator before merging into `main`.
- **Commit style:** One-line subject + prose body explaining the
  *why*. Option E and Gradio UI commits are exemplars — look at
  `git log --oneline` and pick the long ones.
- **Tests are gate-keeping.** If `python -m pytest tests/` isn't
  green, do not commit. The suite is fast (<3 s) so there's no
  excuse.
- **Upstream snapshots are read-only.** Everything under
  `upstream/Qwen3-TTS/` and `upstream/OmniVoice/` is a shallow
  clone for reference. If you need to patch upstream behaviour,
  do it in *your* backend wrapper via monkey-patching at service
  startup, not by editing upstream files. The Option E slot-injection
  is a canonical example: it mutates upstream model state at
  runtime without touching a single upstream file.

## 10. Pointers to deeper reading

- [`README.md`](../README.md) — project overview with a Japanese
  status table.
- [`docs/SPECS.md`](SPECS.md) — research phase notes (licensing,
  model APIs, dependency conflict) + Option E postscript.
- [`docs/ARCHITECTURE.md`](ARCHITECTURE.md) — service boundary,
  data-flow diagrams for both Design and Upload flows, module
  layout, skeleton-vs-real table, session store details.
- [`docs/DEPLOYMENT.md`](DEPLOYMENT.md) — GPU environment setup,
  env var tables for every service, three curl-based smoke tests,
  troubleshooting.
- [`docker/README.md`](../docker/README.md) — Docker-specific
  quickstart, GPU allocation, model weight caching, stopping the
  stack.
- `upstream/Qwen3-TTS/finetuning/sft_12hz.py` lines 82 and 155-156
  — read these if you want to truly understand Option E. Six
  lines of upstream code are the entire justification.
- `upstream/Qwen3-TTS/qwen_tts/core/models/modeling_qwen3_tts.py`
  lines 1441, 1447-1448, 1830, 2087-2106, 2120, 2171 — the
  receiving side of the slot-injection mechanism.

---

**If anything in this document contradicts the code, the code
wins** — edit this file to match. The docs are here to save you
time, not to be enforcement.
