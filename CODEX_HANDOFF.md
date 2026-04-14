# Codex 引継ぎ — Qwen3-TTS × OmniVoice 統合研究

> **宛先:** Codex
> **最終更新:** 2026-04-13
> **ブランチ:** `experiment/phase-1a-decode-sweep` (最新の実験コード)
> **main ブランチ:** Phase 4 + Option E + Gradio UI まで完了
> **読むべきドキュメント:** `docs/HANDOFF.md` が最も包括的 (§ 1–10)

---

## 1. プロジェクト概要 (90 秒版)

Qwen3-TTS (自然言語で声をデザイン、10 言語) と OmniVoice (ゼロショット声クローン、646 言語) を組み合わせて、自由形式のテキストで声を設計し、任意の言語で合成する統合システムを構築する研究。

2 つの経路がある:
- **Design session**: VoiceDesign モデルで参照音声を生成 → OmniVoice で任意言語にクローン。VoiceDesign は全 instruct タイプに native 対応。
- **Upload session (Option E)**: ユーザー録音から ECAPA-TDNN speaker embedding (dim=2048) を抽出 → CustomVoice の `codec_embedding` スロットに runtime 注入 → instruct で refine → OmniVoice で多言語化。

## 2. 現在の到達点

### 動作確認済み (main ブランチ)
- 4 サービス (qwen_tts / omnivoice / orchestrator / gradio_ui) + Redis
- 108 CPU tests green
- GPU 実機検証: RTX 6000 Ada (48GB), VRAM ~16GB (Option E フル)

### experiment ブランチで検証済み
- `clone_refine` への seed 制御 → byte-identical 再現性
- decode profile sweep (greedy / low_entropy / mid_entropy / default)
- Best-of-N (N=3) + cosine identity gate (source_cos < 0.95 = reject)
- bridge_sample_text の style-aware 設計実験

## 3. Upload styled refine の研究結果まとめ

これが今回の研究の中心テーマ。以下の順序で検証した:

### Phase 1: 基本品質 (seed なし)
- identity 保持 (instruct=None): ✅ 安定
- cheerful/whispered/husky/gentle: ✅ だが単発評価だった
- angry: ❌ CustomVoice が感情ラベルを無視

### Phase 2: seed 固定で再評価 → 全スタイルが不安定と判明
- seed を clone_refine に追加、byte-identical 再現を確認
- **全 instruct スタイルが cross-seed で不安定**。baseline (None) だけ安定
- 前回の cheerful ✅ は lucky seed だった
- → 「Upload instruct path は全般的に unstable」と一旦結論

### Phase 3: decode policy sweep → 安定化の兆し
- low_entropy (T=0.3, k=20, p=0.9) で cheerful が 3 seed 中ほぼ安定
- 4 profile × 3 seed × cheerful: identity 11/12 ✅, style 11/12 ✅
- → **decode tuning で near-field style は stabilizable** と判明

### Phase 4: Best-of-N orchestrator 統合 (現在のコード)
- N=3 seed bank [42, 7, 99] + low_entropy + cosine gate
- cheerful: ✅ end-to-end 成功 (Qwen reference + OmniVoice synth)
- angry articulatory: Qwen reference は angry に聞こえないが、一部条件で成功
- raw angry label: ❌ 依然弱い

### Phase 5: Follow-up 実験 → 2 つの重大発見

**発見 1: OmniVoice style amplification は幻だった**
- 同一 Qwen winner → OmniVoice synth 3 回 → 0/3 で angry 再現なし
- 前回の「OmniVoice が anger を増幅した」は sampling variance の lucky hit

**発見 2: target text の prosodic affordance が最終出力感情の支配要因**
- anger-affording text ("Stop right there...") → 2/2 angry
- neutral text → 0/3 angry
- → OmniVoice の感情表現は reference style cue より target text 内容に依存

### Phase 6: bridge_sample_text sweep → target text >> bridge text
- 4 種の bridge text (neutral/imperative/clipped/tense) × angry instruct
- bridge text は Qwen reference の angry cue を改善する ✅
- しかし **final OmniVoice 出力では target text 効果 >> bridge text 効果**
- angry bridge + angry target の組み合わせが angry target 単独より顕著に強いわけではない

### 確定した二層モデル

| Layer | Controls | Dominant for |
|---|---|---|
| Qwen reference (instruct + bridge text) | Speaker identity + style cues | Identity |
| OmniVoice target text | Prosody, pacing, emotion expression | Final emotion |

## 4. 試して失敗したアプローチ (docs/HANDOFF.md § 4b 参照)

| アプローチ | 結果 | 理由 |
|---|---|---|
| Embedding 線形補間 | ❌ α=0.3 で別人 | ECAPA-TDNN は identity/style 分離不可 |
| Style-delta (user + α*(styled-neutral)) | ❌ cosine 0.99 でも知覚的に別人 | codec_embedding→talker が微小摂動に過敏 |
| OmniVoice guidance_scale | ❌ 知覚変化ゼロ | clone mode で CFG が実質無効 |
| Broad regex prompt compiler | ❌ multi-match で bloat、既存 instruct を破壊 | 文字列置換アプローチの構造的欠点 |

## 5. 確定した product strategy

| Upload path | Stability | Recommendation |
|---|---|---|
| Neutral clone (instruct=None) | ✅ stable | Production default |
| Near-field style (cheerful, gentle, whispered, husky) | ✅ practical with Best-of-N | Production-candidate (speaker-dependent) |
| Far-field style (angry, shouting) | ⚠️ speaker-dependent | Experimental; Design session 推奨 |
| Design session (any style) | ✅ stable | Production-ready |

## 6. 未解決の技術課題 (優先度順)

### a. OmniVoice deterministic 化
OmniVoice 出力が非決定的 (md5 毎回異なる)。`position_temperature=0` / `class_temperature=0` で fix できる可能性。backend に露出して sweep が必要。

### b. 別声質での angry 検証
現在のテスト話者は subdued female。energetic speaker で angry が通れば prosodic range 仮説が強化される。

### c. compiler 再設計 (style_plan → canonical render)
broad regex は失敗。将来的には intent parse → style plan → short canonical prompt の形に。ただし decode tuning + Best-of-N が主戦略であり、compiler は補助。

## 7. コードの構成

### 重要ファイル
| パス | 内容 |
|---|---|
| `shared/schemas.py` | 全 Pydantic コントラクト。QwenCloneRefineRequest に seed + decode params あり |
| `services/orchestrator/main.py` | Upload create (baseline必須) + refine (Best-of-N + cosine gate) |
| `services/orchestrator/prompt_compiler.py` | disabled。将来の intent parser 用に残存 |
| `services/qwen_tts/backend.py` | RealQwen3TTSBackend.clone_refine (seed + **kwargs for decode) |
| `services/omnivoice/backend.py` | guidance_scale passthrough (効果なしと確認済み) |
| `docs/HANDOFF.md` | § 3a (実測値), § 4–4f (全実験結果), § 4c (方針), § 8 (open questions) |

### ブランチ構成
| ブランチ | 内容 |
|---|---|
| `main` | Phase 4 + Option E + Gradio UI (77 tests) |
| `experiment/style-strength-control` | seed + embed interp + compiler (108 tests, committed) |
| `experiment/phase-1a-decode-sweep` | decode sweep + Best-of-N + bridge text sweep (108 tests, uncommitted changes) |

### テスト資産
| パス | 内容 |
|---|---|
| `/workspace/audio_out/phase1a/` | decode profile × seed sweep (17 files) |
| `/workspace/audio_out/phase1b/` | orchestrator Best-of-N 検証 (9 files) |
| `/workspace/audio_out/phase1b_followup/` | amplification 再現性 + language 比較 (12 files) |
| `/workspace/audio_out/bridge_text_sweep/` | bridge text × target text 交差実験 (16 files) |

## 8. 読む順序

1. **この文書** — 全体像
2. **`docs/HANDOFF.md`** § 1 (90 秒概要), § 3a (実測値), § 4e–4f (最新実験結果)
3. **`services/orchestrator/main.py`** — Best-of-N + cosine gate の実装
4. **`docs/HANDOFF.md`** § 4b (失敗したアプローチ), § 4c–4d (方針と seed 分析)
