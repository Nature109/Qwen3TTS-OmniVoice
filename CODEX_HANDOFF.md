# Codex 引継ぎ — Qwen3-TTS × OmniVoice 統合研究

> **宛先:** Codex (または後続の Claude Code / 人間エンジニア)
> **最終更新:** 2026-04-12
> **ブランチ:** main (検証済み実装) + `experiment/style-strength-control` (実験ブランチ、後述)
> **前提:** `docs/HANDOFF.md` を既に読んでいれば §1–3 は飛ばして §4 から読める。
> 読んでいなければ、まず `docs/HANDOFF.md` § 1–3 を先に通してからこの文書に戻ること。

---

## 1. このプロジェクトが解決する問題

Qwen3-TTS (自然言語で声をデザイン、10 言語) と OmniVoice (ゼロショット声クローン、646 言語) を組み合わせて、「自由形式のテキストで声を設計し、任意の言語で合成する」統合システムを構築する研究。

> **Goal.** Combine **Qwen3-TTS** (free-form natural-language voice design, 10 languages) with **OmniVoice** (zero-shot cloning, 646 languages) into one integrated system that lets a user:
> 1. Describe a voice in free text (e.g. "Male, 17, tenor, gaining confidence") *or* upload their own reference audio.
> 2. Refine it iteratively with natural-language modifiers like "もっとハスキーに" / "more energetic".
> 3. Synthesize arbitrary text in any of ~646 languages while preserving that voice identity.
>
> — `docs/HANDOFF.md` § 1

2 つの経路がある:

- **Design session**: Qwen3-TTS の VoiceDesign で参照音声を生成 → OmniVoice で任意言語にクローン
- **Upload session (Option E)**: ユーザーの録音から ECAPA-TDNN speaker embedding を抽出 → CustomVoice の `codec_embedding` スロットに runtime 注入 → 自由形式 instruct で refine → OmniVoice で多言語化

## 2. 今回のセッションで何をやったか

2026-04-11〜12 にかけて、RunPod の RTX 6000 Ada (48 GB) 上で **前担当者が設計した全フェーズの実機テストを実行**した。Docker が使えない環境だったため、ネイティブ venv で構築。

### やったこと

1. **環境構築**: transformers バージョン衝突のため 2 つの venv を分離構築。torch 昇格 (omnivoice は 2.5+ 必須)、cuDNN init エラー回避、HF cache 二重化問題、sox 依存など 5 件のハマりどころを解消し `docs/DEPLOYMENT.md` §7.7–7.10 に全て記録
2. **CPU テスト (77 tests)**: 全合格を確認
3. **Phase A (ブート健全性)**: 3 サービス起動、healthcheck、VRAM ベースライン測定
4. **Phase B (Design フロー)**: `/design` → `/clone` → orchestrator session → 多言語 synth → refine ループ、全合格
5. **Phase C (Option E wire-level)**: `/extract_speaker_embedding` → `/clone_refine` → Upload session 全パス、dim=2048 を確認
6. **Phase D (Option E 品質検証)**: 本人録音での identity 保持、5 種の style control、5 言語 cross-language identity、長文 identity drift テスト
7. **Phase E (統合)**: Redis 永続化 (orchestrator 再起動後もセッション生存)、N=4 並行テスト
8. **Phase F (障害)**: 無効入力の graceful error、20 並行 upload の VRAM/timeout 挙動
9. **追加実験**: angry の instruct 言い換え 5 パターン、VoiceDesign との比較、French identity 劣化の 6 段階切り分け

## 3. 実測値 — 設計時の推定との差分

> | Metric | Prior estimate | Measured |
> |---|---|---|
> | Phase 2 VRAM (VoiceDesign + OmniVoice) | 12–14 GB | **~7 GB** |
> | Option E VRAM (+ Base + CustomVoice) | 20–24 GB | **~16 GB** |
> | Speaker embedding dim (ECAPA-TDNN → CustomVoice slot) | 192 or 512 | **2048** |
> | `/design` latency (warm) | 2–5 s | ~1 s (first call ~5.6 s including warmup) |
> | `/clone` latency | 3–8 s | ~1.8 s |
> | `/clone_refine` latency | 3–8 s | ~3 s |
> | N=4 parallel synthesize total time | single × N or less | **≈ single × N** |
>
> — `docs/HANDOFF.md` § 3a

**最大の訂正は speaker embedding dim = 2048。** HANDOFF/SPECS で「192 or 512」と推定されていたが実測で 2048 と判明。Option E の VRAM も「2 GPU 必須」から「単一 24 GB GPU に余裕で収まる」に訂正済み。

## 4. Option E の品質検証結果 — プロジェクト最大の未知だったもの

> **D-1 Identity preservation** | ✅ | Clone output is recognisably the same person as the original recording. **Option E is viable.**
>
> — `docs/HANDOFF.md` § 4

**Option E は動作する。** fine-tuning 無しで、任意のユーザー録音から speaker embedding を抽出し、CustomVoice に注入して自由形式 instruct と組み合わせられることが人の耳で確認された。

### 品質マトリクス全体

> | Category | Verdict | Detail |
> |---|---|---|
> | **D-1 Identity preservation** | ✅ | Clone output is recognisably the same person as the original recording. |
> | D-2 Style: cheerful | ✅ | Brighter tone, same speaker. |
> | D-2 Style: whispered | ✅ | Clearly softer / quieter. |
> | D-2 Style: gentle | ✅ | Reassuring quality audible. |
> | D-2 Style: angry | ⚠️ | Emotion labels and acoustic adjectives are ignored by CustomVoice. Only **articulatory descriptions** ("tense jaw, clipped consonants, high energy, forceful projection") were effective. |
> | D-2 Style: husky | ✅ | Audible change toward huskiness. |
> | D-3 OmniVoice clone (base) | ✅ | Identity preserved through OmniVoice re-clone. |
> | D-3 OmniVoice clone (husky refine) | ✅ | Style + identity both survive the second model hop. |
> | D-4 Cross-lang: ja, sw, zu, es | ✅ | Same speaker identity in four non-English languages. |
> | D-4 Cross-lang: fr | ❌ | Identity degraded in French. |
> | D-5 Long-form (32 s) | ✅ | No identity drift across the passage. |
>
> — `docs/HANDOFF.md` § 4

### ❌ 2 件の原因と対処 (追加実験で特定済み)

#### angry: CustomVoice の instruct decoder が感情ラベルを無視する

> | Instruct type | Upload / Option E (CustomVoice) | Design (VoiceDesign) |
> |---|---|---|
> | Register: husky, whispered | ✅ | ✅ |
> | Energy: cheerful, gentle | ✅ | ✅ |
> | Emotion label: angry, aggressive | ❌ (ignored) | ✅ |
> | Acoustic adjective: loud, sharp, fast | ❌ (ignored) | ✅ |
> | Articulatory: tense jaw, clipped consonants | ✅ | ✅ |
>
> **Rule of thumb for Upload sessions:** describe *how the mouth moves and what the body does*, not *how the voice sounds* or *what emotion is being expressed*.
>
> — `docs/HANDOFF.md` § 4a

追加実験で 5 パターンの instruct 言い換えを試し、**唯一効いたのは調音的記述** ("tense jaw, clipped consonants, high energy, forceful projection") だった。VoiceDesign 側では "angry" がそのまま効くので、これは CustomVoice モデル固有の制約。

**対処:** Upload session 向けの instruct ガイドラインを設ける (Gradio UI のヘルプテキスト等)。Design session は制約なし。

#### French: OmniVoice の French clone が styled reference に弱い

> Follow-up experiments showed: French with `instruct=None` preserves identity fine (C-1 ✅). But French with *any* instruct (husky ❌, cheerful ❌) collapses identity. A Design-session French clone also failed, suggesting OmniVoice's French cloning itself is weak when the reference audio has non-neutral prosody.
>
> — `docs/HANDOFF.md` § 4

6 段階の切り分け実験 (Exp-C) で確定:
- French + instruct なし → identity ✅ (問題ない)
- French + instruct あり (husky/cheerful) → identity ❌
- Design session (Option E 不使用) + French → 同じく崩壊

→ **Option E の問題ではなく、OmniVoice の French clone が非中立的な参照音声に対して脆弱。**

**対処:** French 出力時は instruct refine をスキップし baseline reference から直接 synth する。

## 5. 並行性の実態

> First data point from 2026-04-11 on a single GPU: **N=4 parallel synthesize calls ran in ≈ N × single-call time**, i.e. no observable parallelism. Likely causes: single-worker uvicorn (`--workers 1` default), or the OmniVoice `_cvoice_lock` holding across the full `generate`.
>
> — `docs/HANDOFF.md` § 8

Phase F-2 で 20 並行 upload create を実施。17/20 成功、3 件は orchestrator → qwen_tts 間の httpx ReadTimeout (デフォルト ~120s)。`_cvoice_lock` がモデル全体を直列化しているため、20 リクエストが完全に直列処理されて tail latency が timeout を超過。VRAM は +178 MiB と安定しており、slot pool は想定どおり動作。

**ボトルネックは slot pool ではなくグローバルロック。** slot 毎のロック化 or uvicorn workers 増がスケーラビリティの次の一手。

## 6. 環境構築で踏んだ地雷 (次回のため)

全て `docs/DEPLOYMENT.md` §7.6–7.10 に記録済みだが、特に重要な 3 つ:

1. **`HF_HOME` と `TRANSFORMERS_CACHE` を同時設定するな** — transformers と huggingface_hub が別ディレクトリに書いて不整合になる (`docs/DEPLOYMENT.md` § 7.8)
2. **omnivoice は torch 2.5+ 必須** — `torch.nn.attention.flex_attention` を使うため (`docs/DEPLOYMENT.md` § 7.10)
3. **cuDNN init error の回避** — omni venv の torch 2.6 bundled cuDNN が初期化に失敗する場合 `torch.backends.cudnn.enabled = False` で起動 (`docs/DEPLOYMENT.md` § 7.9)

## 7. 残っている作業

### 今回のセッションで更新済みのドキュメント

| ファイル | 更新内容 |
|---|---|
| `docs/HANDOFF.md` | § 3a (実測値), § 4 (品質検証結果), § 4a (instruct expressivity guide), § 8 (並行性) |
| `docs/DEPLOYMENT.md` | § 1 (VRAM 実測テーブル), § 7.6–7.10 (5 件のトラブルシュート) |
| `docs/SPECS.md` | Option E 検証結果テーブル + 結論を更新 |
| `README.md` | Option E ステータスを「実験的」→「GPU 実機検証済み」に昇格 |

### 未解決の open question (HANDOFF § 8 参照)

| 項目 | 状況 | 次のアクション |
|---|---|---|
| **Gradio UI ブラウザテスト** | 未実施 | `ORCHESTRATOR_URL=http://localhost:8100` で起動し HANDOFF § 6.4 のチェックリストを手動で通す |
| **並行スケーラビリティ** | ボトルネック = グローバルロックと判明 | slot 毎のロック化 or `--workers N` の影響を測る |
| **OmniVoice 646 言語 UI** | 34 のみプリセット | searchable combo box or 全件 dropdown の UX 判断 |
| **認証 / rate limiting** | なし | orchestrator edge に FastAPI middleware |
| **構造化ログ / tracing** | なし | production 化前に必要 |
| **French 品質改善** | OmniVoice 側の制限と判明 | instruct なし回避策で十分か、OmniVoice upstream に issue を立てるか |
| **CustomVoice instruct 表現力** | 方針確定 (§ 4c): instruct リライト層が本命、latent-space spike が研究枠 | 実装着手: ルールベース辞書 + LLM fallback の 2 層リライト |

## 7a. Embedding 操作による style 強化の試行と失敗

Branch `experiment/style-strength-control` で実装・検証した。
詳細は `docs/HANDOFF.md` § 4b。

### 試行 1: 線形補間 — `(1-α)*user + α*styled`

**結果: ❌** α=0.3 で既に別人。style のトレードオフ曲線が存在しない。

### 試行 2: Style-Delta — `user + α*(styled - neutral)`

cosine(result, user) は α=0.5 でも 0.99 を維持していたが、
**知覚的には同じく α=0.3 で別人。** Embedding 空間での数値的
近さと知覚上の identity は非線形に対応している。

### guidance_scale (OmniVoice CFG)

0.5〜8.0 をスイープ。**知覚上の変化ゼロ。** Clone モードでは
CFG が実質的に効かない。

### 学んだこと

> Embedding 空間での cosine similarity が高くても、CustomVoice の
> 生成器 (codec_embedding → talker) は微小な摂動にも敏感で、人間の
> 知覚上の identity が維持されない。
>
> — `docs/HANDOFF.md` § 4b

**ECAPA-TDNN の speaker embedding 空間は、identity と style が
分離可能な構造になっていない。** この空間でいくら操作しても
identity を壊さずに style だけ注入することはできない。

### 次のアプローチ候補

1. **Instruct 自動リライト:** 感情ラベル → 調音的記述に自動変換。
   CustomVoice は "tense jaw, clipped consonants" に反応するので、
   embedding 操作を完全に回避。最も低リスク。
2. **Latent-space 操作:** codec_embedding ではなく talker の中間
   hidden states レベルで style 注入。より高次元で生成器に近い。
3. **Few-shot fine-tuning:** per-user LoRA。最も確実だが高コスト。

### テスト資産の場所

| パス | 内容 |
|---|---|
| `/workspace/audio_out/real_*.wav` | 本人録音での Option E 検証音声 (15 ファイル) |
| `/workspace/audio_out/exp*.wav` | 追加実験 (angry 言い換え 5 種 + French 切り分け 7 種) |
| `/workspace/audio_out/b*.wav`, `d*.wav` | Phase B/D の初期テスト音声 |
| `/workspace/run_tests.py` | Phase A+B+E3+F1 自動テスト |
| `/workspace/run_option_e.py` | Phase C+D+E2 自動テスト |
| `/workspace/run_real_voice.py` | 本人録音での D-1〜D-5 + determinism |
| `/workspace/run_followup.py` | angry 言い換え + French 切り分け |
| `/workspace/run_f2_stress.py` | 20 並行 upload ストレステスト |
| `/workspace/run_style_strength_eval.py` | 方針 1 線形補間の聴感評価 |
| `/workspace/run_style_delta_eval.py` | 方針 1 style-delta の聴感評価 |
| `/workspace/audio_out/eval_new/` | 線形補間 + guidance_scale の生成 WAV (15 件) |
| `/workspace/audio_out/eval_delta/` | style-delta の生成 WAV (10 件) |
| `/workspace/start_services.sh` | 3 サービス起動 (port 8100/8101/8102) |
| `/workspace/start_omni.py` | cuDNN 無効化ラッパー |

## 8. 読むべきドキュメントの順番

1. **`docs/HANDOFF.md`** — § 1 (90 秒概要), § 3a (実測値), § 4 + 4a + 4b (品質検証 + instruct ガイド + embedding 実験)
2. **`docs/ARCHITECTURE.md`** — Design/Upload 両フローのデータフロー図
3. **`shared/schemas.py`** — 全 Pydantic コントラクト
4. **`services/orchestrator/main.py`** — システムが end-to-end で何をできるか
5. **`docs/DEPLOYMENT.md`** — 環境構築、§ 7 のトラブルシュートは必読

---

> **If anything in this document contradicts the code, the code wins** — edit this file to match.
>
> — `docs/HANDOFF.md` 末尾
