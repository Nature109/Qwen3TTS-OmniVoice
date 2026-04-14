# voice-design-research

**Qwen3-TTS × OmniVoice** を組み合わせて 600+ 言語で自由形式のボイスデザインを実現するための統合研究リポジトリ。

## 目的

OmniVoice は 646 言語のゼロショット TTS を提供する一方、Voice Design 機能は属性カンマ区切り (`gender, age, pitch, accent`) と表現の自由度が低い。Qwen3-TTS は自然言語 instruct で詳細なボイスデザインができるが、対応言語は 10 言語のみ。

このリポジトリでは両者を組み合わせ、

1. Qwen3-TTS の自然言語 instruct でターゲットの声を設計
2. その出力を参照音声として OmniVoice に渡し、任意の言語で合成
3. 「もっと元気に」等の追加プロンプトで補正可能なセッション管理を構築

する統合システムの設計・PoC を行う。

## ディレクトリ構成

```
voice-design-research/
├── README.md            このファイル
├── LICENSE              Apache 2.0
├── NOTICE               upstream プロジェクトへの帰属表示
├── .gitignore
├── docs/
│   ├── SPECS.md         技術仕様書 (ライセンス・API・統合方針)
│   ├── ARCHITECTURE.md  サービス構成とデータフロー (Design/Upload両経路)
│   ├── DEPLOYMENT.md    GPU環境での起動手順・環境変数・トラブルシュート
│   └── HANDOFF.md       他セッション (Claude Code / Codex) への引き継ぎ資料
├── shared/
│   └── schemas.py       Pydantic 共通スキーマ
├── services/
│   ├── qwen_tts/        Qwen3-TTS FastAPI ラッパー (transformers 4.57 環境)
│   │                    VoiceDesign + Option E (Base+CustomVoice) をサポート
│   ├── omnivoice/       OmniVoice FastAPI ラッパー (transformers 5.3+ 環境)
│   ├── orchestrator/    セッション管理 + ブリッジロジック (ML依存なし)
│   │                    Design / Upload セッション両方をルーティング
│   └── gradio_ui/       Gradio Webフロントエンド (CPU, ML依存なし)
├── docker/
│   ├── qwen_tts.Dockerfile           CUDA + transformers 4.57
│   ├── omnivoice.Dockerfile          CUDA + transformers 5.3+
│   ├── orchestrator.Dockerfile       python:3.11-slim (CPU)
│   ├── gradio_ui.Dockerfile          python:3.11-slim (CPU)
│   ├── docker-compose.yml            フル本番構成 (GPU + Redis + 4サービス)
│   ├── docker-compose.cpu.yml        GPU無し用 skeleton override
│   └── README.md                     Docker使用方法
├── tests/                  77 tests 全てCPUで実行可能
│   ├── test_gradio_ui_client.py     17 tests (Gradio UI のピュアロジック)
│   ├── test_omnivoice_service.py    13 tests
│   ├── test_orchestrator_mock.py    17 tests (Design + Upload 両経路)
│   ├── test_qwen_tts_service.py     14 tests (Design + clone_refine)
│   └── test_redis_session_store.py  16 tests (Upload source round-trip 含む)
└── upstream/
    ├── Qwen3-TTS/       https://github.com/QwenLM/Qwen3-TTS (Apache 2.0)
    └── OmniVoice/       https://github.com/k2-fsa/OmniVoice (Apache 2.0)
```

`upstream/` 配下は外部プロジェクトのスナップショット (shallow clone) を保持。改変時は変更ファイルに注記を残し、NOTICE に従うこと。

## ステータス

- **Phase 1 (完了)**: サービス骨格 + 共通スキーマ + セッション管理 + モックテスト
- **Phase 2 — Qwen3-TTS 側 (完了)**: `RealQwen3TTSBackend` + Protocol抽象化 + FakeBackendでのHTTP/seed/言語検証
- **Phase 2 — OmniVoice 側 (完了)**: `RealOmniVoiceBackend` + Protocol抽象化 + FakeBackendでのHTTP/ref audio/language検証
- **Phase 3 (完了)**: `RedisSessionStore` 追加 (永続化 + マルチレプリカ対応)、optimistic locking、fakeredisによる単体+統合テスト
- **Phase 4 (完了)**: 3サービスのDockerfile + docker-compose.yml (GPU + Redis) + CPU-only override、`docker compose up` で全スタック起動可能
- **Option E: Upload → Refine (完了, Best-of-N pipeline 検証済み)**: ユーザーがアップロードした参照音声に対して自由形式 instruct で refine できる機能。Qwen3-TTS CustomVoice の `codec_embedding` テーブルに runtime でユーザーの ECAPA-TDNN speaker embedding (dim=2048) を注入するスロット方式。`QWEN_TTS_CLONE_REFINE_ENABLED=1` でオプトイン。**Best-of-N (N=3) + low-entropy decode (T=0.3) + cosine identity gate** により near-field style (cheerful/gentle/whispered/husky) は production-candidate。far-field style (angry/shouting) は参照音声の prosodic range に依存し speaker-dependent。詳細は [`docs/HANDOFF.md`](docs/HANDOFF.md) § 4e 参照。
- **Gradio UI (完了)**: `services/gradio_ui/` にGradioベースのWebフロントエンドを追加。Design(ゼロから) / Upload(参照音声から) のソース切替、Qwen-only / Qwen→OmniVoice パイプラインの出力切替、10言語(Qwen) + 34言語プリセット(日本語注釈付き) + 自由入力(OmniVoice) の言語選択。`docker compose up gradio_ui` で `http://localhost:7860` にアクセス可能。
- **合計 77 tests passing** (GPU不要、CPU-only環境で実行可能)

全機能のテストは GPU なしで実行可能:
```bash
cd voice-design-research
pip install -r services/orchestrator/requirements.txt pytest pytest-asyncio
python -m pytest tests/ -v
```

## 統合上の主要な制約

| 項目 | 内容 |
|---|---|
| 依存関係 | `transformers==4.57.3` (Qwen3-TTS) vs `>=5.3.0` (OmniVoice) → **同一 Python 環境では共存不可** |
| 統合戦略 | プロセス分離 (FastAPI 等のマイクロサービス) で両モデルを別環境にホスト |
| ブリッジ | Qwen3-TTS の生成音声を WAV ファイルとして OmniVoice の voice clone に渡す |
| サンプリングレート | 両モデルとも 24 kHz 出力 (リサンプル不要) |
| GPU メモリ | Qwen3-TTS 1.7B + OmniVoice (Qwen3-0.6B ベース) → 16-24 GB VRAM 推奨 |

詳細は [`docs/SPECS.md`](docs/SPECS.md) を参照。

## 統合アーキテクチャ (案A: 参照音声ブリッジ)

```
                      ┌───────────────────────────┐
                      │ Gradio UI (port 7860)     │
                      │ Design / Upload selector  │
                      │ Qwen-only / Full-pipeline │
                      │ 10 bridge + 34 target lang│
                      └─────────────┬─────────────┘
                                    │ HTTP
                                    v
                      ┌───────────────────────────┐
                      │ Orchestrator (port 8000)  │
                      │ Session CRUD + Redis      │
                      │ source='design' / 'upload'│
                      └──────┬───────────────┬────┘
                             │               │
          ┌──────────────────┘               └──────────────────┐
          │ /design  or                                         │ /clone
          │ /extract_speaker_embedding + /clone_refine          │
          v                                                     v
┌────────────────────────────┐              ┌──────────────────────────────┐
│ Qwen3-TTS Service (8001)   │              │ OmniVoice Service (8002)     │
│ (env: transformers 4.57)   │              │ (env: transformers 5.3+)     │
│                            │              │                              │
│ VoiceDesign (always)       │              │ create_voice_clone_prompt    │
│ Base + CustomVoice (opt-in │─ ref.wav ──▶ │ generate(language="sw" …)    │
│   via QWEN_TTS_CLONE_      │  24 kHz      │                              │
│   REFINE_ENABLED=1)        │              │                              │
└────────────────────────────┘              └──────────────┬───────────────┘
                                                           v
                                                    出力 WAV (24 kHz)
                                                    646 言語の任意の1つ
```

**Design session** は `VoiceDesign` + OmniVoice clone。**Upload session** (Option E) は
`Base` でユーザー音声から speaker embedding を抽出し、`CustomVoice` の `codec_embedding`
テーブルに runtime 注入して自由形式 instruct と併用。後段の OmniVoice は両経路で共通。

## ライセンス

このリポジトリのコードは **Apache License 2.0** で公開する。
`upstream/Qwen3-TTS/` および `upstream/OmniVoice/` は各々のオリジナルライセンス (両方とも Apache 2.0) に従う。詳細は [`NOTICE`](NOTICE) を参照。

## 参考

- Qwen3-TTS: https://github.com/QwenLM/Qwen3-TTS (arXiv:2601.15621)
- OmniVoice: https://github.com/k2-fsa/OmniVoice (arXiv:2604.00688)
