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
│   └── SPECS.md         技術仕様書 (ライセンス・API・統合方針)
└── upstream/
    ├── Qwen3-TTS/       https://github.com/QwenLM/Qwen3-TTS (Apache 2.0)
    └── OmniVoice/       https://github.com/k2-fsa/OmniVoice (Apache 2.0)
```

`upstream/` 配下は外部プロジェクトのスナップショット (shallow clone) を保持。改変時は変更ファイルに注記を残し、NOTICE に従うこと。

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
[ユーザー自然言語 prompt]
        │
        v
┌────────────────────────────┐
│ Qwen3-TTS Service          │
│ (env: transformers 4.57)   │
│ generate_voice_design(...) │
└─────────────┬──────────────┘
              │ ref.wav (24 kHz, 3-10s)
              v
┌──────────────────────────────────┐
│ OmniVoice Service                │
│ (env: transformers 5.3+)         │
│ create_voice_clone_prompt(...)   │
│ generate(language="sw" 等)        │
└─────────────┬────────────────────┘
              v
        出力 WAV (24 kHz, 任意言語)
```

## ライセンス

このリポジトリのコードは **Apache License 2.0** で公開する。
`upstream/Qwen3-TTS/` および `upstream/OmniVoice/` は各々のオリジナルライセンス (両方とも Apache 2.0) に従う。詳細は [`NOTICE`](NOTICE) を参照。

## 参考

- Qwen3-TTS: https://github.com/QwenLM/Qwen3-TTS (arXiv:2601.15621)
- OmniVoice: https://github.com/k2-fsa/OmniVoice (arXiv:2604.00688)
