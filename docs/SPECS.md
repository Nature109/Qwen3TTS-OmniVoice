# Qwen3-TTS × OmniVoice 統合: ライセンス・技術仕様書

調査日: 2026-04-11
ワークスペース: `/home/user/voice-design-research/`

---

## 1. 対象リポジトリ

| 項目 | Qwen3-TTS | OmniVoice |
|---|---|---|
| GitHub | https://github.com/QwenLM/Qwen3-TTS | https://github.com/k2-fsa/OmniVoice |
| Hugging Face | Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign 他 | k2-fsa/OmniVoice |
| 開発元 | Alibaba Cloud / Qwen Team | Xiaomi Corp. / k2-fsa (Han Zhu et al.) |
| 公開日 | 2026-01-22 | 2026 (arXiv:2604.00688) |
| 論文 | arXiv:2601.15621 | arXiv:2604.00688 |

ユーザーが「Qwen3.5」と呼んでいたものは正式名称 **Qwen3-TTS**。

---

## 2. ライセンス

| 項目 | Qwen3-TTS | OmniVoice |
|---|---|---|
| コードライセンス | **Apache 2.0** | **Apache 2.0** |
| モデル重みライセンス | **Apache 2.0** (HF確認済) | **Apache 2.0** (HF確認済) |
| 商用利用 | 可 | 可 |
| 改変・再配布 | 可 (NOTICE/LICENSE保持義務) | 可 (NOTICE/LICENSE保持義務) |
| Copyright | 2026 Alibaba Cloud | 2026 Xiaomi Corp. |

**結論**: 両方とも純Apache 2.0で**商用利用に制約なし**。Tongyi Qianwenライセンスのような追加制約も無し。
注: OmniVoiceは内部でQwen3-0.6Bをベースモデルとして使用しているが、それも含めてApache 2.0公開。

---

## 3. Qwen3-TTS 技術仕様

### モデルラインナップ
| モデル | 用途 | サイズ | Instruction制御 |
|---|---|---|---|
| Qwen3-TTS-12Hz-1.7B-**VoiceDesign** | 自然言語からのボイス生成 | 1.7B | ✅ |
| Qwen3-TTS-12Hz-1.7B-**CustomVoice** | 9プリセット話者 + style制御 | 1.7B | ✅ |
| Qwen3-TTS-12Hz-1.7B-**Base** | 3秒からのボイスクローン (FT基盤) | 1.7B | ❌ |
| Qwen3-TTS-12Hz-0.6B-CustomVoice | 軽量版CustomVoice | 0.6B | ❌ |
| Qwen3-TTS-12Hz-0.6B-Base | 軽量版Base | 0.6B | ❌ |
| Qwen3-TTS-Tokenizer-12Hz | 音響トークナイザ | - | - |

### 対応言語(10言語のみ)
Chinese, English, Japanese, Korean, German, French, Russian, Portuguese, Spanish, Italian
+ 中国語の方言複数(北京、四川 等)

→ **600言語問題の根源**。Qwen3-TTS単体では10言語しか合成不可。
→ さらにコード上、未対応言語を渡すと `ValueError` で**ハードフェイルする** (`_validate_languages`)。

### Voice Design API (核心)
```python
from qwen_tts import Qwen3TTSModel
model = Qwen3TTSModel.from_pretrained(
    "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
    device_map="cuda:0",
    dtype=torch.bfloat16,
    attn_implementation="flash_attention_2",
)
wavs, sr = model.generate_voice_design(
    text="...",
    language="English",       # 10言語のいずれか必須
    instruct="Male, 17 years old, tenor range, gaining confidence...",
)
# wavs: List[np.ndarray], sr: int
```

`instruct` は完全自由形式の自然言語(英語/中国語等)。性別・年齢・音域・感情・キャラクター付けまで詳細に指定可能。**これがOmniVoice標準のVoice Design(属性カンマ区切り)に対する自由度上の優位**。

### Voice Clone API
```python
prompt_items = model.create_voice_clone_prompt(
    ref_audio=...,              # path / URL / base64 / (np.ndarray, sr)
    ref_text="...",             # 必須(x_vector_only_mode=Trueなら不要)
    x_vector_only_mode=False,
)
wavs, sr = model.generate_voice_clone(
    text="...", language="English", voice_clone_prompt=prompt_items,
)
```
- 3秒の参照音声からクローン可能
- `x_vector_only_mode=True` で speaker embedding のみで動作可能
- ICLモード(参照テキスト+音声)とx-vectorモードの両方をサポート

### Voice Design then Clone (公式ワークフロー)
README §"Voice Design then Clone"で**公式に文書化されている**:
1. VoiceDesignモデルで参照音声を生成
2. その参照音声を `create_voice_clone_prompt` に渡してクローン用プロンプト構築
3. Baseモデルで `generate_voice_clone` を呼ぶ
→ **Qwen内で完結する場合の方法。OmniVoiceブリッジの設計の参考になる。**

### アーキテクチャ
- Discrete multi-codebook LM (DiTバイパス、E2E)
- Qwen3-TTS-Tokenizer-12Hz: 12.5Hz音響トークン、16コードブック、2048語彙
- Dual-Track ハイブリッドストリーミング
- end-to-end latency: 97ms (ストリーミング)
- 出力サンプリングレート: モデル依存(decode結果のsr)

### 依存関係 (重要)
```
transformers==4.57.3   ← 厳密ピン
accelerate==1.12.0     ← 厳密ピン
torch (任意)
flash-attn (推奨, GPU)
```

---

## 4. OmniVoice 技術仕様

### モデル
- **k2-fsa/OmniVoice** (単一モデルで全機能対応)
- ベースLLM: **Qwen3-0.6B**
- アーキテクチャ: Diffusion Language Model 形式の discrete NAR
- 8コードブック、audio_vocab_size=1025
- 出力: 24kHz
- RTF: 0.025 (40倍リアルタイム)

### 対応言語: **646言語** (実カウント)
`docs/lang_id_name_map.tsv` から検証:
- 総言語数: **646** (「600+」は実数より若干控えめ)
- 総学習データ: **581,489時間**
- 言語別データ分布:
  - 100時間以上: 76言語
  - 10〜100時間: 305言語
  - 1〜10時間: 254言語
  - 1時間未満: **11言語(非常に低リソース)**

→ ロングテールの言語(下位300言語以上)では学習データが10時間未満で、品質が大幅に劣化する可能性が高い。

### 統一API: `model.generate(...)`
```python
audio = model.generate(
    text="...",
    language="English",         # 言語名 or ISO id (en, ja, ...) 任意
    ref_audio="ref.wav",        # Voice Cloneモード
    ref_text="...",             # 省略可(Whisperで自動文字起こし)
    instruct="female, low pitch, british accent",  # Voice Designモード
    duration=10.0,              # 固定長(秒)
    speed=1.0,                  # 速度
    num_step=32, guidance_scale=2.0,
)
# audio: list[torch.Tensor (1, T)], 24kHz
```

3モード(Clone / Design / Auto)が**同じ`generate()`で切り替え可能**。これが統合上の大きな利点。

### Voice Design (限定的)
`docs/voice-design.md` に明記。属性のカンマ区切りで以下のみ指定可能:
- **gender**: male / female
- **age**: child / teenager / young adult / middle-aged / elderly
- **pitch**: very low / low / moderate / high / very high
- **style**: whisper のみ
- **English accent**: american, british, australian, canadian, indian, chinese, korean, japanese, portuguese, russian
- **Chinese dialect**: 河南话, 陕西话, 四川话, 等12種

→ ユーザーが指摘した通り **「自由度が低い」のは事実**。性格・感情・キャラクター描写は不可。

### Non-verbal タグ
`[laughter]`, `[sigh]`, `[surprise-ah]`, `[question-ei]` 等を本文中に挿入可能。

### Voice Clone (重要)
```python
prompt = model.create_voice_clone_prompt(
    ref_audio="ref.wav",
    ref_text="...",  # 省略可、Whisperで自動文字起こし
)
audio = model.generate(text="...", voice_clone_prompt=prompt, language="sw")  # スワヒリ語等
```
- 3〜10秒の参照音声推奨
- 内部で audio token化、24kHzにリサンプリング
- `VoiceClonePrompt` (`ref_audio_tokens`, `ref_text`, `ref_rms`) を再利用可能

### 依存関係 (重要)
```
torch>=2.4
torchaudio>=2.4
transformers>=5.3.0       ← Qwen3-TTSと衝突
accelerate
```

---

## 5. 統合における致命的問題: 依存関係衝突

| パッケージ | Qwen3-TTS要求 | OmniVoice要求 | 互換 |
|---|---|---|---|
| transformers | ==4.57.3 (固定) | >=5.3.0 | ❌ |
| accelerate | ==1.12.0 (固定) | (制約なし) | ⚠️ |

**結論**: 単一Python環境での同居は不可能。**プロセス分離が必須**。

### 対処法 (3案)
1. **マイクロサービス分離**: Qwen3-TTSとOmniVoiceをそれぞれ独立したFastAPI/gRPCサーバーとして起動。中間データはWAVファイルかnumpy bytesで受け渡し
2. **コンテナ分離**: Docker Compose で2コンテナ、共有ボリュームで音声ファイル交換
3. **逐次実行**: バッチワークフローでconda envを切り替えながら実行(リアルタイム不可)

最も実用的なのは**案1のマイクロサービス分離**。共通インターフェイスを薄いラッパーで定義する。

---

## 6. 統合アーキテクチャ確定版 (案A: 参照音声ブリッジ)

```
┌────────────────────┐         ┌─────────────────────┐
│ ユーザープロンプト  │         │ ターゲット言語(任意)│
│ "17歳男性、自信が  │         │ 例: スワヒリ語      │
│  ついてきた声"      │         │                     │
└──────────┬─────────┘         └──────────┬──────────┘
           │                               │
           v                               │
┌──────────────────────────┐               │
│ Qwen3-TTS Service        │               │
│ (env: transformers 4.57) │               │
│                          │               │
│ generate_voice_design(   │               │
│   text="<英語neutral>",   │               │
│   language="English",     │               │
│   instruct=<ユーザー入力>)│               │
└──────────┬───────────────┘               │
           │ ref.wav (3〜10秒, 24kHz)        │
           v                               v
┌─────────────────────────────────────────────┐
│ OmniVoice Service                            │
│ (env: transformers 5.3+)                     │
│                                              │
│ create_voice_clone_prompt(ref_audio=ref.wav) │
│ generate(text=<ターゲット文>,                 │
│          voice_clone_prompt=...,              │
│          language="sw")                       │
└──────────────────┬──────────────────────────┘
                   v
              出力WAV (24kHz)
```

サンプリングレートは両モデルとも**24kHz**で揃っており、リサンプル不要。

---

## 7. 「もっと元気に」追加プロンプト補正の設計

Qwen3-TTSのVoiceDesignモデルは決定論的ではないが、`instruct`を**累積**して再生成すれば望ましい挙動になる。

### 状態管理
```python
class VoiceSession:
    base_prompt: str             # ユーザー初期入力
    modifier_stack: list[str]    # ["もっと元気に", "少し早口で"]
    seed: int                    # 一貫性のためのseed
    cached_ref_audio: bytes      # 直近生成の参照音声
```

### 補正フロー
1. `base_prompt + " " + " ".join(modifier_stack)` を Qwen3-TTS に渡す
2. seedを固定して再生成 → 新ref_audio
3. OmniVoiceで再合成

注意点:
- 補正後の声が「同一人物」に聞こえることはseedだけでは保証されない
- 厳密な同一性が必要な場合は、生成済みのspeaker embeddingを補間する方式が必要
- Qwen3-TTSの`x_vector_only_mode=True`では参照音声を渡せるので、初回生成のembeddingを保持し、prompt変更分だけ調整する手法も検討可能

---

## 8. 主なリスク再評価 (実コード確認後)

| リスク | 評価 | 根拠 |
|---|---|---|
| 依存関係衝突 | **高(発覚)** | transformers 4.57 vs 5.3+。プロセス分離必須 |
| 言語非対応エラー | **高** | Qwen3-TTS が ValueError 投げる。10言語制約は厳格 |
| 低リソース言語の品質 | **高** | OmniVoice 265言語は10時間未満学習 |
| ライセンス | **無** | 両Apache 2.0、商用利用可 |
| GPU メモリ | **中** | 1.7B + diffusion model = 16GB級GPU推奨 |
| サンプリングレート不整合 | **無** | 両24kHz |
| 補正プロンプトの話者同一性 | **中** | seed管理 + embedding interpolation 必要 |

---

## 9. 次のアクション提案

### PoC前にやるべきこと
1. **マイクロサービスの最小スケルトン**: Qwen3-TTS / OmniVoice 各々の FastAPI ラッパー
2. **共通スキーマ定義**: `VoiceDesignRequest`, `VoiceSession`, `RefAudio` の Pydantic モデル
3. **GPU 環境の用意**: 16GB以上のVRAM(理想は24GB)、CUDA 12.x

### PoCで検証する5項目 (前回提案を実コードで再確認後)
1. ✅ Qwen3-TTSが英語で参照音声を生成できる(`test_model_12hz_voice_design.py`で確認可能)
2. ⚠️ OmniVoiceの`create_voice_clone_prompt` → `generate(language="sw")` 等で言語跨ぎクローンの品質
3. ⚠️ 5言語でのSECS(話者類似度)測定 — OmniVoice同梱の `eval/` ツールが利用可能
4. ⚠️ 補正プロンプト("元気に")後の話者同一性
5. ⚠️ 上位/中位/下位言語のサンプリング品質測定

---

## 10. 確定事項サマリ

| 項目 | 確定値 |
|---|---|
| Qwen3-TTSライセンス | Apache 2.0 (コード+重み両方) |
| OmniVoiceライセンス | Apache 2.0 (コード+重み両方) |
| 商用利用 | 両方とも可 |
| Qwen3-TTS対応言語 | 10言語 (厳格バリデーション) |
| OmniVoice対応言語 | 646言語 (うち品質確保は約76言語) |
| Qwen3-TTS Voice Design入力 | 自由形式自然言語 instruct |
| OmniVoice Voice Design入力 | 属性カンマ区切り(限定) |
| 統合戦略 | 案A: 参照音声ブリッジ + マイクロサービス分離 |
| 出力サンプリングレート | 両24kHz (リサンプル不要) |
| 致命的制約 | transformers バージョン衝突 → プロセス分離必須 |

---

## 参考URL

- Qwen3-TTS GitHub: https://github.com/QwenLM/Qwen3-TTS
- Qwen3-TTS HF Collection: https://huggingface.co/collections/Qwen/qwen3-tts
- Qwen3-TTS Paper: https://arxiv.org/abs/2601.15621
- OmniVoice GitHub: https://github.com/k2-fsa/OmniVoice
- OmniVoice HF: https://huggingface.co/k2-fsa/OmniVoice
- OmniVoice Paper: https://arxiv.org/abs/2604.00688
- OmniVoice Demo Page: https://zhu-han.github.io/omnivoice

---

## 追補: Option E — 参照音声 + 自由形式 instruct による refine 経路

> 追記日: 2026-04-11 (Gradio UI merge 後)

このセクションは § 7 「『もっと元気に』追加プロンプト補正の設計」の
後続発見で、**ユーザーが自分の声をアップロードして、自然言語 instruct
で反復的に補正する**ユースケースを OmniVoice の属性ベース Voice Design
に頼らず実現する方法。

### 発見の経緯

OmniVoice の `instruct` パラメータは以下の閉じた語彙だけを受け付け、
それ以外の文字列は `upstream/OmniVoice/omnivoice/models/omnivoice.py:1335`
付近のバリデーションで棄却される:

```
gender = male|female
age = child|teenager|young adult|middle-aged|elderly
pitch = very low|low|moderate|high|very high
style = whisper
English accent = american|british|…
Chinese dialect = 四川话|陕西话|…
```

このため「もっとハスキーに」のような自由形式プロンプトを
OmniVoice 側で受け付けるのは不可能。一方で Qwen3-TTS の Base モデル
(clone) には `instruct` パラメータ自体が存在せず、VoiceDesign は
音声入力を受け付けない。**一見すると、"参照音声 + 自由形式 instruct"
という要件はどの単一モデルでも満たせない**ように見える。

しかし、Qwen3-TTS リポジトリの finetuning script を読むと、**Base
モデルの `speaker_encoder` (ECAPA-TDNN) が生成する speaker embedding
を、CustomVoice モデルの `codec_embedding.weight[slot]` にそのまま
代入する**パターンが実際に使われていることが判明した:

```python
# upstream/Qwen3-TTS/finetuning/sft_12hz.py:82
speaker_embedding = model.speaker_encoder(ref_mels.to(...)).detach()

# 同 155-156
weight = state_dict['talker.model.codec_embedding.weight']
state_dict['talker.model.codec_embedding.weight'][3000] = \
    target_speaker_embedding[0].detach().to(weight.device).to(weight.dtype)
```

つまり:

- Base モデルの speaker_encoder の出力 (ECAPA-TDNN)
- CustomVoice モデルの codec_embedding スロット

は**完全に同じ表現空間**を共有している。形状も dtype も互換。
既存のプリセット話者 (Vivian, Ryan, Uncle_Fu …) もこの仕組みで
登録されており、CustomVoice の推論時は `talker.get_input_embeddings()
(spk_id)` (== `talker.model.codec_embedding`、
`modeling_qwen3_tts.py:1441, 1447-1448`) を通して同じ table から
引いている (`modeling_qwen3_tts.py:2095`)。

### 実行時スロット注入の仕組み

これを**推論時・メモリ上・リクエスト単位**で再現すれば、
fine-tuning 無しで任意のユーザー音声に対して CustomVoice を走らせ、
自由形式 instruct と併用できる。`services/qwen_tts/backend.py` の
`RealQwen3TTSBackend.clone_refine` がこれを実装している:

1. Base モデル (`self._base_model`) の `extract_speaker_embedding` を
   呼んで 1-D float32 の speaker embedding を取得。
2. スロット pool (デフォルト 3000–3099) から1つ割り当て。
3. グローバル `threading.Lock()` を取得し、以下を順に実施:
   - `cvoice.model.talker.model.codec_embedding.weight[slot] = spk_emb`
   - `cvoice.model.config.talker_config.spk_id[name] = slot`
   - `cvoice.model.config.talker_config.spk_is_dialect[name] = False`
     (`modeling_qwen3_tts.py:2120` が Chinese/auto 言語時に無条件で
     参照するため、欠如すると KeyError)
   - `cvoice.generate_custom_voice(text, language, speaker=name,
     instruct=instruct)` を実行
4. 終わったら spk_id / spk_is_dialect からエントリを pop し、スロットを
   pool に返却。weight 側の行はそのまま残して次回の割り当て時に上書き。

`supported_speakers` は `self.config.talker_config.spk_id.keys()`
(`modeling_qwen3_tts.py:1830`) でキャプチャされた dict_keys のライブ
ビューなので、同じ dict オブジェクトを in-place 変更すれば即座に
検知される。`_validate_speakers` は呼び出しごとに set を作り直すため
(`qwen3_tts_model.py:132-138`)、キャッシュによる衝突もない。

### アーキテクチャ的含意

| 観点 | 状況 |
|---|---|
| ライセンス | Apache 2.0 — 変更と再配布 OK |
| 変更コード | upstream 側は**無改変**、`RealQwen3TTSBackend` での runtime mutation のみ |
| 言語カバレッジ | bridge 側は Qwen 10 言語、最終出力は OmniVoice 646 言語 |
| 品質 | **検証済み (2026-04-12)** — 下記参照 |
| VRAM コスト | VoiceDesign + Base + CustomVoice で実測 +~9 GB (計 ~16 GB)。opt-in |

### 実機検証結果 (2026-04-12)

GPU 実機 (RTX 6000 Ada, 48 GB) 上で実際の人間の録音 (6.5 s, 24 kHz)
を OOD 話者として使い、zero-shot 汎化を検証した。

| チェック項目 | 結果 |
|---|---|
| Identity preservation (instruct=None) | ✅ 同一話者として認識可能 |
| Style: cheerful / whispered / gentle | ✅ 効果が聴き取れる |
| Style: husky | ✅ 変化が聴き取れる |
| Style: angry (感情ラベル) | ❌ 効果なし (CustomVoice 固有) |
| Style: angry (調音的記述) | ✅ "tense jaw, clipped consonants..." で効果あり |
| Style: angry (embedding 空間操作) | ❌ 線形補間・style-delta とも identity が崩壊 (§ 4b) |
| Cross-language (ja/sw/zu/es) | ✅ 同一話者を保持 |
| Cross-language (fr, instruct なし) | ✅ identity 保持 |
| Cross-language (fr, instruct あり) | ❌ OmniVoice の French clone が styled reference に弱い |
| Long-form (32 s 連続) | ✅ identity drift なし |
| Speaker embedding 決定性 | ✅ 同一入力 → 同一 embedding |

**結論:** CustomVoice の zero-shot 汎化は **identity preservation
の用途では十分に動作する**。fine-tuning 無しで任意の話者音声から
clone + 自由形式 instruct が使える。

instruct の表現力には偏りがある:
- **効く:** register 系 (husky, whispered), energy 系 (cheerful,
  gentle), 調音的記述 (tense jaw, clipped consonants)
- **効かない:** 感情ラベル (angry, aggressive), 音響形容詞 (loud,
  sharp, fast) — ただし VoiceDesign (Design フロー) では全て効く

French の identity 劣化は追加検証で原因を特定済み:
instruct=None なら French identity は保持される (✅)。instruct
ありの styled reference を OmniVoice で French にクローンすると
崩壊する。Design session 経由でも同様であり、OmniVoice の French
clone 品質が非中立的な参照音声に対して脆弱であることが原因。

詳細は [`HANDOFF.md`](HANDOFF.md) § 4 / § 4a を参照。

検証手順の詳細は [`HANDOFF.md`](HANDOFF.md) § 4 を参照。

### 関連ファイル

- `services/qwen_tts/backend.py` — `RealQwen3TTSBackend.clone_refine`,
  `_SlotPool`
- `services/qwen_tts/main.py` — `/extract_speaker_embedding`,
  `/clone_refine` エンドポイント
- `services/orchestrator/main.py` — `POST /voice/sessions/upload`,
  source-aware `refine_session`
- `shared/schemas.py` — `VoiceSession.source`, `speaker_embedding_b64`,
  `QwenCloneRefineRequest/Response`
- `upstream/Qwen3-TTS/finetuning/sft_12hz.py:82, 155-156` — 発見の
  根拠となった canonical なパターン
- `upstream/Qwen3-TTS/qwen_tts/core/models/modeling_qwen3_tts.py:
  1441, 1830, 2087-2106, 2120, 2171` — 推論時の codec_embedding
  参照ポイント
