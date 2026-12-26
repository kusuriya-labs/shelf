# Shelf Marginalia — MuseGlimmer 1.5 継続記憶・超長文・物理レイヤ推論ガイド

**Shelf Marginalia**（マージナリア＝本の欄外書き込み）は、凍結した `Muse-Glimmer-1.5-30B-EXL3-INT8-4bpw` 本体（本文）の重みを一切変更せず、外付けの **ネイティブ QSA v2（超長文スパース）**・**NoPE Global 13 層 長期 KV バンク（`.sfkvbank`）**・**浅層 PLE（`SFMP0001`）＋ L2 後半 4 層 SwiGLU-LoRA（`.sflr`）**・**無停止オンライン／睡眠継続学習**・**推論制御ガード（`StopToAnswer`）**・**難問並列探索（`B=2` 非対称 `KV-Fork` ＋ `S0-2_mass` NoPE 結晶化 ＋ `DFlash2` ギアチェンジ ＋ GPU-MCU 統合）** を重ねて動かすための運用ガイドである。

内部アーキテクチャおよび詳細契約の正本は [docs/developer/museglimmer.md](docs/developer/museglimmer.md) および [docs/developer/default_policies.md](docs/developer/default_policies.md) を参照。

---

## 1. 既定で有効化される機能・オプトイン機能・実験枠の切り分け

`shelf-server` で MuseGlimmer 1.5 を起動すると、実証済みの SidecarV7 機能はすべて **既定 ON**（チェックポイント自動検出＋空き GPU への裏学習ワーカー自動割当）で動作する。ファイル未配置のモジュールは通常推論に影響せず待機する。

| カテゴリ | 機能 | 既定 | 有効化／無効化フラグ・環境変数 |
| :--- | :--- | :---: | :--- |
| 推論制御 | `StopToAnswer`（思考予算ガード：`reserve=1024`、短い `max_new_tokens` は 25% 上限クランプ） | **ON** | `--no-muse-stop-to-answer` / `SHELF_MUSE_STOP_TO_ANSWER=0` |
| 超長文スパース | ネイティブ QSA v2（`SFQSA002` INT8、`sparse_prefill=ON`、`pin_recent=2048`） | **ON** | `--no-sidecar-v7-qsa` / `SHELF_SIDECAR_V7_QSA=0` |
| 外付け長期記憶 | L2 後半 4 層 SwiGLU-LoRA（`active_sleep_lora.sflr` / `*sleep*` / `*swiglu*.sflr`） | **ON** | `--no-sidecar-v7-sleep-lora` / `SHELF_SIDECAR_V7_SLEEP_LORA=0` |
| 外付け長期記憶 | 浅層 Mip0/Mip1 PLE（`SFMP0001`、Layer 1–4 `conv1d`＋文脈ゲート、`*.sfmp`） | **ON** | `--no-sidecar-v7-shallow-ple` / `SHELF_SIDECAR_V7_SHALLOW_PLE=0` |
| 継続学習 | 軽量対話テレメトリ書出し（非ストリーム／ストリーム両対応） | **ON** | `--no-sidecar-v7-telemetry` / `SHELF_SIDECAR_V7_TELEMETRY=0` |
| 継続学習 | 裏学習ワーカー自動起動（QSA 自己修復・睡眠ルール抽出・自動深層睡眠 `active_sleep_lora.sflr`・`.sfkvbank` 高ヒット連携） | **ON** | `--no-sidecar-v7-online-train` / `SHELF_SIDECAR_V7_ONLINE_TRAIN=0` |
| 外付け長期記憶 | **NoPE Global 13 層 長期 KV バンク（`.sfkvbank` / `SFKB0001` + 自動記録）** | **ON（`TP=1`/`TP=2`）** | `--kv-bank <path>` / `--no-kv-bank` / `--no-kv-bank-auto-capture` / `SHELF_MUSE_KV_BANK=0`（`TP=1`/`TP=2` 間で `.sfkvbank` 相互互換、`TP>2`・`DP>1` は自動 OFF） |
| 難問並列探索 | **`B=2` 非対称 `KV-Fork` ＋ `S0-2_mass` NoPE 結晶化（`rotg4:k5v4` / `DFlash2` ギアチェンジ / GPU-MCU 統合）** | **ON（`TP=1`/`TP=2`）** | `--no-muse-kv-fork` / `--muse-kv-fork-step 2400` / `SHELF_MUSE_KV_FORK=0`（同時実行中・KV-Bank マウント時・`DP>1` は通常経路へ自動フォールバック） |
| 実験枠 | 神経修飾（`.sfsv6`）・層内分散 Loop-LoRA（`--sidecar-v7-profile experimental`）・`ROLLBACK`（`--muse-rollback`）・`surgical_loop_mode`・DFlash-2 LoRA（Stage D1）・DStreamer（Stage D2） | OFF | 明示フラグ指定時のみ有効 |

---

## 2. QSA v2 チェックポイントの取得と配置

事前学習済みのネイティブ QSA v2 インデクサ（`muse_glimmer_qsa_v7_scaled_i8.sfqsa`、53 MiB）を [CopenDeCamp/shelf-sidecar-assets](https://github.com/CopenDeCamp/shelf-sidecar-assets) から取得し、モデルディレクトリ配下の `sidecar/` へ配置する。

### `curl` で取得する場合

```bash
MODEL_DIR="models/kusuriya-labs/Muse-Glimmer-1.5-30B-EXL3-INT8-4bpw"
mkdir -p "${MODEL_DIR}/sidecar"

curl -L -o "${MODEL_DIR}/sidecar/muse_glimmer_qsa_v7_scaled_i8.sfqsa" \
  https://github.com/CopenDeCamp/shelf-sidecar-assets/releases/download/muse-glimmer-qsa-v7-20261226/muse_glimmer_qsa_v7_scaled_i8.sfqsa
```

### `gh` CLI で取得する場合

```bash
MODEL_DIR="models/kusuriya-labs/Muse-Glimmer-1.5-30B-EXL3-INT8-4bpw"
mkdir -p "${MODEL_DIR}/sidecar"

gh release download muse-glimmer-qsa-v7-20261226 \
  -R CopenDeCamp/shelf-sidecar-assets \
  -p "muse_glimmer_qsa_v7_scaled_i8.sfqsa" \
  -D "${MODEL_DIR}/sidecar"
```

### チェックサム確認

```bash
echo "41b3647bab8275c203230b99003bff2e5a487201436b73e208b581b1bacc28fd  ${MODEL_DIR}/sidecar/muse_glimmer_qsa_v7_scaled_i8.sfqsa" | sha256sum -c -
```

- チェックポイントの自動探索順は各モジュール共通で `<data_dir>/work/` → `<model_dir>/sidecar/` → `<model_dir>/` である。
  - QSA v2: `active_online.sfqsa` → `muse_glimmer_qsa_v7_scaled_i8.sfqsa` → `*.sfqsa`
  - L2 睡眠 SwiGLU-LoRA: `active_sleep_lora.sflr` → `muse_30b_l2_swiglu_lora_4layer.sflr` → `sleep_lora.sflr` → `*sleep*.sflr` / `*swiglu*.sflr`
  - 浅層 PLE: `active_shallow.sfmp` → `shallow_ple.sfmp` → `*.sfmp`
- 初期状態で `.sflr` や `.sfmp` が空でも問題ない。対話テレメトリからルールが蓄積されると、裏学習ワーカーが深層睡眠サイクルで `<data_dir>/work/active_sleep_lora.sflr` を自動生成し、推論サーバーへ無再起動ホットリロードする。

---

## 3. `shelf-server` の起動方法

前提として `build/shelf-compute` と `build/shelf-server` がビルド済みであること。
旧 Quest 型スパース用の環境変数 `SHELF_MUSE_GLIMMER_SPARSE=1` はネイティブ QSA v2 と用途が異なるため指定しないこと。

### パターン A: `2:2` 推奨構成（4× R9700: GPU 0,1 で TP=2 推論 ＋ GPU 2,3 で裏学習を自動起動）

```bash
./build/shelf-server \
    --model-dir models/kusuriya-labs/Muse-Glimmer-1.5-30B-EXL3-INT8-4bpw \
    --dflash2-model-dir models/kusuriya-labs/Muse-Glimmer-1.5-30B-DFlash2-EXL3-INT8-4bpw \
    --ngram \
    --device 0,1 --tensor-parallel 2 \
    --prefill-chunk 2048 \
    --max-num-batched-tokens 2048 \
    --max-seq-len 524288 \
    --kv-cache-dtype rotg4:k5v4 \
    --host 0.0.0.0 \
    --port 8123
```

- `--device 0,1` 以外の空き GPU（`2,3`）を自動検出し、`tools/sidecar_v7_online_trainer.py` がバックグラウンド起動する。
- 難問並列探索（`KV-Fork=on(@2400)`）と長期 KV バンク（`KV-Bank=on(auto-cap)`）はいずれも **`TP=2` でも既定 ON** である（無効化する場合は `--no-muse-kv-fork` / `--no-kv-bank` を指定）。`TP=1` と `TP=2` の間で同一の `.sfkvbank` ファイルをそのまま共有できる。
- 推論サーバー終了時（`Ctrl-C` / `SIGTERM`）は裏学習ワーカーの安全停止と KV バンクの自動保存を行う。

### パターン B: `1:1` 構成（GPU 0 で推論 ＋ GPU 1 で裏学習）

```bash
./build/shelf-server \
    --model-dir models/kusuriya-labs/Muse-Glimmer-1.5-30B-EXL3-INT8-4bpw \
    --dflash2-model-dir models/kusuriya-labs/Muse-Glimmer-1.5-30B-DFlash2-EXL3-INT8-4bpw \
    --ngram \
    --device 0 --tensor-parallel 1 \
    --sidecar-v7-train-gpus 1 \
    --prefill-chunk 2048 \
    --max-num-batched-tokens 2048 \
    --max-seq-len 524288 \
    --kv-vram-tokens 32768 \
    --kv-cache-dtype rotg4:k5v4 \
    --host 0.0.0.0 \
    --port 8123
```

- 1 GPU で 512K〜1M トークンの超長文を扱う場合は `--kv-vram-tokens 32768`（Host-L2 KV ティアリング）を併用すると QSA v2 の高速化が最大限に効く。
- `TP=1` / `TP=2` 構成とも、長期 KV バンクに加えて **難問並列探索（`KV-Fork=on(@2400)`）が既定 ON** で動作する。

### パターン C: 単一 GPU 構成（空き学習 GPU なし）

GPU が 1 枚しかない環境で `--device 0` 起動すると、推論 GPU との VRAM 競合（OOM）を防ぐため裏学習ワーカーの自動起動だけを抑止し、QSA v2・既存記憶・長期 KV バンク・テレメトリ収集のみ安全に継続する（起動バナーに `Online/Sleep=telemetry-only(no-spare-gpu)` と表示される）。別時間帯に手動で `tools/sidecar_v7_online_trainer.py --once` を実行して学習結果を反映できる。

---

## 4. 稼働確認・管理 API・データディレクトリ構成

### 起動バナー確認

起動成功時、標準エラー出力に次のような `SidecarV7` 行が表示される。

```text
SidecarV7:          QSA=on(sp=1,pin=2048), Memory=auto(no-file), KV-Bank=on(auto-cap), KV-Fork=on(@2400), Online/Sleep=on(gpus=1)
```

`active_sleep_lora.sflr` や `active_shallow.sfmp` がロードされると `Memory=L2-SwiGLU+Shallow` のように表示される。

### SidecarV7 管理 API とログ

```bash
# QSA・浅層 PLE・裏学習ワーカー・深層睡眠の稼働状態を確認
curl -s http://127.0.0.1:8123/v1/sidecar_v7/status | jq

# 深層睡眠（後半 4 層 SwiGLU-LoRA 蒸留）を即時手動トリガー
curl -s -X POST http://127.0.0.1:8123/v1/sidecar_v7/sleep \
  -H 'Content-Type: application/json' \
  -d '{"reason": "manual"}' | jq

# チェックポイントを無再起動ホットリロード
curl -s -X POST http://127.0.0.1:8123/v1/sidecar_v7/reload \
  -H 'Content-Type: application/json' \
  -d '{
    "qsa_path": "/path/to/active_online.sfqsa",
    "qsa_enabled": true,
    "shallow_ple_path": "/path/to/active_shallow.sfmp",
    "shallow_ple_enabled": true,
    "sleep_lora_path": "/path/to/active_sleep_lora.sflr"
  }' | jq

# 裏学習ワーカーログを確認
tail -f models/kusuriya-labs/Muse-Glimmer-1.5-30B-EXL3-INT8-4bpw/.shelf_sidecar/work/online_trainer.log
```

### 既定データディレクトリの構成

既定の保存先は `<model_dir>/.shelf_sidecar`（書込不可時は `~/.local/share/shelf/sidecar/<model_name>`）。`--sidecar-v7-data-dir /path/to/dir` で変更できる。

```text
.shelf_sidecar/
├── telemetry/
│   └── dialog_events.jsonl       # 対話テレメトリ（非ストリーム・ストリーム両対応）
└── work/
    ├── memory.sfkvbank           # 長期 KV バンク（既定 ON で自動永続化）
    ├── active_online.sfqsa       # オンライン自己修復された QSA v2
    ├── active_sleep_lora.sflr    # 深層睡眠で自動蒸留・ホットリロードされる後半 4 層 SwiGLU-LoRA
    ├── active_shallow.sfmp       # 浅層 PLE テーブル（SFMP0001）
    ├── canonical_rules.json      # 睡眠ルール蒸留（[RULE]/[POLICY]/[STYLE]/[PROCEDURE]）データベース
    ├── sleep_state.json          # 深層睡眠サイクルの実行履歴・ゲート評価結果
    └── online_trainer.log        # 裏学習ワーカーログ
```

---

## 5. NoPE Global 13 層 長期 KV バンク（`.sfkvbank`）の運用

長期 KV バンクは、SWA 39 層（固定長リング）へ一切触れず **NoPE Global 13 層のみ** に異セッション由来の KV ページ（`rotg4:k5v4` ≒ `4.16 KB/tok`）を仮想先頭マウントする長期記憶機構である。無関係クエリではゼロ発火ゲートにより自動アンマウントされ、ベースラインと完全一致する。また `U > T` 信頼ロックにより、`tool` 由来の更新で `user` 記憶を上書き・削除しない。

### CLI オプション

| オプション | 既定値 | 説明 |
| :--- | :---: | :--- |
| `--kv-bank PATH` | `<data_dir>/work/memory.sfkvbank` | 長期 KV バンクファイル（`.sfkvbank`）の読み込み／保存先（既定 ON） |
| `--no-kv-bank` | — | 長期 KV バンクの既定自動有効化を無効化（`SHELF_MUSE_KV_BANK=0` も可） |
| `--kv-bank-auto-capture` / `--no-kv-bank-auto-capture` | **ON** | ユーザーの情報提供ターンを自動的に `.sfkvbank` へ記録（無効化時は検索マウントのみ） |
| `--kv-bank-top-k N` | `4` | 1 リクエストで検索マウントする最大チャンク数 |
| `--kv-bank-min-score F` | `1.25` | ゼロ発火ゲート閾値（未満時は自動アンマウント） |
| `--kv-bank-max-mount-pages N` | `64` | 1 リクエストで VRAM へマウントする最大ページ数（`64 = 1,024 tok`） |
| `--kv-bank-max-pages N` | `4096` | 自動コンパクションの上限ページ数（`4096 = 65,536 tok`） |

### KV バンク管理 API

```bash
# 状態とチャンク一覧を確認
curl -s http://127.0.0.1:8123/v1/kv_bank/status | jq

# 高ヒット記憶チャンクを取得（浅層 PLE 昇格の素材）
curl -s "http://127.0.0.1:8123/v1/kv_bank/hot?min_hits=2&max_chunks=64" | jq

# 高ヒットチャンクを JSONL へ書き出し（tools/sidecar_v7_shallow_ple_train.py と連携）
curl -s -X POST http://127.0.0.1:8123/v1/kv_bank/export_hot \
  -H 'Content-Type: application/json' \
  -d '{"min_hits": 2, "max_chunks": 64, "out_path": "/tmp/hot_chunks.jsonl"}' | jq

# 特定チャンクまたはタグを Tombstone 化（論理削除）
curl -s -X POST http://127.0.0.1:8123/v1/kv_bank/tombstone \
  -H 'Content-Type: application/json' \
  -d '{"chunk_id": 1, "tombstone": true, "role": "user"}' | jq

# 重複圧縮・LRU コンパクションおよびディスク永続化
curl -s -X POST http://127.0.0.1:8123/v1/kv_bank/compact \
  -H 'Content-Type: application/json' \
  -d '{"max_pages": 2048}' | jq
curl -s -X POST http://127.0.0.1:8123/v1/kv_bank/save | jq
```

---

## 6. 難問向け `B=2` 非対称 `KV-Fork`（`S0-2_mass` ＋ `DFlash2` ギアチェンジ ＋ GPU-MCU 統合）

`TP=1` および `TP=2`（`DP=1`）の `shelf-server` では **既定 ON**（`--no-muse-kv-fork` または `SHELF_MUSE_KV_FORK=0` で無効化、`--muse-kv-fork-step 2400` で発火位置を変更可）で動作し、`shelf-compute --serve-stdio` の `kv_fork_generate` RPC からも直接呼び出せる。

- **自動適用の安全ガード**: 思考有効かつ `max_new_tokens >= crystal_fork_step + 512`（既定 `2,912`）の単一リクエストかつ、KV バンク非マウント（ゼロ発火）・非キャプチャ・ツール／画像／grammar／`stop`／`presence_penalty`／`min_p` 未指定・セッションアイドル時に自動発動する。他リクエストが同時実行中、または KV バンクがマウントされたリクエスト、`DP > 1` 構成では通常の `generate` 経路へ自動フォールバックする。

1. **易問・中問ファストパス（`0 .. 2,335 tok`）**: `DFlash2 + Online N-gram + GPU-MCU` で通常生成と同一速度で完走（Fork なし・Judge スキップ・オーバーヘッド 0%）。
2. **自動ギアチェンジ＋`S0-2_mass` NoPE 結晶化（`@2400`）**: 思考が 2,336 トークンを超えた場合のみ、KV キャッシュをゼロコピー引き継ぎして直近 64 Q を収集し、2,400 トークン時点で `b0`（Full KV 保護）と `b1`（NoPE Global 13 層上位 10% 生バイト物理デフラグ移植 ＋ 26 KB FP32 代表スロット `+\log(N_{\text{drop}})` 質量保存 ＋ SWA 39 層直近 192 tok `floor` 維持）へ COW 分岐。
3. **GPU-MCU 常駐 `B=2` 並走＋逆方向 Judge Pass**: 結晶化後の残り全ステップを GPU-MCU 常駐カーネル（`rotg4:k5v4` GQA-16 共有 WMMA ＋ Split-K）で並走し、完走後にバッチ 1 パスの逆方向 Judge Pass（欠陥検出 `log P(No) - log P(Yes)`）で勝者ブランチを選出する。`temperature > 0` 指定時は思考中を温度ありサンプリング・`to=user` 回答フェーズを Greedy (`0.0`) へ自動切替する。

### `kv_fork_generate` RPC の主なリクエスト項目

```json
{
  "op": "kv_fork_generate",
  "request_id": 1,
  "input_ids": [200022, "..."],
  "max_new_tokens": 8192,
  "max_branches": 2,
  "asymmetric_crystal": true,
  "use_dflash2": true,
  "crystal_fork_step": 2400,
  "crystal_keep_ratio": 0.10,
  "crystal_w_keep": 192,
  "crystal_w_obs": 64,
  "crystal_mass_bias_scale": 1.0,
  "stop_answer_reserve": 1024,
  "temperature": 0.0,
  "top_p": 1.0,
  "top_k": 0,
  "post_thinking_temperature": -1.0,
  "crystal_same_seed": false,
  "repeat_ngram": 32,
  "repeat_hits": 64,
  "repeat_max_unique_4gram_ratio": 0.40,
  "judge_prompt_ids": ["..."],
  "judge_yes_ids": ["..."],
  "judge_no_ids": ["..."]
}
```

- `temperature` / `top_p` / `top_k` で確率的サンプリングに対応（既定 `temperature=0.0` は Greedy）。`post_thinking_temperature >= 0.0` を指定すると `to=user` 回答フェーズ移行時に温度を自動切替でき（例: 思考中 `0.3` → 回答時 `0.0`）、`crystal_same_seed` で `b0`/`b1` の乱数シードを独立（既定 `false`）または同一（`true`）に選べる。
- `repeat_ngram=32, repeat_hits=64, repeat_max_unique_4gram_ratio=0.40` により、手計算の表形式トレースでの誤爆を抑えつつ真の反復崩壊のみを枝刈りする。

---

## 7. よく使う運用オプション

- **保存先を変更する**: `--sidecar-v7-data-dir /var/lib/shelf_sidecar`
- **継続学習のポーリング間隔を変える**: `--sidecar-v7-train-poll-sec 60`（既定 `30.0` 秒）
- **深層睡眠の自動開始条件を変える**: `--sidecar-v7-sleep-idle-sec 300`（既定 `300.0` 秒）・`--sidecar-v7-sleep-interval-sec 3600`（既定 `3600.0` 秒）
- **学習 GPU を明示指定する**: `--sidecar-v7-train-gpus 2,3`
- **裏学習ワーカーだけ止める（テレメトリは残す）**: `--no-sidecar-v7-online-train`
- **QSA v2 の Sparse Prefill だけ止める**: `--no-sidecar-v7-qsa-sparse-prefill`
- **QSA v2 の直近ピン留め幅・ブロック予算を変える**: `--sidecar-v7-qsa-pin-recent 2048`・`--sidecar-v7-qsa-budget 512`・`--sidecar-v7-qsa-fallback-th 0.88`
