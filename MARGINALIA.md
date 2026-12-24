# Shelf Marginalia — MuseGlimmer 1.5 継続記憶・超長文サイドカー起動ガイド

**Shelf Marginalia**（マージナリア＝本の欄外書き込み）は、凍結した `Muse-Glimmer-1.5-30B-EXL3-INT8-4bpw` 本体（本文）の重みを一切変更せず、外付けの **ネイティブ QSA v2（超長文スパース）**・**外付け長期記憶（Memory LoD / PLE / 睡眠 SwiGLU-LoRA）**・**無停止オンライン／睡眠継続学習** を重ねて動かすためのシステムである。

---

## 1. 既定で有効化される機能と実験枠の切り分け

`shelf-server` で MuseGlimmer 1.5 を起動すると、実証済み以上の機能はすべて **既定 ON**（チェックポイント自動検出＋空き GPU への裏学習ワーカー自動割当）で動作する。ファイル未配置のモジュールは通常推論に影響せず待機する。

| カテゴリ | 機能 | 既定 | 無効化フラグ / 環境変数 |
| :--- | :--- | :---: | :--- |
| 推論制御 | `StopToAnswer`（思考予算ガード） | **ON** | `--no-muse-stop-to-answer` / `SHELF_MUSE_STOP_TO_ANSWER=0` |
| 超長文スパース | ネイティブ QSA v2（`SFQSA002` INT8、`sparse_prefill=ON`、`pin_recent=2048`） | **ON** | `--no-sidecar-v7-qsa` / `SHELF_SIDECAR_V7_QSA=0` |
| 外付け長期記憶 | L1 動的 Delta-PLE（`SFDPLE02` ゼロコピー `mmap` / `POINT`） | **ON** | `--no-sidecar-v7-delta-ple` / `SHELF_SIDECAR_V7_DELTA_PLE=0` |
| 外付け長期記憶 | L2 Mip2 セマンティック記憶（`SFL2M001` IVF / `LINEAR`） | **ON** | `--no-sidecar-v7-semantic-l2` / `SHELF_SIDECAR_V7_SEMANTIC_L2=0` |
| 外付け長期記憶 | L2 後半 4 層 SwiGLU-LoRA（`*sleep*` / `*swiglu*.sflr`） | **ON** | `--no-sidecar-v7-sleep-lora` / `SHELF_SIDECAR_V7_SLEEP_LORA=0` |
| 外付け長期記憶 | 浅層 Mip0/Mip1 PLE（`SFMP0001`、Layer 1–4 `conv1d`＋文脈ゲート） | **ON** | `--no-sidecar-v7-shallow-ple` / `SHELF_SIDECAR_V7_SHALLOW_PLE=0` |
| 継続学習 | テレメトリ書出し（非ストリーム／ストリーム両対応） | **ON** | `--no-sidecar-v7-telemetry` / `SHELF_SIDECAR_V7_TELEMETRY=0` |
| 継続学習 | オンライン差分蒸留＋安全エイリアス展開＋自動深層睡眠学習（L2 `.sfl2m`＋後半 4 層 SwiGLU-LoRA `active_sleep_lora.sflr`） | **ON** | `--no-sidecar-v7-online-train` / `SHELF_SIDECAR_V7_ONLINE_TRAIN=0` |
| 実験枠 | 神経修飾（`.sfsv6`）・分散 Loop-LoRA・`ROLLBACK`・DFlash-2 LoRA（D1）・DStreamer（D2）・Qwen4 ドナー PLE | OFF | 明示フラグ指定時のみ有効 |

---

## 2. QSA v2 サイドカーチェックポイントの取得と配置

事前学習済みのネイティブ QSA v2 インデクサ（`muse_glimmer_qsa_v7_scaled_i8.sfqsa`、53 MiB）を [CopenDeCamp/shelf-sidecar-assets](https://github.com/CopenDeCamp/shelf-sidecar-assets) から取得し、モデルディレクトリ配下の `sidecar/` へ配置する。

### `curl` で取得する場合

```bash
MODEL_DIR="models/kusuriya-labs/Muse-Glimmer-1.5-30B-EXL3-INT8-4bpw"
mkdir -p "${MODEL_DIR}/sidecar"

curl -L -o "${MODEL_DIR}/sidecar/muse_glimmer_qsa_v7_scaled_i8.sfqsa" \
  https://github.com/CopenDeCamp/shelf-sidecar-assets/releases/download/muse-glimmer-qsa-v7-20261224/muse_glimmer_qsa_v7_scaled_i8.sfqsa
```

### `gh` CLI で取得する場合

```bash
MODEL_DIR="models/kusuriya-labs/Muse-Glimmer-1.5-30B-EXL3-INT8-4bpw"
mkdir -p "${MODEL_DIR}/sidecar"

gh release download muse-glimmer-qsa-v7-20261224 \
  -R CopenDeCamp/shelf-sidecar-assets \
  -p "muse_glimmer_qsa_v7_scaled_i8.sfqsa" \
  -D "${MODEL_DIR}/sidecar"
```

### チェックサム確認

```bash
echo "df4e49bb6258f3691eda9e8da0b6fd542ae66e64c0c50b1599fd0106112e6b85  ${MODEL_DIR}/sidecar/muse_glimmer_qsa_v7_scaled_i8.sfqsa" | sha256sum -c -
```

- L1 動的 Delta-PLE（`.sfdple`）や L2 記憶（`.sfl2m`）は初期状態で空のままで問題ない。対話ログから承認された事実が蓄積されると、裏学習ワーカーが `<data_dir>/work/active_online.sfdple` を自動生成し、推論サーバーへ無再起動ホットリロードする。
- チェックポイントの自動探索順は、各モジュール共通で `<data_dir>/work/` → `<model_dir>/sidecar/` → `<model_dir>/` である。

---

## 3. 起動方法

前提として `build/shelf-compute` と `build/shelf-server` がビルド済みであること。
なお、旧 Quest 型スパース用の環境変数 `SHELF_MUSE_GLIMMER_SPARSE=1` はネイティブ QSA v2 と用途が異なるため指定しないこと。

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
- 推論サーバー終了時（`Ctrl-C` / `SIGTERM`）は裏学習ワーカーも自動で安全停止する。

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

### パターン C: 単一 GPU 構成（空き学習 GPU なし）

GPU が 1 枚しかない環境で `--device 0` 起動すると、推論 GPU との VRAM 競合（OOM）を防ぐため GPU 学習ワーカーの自動起動だけを抑止し、QSA v2・既存記憶の読込み・テレメトリ収集のみ安全に継続する。後から別時間帯に手動で `tools/sidecar_v7_online_trainer.py --once` を実行して記憶を反映できる。

---

## 4. 稼働確認と管理 API

### 起動バナー確認

起動成功時、標準エラー出力に次のような `SidecarV7` 行が表示される。

```text
SidecarV7:          QSA=on(sp=1,pin=2048), Memory=auto(no-file), Online/Sleep=on(gpus=2,3)
```

### 状態確認 API とログ

```bash
# QSA・PLE・裏学習ワーカーの稼働状態を確認
curl -s http://127.0.0.1:8123/v1/sidecar_v7/status | jq

# 裏学習ワーカーの実行ログを確認
tail -f models/kusuriya-labs/Muse-Glimmer-1.5-30B-EXL3-INT8-4bpw/.shelf_sidecar/work/online_trainer.log
```

### 既定データディレクトリの構成

既定の保存先は `<model_dir>/.shelf_sidecar`（書込不可時は `~/.local/share/shelf/sidecar/<model_name>`）。`--sidecar-v7-data-dir /path/to/dir` で任意の場所へ変更できる。

```text
.shelf_sidecar/
├── telemetry/
│   └── dialog_events.jsonl       # 対話テレメトリ（非ストリーム・ストリーム両対応）
└── work/
    ├── active_online.sfdple      # 自動生成・更新される L1 記憶（4 項目シャドウゲート通過版）
    ├── active_online.sfqsa       # オンライン自己修復された QSA v2
    ├── active_mip2_l2.sfl2m      # 深層睡眠で自動統合・ホットリロードされる L2 意味記憶
    ├── active_sleep_lora.sflr    # 深層睡眠で自動蒸留・ホットリロードされる後半 4 層 SwiGLU-LoRA
    ├── canonical_concepts.json   # 睡眠概念統合の正規化データベース
    ├── canonical_rules.json      # 睡眠ルール蒸留（[RULE]/[POLICY]/[STYLE]/[PROCEDURE]）データベース
    ├── sleep_state.json          # 深層睡眠サイクルの実行履歴・ゲート評価結果
    ├── feedback_history.jsonl    # GPU Feedback Ring 回収履歴
    ├── staging_queue.json        # 既存仕様上書きの 2 段階確認隔離キュー
    └── online_trainer.log        # 裏学習ワーカーログ
```

---

## 5. よく使う運用オプション

- **保存先を変更する**: `--sidecar-v7-data-dir /var/lib/shelf_sidecar`
- **継続学習のポーリング間隔を変える**: `--sidecar-v7-train-poll-sec 60`（既定 `30.0` 秒）
- **深層睡眠の自動開始条件を変える**: `--sidecar-v7-sleep-idle-sec 300`（アイドル秒数、既定 `300.0` 秒）・`--sidecar-v7-sleep-interval-sec 3600`（定期実行最大間隔、既定 `3600.0` 秒）
- **深層睡眠を即時手動トリガーする**:

```bash
curl -s -X POST http://127.0.0.1:8123/v1/sidecar_v7/sleep \
  -H 'Content-Type: application/json' \
  -d '{"reason": "manual"}' | jq
```

- **GPU Feedback Ring を回収確認する**: `curl -s http://127.0.0.1:8123/v1/sidecar_v7/feedback | jq`
- **学習 GPU を明示指定する**: `--sidecar-v7-train-gpus 2,3`
- **裏学習ワーカーだけ止める（テレメトリは残す）**: `--no-sidecar-v7-online-train`
- **QSA v2 の Sparse Prefill だけ止める**: `--no-sidecar-v7-qsa-sparse-prefill`
- **手動でチェックポイントを無再起動ホットリロードする**:

```bash
curl -s -X POST http://127.0.0.1:8123/v1/sidecar_v7/reload \
  -H 'Content-Type: application/json' \
  -d '{
    "qsa_path": "/path/to/muse_glimmer_qsa_v7_scaled_i8.sfqsa",
    "qsa_enabled": true,
    "delta_ple_path": "/path/to/active_online.sfdple",
    "delta_ple_enabled": true
  }' | jq
```

---

## 6. OpenCode からの接続・テスト手順

OpenCode（`v2.6.4`）を `shelf-server` へ接続して基本疎通・オンライン学習・無再起動リロード・Foil／毒データ防御・上書き更新・QSA v2 を順に検証する手順は [MARGINALIA_OPENCODE_TEST.md](MARGINALIA_OPENCODE_TEST.md) を参照。
