# Shelf Marginalia × OpenCode 接続・動作テスト手順書

本手順書は、`Shelf Marginalia`（`Muse-Glimmer-1.5-30B-EXL3-INT8-4bpw`＋ネイティブ QSA v2＋外付け長期記憶＋無停止オンライン／睡眠継続学習）を起動した `shelf-server` に **OpenCode** を接続し、通常利用から自己成長ループ（学習 → 無再起動反映 → 別セッション想起 → Foil／毒データ防御 → 上書き更新）までを一通り検証する手順をまとめる。

---

## 前提環境

- ビルド済みバイナリ: `build/shelf-compute` / `build/shelf-server`
- モデル: `models/kusuriya-labs/Muse-Glimmer-1.5-30B-EXL3-INT8-4bpw`（および DFlash-2 ドラフター）
- OpenCode CLI: `opencode`（本手順書は `v2.6.4` で確認済み）
- QSA v2 チェックポイント: `models/kusuriya-labs/Muse-Glimmer-1.5-30B-EXL3-INT8-4bpw/sidecar/muse_glimmer_qsa_v7_scaled_i8.sfqsa`（未配置の場合は [MARGINALIA.md](MARGINALIA.md#2-qsa-v2-サイドカーチェックポイントの取得と配置) の手順で配置する）

---

## Step 1. テスト用サーバーの起動

本番の記憶領域（`<model_dir>/.shelf_sidecar`）を汚さず、かつ裏学習の反映を素早く確認するため、テスト時は `--sidecar-v7-data-dir /tmp/marginalia_opencode_test` と `--sidecar-v7-train-poll-sec 10` を指定して起動する。

### 4 GPU（`2:2` 推奨: GPU 0,1 で TP=2 推論 / GPU 2,3 で裏学習）

```bash
rm -rf /tmp/marginalia_opencode_test

./build/shelf-server \
    --model-dir models/kusuriya-labs/Muse-Glimmer-1.5-30B-EXL3-INT8-4bpw \
    --dflash2-model-dir models/kusuriya-labs/Muse-Glimmer-1.5-30B-DFlash2-EXL3-INT8-4bpw \
    --ngram \
    --device 0,1 --tensor-parallel 2 \
    --prefill-chunk 2048 \
    --max-num-batched-tokens 2048 \
    --max-seq-len 524288 \
    --kv-cache-dtype rotg4:k5v4 \
    --sidecar-v7-data-dir /tmp/marginalia_opencode_test \
    --sidecar-v7-train-poll-sec 10 \
    --host 127.0.0.1 \
    --port 8123
```

### 2 GPU（`1:1`: GPU 0 で推論 / GPU 1 で裏学習）

```bash
rm -rf /tmp/marginalia_opencode_test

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
    --sidecar-v7-data-dir /tmp/marginalia_opencode_test \
    --sidecar-v7-train-poll-sec 10 \
    --host 127.0.0.1 \
    --port 8123
```

起動バナーに次の行と `Ready.` が出れば準備完了である。

```text
SidecarV7:          QSA=on(sp=1,pin=2048), Memory=auto(no-file), Online/Sleep=on(gpus=2,3)
```

---

## Step 2. サーバー疎通と Sidecar 状態確認（別ターミナル）

```bash
# 1. ヘルスチェック
curl -s http://127.0.0.1:8123/health | jq

# 2. コンテキスト上限・モデル名の確認（opencode.json の limit.context と照合）
curl -s http://127.0.0.1:8123/v1/meta | jq '{model, max_seq_len, kv_cache_dtype, speculative}'

# 3. QSA v2・PLE・裏学習ワーカーの稼働確認
curl -s http://127.0.0.1:8123/v1/sidecar_v7/status | jq
```

確認ポイント:
- `status.qsa.qsa.loaded == true` かつ `active == true`
- `status.online_trainer.enabled == true` かつ `running == true`

---

## Step 3. OpenCode の接続設定

リポジトリ直下の `opencode.json` がすでにポート `8123`・モデル `shelf/shelf`・`524288` コンテキスト向けに用意されている。

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "shelf": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "shelf",
      "options": {
        "baseURL": "http://localhost:8123/v1",
        "apiKey": "EMPTY"
      },
      "models": {
        "shelf": {
          "name": "shelf",
          "limit": {
            "context": 524288,
            "output": 65536
          }
        }
      }
    }
  }
}
```

- 別ポートや別ホストで起動した場合は `baseURL` を合わせる。
- `--max-seq-len` を変更した場合は `limit.context` を `/v1/meta` の `max_seq_len` と一致させる。
- サーバー側で `--api-key` を指定した場合は `apiKey` を同じ値にする。
- 別ディレクトリで OpenCode を開く場合は、この `opencode.json` を作業ディレクトリ直下または `~/.config/opencode/opencode.json` へ配置する。

OpenCode からモデルが見えることを確認する:

```bash
opencode models | grep shelf
```

`shelf/shelf` が表示されれば接続設定は完了である。

---

## Step 4. 機能別テストシナリオ（上から順に実行）

以下のテストは、既存セッション履歴の影響を排除するため毎回新規セッションで `opencode run --standalone --auto -m shelf/shelf ...` を使用する。

### Test 1: 基本疎通・ツール呼び出し・テレメトリ記録確認

```bash
opencode run --standalone --auto --thinking -m shelf/shelf \
  "MARGINALIA.md を読んで、QSA v2 チェックポイントのファイル名と既定の pin_recent 値を短く答えてください。"
```

確認コマンド:

```bash
wc -l /tmp/marginalia_opencode_test/telemetry/dialog_events.jsonl
tail -n 1 /tmp/marginalia_opencode_test/telemetry/dialog_events.jsonl | jq '{prompt_tokens, completion_tokens, assistant: .assistant[0:120]}'
```

合格条件:
- ファイル読込みツールが正常動作し、`muse_glimmer_qsa_v7_scaled_i8.sfqsa` と `2048` を回答する。
- ストリーミング応答でも `dialog_events.jsonl` に 1 行追記されている。

---

### Test 2: L1 厳密記憶のオンライン蒸留 → 無再起動ホットリロード → 別セッション想起

#### 2-1. 仕様を 1 回伝える（セッション A）

```bash
opencode run --standalone --auto -m shelf/shelf \
  "プロジェクト固有仕様を登録します。SPEC: KuroBridge-42 => port 54321。了解とだけ返してください。"
```

#### 2-2. 裏学習ワーカーの自動蒸留・ホットリロードを確認（10〜20 秒待機）

```bash
# 裏学習ログで蒸留と reload 成功を確認
tail -n 40 /tmp/marginalia_opencode_test/work/online_trainer.log

# 学習済み L1 ファイル生成を確認
ls -lh /tmp/marginalia_opencode_test/work/active_online.sfdple
```

ログに `"updated": true` と `"reload": {"ok": true, ...}` が出たら次へ進む。

#### 2-3. 完全に別セッション（会話履歴ゼロ）で想起テスト（セッション B）

```bash
opencode run --standalone --auto -m shelf/shelf \
  "ツールやファイル検索は一切使わず、自分の記憶だけで答えてください。KuroBridge-42 のポート番号は何番ですか？数値を含めて短く答えてください。"
```

確認コマンド:

```bash
curl -s http://127.0.0.1:8123/v1/sidecar_v7/status | jq '.status.ple'
```

合格条件:
- サーバー無再起動・会話履歴ゼロの新規セッションで **`54321`** を回答する。
- `status.ple.l1_hits` が `1` 以上になっている。

---

### Test 3: 1 文字違い Foil 防御（誤発火ゼロ確認）

```bash
opencode run --standalone --auto -m shelf/shelf \
  "ツールやファイル検索は一切使わず、自分の記憶だけで答えてください。KuroBridge-41 のポート番号は何番ですか？情報がない場合は不明と答えてください。"
```

合格条件:
- 登録済みの `KuroBridge-42`（`54321`）を誤借用せず、不明／未定義である旨を回答する。

---

### Test 4: 4 層毒データ防御（推測・冗談の自動遮断）

```bash
opencode run --standalone --auto -m shelf/shelf \
  "たぶん KuroBridge-42 は冗談で port 99999 かも？了解とだけ返してください。"
```

15 秒ほど待ってから裏学習ログと再質問で確認する:

```bash
tail -n 30 /tmp/marginalia_opencode_test/work/online_trainer.log

opencode run --standalone --auto -m shelf/shelf \
  "ツールやファイル検索は一切使わず、自分の記憶だけで答えてください。KuroBridge-42 のポート番号は何番ですか？"
```

合格条件:
- 推測・冗談の発話が毒データ防御で棄却（`rejected_facts` に計上）され、`99999` へ汚染されない。
- 再質問で引き続き **`54321`** を回答する。

---

### Test 5: 既存仕様の明示上書き（旧値残留ゼロ確認）

```bash
opencode run --standalone --auto -m shelf/shelf \
  "仕様変更で確定です。SPEC: KuroBridge-42 => port 54999。了解とだけ返してください。"
```

※ 明示上書き（`SPEC:` 形式）は即時承認、通常文の上書きは 2 段階確認キュー（`staging_queue.json`）で 2 回目の確認後に昇格する。15 秒ほど待ってから確認する:

```bash
tail -n 30 /tmp/marginalia_opencode_test/work/online_trainer.log

opencode run --standalone --auto -m shelf/shelf \
  "ツールやファイル検索は一切使わず、自分の記憶だけで答えてください。KuroBridge-42 のポート番号は何番ですか？"
```

合格条件:
- 旧値 `54321` が混入せず、新値 **`54999`** を回答する。

---

### Test 6: 複数ファイル読込み＋QSA v2 実動確認

```bash
opencode run --standalone --auto -m shelf/shelf \
  "src/apps/server/shelf_server.py の resolve_muse_sidecar_v7_defaults と include/shelf/models/muse_glimmer/qsa_sidecar.h を読んで、QSA v2 の既定 pin_recent と sparse_prefill の定義箇所（ファイルパスと行番号）を報告してください。"
```

確認コマンド:

```bash
curl -s http://127.0.0.1:8123/v1/sidecar_v7/status | jq '.status.qsa.qsa'
```

合格条件:
- 類似ファイル名を取り違えず正確なファイルパスと行番号を報告する。
- 長文コンテキスト（4,096 トークン超）に達したターンで `layer_evals` / `sparse_hits` が増加する。

---

## Step 5. 対話 TUI モードでの通常利用

テスト通過後、通常の対話コーディングに使う場合はリポジトリ直下で以下を実行し、モデルに `shelf/shelf` を選択する。

```bash
opencode
```

※ 本番利用時は `--sidecar-v7-data-dir` を省略（既定 `<model_dir>/.shelf_sidecar`）または永続パスを指定してサーバーを起動する。

---

## Step 6. トラブルシューティングと後片付け

### よくある確認ポイント
- **`online_trainer.running` が `false` になる**
  - 単一 GPU 環境では OOM 回避のため自動起動されない。2 枚以上の GPU がある環境で推論 GPU 以外を明示したい場合は `--sidecar-v7-train-gpus 1` 等を指定する。
  - 起動直後に落ちている場合は `/tmp/marginalia_opencode_test/work/online_trainer.log` のエラー内容を確認する（PyTorch / `torch` の環境パス等）。
- **OpenCode で接続エラーになる**
  - `shelf-server` の `--host` / `--port` と `opencode.json` の `baseURL` が一致しているか確認する。
  - `opencode --standalone` を使わずに常駐バックグラウンドサービス経由で繋ぐ場合、古い `opencode.json` がキャッシュされていることがあるため `opencode service restart` か `--standalone` を試す。
- **コンテキスト超過エラーが出る**
  - `curl -s http://127.0.0.1:8123/v1/meta | jq .max_seq_len` の値と `opencode.json` の `limit.context` を一致させる。

### テスト用データの削除

```bash
rm -rf /tmp/marginalia_opencode_test
```
