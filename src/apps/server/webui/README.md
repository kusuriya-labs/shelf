# shelf-ui でチャットと稼働状況を確認する

起動済みの `shelf-server` にブラウザから接続するための任意のアダプターです。
ソース一式と Python 3.10 以降、`aiohttp`（`web.AppKey` と `handler_cancellation` を利用）が必要です。
リポジトリのルートで次のコマンドを実行し、ブラウザで <http://127.0.0.1:8132/> を開きます。

```bash
python3 src/apps/server/webui/shelf_ui_server.py \
  --upstream http://127.0.0.1:8000 --port 8132 --webui
```

上の引数はすべて既定値です。`--webui` と `--no-webui` はこのアダプターのオプションです。
`--no-webui` を指定すると、`/`、`/web/*`、`/fonts/*`、`/api/monitor` は HTTP 410 を返します。
`/healthz` はアダプターの応答を確認するための経路です。上流へ転送するのは
`/v1/models`、`/v1/meta`、`/v1/chat/completions` です。

## 認証と接続制限

`--api-key` または環境変数 `SHELF_API_KEY` でキーを設定すると、`/v1/*` と `/api/*` で
`Authorization: Bearer ...` または `x-api-key` を検証します。画面、静的ファイル、`/healthz` は公開のままです。
上流でも認証する場合は同じキーを設定してください。画面では **Chat settings** の **API key** に入力し、
**Apply** で反映します。キーはページのメモリにだけ保持します。

アダプターは受信した認証ヘッダーを上流へ転送し、元の Host、Origin、Cookie は転送しません。
上流のリダイレクトは追跡しません。信頼できる接続先を指定してください。
画面のフォントやスクリプトは同梱しています。モデル出力内のリンクを開いた場合や、外部の上流を設定した場合は外部と通信します。

待ち受け先は既定で `127.0.0.1` です。ループバック以外で待ち受ける場合は、
`--allowed-host` にアクセス時のホスト名を指定します。Host、Origin、Sec-Fetch-Site を検証します。
アダプターの待ち受けは HTTP です。暗号化されていないネットワークへキーや会話を送らないでください。

```bash
python3 src/apps/server/webui/shelf_ui_server.py \
  --host 0.0.0.0 --allowed-host ui.example.test
```

## チャット

- 履歴はブラウザの IndexedDB に保存します。利用できない場合はページを閉じるまでメモリに保持します。
  チャットの新規作成、切り替え、削除で進行中の応答を中断します。生成時には直近の最大 24 メッセージを、
  およそ 1 万文字を目安に送信します。最後のメッセージはこの目安を超えても送信します。
- 思考の強さは `/v1/meta` の `reasoning.reasoning_efforts` から取得します。
  `reasoning.enabled=false` の場合は選択欄を隠し、`reasoning_effort` を省略します。
  `seed` には 0 や負数を含む符号付き 64 ビット整数を指定できます。
- ツールの作成・実行や `tool_calls` の表示には対応していません。ツールを含む複数ターンの対話には API を直接利用してください。
- 本文は 16 MiB 以下の UTF-8 JSON オブジェクトに限ります。超過時は HTTP 413、不正な JSON や
  真偽値以外の `stream` には HTTP 400 を返します。クライアントの切断時には上流への要求を中断します。
  `--upstream-connect-timeout`（既定 10 秒）と `--upstream-read-timeout`（既定 60 秒）で接続と読み取りの待ち時間を指定できます。

## Monitor

Speed は要求ごとに SSE の `usage.completion_tokens` を優先し、得られない場合は文字数から推定して「≈」を付けます。
GPU 使用率、VRAM、温度、電力は既定で上流の `/v1/meta` の `gpu_cards`、`cards`、`gpu` だけを参照します。
取得できない項目は「—」です。認証に失敗した場合も別の利用者の監視結果を再利用しません。

既定では外部コマンドや GPU の sysfs を読みません。`--enable-rocm-smi` と `--enable-sysfs` は
それぞれの取得方法を明示的に有効にします。高負荷時の SMU への問い合わせを避けるため、通常は両方とも無効のままにしてください。

## ライセンス

スタイル、アイコン、履歴管理の土台には [Strata](https://github.com/Niko1221/Strata) を使用しています。
Copyright (c) 2026 Niko1221 and the Strata contributors. [MIT ライセンス全文](LICENSE-Strata)。
同梱フォント Outfit の利用条件は [SIL Open Font License](web/fonts/OFL.txt) を参照してください。
