# shelf-ui（任意の front UI）

`shelf-server` に対する薄い chat と monitor のアダプタ。engine と `shelf-server` 本体は変更しない。

- chat: `/v1/chat/completions`、`/v1/models`、`/v1/meta` を upstream へ透過する。SSE もそのまま伝送する。
- monitor: Speed / GPU load / VRAM / GPU temp / Power の 5 項目。GPU 情報は既定で upstream の `/v1/meta` だけを参照する。
- 履歴はブラウザ側の IndexedDB。サーバ側にチャット保存 endpoint はない。

## 起動

```bash
python3 src/apps/server/webui/shelf_ui_server.py \
  --upstream http://127.0.0.1:8000 --port 8132 --webui
```

`--upstream` の既定は `shelf-server` と同じ `http://127.0.0.1:8000`、UI の listen port は `8132`。
`--upstream-connect-timeout` と `--upstream-read-timeout` で connect / read timeout を秒指定できる。

UI（SPA を `/` に配信）は既定で ON。`--no-webui` を付けると `/`、`/web/*`、`/fonts/*`、
`/api/monitor` をすべて HTTP 410 にする。`/v1/models`、`/v1/meta`、
`/v1/chat/completions`、`/healthz` は API 面として残る。

## 認証と接続制限

`--api-key` を指定すると `/v1/*` と `/api/*`（`/api/monitor` を含む）に
`Authorization: Bearer ...` または `x-api-key` の検証を行う。`/`、静的資産、`/healthz` は公開のまま。
UI の Settings に入力した API key はメモリ上だけ保持し、本保存も localStorage への保存も行わない。
アダプタは受信した `Authorization` と `x-api-key` を upstream へ転送するが、Host / Origin / Cookie は転送しない。

listen address は既定で `127.0.0.1`。非 loopback の `--host` を使う場合は、許可する Host を
`--allowed-host` で少なくとも1つ明示する。Host 検証に加え、Origin と `Sec-Fetch-Site` も検証し、
クロスオリジンの状態変更要求を拒否する。

```bash
python3 src/apps/server/webui/shelf_ui_server.py \
  --host 0.0.0.0 --allowed-host ui.example.test --api-key ...
```

## 入力・timeout・キャンセル

JSON は UTF-8 の object に限定し、不正 JSON / array / scalar / 非 boolean の `stream` は HTTP 400。
request body は `Content-Length` の事前検査と読み込み時の両方で 16 MiB 上限を適用し、超過時は HTTP 413。
クライアント切断時は aiohttp の `handler_cancellation=True` で upstream の生成タスクをキャンセルする。

## monitor と speed

既定では `/api/monitor` が upstream の `/v1/meta` を参照し、その `gpu_cards` / `cards` / `gpu` を表示する。
現行の `shelf-server` の meta に load / temp / power がない項目は `—` になる。
`rocm-smi` や amdgpu sysfs を使う場合は `--enable-rocm-smi` / `--enable-sysfs` を明示的に指定する。
既定では外部コマンドを実行しない。

Speed は SSE の `usage.completion_tokens` を優先し、なければ文字数からの明示的な推定値を使う。
速度と進行状態は要求ごと・チャットごとの状態で管理し、複数要求のグローバルな速度状態を共有しない。

## UI の対応範囲

SSE parser は CRLF、chunk 境界をまたぐ event、複数の `data:` 行、comment / event field、
UTF-8 の最終 flush と末尾 event に対応する。`seed` は `0` と符号付き 64-bit の負の値も送信できる。

UI は function tool の作成・実行や `tool_calls` の表示に対応しない。既存の raw field を送信しても
tool calling の多段会話を UI 上で完結できないため、tools / structured multi-turn は直接の API client で利用する。

## 由来と license

UI の土台は Strata（MIT, <https://github.com/Niko1221/Strata>）。
tokens / components / app の css とクラス名、chatstore.js を移植し、monitor を上の 5 項目に削って置き直している。
