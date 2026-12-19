# shelf-ui（任意の front UI）

`shelf-server` に対する薄い chat と monitor のアダプタ。本体（engine / shelf-server）は無改修。

- chat: OpenAI 互換（`/v1/chat/completions` / `/v1/models`）を透過。SSE ストリームもそのまま通す。
- monitor: 5 項目だけ — Speed（プロキシが実測した token / 秒）、GPU load（amdgpu sysfs `mem_busy_percent`）、VRAM / GPU temp / Power（`rocm-smi --json`）。
- 履歴はブラウザ側の IndexedDB。サーバ側にストレージを要求しない。

## 起動

```bash
python3 src/apps/server/webui/shelf_ui_server.py \
  --upstream http://127.0.0.1:8131 --port 8132 --webui
```

`--upstream` は shelf-server の URL。UI（SPA を `/` に配信）は既定で ON、
`--no-webui` で消すと API 面だけ（既存の front を保席したい場合）。monitor の数値は
amdgpu sysfs と `rocm-smi` が見える環境で動き、計れない項目は null のままになる。

## 由来と license

UI の土台は Strata（MIT, <https://github.com/Niko1221/Strata>）。
tokens / components / app の css とクラス名、chatstore.js を移植し、
monitor は上の 5 項目に削って置き直している。
