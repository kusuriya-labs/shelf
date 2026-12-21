# Shelf ThinLib Gate 2 — stdio JSONL サービングプロトコル・リクエスト状態遷移の共通化

上位方針: [Shelf_ThinLibrary_Architecture_Principles.md](Shelf_ThinLibrary_Architecture_Principles.md)
前提: [Gate 1](Shelf_ThinLib_Gate1_LogitProcessor_Guards_Guide.md) 完了後を推奨（機能フラグと Logit Processor 契約が揃うため）。

## 0. 実行前の前提と禁止事項

- [AGENTS.md](../../AGENTS.md)、[docs/developer/architecture.md](../developer/architecture.md)、[docs/developer/server_status.md](../developer/server_status.md)（および stdio 契約関連文書）、[docs/developer/workflow.md](../developer/workflow.md) を確認し、`<repo>/.worktrees/` に専用 worktree を作成して作業する。
- コード内にコメントを書かない。
- `src/shelf/` 配下（ライブラリ層）へ `nlohmann/json` や HTTP / OpenAI スキーマを持ち込まない（`check_no_server_deps` の制約を守る）。JSONL サービングプロトコル共通層は **`src/apps/compute/`** 配下に置く。
- 既存の `shelf-server`（Python クライアント）とのワイヤープロトコル互換性（`event` / `id` / `request_id` / `token` / `token_id` / `need_mask` / `done` / `error` / `ready` / `reconfigured` / `batch_frames`）を 1 ビットも壊さない。

| 本 Gate で行う | 本 Gate で行わない |
|---|---|
| `src/apps/compute/` 内の JSONL 入出力・リクエスト管理・`commit_token` の共通化 | `src/shelf/engine/` への JSON 依存追加 |
| `mistral5_compute.cpp`・`hy4_compute.cpp`・`stdio_server.hip` の重複ループ削減 | モデルの内部バッチ実行アルゴリズム（`Executor` / `Hy4BatchSession`）の統合 |
| `ThinkingBudget` / `PostThinkingSamplingState` / delayed grammar の状態遷移を一本化 | `shelf-server` 側のプロトコル仕様変更 |
| `serve_request.h` の `nlohmann/json` 依存を `include/shelf/models/` から `apps/compute/` 側へ整理 | CLI 外部オプション名の破壊的変更 |

---

## 1. 現状の棚卸し

現在、`src/apps/compute/` に 3 つの独立した stdio JSONL サーバー実装が並立している。

| ファイル | 規模 | 主な重複・差異 |
|---|---|---|
| [stdio_server.hip](../../src/apps/compute/stdio_server.hip) | 約 30 KB | 共通 `ServeController` 向け。`poll` ベースの非同期 stdin 読込、`emit_json`、`append_serve_event_json`、`mask` / `cancel` / `shutdown` 処理 |
| [mistral5_compute.cpp](../../src/apps/compute/mistral5_compute.cpp) | 約 67 KB | `ActiveRequest` / `PendingRequest`、`commit_token`（`enforce_thinking_budget` + `PostThinkingSamplingState` + delayed grammar + `need_mask`）、`read_mask`、`emit_token_batch`、`make_done_event`、`run_serve_loop`、`reconfigure`、`ServeFatalState` を独自実装 |
| [hy4_compute.cpp](../../src/apps/compute/hy4_compute.cpp) | 約 40 KB | 独自の JSONL ループ・リクエスト検証・`cancel` / `generate` / `done` 整形。`grammar` / `post_thinking` / `presence_penalty` は個別拒否 |
| [stdio_request_parse.h](../../src/apps/compute/stdio_request_parse.h) | 約 28 KB | 既に共通化されているパーサ群（`parse_stdio_sampling`・`parse_stdio_thinking`・`parse_stdio_post_thinking`）。`mistral5_compute.cpp` は部分利用、`hy4_compute.cpp` はほぼ未利用 |
| [serve_request.h](../../include/shelf/models/mistral5/serve_request.h) | 約 4 KB | `include/shelf/models/mistral5/` 配下に `nlohmann/json.hpp` を持つリクエスト検証関数が存在 |

---

## 2. 目標設計

### 2.1 `src/apps/compute/` 内の薄いプロトコル部品群

巨大な基底クラスではなく、以下の 4 つの小さなモジュールへ分割する（すべて `namespace shelf::app`、ヘッダまたは `apps/compute` 内 TU）。

1. **`stdio_wire.{h,cpp}`（JSONL フレーム入出力・非ブロッキング読込）**
   - `JsonlReader`（`jsonl_input.h` を統合し、`poll` + 行バッファ + EOF/シグナル判定を統一）。
   - `emit_json` / `emit_token_batch`（`batch_frames` 配列化を含む）/ `emit_error` / `emit_ready`。
   - `id` と `request_id` の両方を受け付けて応答に反映する正規化ヘルパ（`RequestIdKey`）。
2. **`stdio_request_state.{h,cpp}`（1 リクエストの生成状態機械）**
   - `RequestTokenState`: `ThinkingBudget`・`PostThinkingSamplingState`・delayed grammar・`generated` 履歴・`sample_idx`・`waiting_mask` を保持。
   - `commit_generated_token(RequestTokenState&, int32_t token, int32_t eos_token_id, bool ignore_eos)` が、思考予算強制・post-thinking 切替・`need_mask` 算出・終了判定（`eos` / `length`）を一貫して行う。
   - `read_grammar_bitmask`（[stdio_mask.h](../../src/apps/compute/stdio_mask.h) の Base64 デコード＋末尾ビットマスク＋非ゼロ検査を統合）。
3. **`stdio_capabilities.h`（モデル別サポート能力の宣言 POD）**
   - `StdioModelCapabilities`: `supports_grammar`, `supports_delayed_grammar`, `supports_presence_penalty`, `supports_post_thinking`, `supports_thinking_budget`, `supports_multimodal_payload`, `supports_reconfigure`, `supports_ja_langmix_guard` 等を明示。
   - リクエスト受信時の「未対応機能の拒否」を `stdio_request_parse.h` の単一バリデータで処理し、モデルごとに手書きの `if (req.contains(...)) throw` を散在させない。
4. **`stdio_serve_driver.h`（イベントループ骨格テンプレート／コールバック駆動）**
   - 仮想ディスパッチ不要のテンプレートまたは関数ポインタ構造体で、`admit` / `cancel` / `apply_mask` / `reconfigure` / `step` / `has_active` / `is_fatal` / `shutdown` を接続する。
   - 実行ループの制御（stdin のドレイン → キャンセル・マスク適用 → 1 ステップ実行 → `batch_frames` 出力 → fatal 時のクリーン終了）を 1 箇所に集約する。

### 2.2 `mistral5/serve_request.h` の整理

- `include/shelf/models/mistral5/serve_request.h` の JSON パース関数は `src/apps/compute/` 側へ移す（またはテストの参照先を `apps/compute` 側へ切り替え、`include/shelf/` から `nlohmann/json.hpp` 依存を削減する）。
- 既存テスト（`test_mistral5_cpu.cpp` 等）が `serve_request.h` を参照している場合は、先に参照先を洗い出して同時に移行する。

---

## 3. 実装手順（小工程）

| 小工程 | 作業内容 | ビルド可能な完了状態 |
|---|---|---|
| **G2-A** | 3 経路（`stdio_server`・`mistral5_compute`・`hy4_compute`）の JSON フィールド差分表を作成 | `ready` / `token` / `done` / `error` / `reconfigured` の全フィールド互換性を把握 |
| **G2-B** | `stdio_wire`・`stdio_request_state`・`stdio_capabilities` を新設＋単体テスト追加 | プロトコル部品単体で CPU テスト全件 PASS |
| **G2-C** | `mistral5_compute.cpp` の `run_serve_loop` と `ActiveRequest` を共通部品へ移行 | `mistral5_compute.cpp` から重複コードを削除し、全 `mistral5` テストが PASS |
| **G2-D** | `hy4_compute.cpp` の serve ループとリクエスト解析を共通部品へ移行 | `hy4_compute.cpp` の重複を解消し、`hy4` サービング回帰が PASS |
| **G2-E** | `stdio_server.hip` の入出力・パーサ共通部を整理し、不要な重複コードを削除 | 3 経路すべてが共通ワイヤー層・能力検査を共有 |
| **G2-F** | `shelf-server` 回帰テスト・境界検査・文書同期 | サーバー結合回帰を含め全受入条件を満たす |

### G2-A: ワイヤープロトコル差分の棚卸し

以下を確認し、3 経路間の細かな差異（例: `id` vs `request_id`、`token` vs `token_id`、`mtp_stats` / `dflash_stats` / `prefix_cache_hit_tokens` の追加フィールド）を一覧化する。差異があるフィールドは「互換維持のためそのまま出力する」か「拡張フック `append_extra_done_fields` で付与する」方針を決め、クライアント破壊を防ぐ。

```bash
rg -n '"event"|"request_id"|"token_id"|"need_mask"|"finish_reason"|"reconfigure"' \
  src/apps/compute/ src/apps/server/
```

### G2-B〜G2-E: 段階的移行の注意点

1. **バッチ化フレーム（`batch_frames`）の維持**: `mistral5` 等で使っている複数トークンイベントの JSON 配列出力を落とさない。
2. **Fatal 状態時の挙動維持**: `mistral5` の P2P 中断（`ServeFatalState`）発生時に、実行中・待機中の全リクエストへエラーを返して安全にループを抜ける契約を維持する。
3. **マルチモーダルペイロード（`mm_payload_path`）**: `capabilities.supports_multimodal_payload` が真のバックエンドのみ受理し、他では明示エラーを返す。
4. **`hy4_compute.cpp` の `SHELF_HY4_ONLY` 互換**: `apps/compute` の共通ファイルが `shelf_runtime` 全体に依存しないように注意する（`stdio_request_parse.h` の依存ヘッダを確認し、必要に応じて軽量ヘッダへ分離する）。

---

## 4. 検証手順・受入条件

### 必須 CPU 検証

```bash
cmake --build build --parallel
ctest --test-dir build -L '^cpu$' -L '^required$' --output-on-failure
pytest tests/python
```

対象テスト:
- 新規: `test_stdio_protocol_cpu`（`commit_generated_token` の thinking budget / post-thinking / delayed grammar / `need_mask` / `eos` 境界、`id`・`request_id` 互換、`batch_frames`、未対応能力の拒否）
- 既存: `test_stdio_request_parse`, `test_mistral5_cpu`, `test_hy4_backend`, `test_hy4_session`, `test_architecture_boundaries`
- サーバー回帰（該当環境で）: `python3 tests/server/run_server_regression.py`
- サニタイザー: `test_stdio_protocol_cpu`・`test_stdio_request_parse` を ASan + UBSan で実行。
- `check_no_server_deps`（`src/shelf/` へのサービング技術混入がないこと）と `-DSHELF_HY4_ONLY=ON` ビルドを確認する。

### GPU 回帰検証（GPU 環境がある場合）

- `CTEST_PARALLEL_LEVEL=1 python3 tests/run_required_acceptance.py --build-dir build`
- `mistral5` および `hy4_flash` の `serve` 経路で、連続バッチ・`cancel`・`reconfigure`・`grammar`・`prefix cache` ヒット時のイベント列が移行前と一致することを確認する。
