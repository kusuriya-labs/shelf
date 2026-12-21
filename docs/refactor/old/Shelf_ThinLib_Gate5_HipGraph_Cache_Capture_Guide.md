# Shelf ThinLib Gate 5 — HIP Graph LRU キャッシュと `ScopedGraphCapture` RAII の共通ライブラリ化

上位方針: [Shelf_ThinLibrary_Architecture_Principles.md](Shelf_ThinLibrary_Architecture_Principles.md)

## 0. 実行前の前提と禁止事項

- [AGENTS.md](../../AGENTS.md)、[docs/developer/architecture.md](../developer/architecture.md)、[docs/developer/workflow.md](../developer/workflow.md) を確認し、`<repo>/.worktrees/` に専用 worktree を作成して作業する。
- コード内にコメントを書かない。
- 本 Gate では **HIP Graph のライフサイクル管理（LRU キャッシュ・上限退避・全ランク確実破棄・capture 失敗時の安全なキャンセルと破棄・統計カウンタ）** だけを共通化する。
- 各モデル固有の Graph キー構造（`Mistral5GraphKey`, `hy4::GraphKey`）、ステップ記述子、キャプチャ境界（どの演算・バリアを Graph に入れるか）はモデル側に残す。
- 解放処理は [AGENTS.md](../../AGENTS.md) のリソースライフサイクルルール（明示的 `shutdown` / `invalidate_and_destroy`、途中失敗しても残りをすべて解放、所有デバイスへ `hipSetDevice` して決定論的順序で破棄）を厳守する。

| 本 Gate で行う | 本 Gate で行わない |
|---|---|
| `HipGraphLruCache<Key, MaxRanks>` の共通テンプレート化 | Graph キャプチャ対象カーネルやバリアプロトコルの変更 |
| `ScopedGraphCapture` RAII（begin / finish / cancel）の共通化 | 共通 `runtime/executor.hip` の Graph 計画ロジックの全面書き換え |
| `mistral5`・`hy4_flash`・`inkling2` の Graph 所有・破棄の正本統一 | キャッシュ上限（例: `mistral5` の 96 件）の無断変更 |

---

## 1. 現状の棚卸し

| 実装箇所 | 役割と重複内容 |
|---|---|
| [mistral5/graph.h](../../include/shelf/models/mistral5/graph.h) / [graph.cpp](../../src/shelf/models/mistral5/graph.cpp) | `Mistral5GraphCache`: 最大 96 件の LRU 管理（`last_use` 更新、満杯時退避）、`captures_` / `replays_` / `fallbacks_`、`capture_disabled_`、複数ランクの `hipGraphExecDestroy`（デバイス切替付き） |
| [hy4_flash/graph.h](../../include/shelf/models/hy4_flash/graph.h) / [graph.cpp](../../src/shelf/models/hy4_flash/graph.cpp) | `GraphCapture`（`hipStreamBeginCapture` / `hipStreamEndCapture` / `hipGraphInstantiate` / `hipGraphDestroy`、失敗時の `cancel` とエラー文字列集約）、`GraphPlan::release` での全ランク `hipGraphExec_t` / `hipEvent_t` 破棄 |
| [inkling2/executor.h](../../include/shelf/models/inkling2/executor.h) / [executor.cpp](../../src/shelf/models/inkling2/executor.cpp) | `DecodeGraph`: `device` / `capture` ストリーム / `exec` の所有と明示的 `shutdown()`＋デストラクタフォールバック |

---

## 2. 目標設計

### 2.1 新規ターゲット: `shelf_hip_graph_util`

ヘッダオンリーまたは極小静的ライブラリとして、`cmake/targets.cmake` の `SHELF_HY4_ONLY` ガードより前に定義する。依存は `shelf_core` と `hip::host` のみ。

配置候補:
- `include/shelf/core/gpu/hip_graph_cache.h`（または `include/shelf/runtime/graph/hip_graph_util.h`）
- 必要に応じて `src/shelf/core/gpu/hip_graph_util.cpp`

### 2.2 提供する 3 つの薄いプリミティブ

1. **`OwnedGraphExec`（単一デバイス `hipGraphExec_t` の所有 RAII）**
   - `device_id` と `hipGraphExec_t` を保持。ムーブ専用。
   - `Status destroy() noexcept`: `hipSetDevice(device_id)` 後に `hipGraphExecDestroy` を実行しハンドルを無効化する。
   - デストラクタはフォールバックとして `destroy()` を呼ぶ。
2. **`ScopedGraphCapture`（キャプチャ区間の RAII ガード）**
   - `Status begin(int device_id, hipStream_t stream, hipStreamCaptureMode mode = hipStreamCaptureModeThreadLocal) noexcept`
   - `Status finish(hipGraphExec_t& out_exec) noexcept`（`hipStreamEndCapture` → `hipGraphInstantiate` → `hipGraphDestroy` を確実に実行し、途中のエラー時も `graph` をリークしない）
   - `Status cancel() noexcept`（`hipStreamEndCapture` が `hipErrorStreamCaptureInvalidated` を返した場合も正常な中断として安全に後始末し、`graph` が返った場合は `hipGraphDestroy` する）
   - 未 `finish` のままスコープを抜けた場合はデストラクタで `cancel()` を実行し、ストリームをキャプチャ状態のまま放置しない。
3. **`HipGraphLruCache<Key, MaxRanks = 4>`**
   - キャッシュエントリは `Key key`、`std::array<hipGraphExec_t, MaxRanks> exec`、`std::array<int, MaxRanks> device_ids`、`uint32_t rank_count`、`uint64_t last_use` を保持。
   - `explicit HipGraphLruCache(size_t max_entries = 96)`（上限は呼び出し側で設定可能）。
   - `find(const Key&)`（ヒット時の `record_replay` で `last_use` 更新）、`prepare_insert()`、`insert(...)`（満杯時は最も古い `last_use` を決定論的に退避し全ランク破棄）、`Status invalidate_and_destroy() noexcept`（途中で 1 件失敗しても残りの全エントリ・全ランクを解放し最初の失敗 `Status` を返す）。
   - 統計カウンタ（`captures()`, `replays()`, `fallbacks()`, `evictions()`, `is_capture_disabled()`, `disable_capture()`）を提供。
   - ユニットテスト用に `DestroyFn`（既定は HIP 実呼び出し、テスト時はモック関数を注入可能）をテンプレート引数またはポリシーとして渡せるようにし、**GPU なしの CPU テストで LRU 退避・途中失敗時の残余解放・デストラクタ挙動を 100% 検証可能**にする。

---

## 3. 実装手順（小工程）

| 小工程 | 作業内容 | ビルド可能な完了状態 |
|---|---|---|
| **G5-A** | `OwnedGraphExec`・`ScopedGraphCapture`・`HipGraphLruCache` の実装とモックベース CPU 単体テスト | `shelf_hip_graph_util` が独立ビルドでき、LRU・退避・エラー集約テストが ASan/UBSan で PASS |
| **G5-B** | `mistral5::Mistral5GraphCache` を `HipGraphLruCache<Mistral5GraphKey, 4>` ベースへ移行 | `mistral5/graph.cpp` の LRU・破棄重複コードを削減し、全 `mistral5` テストが PASS |
| **G5-C** | `hy4_flash::GraphCapture` の begin/finish/cancel を `ScopedGraphCapture` へ委譲 | `hy4_flash/graph.cpp` のキャプチャ例外・クリーンアップ経路を統一し、既存テストが PASS |
| **G5-D** | `inkling2::DecodeGraph` の所有・破棄を `OwnedGraphExec` へ整理し、境界テスト・文書更新 | 全モデル・`SHELF_HY4_ONLY` ビルドおよび境界テストが PASS |

### G5-A: CPU 単体テスト（`test_hip_graph_cache_cpu`）の必須項目

モック `DestroyFn` を使い、GPU なしで以下をすべて検証する:
1. 上限 `N` 件到達時の LRU 退避順序（新規記録と `record_replay` の両方で `last_use` が更新されること）。
2. `invalidate_and_destroy()` 実行時、1 番目の破棄がエラーを返しても残りの全エントリ・全ランクが必ず破棄され、返却 `Status` は失敗を示すこと。
3. 退避時・破棄時に各ランクの `device_id` に対して破棄フックが正しい順で呼ばれること。
4. `disable_capture()` 後の状態遷移と統計値（`captures` / `replays` / `fallbacks` / `evictions`）の正確性。

---

## 4. 検証手順・受入条件

### 必須 CPU 検証

```bash
cmake --build build --parallel
ctest --test-dir build -L '^cpu$' -L '^required$' --output-on-failure
```

対象テスト:
- 新規: `test_hip_graph_cache_cpu`（ASan + UBSan 必須）
- 既存: `test_mistral5_cpu`, `test_hy4_backend`, `test_architecture_boundaries`
- `-DSHELF_HY4_ONLY=ON` ビルドが通ること。

### GPU 回帰検証（GPU 環境がある場合）

- `CTEST_PARALLEL_LEVEL=1 python3 tests/run_required_acceptance.py --build-dir build`
- `mistral5`（単一スロット 1〜4 行、バッチ最大 64 行、`reset()` による破棄）、`hy4_flash`（連続 Graph キャプチャ・フォールバック）、`inkling2`（decode Graph）で、グラフ再生結果のビット／トークン一致および終了時のリーク 0 を確認する。
- グラフ再生のホットパスで追加のヒープ確保や検索オーバーヘッドが増えていないことを確認する。
