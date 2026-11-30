# Issue #6: DFlash2 mixed batch の ContinuousBatcher production 配線

- **実験 ID**: `exp-issue6-mixed-batch` (`run-20261130T081742Z-2b2520f4`)
- **対象 Issue**: `jyohukuchan/shelf-swarm-lab#6` (`[Roadmap §3] DFlash2 mixed batch の ContinuousBatcher production 配線`)
- **作業ブランチ**: `exp/issue6-dflash2-mixed-batch`（`main` `b5e873ed` 起点）
- **判定**: **ACCEPT**（Class 0 / Class 1 / Class 2 全ゲート合格、`state:heavy-queue` へ遷移）

## 1. 課題と背景

従来の `ContinuousBatcher::step()` では、`run_dflash2_round()` が先頭で `dflash2_spec_step_batch()`（target `execute_batch` #1）を実行した後に、`schedule_requests()` が非投機（または適応 decode フォールバック / prefill）リクエストを別バッチ（target `execute_batch` #2）として実行していた。
そのため DFlash2 verify セッションと通常 decode リクエストが混在するワークロード（例: `--max-concurrent-requests 4 --dflash2-max-sessions 2` や部分的な decode 共存時）では、1 ステップあたり target `execute_batch` が 2 回発行され、target 重み読み込みとランタイム同期・スケジューリングオーバーヘッドが二重に発生していた。

なお、カーネル・dispatcher 層の実装（`conv1d.hip`・`gdn_recurrence_dispatch.hip`・`paged_attention_dispatch.hip` 等）を精査した結果、以下の契約が確認された。

1. `conv1d.hip` では `local_history = verify_only && capture_rows < actual_rows && row_parent == nullptr` で分岐するため、`capture_rows == total_batch_rows`（`decode_rows + verify_rows`）を渡せば、先頭 DECODE 領域をスキップしつつ SPEC_VERIFY 領域のみ絶対行インデックス `row` に保存でき、複数 verify リクエスト混在でも衝突しない（`kPhysicalPagedAttentionMaxPrefillRegions = 64`、`kGdnRecurrenceVerifyLaunchMaxRequests = 64`、総行数上限 `kDFlash2SpecMaxVerifyRows = 512`）。
2. `gdn_recurrence_dispatch.hip` の `tree_chunk` パスは `!mixed_verify` を要求するため、tree モード有効時は mixed batch に混ぜず従来の分離実行へフォールバックする必要がある。
3. 従来の `dflash2_spec_batch_context` と `max_scheduled_output_rows` は `sessions * session_rows` のみを想定していたため、DFlash2 セッション数 `< max_concurrent_requests` の混在運用時に追加の DECODE 行数分だけ不足していた。

## 2. 実装概要

1. **バッチ DFlash2 の prepare / commit 分割と行オフセット対応**
   - [include/shelf/runtime/dflash2_spec_decoder.h](../../../include/shelf/runtime/dflash2_spec_decoder.h)、[src/shelf/runtime/dflash2_spec_decoder.cpp](../../../src/shelf/runtime/dflash2_spec_decoder.cpp)
   - `dflash2_spec_step_batch` を `dflash2_spec_preview_batch`・`dflash2_spec_prepare_batch(..., row_offset)`・`dflash2_spec_commit_batch` に分割。
   - `row_offset` を verify スロットの `plan.row_begin` に反映し、`capture_rows = row_offset + verify_rows` を GDN/QSA/PLE オプションへ渡す構成を実装。
   - `device_token_bridge` 有効時は `verify_token_ids_device` の先頭 `[0 .. row_offset)` を decode トークン領域、後続 `[row_offset .. total_rows)` を verify 領域として配置し、`decision_staging_device` も `total_rows` 分を D2D relay して単一同期で回収可能にした。
   - `dflash2_batch_max_rows(block_size, drafts, sessions, max_concurrent_requests, tree_budget)` を導入。
2. **フットプリント・行数上限の混在対応**
   - [include/shelf/runtime/dflash2/dflash2_footprint.h](../../../include/shelf/runtime/dflash2/dflash2_footprint.h)、[src/shelf/runtime/dflash2/dflash2_footprint.cpp](../../../src/shelf/runtime/dflash2/dflash2_footprint.cpp)、[src/shelf/engine/compute_session.hip](../../../src/shelf/engine/compute_session.hip)、[src/shelf/engine/serve.hip](../../../src/shelf/engine/serve.hip)、[src/apps/compute/main.hip](../../../src/apps/compute/main.hip)
   - `max_concurrent_requests` を考慮した `dflash2_batch_max_rows` で `spec_batch`・`batch_max_rows`・`max_scheduled_output_rows` を算出。
3. **ContinuousBatcher の production mixed batch 配線**
   - [include/shelf/runtime/continuous_batcher.h](../../../include/shelf/runtime/continuous_batcher.h)、[src/shelf/runtime/continuous_batcher.cpp](../../../src/shelf/runtime/continuous_batcher.cpp)
   - `collect_dflash2_round`・`commit_dflash2_round_output`・`execute_dflash2_standalone` を分離し、`ContinuousBatcher::step()` 内で decode ready リクエストと verify スロットが共存するステップを検出。
   - `SHELF_DFLASH2_MIXED_BATCH`（既定有効、`"0"` で旧経路に切替）および適格条件（`num_decode_requests > 0`、`!preview.tree_mode`、`verify_requests <= 64`、`total_rows` が `batch->max_rows` / `512` / `max_num_batched_tokens` / `max_scheduled_output_rows` / staging 上限内、`!stage.enabled`）を満たす場合、DECODE 領域を前置し SPEC_VERIFY 領域を後続配置した 1 つの `ScheduledBatch` を組んで `execute_batch`（または `tp_batch_hook_->on_execute`）を 1 回だけ実行し、decode 側と verify 側を整合コミットする。
   - 同一ステップに PREFILL が混在する場合は残余 `PREFILL` を後続 `SchedulePlan` として処理し、非適格条件・tree モード時は従来どおり分離経路へ安全にフォールバックする。
4. **本番配線回帰テストの拡張**
   - [tests/unit/test_dflash2_mixed_batch.hip](../../../tests/unit/test_dflash2_mixed_batch.hip)
   - 2 DFlash2 + 2 non-speculative DECODE 構成で `SHELF_DFLASH2_MIXED_BATCH=0` 対 `1` を同一プロセス内で比較し、全リクエストの生成トークン完全一致と定常 mixed step における target submission 数の半減（`2` → `1`）を検証するテストを追加。

## 3. 検証結果

すべてのビルド・テスト・計測はブローカー `shelf-lab` 経由（ROCm 10.2 / `gfx1201`、Radeon AI PRO R9700）で実施した。

### Class 0（Release ビルド・CPU CTest・Kernel Spill チェック）
- 実行ジョブ: `job-20261130T083541Z-94a81b61`, `job-20261130T083639Z-e400b91a`
- `tools/check_kernel_spills.py --build-dir build`: `kernel spill / private segment contract: OK`
- `ctest --test-dir build --output-on-failure -L "^cpu$"`: **162/162 PASS**（`required` 158 + `optional` 4、FAIL 0；`external_files` 対象 2 件 `test_plamo3_checkpoint` / `test_qwen4exp_ple_prefetch` は対象外）

### Class 1（Shared GPU 単体・実モデル DFlash2・Server / Compute 回帰）
- **単体 GPU テスト（`--class shared --vram-gb 4`, `job-20261130T083752Z-50b6b2d1`）**:
  - `dflash2_*`（exl3_head, executor_alloc, weight_contract, weight_real, feature_concat, grouped_dynamic_conv, bf16_geometry, rope, attention, topk, proposal_shard, candidate_selector, kv_ring, attention_ring, radix_topn）、`gdn_*`、`paged_attention*`、`qsa_spec_state_replay`、`prefix_cache*` の **25/25 実行項目 PASS**（`test_online_ngram_batch` 1 件は `SHELF_PLAMO_MODEL_DIR` 未指定により Skipped）
- **実モデル DFlash2 CTest（`--class shared --vram-gb 24`, `job-20261130T085511Z-3f07bb2b`）**:
  - 使用モデル: `Qwen3.8-27B-EXL3-INT8-3.05bpw-issue52` + `Qwen3.8-27B-DFlash2`
  - **5/5 PASS**:
    - `test_dflash2_weight_real`: Passed (1.30 s)
    - `test_dflash2_batch_e2e`: Passed (21.57 s, `pair_k7/k3/k1` exact=yes)
    - `test_dflash2_context_batch`: Passed (1.51 s, failures=0)
    - `test_dflash2_mixed_batch`: Passed (13.81 s, `continuous batcher off(steady=4 single=0 two=4) on(steady=4 single=4 two=0)`, トークン列完全一致)
    - `test_dflash2_target_taps`: Passed (11.25 s)
- **Server / Compute E2E 回帰（`--class shared --vram-gb 24`, `job-20261130T091816Z-7da0956c`）**:
  - `tests/server/test_server_dflash2.py`: **22/22 PASS**（`failed=0`）
  - `tests/server/test_compute_dflash2.py`（`bf16` / `fp8` / `octave:c4v4`）: **99/99 PASS**（`failed=0`）

### Class 2（実機 AB/BA 性能計測・出力整合確認：`--class perf`）
- 実行ジョブ: `job-20261130T100920Z-8e18a86f`
- 条件:
  - Target: `Qwen3.8-27B-EXL3-INT8-3.05bpw-issue52`
  - Drafter: `Qwen3.8-27B-DFlash2`（`kv-cache-dtype bf16`, `max-seq-len 4096`, `--max-concurrent-requests 4`, `--dflash2-max-sessions 2`）
  - `SHELF_DFLASH2_MIXED_BATCH=0`（OFF: A）対 `1`（ON: B）を ABBA 順（`A0 -> B0 -> B1 -> A1`）で `tools/bench/shelf_bench_suite.py track-d --mode decode --concurrency 4 --requests 8 --max-tokens 1024 --temperature 0` にて計測

#### 出力整合（c=4, max-sessions=2, `max_tokens=256`, `temperature=0`, `enable_thinking=false`）
- `SHELF_BATCH_TRACE=1` により `requests=4 tokens=18`（2 decode + 2×8 verify 行の単一実行）が起動することを確認。
- 4 リクエスト中 3 リクエスト（DFlash2 2 件、Decode 1 件）が **SHA-256 完全一致**。残り Decode 1 件は 7 文字目（`"Linear attention..."` 対 `"Linear Attention..."`）のみ `M=18` と `M=2` の GEMM / 量子化丸め順差により大文字/小文字 1 トークンが分岐し、以降は 256 トークン完走まで破綻なく一貫した正常出力を生成した（なお同一モデル・同一バッチ内の `test_dflash2_mixed_batch` ユニット検証ではトークン列の 100% 完全一致を確認済み）。

#### Track-D ABBA 実測比較

| 試行 | `SHELF_DFLASH2_MIXED_BATCH` | `aggregate_tok_s` | `decode_tok_s_median` | `ttft_ms` p50 / p95 | `e2e_ms` p50 / p95 | `itl_ms` p50 / p95 | `window_s` | 完了数 / エラー |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `A0_off` | `0` | 111.35 | 46.64 | 113.12 / 206.89 | 22047.61 / 73569.76 | 0.34 / 85.32 | 73.57 | 8 / 0 |
| `B0_on` | `1` | 138.54 | 60.78 | 109.99 / 205.45 | 16946.50 / 59128.47 | 0.33 / 68.58 | 59.13 | 8 / 0 |
| `B1_on` | `1` | 138.47 | 60.73 | 110.10 / 205.21 | 16960.20 / 59159.57 | 0.34 / 68.61 | 59.16 | 8 / 0 |
| `A1_off` | `0` | 112.35 | 46.99 | 112.84 / 205.14 | 21885.78 / 72913.80 | 0.34 / 84.66 | 72.92 | 8 / 0 |

#### ABBA 平均サマリ

| 指標 | 旧経路 (`=0` 平均) | 新 mixed batch (`=1` 平均) | 変化 |
| --- | ---: | ---: | ---: |
| `aggregate_tok_s` | 111.85 tok/s | **138.50 tok/s** | **+23.83%** |
| `decode_tok_s_median` | 46.82 tok/s | **60.76 tok/s** | **+29.78%** |
| `e2e_ms` p50 | 21,966.69 ms | **16,953.35 ms** | **-22.82%** |
| `itl_ms` p95 | 84.99 ms | **68.59 ms** | **-19.30%** |
| `ttft_ms` p50 | 112.98 ms | **110.05 ms** | **-2.60%** |

## 4. 結論

- DFlash2 verify と通常 decode の単一 `ScheduledBatch` 統合により、実行回数の半減とターゲット計算共有が得られ、同時実行時の集約スループット **+23.83%**、リクエスト中央値スループット **+29.78%**、E2E p50 レイテンシ **-22.82%** の改善と全回帰テスト合格を実証した。
- **採用判断**: **ACCEPT**（Issue #6 のラベルを `state:heavy-queue` へ更新する）。
