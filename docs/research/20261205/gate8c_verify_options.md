# Gate 8-C 受入記録 — Target Verify options 構築の共通化

- 実施日: 2025-12-05
- 基点 commit: `b7efaf0d`（G8-B tree decision）
- build: `build-gate1`

## 1. 棚卸し

各方式が Target Executor に渡す `ExecuteBatchOptions` を組み立てる箇所を調べた。

| 箇所 | 関数 | rank 数 |
|---|---|---|
| MTP serial / wavefront | `mtp_drafter.cpp` の `verify_options_for` / `build_verify_options` | 1 + extra_ranks |
| MTP fused batch | `mtp_spec_step_batch` 内 | context.ranks |
| DFlash2 single | `dflash2_spec_decoder.cpp` の `build_gdn_options` | gdn_ranks |
| DFlash2 batch | `build_batch_gdn_options` | ctx.history |
| N-gram standalone | `continuous_batcher.cpp` の `plan_ngram_round` 経路 | ngram_verify_.ranks |

5 箇所すべてが同じ 4 つの device view を field 単位で詰め替えていた。

```text
gdn_spec_history      = gdn_spec_history_view(history, rows)
gdn_compact.{delta,k,a,*_layer_stride}
qsa_spec_history.{partial,counts,rows,partial_state_stride,count_state_stride}
ple_conv_history.{store,rows,state_stride}
use_verify_graph
```

方式固有の差は 2 点だけだった。

- capture row 数（MTP は `rows`、DFlash2 は `capture_rows`、N-gram は `num_tokens`）
- `gdn_compact.defer_state_store`（DFlash2 batch のみ 1）と `use_verify_graph` の条件

## 2. 共通化した内容

`include/shelf/runtime/spec_verify_options.h` を追加した。

```cpp
struct SpecVerifyStateView {
    execution::GdnSpecHistoryDeviceView gdn_history{};
    execution::GdnCompactLogDeviceView gdn_compact{};
    execution::QsaSpecHistoryDeviceView qsa_history{};
    execution::PleConvSpecHistoryDeviceView ple_history{};
};

inline ExecuteBatchOptions make_verify_options(const SpecVerifyStateView& view,
                                               bool use_verify_graph);
```

`ExecuteBatchOptions` は既に `inference/execution/spec_decode_context.h` を include
しているため、新しい依存は追加していない。

5 箇所を `SpecVerifyStateView` の組み立て + `make_verify_options` 呼び出しへ置き換えた。
dispatch、batch 構築、`on_execute` / `execute_batch` の呼び分けは一切変更していない。

## 3. 方法別に残したもの

| 方式 | 残した mode-specific 処理 |
|---|---|
| MTP | `verify_options_for` が `MtpGdnRankState` から view を作る。fused batch は同じ view を rank ごとに作る |
| DFlash2 single | tree 用に `tree_row_parent` / `rope_positions` / `tree_anc_*` / `tree_committed_end*` を後段で設定（既存のまま） |
| DFlash2 batch | `defer_state_store = 1` を view に設定 |
| N-gram | tree 時の metadata upload と `force_tree_chunk`、`use_verify_graph` の行数条件 |

`use_verify_graph` の条件は各方式の既存値をそのまま渡している。MTP は常に true、
N-gram は `num_requests == 1 && rows in {4,8,10,16}` である。

## 4. 検証

| 項目 | 結果 |
|---|---|
| incremental build | PASS（新規 warning なし） |
| `test_qwen35_spec_verify` | passed=231, failed=0 |
| `test_dflash2_*` + `test_online_ngram` + `test_mtp_*`（23 test） | 22 PASS / 1 skip（`test_dflash2_tp_e2e`、外部 checkpoint 不在） |
| `test_gdn_spec_history` / `test_qsa_spec_state_replay` | PASS |
| `test_qwen35moe_spec_verify_rollback` | PASS |
| `test_prefix_cache`（432 checks）/ `test_prefix_cache_batcher` | PASS |
| `test_qwen4exp_load`（実 checkpoint） | PASS |
| `test_architecture_boundaries` | passed=3254, failed=0 |
| CPU suite | 174 件中 1 skip、`test_fp8_kernel_spill_contract` は base でも失敗 |

性能（Single Qwen3.8-27B EXL3、context 128 / tokens 32 / warmup 4）:

| 指標 | G8-B | 本変更後 |
|---|---:|---:|
| gpu_tokens_per_sec | 33.27 | 33.14 |
| rank0_arena_used_bytes | 13678701696 | 13678701696 |
| kv_reserved_bytes | 12582912 | 12582912 |

差は同一 build 内の run ばらつきの範囲で、arena と KV は一致している。

## 5. 未検証

- MTP / DFlash2 / N-gram の実 checkpoint での speculative 実行と性能比較
  （`--mtp` / `--dflash2-model-dir` の E2E）。
- multi-request / mixed batch の実 checkpoint 実行。
- GDN / QSA / PLE / Looped の commit 後 state と逐次 Decode reference の全方式比較。
- cancel・部分失敗時の drain と resource 解放。
- G8-D（state commit primitive の整理）、G8-E（方式別接続）、G8-F、G8-G、G8-H。
- Gate 5 failure injection、Gate 6-H 未検証項目、Gate 9。

## 6. 判定

Target Verify の `ExecuteBatchOptions` 構築は 1 実装になり、5 箇所の field 単位の
重複を削除した。dispatch と mode-specific 条件は変更していない。
build、CPU / GPU spec 回帰、DFlash2、実 checkpoint load、性能は PASS。
G8-D 以降が残るため Gate 8 全体は **未検証**。
