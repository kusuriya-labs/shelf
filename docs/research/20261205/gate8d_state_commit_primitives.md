# Gate 8-D 受入記録 — state commit primitive の棚卸しと共通化

- 実施日: 2025-12-05
- 基点 commit: `127446a9`（G8-C verify options）
- build: `build-gate1`

## 1. 棚卸し

`docs/refactor/Shelf_Gate8_Speculation_Lifecycle_Unification_Guide.md` §5 の state
commit 操作を、実際の呼び出し元ごとに整理した。

| State | 正本 | 呼び出し元 |
|---|---|---|
| KV append trim | `rollback_sequence_append` | MTP / DFlash2 single / DFlash2 batch / N-gram / prefix cache / executor |
| KV tree gather | `gather_spec_kv_path` | DFlash2 single / DFlash2 batch / N-gram |
| GDN snapshot / restore | `spec_gdn_snapshot*` / `spec_gdn_restore*` | MTP / DFlash2 |
| GDN conv restore | `restore_gdn_spec_conv` | MTP / DFlash2 / N-gram |
| GDN compact replay | `commit_gdn_compact_log` | MTP / DFlash2 single / DFlash2 batch / N-gram |
| QSA / PLE | `restore_spec_state` / `restore_rank_qsa` / `restore_rank_ple` | DFlash2 / MTP |
| Looped | `commit_loop_think_row` | DFlash2 / N-gram |

### 1.1 重複していた処理

**(a) compact log view の組み立て: 9 箇所**

`GdnCompactLogDeviceView` は 3 pointer + 3 stride の単純な記述子だが、MTP / DFlash2
single / DFlash2 batch / N-gram の各所が同じ field 代入を手書きしていた。

```text
dflash2_spec_decoder.cpp  5 箇所（single options, tree replay ×2, full accept, partial, batch）
mtp_drafter.cpp           2 箇所（verify_options_for, fused batch options, commit）
```

**(b) `ceil_div_u32` の定義: 2 箇所**

`mtp_drafter.cpp` と `dflash2_spec_decoder.cpp` が同一の関数をそれぞれ
`noexcept` 付き / なしで定義していた。

**(c) 位置から必要 page を求めて rollback: 8 箇所**

```text
ceil_div(position, page_tokens) -> rollback_sequence_append(...)
```

MTP 2 箇所、DFlash2 5 箇所、N-gram 1 箇所で同じ 2 行が繰り返されていた。

## 2. 共通化した内容

`include/shelf/runtime/spec_verify_options.h`（G8-C で追加）に 3 つを追加した。

```cpp
inline std::uint32_t spec_pages_for_tokens(std::uint32_t tokens,
                                           std::uint32_t page_tokens) noexcept;

inline Status spec_trim_kv_to_position(state::PagedSequenceState& sequence,
                                       std::uint32_t page_tokens, hipStream_t stream);

inline execution::GdnCompactLogDeviceView make_gdn_compact_view(
    float* delta, float* k, float* a, std::uint64_t delta_layer_stride,
    std::uint64_t k_layer_stride, std::uint64_t a_layer_stride,
    std::uint32_t defer_state_store = 0u, std::uint32_t force_tree_chunk = 0u);
```

- `ceil_div_u32` のローカル定義 2 つを削除し、`spec_pages_for_tokens` に統一
- `ceil_div` + rollback の 8 箇所を `spec_trim_kv_to_position` に統一
- compact log view の 9 箇所を `make_gdn_compact_view` に統一

## 3. あえて統合しなかったもの

ガイド §5.3 は「機械的に同じ index にしない」としている。実際に restore の行 index は
方式ごとに意味が異なるため、`restore_gdn_spec_conv` / `restore_spec_state` /
`restore_rank_qsa` / `restore_rank_ple` は統合していない。

| 呼び出し元 | GDN conv の行 index |
|---|---|
| MTP partial accept | `row_base + accepted_drafts` |
| DFlash2 single partial | `accepted` |
| DFlash2 single tree | `walk.rows[accepted]` |
| DFlash2 batch | `plan.row_begin + (tree ? walk.rows[accepted] : accepted)` |
| N-gram | `token_begin + (tree ? walk.rows[accepted] : accepted)` |

- MTP は QSA / PLE に `row_base + accepted_drafts + 1u` を使い、GDN conv は
  `+ accepted_drafts` である。DFlash2 は `accepted + 1u` で QSA / PLE を復元する。
- DFlash2 batch は chunk 境界で `history_row(prefix - 1u)` と `history_row(accepted)` の
  2 回 restore する特殊経路を持つ。

これらは「同じ関数名」でも受理 prefix と row の対応が異なる。1 つの wrapper に
まとめると、tree の非連続 row や +1 の有無が失われるため、既存の呼び出しを残した。

同様に `gather_spec_kv_path` は tree 専用の非連続 gather で、既に 1 実装のみである。

## 4. 追加した test

`tests/unit/test_qwen35_spec_verify.cpp` に page 計算の契約 test を追加した。

| test | 期待 |
|---|---|
| 0 token | 0 page |
| 1 token / 16 | 1 page |
| 32 token / 16 | 2 page（端数なし） |
| 33 token / 16 | 3 page（切り上げ） |
| page_tokens 0 | 0（設定エラーを 0 として扱う） |

```text
test_qwen35_spec_verify: passed=236 failed=0
```

`spec_trim_kv_to_position` の `page_tokens == 0` は `invalid_state` を返す。

## 5. 検証

| 項目 | 結果 |
|---|---|
| incremental build | PASS（新規 warning なし） |
| `test_qwen35_spec_verify` | passed=236, failed=0 |
| spec / DFlash2 / MTP / N-gram（25 test） | 24 PASS / 1 skip（`test_dflash2_tp_e2e`、外部 checkpoint 不在） |
| `test_qwen35moe_spec_verify_rollback` | PASS |
| `test_prefix_cache`（432 checks）/ `test_prefix_cache_batcher` | PASS |
| `test_qwen4exp_load` / `test_qwen4moe_load`（実 checkpoint） | PASS |
| `test_architecture_boundaries` | passed=3254, failed=0 |
| CPU suite | 174 件中 1 skip、`test_fp8_kernel_spill_contract` は base でも失敗 |

性能（Single Qwen3.8-27B EXL3、context 128 / tokens 32 / warmup 4）:

| 指標 | G8-C | 本変更後 |
|---|---:|---:|
| gpu_tokens_per_sec | 33.14 | 33.12 |
| rank0_arena_used_bytes | 13678701696 | 13678701696 |
| kv_reserved_bytes | 12582912 | 12582912 |

arena と KV は一致し、decode は測定ばらつきの範囲である。

## 6. 未検証

- MTP / DFlash2 / N-gram の実 checkpoint での speculative 実行と、state commit 後の
  有効 state を逐次 Decode reference と比較する検証。
- multi-request / mixed batch の実 checkpoint 実行。
- cancel・部分失敗時の drain と resource 解放。
- G8-E（方式別 commit caller の接続）、G8-F、G8-G、G8-H。
- Gate 5 failure injection、Gate 6-H 未検証項目、Gate 9。

## 7. 判定

state commit のうち、意味が同一な 3 操作（page 計算、KV trim、compact log view）を
共通 primitive に集約し、11 箇所の重複を削除した。行 index の意味が異なる restore 系は
方式別に残した。
build、CPU / GPU spec 回帰、DFlash2、実 checkpoint load、性能は PASS。
G8-E 以降が残るため Gate 8 全体は **未検証**。
