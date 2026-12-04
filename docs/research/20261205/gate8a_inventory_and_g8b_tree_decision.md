# Gate 8-A / G8-B 受入記録 — 投機推論 lifecycle の棚卸しと decision 契約の統一

- 実施日: 2025-12-05
- 基点 commit: `b99b3b8f`（G7-H 受入記録）
- build: `build-gate1`

## 1. G8-A: 現行経路の棚卸し

### 1.1 責務の正本

| 役割 | 現在の正本 | 呼び出し元 |
|---|---|---|
| 採用判定（linear） | `runtime/spec_decode.{h,cpp}` の `spec_greedy_accept` | MTP / DFlash2 single / DFlash2 batch / N-gram |
| 停止・残数による切り詰め | `runtime/spec_decode.{h,cpp}` の `spec_bound_result` | 同上 |
| tree の accepted path | `runtime/dflash2/dflash2_tree.h` の `walk_dflash2_tree` | DFlash2 single / DFlash2 batch / N-gram |
| Verify の device view | `inference/execution/spec_decode_context.h` の `SpecDecodeContext` | 各方式 |
| GDN snapshot / restore | `runtime/spec_decode.{h,cpp}`、`runtime/gdn_spec_history.*` | MTP / DFlash2 / N-gram |
| QSA / PLE state | `inference/state/spec_state_history.*` の `create_spec_state_history` / `restore_spec_state` | MTP / DFlash2 / N-gram |
| KV path gather | `runtime/dflash2_spec_decoder.*` の `gather_spec_kv_path` | DFlash2 / N-gram |
| KV rollback | `inference/state/paged_sequence_state.cpp` の `rollback_sequence_append` | 全方式 |
| 方式別 proposal | `runtime/mtp/mtp_drafter.cpp`、`runtime/dflash2*`、`runtime/online_ngram.cpp` | 各方式 |
| request publish | `runtime/continuous_batcher.cpp` の `commit_sampled_token` / `finish_request` | 全方式 |

`SpecPhase` は enum として存在するが、現行の各方式は phase 名を出力に使う程度で、
状態遷移の単一ドライバにはなっていない。これは既存挙動であり、本 Gate では変更しない。

### 1.2 方式 × topology の対応（現行実装の実測）

| 方式 | linear | tree | serial / fused | single / multi req | 対応 topology |
|---|---|---|---|---|---|
| MTP | yes | no | serial + wavefront + fused batch | single / multi | Single / TP / EP（既存 test） |
| DFlash2 | yes | yes | single step + batch commit | single / mixed | Single / TP proposal（実測は Single） |
| Online N-gram | yes | 条件付き（single、chunked verify） | standalone + DFlash2 hybrid | multi | Single / TP（chunked 経路のみ tree） |

### 1.3 重複していた処理

棚卸しで見つかったのは次の 1 点である。tree walk の結果を `SpecVerifyResult` へ
変換する処理が 3 箇所に逐語で重複していた。

```text
src/shelf/runtime/dflash2_spec_decoder.cpp  single step   (+1 箇所)
src/shelf/runtime/dflash2_spec_decoder.cpp  batch commit  (+1 箇所)
src/shelf/runtime/continuous_batcher.cpp    ngram tree     (+1 箇所)
```

各箇所は同じ規則を手書きしていた。

- accepted = `walk.rows.size() - 1`
- `walk.rows[1..]` を `tokens` から emitted へ積む
- `accepted == drafts` なら bonus、それ以外は correction
- `num_committed_target_tokens = accepted + 1`

## 2. G8-B: decision 契約の統一

`include/shelf/runtime/spec_decode.h` に `spec_tree_decision` を追加した。

```cpp
Status spec_tree_decision(const std::vector<int32_t>& tokens,
                          const DFlash2TreeWalk& walk, uint32_t drafts,
                          SpecVerifyResult& out);
```

線形系の `spec_greedy_accept` と同じ `SpecVerifyResult` を返すので、後段の
`spec_bound_result`（stop / 残数切り詰め）を全方式で共通に適用できる。
3 箇所の手書き変換をこの 1 実装へ置き換えた。

`spec_decode.h` は `dflash2/dflash2_tree.h` を include する。`dflash2_tree.h` は
pure な tree helper（`std::vector` と `std::span` のみ）で、追加の依存は無い。

## 3. 追加した test

`tests/unit/test_qwen35_spec_verify.cpp` に tree decision の契約 test を追加した。

| test | 内容 |
|---|---|
| `tree_linear_full` | 線形 chain の全採用 = bonus |
| `tree_linear_partial` | 途中拒否 = correction |
| `tree_branch` | 分岐 tree で sampled child の path を採用 |
| `tree_branch_reject` | anchor 直後で拒否 |
| `tree_zero_depth` | draft 0（anchor のみ） |
| empty walk | 空 walk を拒否 |
| `tree bound` | decision 後の `spec_bound_result` で stop 切り詰めが線形と同じ |

```text
test_qwen35_spec_verify: passed=231 failed=0
```

## 4. 検証

| 項目 | 結果 |
|---|---|
| incremental build | PASS（新規 warning なし） |
| `test_qwen35_spec_verify` | passed=231, failed=0 |
| `test_dflash2_tree` / `test_online_ngram` | PASS |
| DFlash2 系 21 test（`-R test_dflash2`） | 20 PASS / 1 skip（`test_dflash2_tp_e2e`、外部 checkpoint 不在） |
| `test_gdn_spec_history` / `test_qsa_spec_state_replay` | PASS |
| `test_prefix_cache`（432 checks）/ `test_prefix_cache_batcher` | PASS |
| `test_mtp_reserve` / `test_qwen35moe_spec_verify_rollback` | PASS |
| `test_qwen4exp_load`（実 checkpoint） | PASS |
| `test_architecture_boundaries` | passed=3251, failed=0 |
| CPU suite | 174 件中 1 skip、`test_fp8_kernel_spill_contract` は base でも失敗 |

性能（Single Qwen3.8-27B EXL3、context 128 / tokens 32 / warmup 4）:

| 指標 | G7-H | 本変更後 |
|---|---:|---:|
| gpu_tokens_per_sec | 33.15 | 33.27 |
| rank0_arena_used_bytes | 13678701696 | 13678701696 |
| kv_reserved_bytes | 12582912 | 12582912 |

## 5. 未検証

- MTP / DFlash2 / N-gram の実 checkpoint での speculative 実行（MTP・DFlash2 の
  `--mtp` / `--dflash2-model-dir` 経路）と性能。
- multi-request / mixed batch の実 checkpoint 比較。
- 各 state（GDN / QSA / PLE / Looped）の commit 後 state と逐次 Decode reference の
  全方式比較。
- cancel / 部分失敗時の drain と resource 解放。
- G8-C 以降（Verify setup の共通化、state commit primitive の整理、方式別接続）。
- Gate 5 failure injection、Gate 6-H 未検証項目、Gate 9。

## 6. 判定

投機推論の採用判定は既に `spec_greedy_accept` / `spec_bound_result` が唯一の正本で
あった。tree 経路だけが同じ decision を手書きしていたため、`spec_tree_decision` へ
統合し、3 箇所の重複を削除した。build、CPU / GPU 回帰、DFlash2 系、実 checkpoint load、
性能は PASS。G8-C 以降が残るため Gate 8 全体は **未検証**。
