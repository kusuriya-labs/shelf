# Gate 8-F 受入記録 — request publish / finish / prefix の lifecycle

- 実施日: 2025-12-05
- 基点 commit: `ab46a8e8`（G8-E commit caller）
- build: `build-gate1`

## 1. 棚卸し

`docs/refactor/Shelf_Gate8_Speculation_Lifecycle_Unification_Guide.md` §7 に沿って、
request の publish / finish / prefix の責務を確認した。

| 責務 | 正本 | 備考 |
|---|---|---|
| token 確定（通常 Decode） | `commit_sampled_token` | `enforce_thinking_budget` → `++generated_tokens` → `generated.push_back` → stop/max 判定 → `pending_decode_token` |
| token 確定（投機の出力） | 各 decoder が確定済み | MTP / DFlash2 は `emitted` を返し、再サンプリングしない |
| request 終了 | `finish_request` | ngram stats、`state=Finished`、`pending_decode_token=-1`、prefix finish、DFlash2 session 解放、sequence 解放、容量返却 |
| prefix 保存 | `prefix_save_prefill` / `prefix_begin_capture` / `prefix_capture_after_step` / `prefix_finish_capture` | boundary は page 境界のみ |
| N-gram 取り込み | `ngram.ingest_timed` | 生成 token ごとに 1 回 |

### 1.1 見つかった問題

**(a) publish の 3 行パターンが 2 箇所に重複し、`generated_tokens` の更新方法が違った**

```text
continuous_batcher.cpp:1780  push_back / note_generated_token / (ingest)  → generated_tokens = 1u
continuous_batcher.cpp:2055  push_back / note_generated_token / (ingest)  → generated_tokens = generated.size()
```

DFlash2 経路は `generated.size()` で上書きし、prefill 経路は定数 `1u` を代入していた。
どちらも結果は同じだが、不変条件（`generated_tokens == generated.size()`）が
コード上で保証されていなかった。

**(b) `record_sampled_token` が完全に未使用**

`include/shelf/runtime/runtime_request.h` で宣言され、`.cpp` で定義されていたが、
production にもテストにも呼び出し元が無かった。`commit_sampled_token` と役割が
重複する死んだ API である。

## 2. 実装

### 2.1 publish の正本

`include/shelf/runtime/runtime_request.h` に追加した。

```cpp
void publish_emitted_tokens(RuntimeRequest& request, const int32_t* tokens,
                            uint32_t count) noexcept;
```

- `generated.push_back`
- `++generated_tokens`
- `note_generated_token`（thinking close）

を 1 箇所で行う。`generated_tokens` を `generated.size()` から再計算せず、
append ごとに進めることで、部分 append でも不変条件が保たれる。

DFlash2 の publish 経路をこれに置き換え、N-gram の `ingest_timed` は
publish の後に別ループで行う（publish は token を確定するだけで、matcher の
取り込みは mode-specific なため）。

### 2.2 未使用 API の削除

`record_sampled_token` を宣言・定義から削除した。

## 3. 二重更新・pending と committed の確認

| 確認項目 | 結果 |
|---|---|
| `commit_sampled_token` が同じ token を 2 回呼ばないか | 通常 Decode の sampled row ごとに 1 回。投機経路は `publish_emitted_tokens` を使い、`commit_sampled_token` を呼ばない |
| `note_generated_token` の二重呼び | `commit_sampled_token` 内 1 回、または `publish_emitted_tokens` 内 1 回のみ。N-gram の `commit_ngram_verify` は `commit_sampled_token` を使う |
| `ngram.ingest_timed` の二重呼び | DFlash2 経路は publish 後に 1 回ずつ。N-gram 経路は `commit_ngram_verify` 内で 1 回ずつ |
| `ngram_stats_committed` | `finish_request` で 1 回だけ加算し、フラグで再入を防ぐ |
| `pending_decode_token` と committed prefix | `commit_sampled_token` は確定 token を `generated` に入れ、次回入力 `pending_decode_token` を別に持つ。`finish_request` は `pending_decode_token = -1` にする。DFlash2 は `request.dflash->pending_token` に correction/bonus を保持し、`sequence.position` は committed prefix のみを指す |
| prefix boundary | `prefix_capture_after_step` は `position % page_tokens == 0` のときだけ capture する。pending token は sequence に入っていないため boundary に混入しない |

## 4. 追加した test

`tests/unit/test_thinking_budget.cpp` に publish の契約 test を追加した。

| test | 内容 |
|---|---|
| `publish_keeps_the_counter_and_the_vector_in_step` | 2 回の span publish で `generated_tokens == generated.size()` |
| `publish_marks_the_thinking_close_token` | close token を含む span で `thinking_closed` になり allowance が 0 になる |
| `publish_with_no_tokens_is_a_no_op` | `nullptr, 0` で何も変えない |

```text
thinking_budget: ok
```

## 5. 検証

| 項目 | 結果 |
|---|---|
| incremental build | PASS（新規 warning なし） |
| `test_thinking_budget` / `test_ignore_eos` | PASS |
| `test_qwen35_spec_verify` | passed=236, failed=0 |
| spec / DFlash2 / MTP / N-gram / prefix（25 test） | 24 PASS / 1 skip（`test_dflash2_tp_e2e`、外部 checkpoint 不在） |
| `test_prefix_cache`（432 checks）/ `test_prefix_cache_batcher` | PASS |
| `test_local_runtime_lifecycle` | PASS |
| `test_gdn_spec_history` / `test_qsa_spec_state_replay` / `test_qwen35moe_spec_verify_rollback` | PASS |
| `test_architecture_boundaries` | passed=3254, failed=0 |
| CPU suite | 174 件中 1 skip、`test_fp8_kernel_spill_contract` は base でも失敗 |

## 6. 実 checkpoint 実行

Qwen3.8-27B-EXL3-INT8-4bpw、R9700、32 token 生成。

| モード | DECODE_TOKENS_PER_SEC | GENERATED_IDS |
|---|---:|---|
| 通常 Decode | 33.09 | 32 token |
| DFlash2 chain | 30.00 | base と 32/32 一致 |
| Online N-gram | 33.05 | base と 32/32 一致（hit 0） |

DFlash2 は `DFLASH2_ACCEPTED_DRAFTS=5` で受理が発生しており、publish 経路を
通ったうえで通常 Decode と同じ token 列を出している。

## 7. 未検証

- MTP の実 checkpoint 投機実行（VRAM 不足で BLOCKED、G8-E と同じ）。
- multi-request / mixed batch の実 checkpoint 実行。
- cancel / 部分失敗時の drain と resource 解放（コード上の owner は確認したが、
  GPU error 注入による実証はしていない）。
- serve（`shelf-server`）経由の streaming publish / finish。
- G8-G（依存境界・重複整理）、G8-H（受入）。
- Gate 5 failure injection、Gate 6-H 未検証項目、Gate 9。

## 8. 判定

投機出力の publish は 1 つの helper に集約され、`generated_tokens` の不変条件が
コード上で保証された。未使用の `record_sampled_token` を削除した。
二重更新（commit / note / ingest / stats）と pending と committed prefix の区別を
確認した。build、CPU / GPU spec 回帰、DFlash2 / N-gram の実 checkpoint 実行は PASS。
G8-G 以降が残るため Gate 8 全体は **未検証**。
