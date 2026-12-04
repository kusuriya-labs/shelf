# Gate 6-H 受入記録 — 全体 parity と性能比較

- 実施日: 2026-12-04
- 基点 commit: `5ab47dda`
- baseline worktree: `.worktrees/baseline-2386dc92`（detached `2386dc92`、`build-baseline`）
- 比較 build: `build-gate1`（branch `refactor/gate1`）
- 条件: R9700 gfx1201、Release、EXL3-INT8 mul24、`--mode forward`、
  context 128 / tokens 32 / warmup 4、`shelf-bench` の `gpu_tokens_per_sec`

## 1. Graph / Program 署名

baseline を `2386dc92` から独立に build し、同じ test を実行して log を比較した。

| test | baseline | 本 branch | 比較 |
|---|---|---|---|
| `test_qwen35_lowering_contract` | 16 passed | 16 passed | log が byte 一致（sha256 `fd52549c…`） |
| `test_qwen35moe_lowering` | 69 passed | 69 passed | log が byte 一致（sha256 `f6336cbc…`） |
| `test_qwen4exp_lower` | 22 passed | 22 passed | log が byte 一致（sha256 `33366e82…`） |
| `test_qwen35moe_executor` | PASS | PASS | sampled sequence / PASS 行が一致。本 branch は `PLAN_ACTUAL` 診断行を 3 行追加 |
| `test_entry_point_parity` | — | PASS | single/rank/stage の planned=46513041, actual=46511504 |

`test_qwen4_definition_contract` は本 branch で追加した test であり baseline には存在しない。
Definition を 2 回生成して plan を比較し、PASS している。

`test_qwen4exp_lower` の sequence head は baseline と同一:

```text
EMBEDDING_LOOKUP,REPEAT_STREAMS,RMS_NORM,LINEAR,LINEAR,SILU,LINEAR,HYPER_MIX,HYPER_INJECT,
LINEAR,LINEAR,LINEAR,LINEAR,STATEFUL_CAUSAL_CONV1D,SILU,L2_NORMALIZE,L2_NORMALIZE,SCALE,
GDN_RECURRENCE,RMS_NORM,SIGMOID,MUL,LINEAR,HYPER_APPLY,RMS_NORM,LINEAR,LINEAR,SILU,LINEAR,
HYPER_MIX,HYPER_INJECT,LINEAR,LINEAR,MOE_ROUTER,MOE_...
```

## 2. 実 checkpoint 性能

### Single GPU（Qwen3.8-27B EXL3）

| 指標 | baseline `2386dc92` | 本 branch | 変化 |
|---|---|---|---|
| gpu_tokens_per_sec | 33.27 | 33.27 | 0.0% |
| rank0_arena_used_bytes | 13678701696 | 13678701696 | 一致 |
| kv_reserved_bytes | 12582912 | 12582912 | 一致 |

### TP=2（Qwen3.8-27B EXL3）

| 指標 | baseline | 本 branch | 変化 |
|---|---|---|---|
| gpu_tokens_per_sec | 41.24 | 41.44 | +0.5%（測定ばらつき内） |
| rank0_arena_used_bytes | 33269096576 | 33269096576 | 一致 |
| kv_reserved_bytes | 26406813696 | 26406813696 | 一致 |

### EP=2（Qwen3.8-Flash-Next EXL3）

| 指標 | baseline | 本 branch | 変化 |
|---|---|---|---|
| gpu_tokens_per_sec | 39.32 | 39.25-39.26 | −0.2%（測定ばらつき内） |
| rank0_arena_used_bytes | 33269111936 | 33269111936 | 一致 |
| kv_reserved_bytes | 7390887936 | 7390887936 | 一致 |

### prefill pp2048（Single）

| 指標 | baseline | 本 branch | 変化 |
|---|---|---|---|
| gpu_tokens_per_sec（run 4 の中央値付近） | 2762.36（runs=5） | 2752.41（runs=5） | −0.36% |
| 2 回目以降の run | 2760-2772 | 2750-2756 | 約 −0.3% |

run 0 は両方とも warmup を含む約 1,086 ms で、2 回目以降が定常値である。

## 3. 解釈

- 3 つの lowering test の Graph / Program 署名は baseline と byte 一致した。
- arena 使用量と KV 予約量は全 topology で完全一致した。
- decode は Single で完全一致、TP=2 / EP=2 は ±0.5% 以内。
- prefill は −0.36% で、同一 build 内の run ばらつき（2760.55-2771.58）と同程度である。

したがって、Gate 1〜6 の構造変更は Graph / Program とメモリ配置を変えず、
decode / prefill の性能も測定誤差の範囲で維持している。

## 4. 未検証

- Qwen4Exp / Qwen4MoE の TP=4、PP、PP 内 TP。
- MTP / DFlash2 / loop adapter の実 checkpoint 性能。
- TTFT、startup 時間、peak VRAM、kernel launch 数、通信量の比較。
- failure injection。
- Gate 7〜9。

## 5. 判定

Graph / Program 署名は baseline と一致し、Single / TP=2 / EP=2 の decode と
prefill 2048 は測定誤差内で維持された。Gate 6-H の範囲は PASS。
Qwen4 の TP=4 / PP、MTP / loop、failure injection は未検証であり、
Gate 5〜6 の受入全体は引き続き **未検証** である。
