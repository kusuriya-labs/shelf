# Gate 3 受入結果

- 実施日: 2026-12-04
- baseline commit: `24749a48`（Gate 3-G 完了時点）
- 比較対象: `2386dc92`（main、Gate 1 開始前）と Gate 3 前の各 Gate 完了時点
- GPU: AMD Radeon AI PRO R9700 (gfx1201) × 2、VRAM 31.86 GiB/GPU
- モデル: `models/kusuriya-labs/Qwen3.8-27B-EXL3-INT8-4bpw`
- ビルド: Release、gfx1201、`SHELF_BUILD_TESTS=ON`

## 1. テスト受入

### 1.1 required suite

```text
ctest --test-dir build-gate1 -L '^required$'
99% tests passed, 3 tests failed out of 283
```

| テスト | 結果 | 判定 |
|---|---|---|
| `test_inkling2_gpu` | FAILED | 変更前 main でも同一に失敗 |
| `test_inkling2_exl3_gpu` | FAILED | 変更前 main でも同一に失敗 |
| `test_fp8_kernel_spill_contract` | FAILED | 変更前 main でも同一に失敗（`plamo3_persistent_decode` の sgpr_spill） |
| 残り 280 件 | PASSED | — |

3 件は `2386dc92` の `build/` でも同じ結果であることを実行して確認した。Gate 3 の変更に起因しない既存 failure として扱う。required の skip は `test_plamo3_checkpoint` のみ（外部 checkpoint 必須）。

### 1.2 Gate 3 で追加したテスト

| テスト | 結果 |
|---|---|
| `test_memory_plan`（CPU、19 ケース） | PASS |
| `test_entry_point_parity`（GPU1、plan と実 arena の比較） | PASS |
| `test_qwen35moe_executor`（GPU1、MoE の plan と実 arena の比較） | PASS |

## 2. 実行時回帰

すべて同一モデル・同一 token 列・同一 build 設定で比較した。

### 2.1 Single GPU

| 項目 | main `2386dc92` | Gate 3 `24749a48` |
|---|---|---|
| pp 128 tokens | 268.35 tok/s | 272.07 tok/s |
| tg context 128, 8 tokens | 31.99 tok/s | 32.02 tok/s |
| `execution_workspace_bytes` | 326167040 | 326167040 |
| `rank0_arena_used_bytes` | 13676604544 | 13676604544 |
| `ARENA_USED_GB` | 30.983 | 30.983 |
| `KV_POOL_RESERVED_BYTES` | 18541969408 | 18541969408 |
| 生成 token | `16362,32392,48,32392` | `16362,32392,48,32392` |

pp / tg の差は測定ばらつきの範囲で、メモリ値と生成 token は完全一致した。

### 2.2 TP=2

| 項目 | main | Gate 3 |
|---|---|---|
| `ARENA_USED_GB` | 30.984 | 30.984 |
| `KV_POOL_RESERVED_BYTES` | 25877282816 | 25877282816 |
| 生成 token | `16362,32392,48,32392` | `16362,32392,48,32392` |
| 共有容量 | （未計測） | 789696 tokens |

### 2.3 PP=2

| 項目 | main | Gate 3 |
|---|---|---|
| `ARENA_USED_GB` | 28.984 | 28.984 |
| 生成 token | `16362,32392,48,32392` | `16362,32392,48,32392` |

### 2.4 DFlash2

| 項目 | main | Gate 3 |
|---|---|---|
| `ARENA_USED_GB` | 30.685 | 30.685 |
| `KV_POOL_RESERVED_BYTES` | 15999172608 | 15999172608 |
| `KV budget` | 14.90 GiB (244112 tokens) | 14.90 GiB (244112 tokens) |
| 生成 token | `16362,32392` | `16362,32392` |

## 3. Gate 3 で確認した契約

- `ExecutorPlan::arena_bytes` が executor 必要容量の唯一の正本であり、Single / TP / PP の実 arena 消費がこの値を上回らない
- KV 予算決定は `plan_memory_budget` の 1 実装で、topology 差は `MemoryTopology` の policy のみ
- 分散起動の共有容量は `topology_capacity` の最小 usable 容量で決まり、TP coordinator が公開する
- PP 後続 stage は stage 0 の page 数を継承し、自分の budget に収まるか検証する
- memory-plan のログと型は `MemoryPlanReport` / `print_memory_plan` の 1 実装

## 4. 未検証・BLOCKED

以下は未検証である。PASS として扱わない。

- 実 checkpoint の Qwen4Exp / Qwen4MoE（VRAM 31.86 GiB に対しモデルが 57〜74 GiB、量子化済みでないため 1 GPU に収まらない）
- MTP の実 checkpoint 生成（`--mtp` は `--max-seq-len 512` で executor 構築時に 0.14 GiB の追加確保が失敗。main でも同一。Gate 3 の予約式に起因しない既存挙動として未解決のまま記録）
- Looped adapter の実 checkpoint
- TP > 2、EP、PP > 2
- HIP Graph OFF 構成
- 外部 checkpoint 必須の optional suite
- Inkling2 の required 2 件（既存 failure）

## 5. Gate 4 への引継ぎ

- 所有権の台帳: `state.model_`（Single）、`TpRankRuntime`（TP rank）、`PipelineStageRuntime`（PP stage）がそれぞれ Pool と Executor を所有する
- MemoryPlan の確定点: Single は `compute_session.hip` の `plan_memory_budget`、TP は `TpRankRuntime::create` の `plan_memory_budget`、PP は `PipelineStageRuntime::create` の `plan_memory_budget`
- `LocalRuntime` の正本候補: 既存 `TpRankRuntime` の中立部分（device / arena / stream / model owner / Pool / Executor / MemoryPlanReport）
- 未解決: MTP の予約不足は Gate 4 の lifecycle 統合とは別件として独立修正する
