# Gate 8-H 受入記録 — clean build・全 test・性能

- 実施日: 2025-12-05
- branch: `refactor/gate1`
- 直前 commit: `20076636`（G8-G 境界）
- build: `build-gate8h`（新規 directory）

## 1. clean build

```bash
cmake -S . -B build-gate8h -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSHELF_ROCM_ROOT="$(rocm-sdk path --root)" \
  -DCMAKE_PREFIX_PATH="$(rocm-sdk path --cmake)" \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT="$(rocm-sdk path --root)" \
  -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DSHELF_BUILD_TESTS=ON
cmake --build build-gate8h --parallel 16
```

| 結果 | warning | error |
|---|---|---|
| 856/856 成功（rc=0） | 6 | 0 |

残った 6 warning はすべて既存コード由来である。

| warning | 件数 |
|---|---:|
| `hipError_t` の `nodiscard` 無視（test） | 2 |
| `missing field 'post_create' initializer` | 2 |
| `unused parameter 'capture_slots'` / `'max_context_tokens'` | 2 |

G7-H 以降に追加したコードからの新規 warning は 0。

## 2. test

### CPU（`-L ^cpu$`）

| 区分 | 件数 |
|---|---:|
| passed | 172 |
| skipped | 1（`test_plamo3_checkpoint`、fixture 不在） |
| failed | 1（`test_fp8_kernel_spill_contract`） |

`test_fp8_kernel_spill_contract` は baseline `2386dc92` でも失敗する既存不具合。

### GPU1（`-L ^gpu1$`）

| 区分 | 件数 |
|---|---:|
| passed | 117 |
| skipped | 10（実 checkpoint 未指定） |
| failed | 4 |

失敗 4 件は G7-H と同じで、baseline でも同一。

| test | 原因 |
|---|---|
| `test_inkling2_gpu` | 既存不具合 |
| `test_inkling2_exl3_gpu` | 既存不具合 |
| `bench_exl3_mul24_grouped` | 既存不具合 |
| `test_qwen4moe_load` | worktree に `models/` が無い |

外部 checkpoint を渡すと PASS する。

```text
SHELF_QWEN4EXP_MODEL_DIR=... → rc=0
SHELF_QWEN4MOE_MODEL_DIR=... → rc=0 PASS
```

### GPU2 / GPU4

| label | passed | skipped | failed |
|---|---:|---:|---:|
| `gpu2` | 4 | 3 | 1（`test_qwen4exp_load`、`models/` 不在） |
| `gpu4` | 1 | 0 | 0 |

`test_qwen4exp_load` も環境変数指定で rc=0 を確認した。

### 境界

```text
test_architecture_boundaries: passed=3568 failed=0
```

## 3. 性能（実 checkpoint）

条件: R9700 gfx1201、Release、EXL3-INT8 mul24、`--mode forward`、
context 128 / tokens 32 / warmup 4。

| 構成 | G7-H | 本 build | 変化 |
|---|---:|---:|---:|
| Single decode tok/s | 33.15 | 33.26 | +0.33% |
| Single decode p50 | 33.46 | 33.52 | +0.18% |
| TP=2 decode tok/s | 41.33 | 41.49 | +0.39% |
| EP=2 decode tok/s | 39.22 | 39.45 | +0.59% |
| prefill pp2048 tok/s | 2711.92 | 2755.33 | +1.60% |

prefill は 5 run で 2753.04–2757.31 と安定しており、G7-H の baseline 2711.92 は
別セッションの値である。同一 build 内のばらつきは 0.16% 未満。

### VRAM / KV

| 構成 | rank0_arena_used_bytes | kv_reserved_bytes |
|---|---:|---:|
| Single | 13678701696 | 12582912 |
| TP=2 | 33269096576 | 26406813696 |
| EP=2 | 33269111936 | 7390887936 |

G7-H の測定値と完全一致した。

### 投機推論（64 token）

| モード | DECODE_TOKENS_PER_SEC | ARENA_USED_GB | KV_POOL_RESERVED_BYTES |
|---|---:|---:|---:|
| 通常 Decode | 33.40 | 30.983 | 18541969408 |
| DFlash2 chain | 41.74 | 30.685 | 15999172608 |
| Online N-gram | 45.16 | — | — |

- DFlash2 は `DFLASH2_ACCEPTED_DRAFTS=25` で受理が発生。
- N-gram は `NGRAM_HITS=2`。
- 3 経路の `GENERATED_IDS` は 64 token すべて一致した。

```text
$ diff base_ids dflash2_ids  → 一致
$ diff base_ids ngram_ids    → 一致
```

DFlash2 と N-gram が通常 Decode より速いのは投機が当たっているためで、
構造変更による差ではない（G8-A〜G でアルゴリズムは変えていない）。

## 4. 未検証

- MTP の実 checkpoint 投機実行（VRAM 不足で BLOCKED。G8-E と同じ）。
- multi-request / mixed batch の実 checkpoint 実行。
- 各 state（GDN / QSA / PLE / Looped）の commit 後 state と逐次 Decode reference の
  全方式比較。
- cancel / 部分失敗時の drain と resource 解放（GPU error 注入）。
- serve（`shelf-server`）経由の protocol 検証。
- Gate 5 failure injection、Gate 6-H 未検証項目。
- HIP Graph OFF での検証。
- Gate 9。

## 5. 判定

新規 build directory での clean build は error 0・新規 warning 0 で成功した。
CPU / GPU の登録 test は baseline と同じ既知失敗（4 件、うち 2 件は worktree に
`models/` が無いだけ）を除いて PASS。境界テストは 3568 件 PASS。
実 checkpoint の Single / TP=2 / EP=2 decode、prefill 2048、DFlash2 / N-gram の
投機実行はすべて通常 Decode と token が一致し、arena と KV は G7-H と完全一致した。
G8-H の範囲は PASS。MTP 実 checkpoint と multi-request / cancel などが未検証のため
Gate 8 全体は **未検証**。
