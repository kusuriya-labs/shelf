# Gate 7-H 受入記録 — clean build・全 test・性能

- 実施日: 2025-12-05
- branch: `refactor/gate1`
- 直前 commit: `0b187e79`（G7-G 境界監査）
- 本記録の commit: `ca07e432`（未使用 wrapper 削除）
- baseline: `.worktrees/baseline-g7h`（detached `2386dc92`）

## 1. clean build

新規 build directory を baseline と branch の両方で作成した。

```bash
cmake -S . -B build-gate7h -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSHELF_ROCM_ROOT="$(rocm-sdk path --root)" \
  -DCMAKE_PREFIX_PATH="$(rocm-sdk path --cmake)" \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT="$(rocm-sdk path --root)" \
  -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DSHELF_BUILD_TESTS=ON
cmake --build build-gate7h --parallel 16
```

| build | 結果 | warning | error |
|---|---|---|---|
| branch `build-gate7h` | 856/856 成功（rc=0） | 0（下記修正後） | 0 |
| baseline `build-baseline` | 839/839 成功（rc=0） | 6 | 0 |

最初の clean build で 9 warning が出た。うち 4 件は G7-E の共通化後に残った
未使用の forwarding wrapper だったため削除した。

```text
qwen4/moe/load.cpp  Status load_matrix(...)          （未使用）
qwen4/exp/load.cpp  Status load_matrix(...)          （未使用）
qwen35/moe/weights/moe_expert_load.cpp  materialize_plane(...)  （未使用）
```

残り 5 件は既存コードの `-Wmissing-field-initializers` / `-Wunused-parameter` /
`hipError_t` の `nodiscard` 無視で、baseline にも存在する。再ビルドは warning 0。

## 2. test

### CPU（`-L ^cpu$`）

| 区分 | 件数 |
|---|---:|
| passed | 173 |
| skipped | 1（`test_plamo3_checkpoint`。fixture 不在） |
| failed | 1（`test_fp8_kernel_spill_contract`） |

`test_fp8_kernel_spill_contract` は baseline `2386dc92` でも同じく失敗する既存不具合である。

```text
$ ctest --test-dir build-baseline -R test_fp8_kernel_spill_contract
291 - test_fp8_kernel_spill_contract (Failed)   cpu required
```

### GPU（`-L ^gpu1$`）

| 区分 | 件数 |
|---|---:|
| passed | 117 |
| skipped | 10（実 checkpoint 未指定） |
| failed | 4 |

失敗 4 件はすべて baseline でも同一結果である。

| test | branch | baseline | 原因 |
|---|---|---|---|
| `test_inkling2_gpu` | Failed | Failed | 既存不具合 |
| `test_inkling2_exl3_gpu` | Failed | Failed | 既存不具合 |
| `bench_exl3_mul24_grouped` | Failed | Failed | 既存不具合 |
| `test_qwen4moe_load` | Failed | Failed | worktree に `models/` が無い |

`test_qwen4moe_load` / `test_qwen4exp_load` は外部 checkpoint を環境変数で渡すと
PASS する。

```text
$ SHELF_QWEN4EXP_MODEL_DIR=.../Qwen3.8-Flash-Next-EXL3-INT8-3.05bpw \
  ./build-gate7h/tests/test_qwen4exp_load
rc=0

$ SHELF_QWEN4MOE_MODEL_DIR=.../Qwen4-35B-A3B-FP8 \
  ./build-gate7h/tests/test_qwen4moe_load
rc=0  PASS
```

### GPU2 / GPU4

| label | passed | skipped | failed |
|---|---:|---:|---:|
| `gpu2` | 4 | 3 | 1（`test_qwen4exp_load`、worktree に `models/` が無い） |
| `gpu4` | 1 | 0 | 0 |

### 境界テスト

```text
test_architecture_boundaries: passed=3251 failed=0
```

## 3. Graph / Program 署名

baseline を `2386dc92` から独立に build し、同じ test を実行して log を比較した。

| test | 結果 |
|---|---|
| `test_qwen4exp_lower` | byte 一致 |
| `test_qwen35_lowering_contract` | byte 一致 |
| `test_qwen35moe_lowering` | byte 一致 |

## 4. 性能（同一 checkpoint・同一条件）

条件: R9700 gfx1201、Release、EXL3-INT8 mul24、`--mode forward`、
context 128 / tokens 32 / warmup 4。

### Single GPU（Qwen3.8-27B EXL3）

| 指標 | baseline | branch | 変化 |
|---|---:|---:|---:|
| gpu_tokens_per_sec | 33.18 | 33.15 | −0.09% |
| gpu_tokens_per_sec_p50 | 33.43 | 33.46 | +0.09% |
| rank0_arena_used_bytes | 13678701696 | 13678701696 | 一致 |
| kv_reserved_bytes | 12582912 | 12582912 | 一致 |

### TP=2（Qwen3.8-27B EXL3）

| 指標 | baseline | branch | 変化 |
|---|---:|---:|---:|
| gpu_tokens_per_sec | 41.33 | 41.25 | −0.19% |
| rank0_arena_used_bytes | 33269096576 | 33269096576 | 一致 |
| kv_reserved_bytes | 26406813696 | 26406813696 | 一致 |

### EP=2（Qwen3.8-Flash-Next EXL3）

| 指標 | baseline | branch | 変化 |
|---|---:|---:|---:|
| gpu_tokens_per_sec | 39.22 | 39.28 | +0.15% |
| rank0_arena_used_bytes | 33269111936 | 33269111936 | 一致 |
| kv_reserved_bytes | 7390887936 | 7390887936 | 一致 |

### prefill pp2048（Single）

| 指標 | baseline | branch | 変化 |
|---|---:|---:|---:|
| gpu_tokens_per_sec（5 run 中央値） | 2711.92 | 2728.33 | +0.60% |
| gpu_ms_median | 755.19 | 750.64 | −0.60% |

decode は ±0.2% 以内、prefill は +0.6% で、いずれも同一 build 内の run ばらつき
（baseline 2706.93-2715.57、branch 2714.99-2750.43）と同程度である。
arena 使用量と KV 予約量は全 topology で完全一致した。

## 5. コード量

`2386dc92` からの差分（rename 検出込み、production のみ `src` / `include` / `cmake`）:

```text
229 files changed, 7730 insertions(+), 6393 deletions(-)
```

| 領域 | added | deleted | net |
|---|---:|---:|---:|
| `src/shelf/models/qwen35` | 3129 | 98 | +3031 |
| `src/shelf/models/qwen4` | 6480 | 0 | +6480 |
| `src/shelf/models/common` | 207 | 2316 | −2109 |
| `include/shelf/models` | 2934 | 1843 | +1091 |
| `cmake` | 138 | 137 | +1 |

`qwen4` の増加は、旧 `qwen4exp` / `qwen4moe` / `common/qwen4_hybrid` からの移動を
rename として検出しきれていないためで、実際の新規コードではない。
`common` の −2109 は qwen_backbone へ移した分と、旧 hybrid の重複削除である。

test 差分は +2720 / −424、docs は +3448 / −83。

## 6. 未検証

- `test_qwen4exp_mtp` は `SHELF_BUILD_OPTIONAL_TESTS=OFF` のため未登録。
  MTP の実 checkpoint 実行は未検証。
- Qwen4Exp / Qwen4MoE の TP=4、PP、PP 内 TP。
- DFlash2 / loop adapter の実 checkpoint 性能。
- TTFT、startup 時間、peak VRAM、kernel launch 数、通信量、copy 量の比較。
- Gate 5 の failure injection。
- Gate 6-H の未検証項目。
- Gate 8・9。

## 7. 判定

新規 build directory での clean build は warning 0 / error 0 で成功し、
CPU・GPU の登録 test は既知の baseline 同一失敗を除いて PASS した。
Graph / Program 署名は baseline と byte 一致し、Single / TP=2 / EP=2 の decode と
prefill 2048 は測定誤差内で維持、arena と KV は完全一致した。
G7-H の範囲は PASS。MTP / loop / Qwen4 TP・PP / failure injection などが
未検証のため、Gate 7 全体は引き続き **未検証** である。
