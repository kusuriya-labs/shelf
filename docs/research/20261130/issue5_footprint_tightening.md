# Issue #5: DFlash2 drafter と executor working set の過大見積り解消

## 1. 背景と目的

`docs/developer/roadmap.md` §6 で指摘されていた以下 2 点のメモリ見積り過剰を解消し、R9700 単体（TP=1）および TP=2 / PP で OOM を招くことなく KV auto-fit 容量と `MEMORY_PLAN` の精度を改善する。

1. **DFlash2 drafter footprint（`dflash2_footprint.cpp`）**
   - `dflash2_draft_scratch_bytes` が drafter 本体の量子化有無に関わらず INT8 activation linear workspace（`linear_workspace.codes` / `scales` / `accum`）を加算していたため、`create_dflash2_executor` が INT8 workspace を確保しない BF16 drafter でも過大計上（27B 構成で約 187.56 MiB）していた。
   - `footprint.spec_batch` が `dflash2_spec_batch_context_bytes` と独立に `step_buffers` 全量を加算し、`step_buffers` 相当分（TP1 で約 41.5 MiB、TP2 で約 20.7 MiB）を重複計上していた。
   - `dflash2_spec_batch_context_bytes` が `{dper, kper, aper}` を単一アラインで合算し、`replay_rows` / `replay_positions` を含めていなかったため、バッチ側コンテキストの見積りが実際の確保単位と完全には一致していなかった。
2. **`create_model_executor` の plan / create 未分離（`executor_footprint.h` のヒューリスティック回避）**
   - 従来は KV pool 確保前に `program.workspace.total_bytes` を取得できないため、`executor_footprint.h` の経験式（`values_per_row × Npad × hidden × 2` ＋ TP/PP での固定 slack 64〜256 MiB）を reserve として使っていた。
   - 単一 GPU 経路（`ComputeSession::initialize`）でも最初にダミーの 1 ページ KV pool（`create_kv_pool(1u)`）を割ってから executor を生成していたため 1 KV ページがロスし、かつ `MEMORY_PLAN` の `working set reserve` にはヒューリスティック値が残って `required > available` の見かけ超過や事前チェックの誤拒否要因となっていた。

---

## 2. 実装した変更

### 2.1 DFlash2 drafter footprint の精密化

- `include/shelf/runtime/dflash2/dflash2_footprint.h` / `src/shelf/runtime/dflash2/dflash2_footprint.cpp`
  - `dflash2_draft_scratch_bytes` と `dflash2_footprint` に `bool quantized_linear = true` を追加し、`!quantized_linear`（BF16 drafter）のときは `linear_workspace` 分を加算しないよう修正。
  - `dflash2_spec_batch_context_bytes` で `dper`・`kper`・`aper` を個別に 256 B アラインし、`replay_rows` と `replay_positions` を加算。
  - `footprint.spec_batch` を `rec_snapshot_bytes + max(batch_ctx_bytes, step_only_bytes)` に改め、`step_buffers` の重複計上を解消。
- `src/shelf/engine/compute_session.hip`
  - `ComputeSession` の drafter footprint 算出で `shelf::weights::is_quantized_model_dir(dflash2_model_dir)` の結果を `quantized_linear` として渡すよう変更。

### 2.2 `plan_executor` / `create_executor_from_plan` の 2 段階分離

- `include/shelf/runtime/executor.h` / `src/shelf/runtime/executor.hip`
  - host 上の graph lowering・`build_program_set`・`build_tp_execution_schedule` のみを実行し、全 tensor / state pool / scratch / partials / program workspace の 256 B アライン上限和 `arena_bytes` を算出する `ExecutorPlan` と `plan_executor(...)` を新設。
  - `ExecutorPlan` と確定後の `PagedKVPool` を受けて実際の GPU メモリ確保のみを行う `create_executor_from_plan(...)` を新設し、`create_executor(...)` は両者のラッパーとして維持。
- 各モデル / パイプライン層への横展開
  - `include/shelf/models/qwen35/runtime/executor.h`, `src/shelf/models/qwen35/runtime/executor_model.cpp` (`plan_model_executor`)
  - `include/shelf/models/qwen35qsa/model/qwen35qsa_model.h`, `src/shelf/models/qwen35qsa/model/qwen35qsa_model.cpp` (`plan_qwen35qsa_model_executor`)
  - `include/shelf/models/tp_rank_model.h`, `src/shelf/models/tp_rank_model.cpp`, `src/shelf/models/qwen35/runtime/tp_rank_model_dense.cpp` (`TpRankModel::plan_executor` および 4 サブクラス / `plan_qwen4exp_model_executor` / `plan_moe_model_executor`)
  - `include/shelf/models/pipeline_stage_model.h`, `src/shelf/models/pipeline_stage_model.cpp`, `src/shelf/models/qwen35/runtime/pipeline_stage_model_dense.cpp` (`PipelineStageModel::plan_executor` および 4 サブクラス)
  - `include/shelf/models/loaded_model.h`, `src/shelf/models/loaded_model.cpp` (`LoadedModel::plan_executor`, `LoadedModel::create_executor_from_plan`)
- 呼び出し側の統合
  - `src/shelf/engine/compute_session.hip` (`ComputeSession::initialize`): KV pool 確保前に `plan_executor` を実行し、`working_set_reserve_bytes = exec_plan.arena_bytes` を直接採用。ダミー `create_kv_pool(1u)` と `apply_auto_working_set_reserve` を削除。
  - `src/shelf/runtime/tp/tensor_parallel.cpp` (`TpRankRuntime::initialize`): `plan_executor` により実 `arena_bytes` を使用し、auto 時の `executor_reserve_bytes` 経験式＋固定 64 MiB slack を撤廃。
  - `src/shelf/runtime/tp/pipeline_parallel.cpp` (`PipelineStageRuntime::initialize`): `plan_executor` により実 `arena_bytes` を使用し、auto 時の `executor_reserve_bytes` 経験式＋固定 64〜256 MiB slack を撤廃。

### 2.3 追加した単体テストと契約ドキュメント更新

- `tests/unit/test_dflash2_footprint.cpp`: `quantized_linear=false` での約 187.56 MiB 削減、`spec_batch` 非重複、BF16 drafter 全体での削減量を検証。
- `tests/unit/test_dflash2_executor_alloc.hip`: `plan_executor` の `plan.arena_bytes` に対して実 arena 消費量 `used_after - used_before <= plan.arena_bytes` かつ無駄な過剰余裕がないことを検証。
- `tests/unit/test_qwen35moe_executor.hip`: MoE + GDN 構成で `plan_executor` / `create_executor_from_plan` の `plan.arena_bytes >= actual_bytes` と通常経路との token 一致を検証。
- `docs/developer/runtime.md`, `docs/developer/dflash2.md`, `docs/developer/qwen35.md`: 現行仕様・契約記述を更新。

---

## 3. 検証結果

### 3.1 Class 0（Release ビルド・CPU CTest・kernel spill チェック）

- 環境: ROCm 10.2 (`/opt/rocm/core-10.2`), `CMAKE_HIP_ARCHITECTURES=gfx1201`, `shelf-lab submit --class cpu` (`job-20261130T083320Z-4a682867`)
- Release ビルド: `ninja -C build` 成功（0 error）
- CPU 必須テスト: `ctest --test-dir build --output-on-failure -L "cpu" -L "required"` → **158/158 PASS（0 fail, 0 skip）**
  - `test_arena_budget`, `test_dflash2_footprint`, `test_executor_footprint`, `test_cli_docs_sync`（ドキュメント更新後も再実行 `job-20261130T083830Z-b636814a` で PASS）含む。
- kernel spill 検証: `python3 tools/check_kernel_spills.py --build-dir build` → **OK（0 spill）**

### 3.2 Class 1（R9700 GPU 単体テスト・required acceptance）

- 環境: `shelf-lab submit --class shared --vram-gb 4` (`job-20261130T083448Z-a938b505`)
- 結果: `ctest --test-dir build --output-on-failure -L "gpu1" -L "required"` → **95/97 PASS（0 skip）**
  - `test_dflash2_executor_alloc`, `test_executor_state_reserve`, `test_qwen35moe_executor`, `test_dflash2_bf16_geometry` 含む 95 件がすべて PASS。
  - 不合格 2 件（`test_moe_layer_e2e`, `test_qwen35_gdn_gate_reference`）はいずれも `tests/fixtures/` 配下の `.safetensors` ファイルを開こうとして `SafetensorError / invalid header length` となったもの。本ホストに `git-lfs` が未導入でリポジトリ内の該当ファイルが `version https://git-lfs.github.com/spec/v1` の 131 B ポインタのままになっている環境起因（`main` でも同一）であり、変更対象の機能退行ではない。

### 3.3 Class 2（R9700 実機での実モデル Before vs After 比較）

- Before: `main` (`b5e873ed`)、After: `exp/issue5-footprint-tightening`
- GPU: AMD Radeon AI PRO R9700 (`gfx1201`, `available 30.99 GiB`), `--arena-gib auto --working-set-reserve-gib 0`
- 使用モデル:
  - Target (EXL3): `/home/homelab1/datapool/ai_models/safetensors/Qwen3.8-27B-EXL3-INT8-3.05bpw-issue52`
  - Drafter (BF16 DFlash2): `/home/homelab1/datapool/ai_models/safetensors/Qwen3.8-27B-DFlash2`
  - Target (FP8): `/home/homelab1/datapool/ai_models/safetensors/Qwen3.8-27B-FP8`

#### A. `--serve-stdio`（実運用バッチバケット 2048 / 4096・実推論 4/2 並列リクエスト）

| 条件 | 指標 | Before (`main`) | After | 差分 |
|---|---|---:|---:|---:|
| EXL3 27B + DFlash2<br>8 slots, batch 4096, FP8 KV<br>(`job-20261130T084504Z-acaf075f`) | working set reserve | 2.66 GiB (実消費 1.47 GiB) | **1.47 GiB** (実消費 1.47 GiB) | **-1.19 GiB** (誤差 0.00 GiB) |
| | drafter runtime | 1.63 GiB | **1.41 GiB** | **-0.22 GiB** |
| | `required` / `available` | 31.03 / 30.99 GiB (超過表記) | **29.84 / 30.99 GiB** | **-1.19 GiB** |
| | KV pool 確保ページ / token | 25,047 pages (400,752 tok) | **25,492 pages (407,872 tok)** | **+445 pages (+7,120 tok)** |
| | 左記 4 req 並列推論 (max_new=32) | 4/4 done, 88.0 tok/s | 4/4 done, **88.1 tok/s** | generated_ids **全一致**, OOM なし |
| EXL3 27B + DFlash2<br>4 slots, batch 2048, FP8 KV<br>(`job-20261130T083718Z-c6353763`) | working set reserve | 1.43 GiB (実消費 0.84 GiB) | **0.84 GiB** (実消費 0.84 GiB) | **-0.59 GiB** (誤差 0.00 GiB) |
| | drafter runtime | 1.23 GiB | **1.01 GiB** | **-0.22 GiB** |
| | `required` / `available` | 31.01 / 30.99 GiB (超過表記) | **30.41 / 30.99 GiB** | **-0.60 GiB** |
| | KV budget (tokens) | 14.60 GiB (470,880 tok) | **14.82 GiB (477,984 tok)** | **+0.22 GiB (+7,104 tok)** |
| FP8 27B (drafter 無し)<br>4 slots, batch 4096, FP8 KV<br>(`job-20261130T084504Z-acaf075f`) | working set reserve | 1.81 GiB (実消費 0.68 GiB) | **0.68 GiB** (実消費 0.68 GiB) | **-1.13 GiB** (誤差 0.00 GiB) |
| | `required` / `available` | 31.54 / 30.99 GiB (超過表記) | **30.41 / 30.99 GiB** | **-1.13 GiB** |
| | KV pool 確保ページ / token | 10,476 pages (167,616 tok) | **10,477 pages (167,632 tok)** | **+1 page (+16 tok)** (dummy page 解消) |
| | 2 req 並列推論 (max_new=32) | 2/2 done, 19.2 tok/s | 2/2 done, **19.2 tok/s** | generated_ids **全一致**, OOM なし |

#### B. 単発推論（`--input-ids-file`, `job-20261130T083718Z-c6353763`）

| 条件 | working set reserve | drafter runtime | KV budget (Before → After) | tok/s (Before → After) | greedy token 一致 |
|---|---|---|---|---|---|
| EXL3 + DFlash2, 8 slots, FP8 KV (64 tok) | 0.31 → **0.30 GiB** | 1.63 → **1.41 GiB** | 13.60 GiB (438,656 tok) → **13.82 GiB (445,776 tok)** (+7,120 tok) | 95.42 → 94.90 | 64/64 一致 |
| EXL3 + DFlash2, 4 slots, BF16 KV (64 tok) | 0.31 → **0.30 GiB** | 1.23 → **1.01 GiB** | 15.14 GiB (248,000 tok) → **15.36 GiB (251,616 tok)** (+3,616 tok) | 96.33 → 95.30 | 64/64 一致 |
| FP8 27B (drafter 無し), FP8 KV (32 tok) | 0.06 → **0.05 GiB** | 0.00 GiB | 5.82 GiB (187,760 tok) → **5.82 GiB (187,776 tok)** (+16 tok) | 19.67 → 19.67 | 32/32 一致 |

注: 単一 GPU（`ComputeSession::initialize`）の `baseline` でも executor は KV 確保前に一時配置されていたため、単一 GPU での KV 増加は主に DFlash2 drafter 精密化分（+226 MiB ≈ +445 FP8 KV pages / +226 BF16 KV pages）＋ダミー KV 1 ページ解消として現れ、`working set reserve` 過大見積り解消（-0.59〜-1.19 GiB）は `MEMORY_PLAN` の高精度化および事前空き容量チェックの誤拒否解消として現れる。一方、`TpRankRuntime::initialize` / `PipelineStageRuntime::initialize`（TP / PP）では KV pool を executor より先に確保するため、本変更による `working set reserve` 実測化と固定 slack 撤廃がそのまま KV auto-fit 容量増加へ直結する（`plan_executor` 契約を全 model 経路で検証・配線済み）。

---

## 4. 判定

- Class 0（ビルド・CPU required 158/158・spill 0）PASS
- Class 1（GPU `gpu1;required` 95/97 PASS、2 件は環境未導入 `git-lfs` ポインタ起因で本変更とは無関係）PASS
- Class 2（R9700 実機で KV 容量拡大・working set reserve 誤差 0.00 GiB・OOM なし・greedy 完全一致・非退行）PASS

以上より、Issue #5 の検証基準を満たしたため `state:heavy-queue` への昇格妥当と判定する。
