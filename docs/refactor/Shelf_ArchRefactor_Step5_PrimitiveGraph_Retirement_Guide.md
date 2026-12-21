# Shelf ArchRefactor Step 5 — 38 命令 `PrimitiveGraph` 層の退役と明示的 C++ 実行器への統一（設計書兼手順書）

- 上位方針: [Shelf_Directory_Architecture_Guide.md](Shelf_Directory_Architecture_Guide.md) / [shelf.html](shelf.html)
- 前提: **Step 4（単一 `IModelRunner` 確立と 4 系統サーブ統合）完了済み**であること
- 対象ブランチ / 作業形態: Step 4 マージ後の `refactor_engine` から `<repo>/.worktrees/arch-step5` を作成して作業する

---

## 0. 目的・スコープ・非目標

### 目的
現状の `shelf` では、**「汎用グラフ IR（`PrimitiveGraph` / `Program` / `ProgramExecutor`）で全モデルを実行する」という旧設計**と、**「各モデルが RDNA4 最適化された直接 C++ レイヤーループ＋Megakernel を叩く」という実態**が二重に併存している。

その結果、以下の肥大と複雑化が生じている:
- **`PrimitiveKind` 38 命令のうち約半数が特定モデル専用**（`STATEFUL_CAUSAL_CONV1D`, `GDN_RECURRENCE`, `HYPER_MIX`, `HYPER_APPLY`, `HYPER_INJECT`, `PLE_GATE`, `PLE_BROADCAST_MUL`, `PLE_CONV`, `PLE_STREAM_DOT`, `QSA_KEY_CACHE`, `QSA_SELECT`, `QSA_ROPE`, `REPEAT_STREAMS`, `MEAN_STREAMS`, `LOOPED_*` 等）であり、新モデル固有機能を追加するたびに IR enum・ビルダー・検証器・スケジューラ・ディスパッチャを貫通修正する構造になっている。
- `src/shelf/inference/execution/`（約 21,750 行、Step 1 後）と `src/shelf/runtime/mtp/mtp_drafter.cpp`（7,569 行）が、モデル固有の実行分岐を巨大な `switch (node.kind)` として抱え込んでいる。
- 高速な Decode / Verify パスは既に各モデル直下の Megakernel へ移行しており、`PrimitiveGraph` は主に **Prefill と一部フォールバック経路のみ** のために数万行のインフラを維持している。

Step 5 では以下 4 点を達成し、**「モデル構造そのものは各 `models/<family>/` 内の明示的 C++ レイヤーループ＋直接カーネル呼び出しで記述する」**最終アーキテクチャを完成させる。

1. **Step 4 で `LegacyGraphModelRunner` 配下に残した 5 ファミリー（`hunyuan_dense`, `plamo3`, `muse_glimmer`, `qwen35`, `qwen4`）を、明示的 C++ `IModelRunner` へ段階移行する**（規模が大きい `qwen4` は 3 サブマイルストーンへ分割）
2. **汎用グラフ IR・実行器群（`runtime/graph/`, `runtime/program/`, `inference/execution/`, `mtp_drafter.cpp`）と、Step 3 で温存していた旧具体状態プール 3 種（`GdnStatePool`, `QsaStatePool`, `PleConvStatePool`, `gdn_spec_history`）を一括退役・削除する**（二重手間ゼロでの最終クリーンアップ）
3. **`kernels/arch/{ple,hyper_connection,qsa,looped_qwen,mtp}` のうち単一ファミリー専用カーネルを所有モデル（`models/qwen4/kernels/` 等）へ完全帰属させ、`kernels/` を汎用プリミティブ層へ純化する**
4. **`apps/bench/`（`executor_build.h`, `tg.hip`, `pp.hip`, `batch.hip`, `quality.hip`）から旧 `Executor` / `LoadedModel` 依存を完全撤去し、`IModelRunner` ベースへ統一する**

### 非目標（Step 5 でやらないこと）
- 新規の汎用グラフ IR や計算グラフコンパイラを作り直すこと
- すでに明示的 C++ 実行器を持つ `mistral5`・`hy4_flash`・`inkling2` の再設計

---

## 1. 現状の正確な実態（Step 4 完了後の想定・`e90f9ccf` 起点）

### 1-1. `PrimitiveKind` 38 命令の内訳（`include/shelf/runtime/graph/primitive_node.h`）

| 区分 | 命令数 | 列挙値 | 移行先 |
| --- | --- | --- | --- |
| 汎用演算（モデル非依存） | 18〜20 命令 | `EMBEDDING_LOOKUP`, `LINEAR`, `RMS_NORM`, `RESIDUAL_ADD`, `SPLIT`, `SILU`, `SIGMOID`, `MUL`, `SWIGLU`, `ROPE`, `L2_NORMALIZE`, `SCALE`, `KV_APPEND`, `PAGED_ATTENTION`, `OUTPUT_GATHER`, `SAMPLING`, `CONCAT`, `MOE_ROUTER`, `MOE_GROUPED_LINEAR`, `MOE_COMBINE` | `shelf::kernel::*` の直接 C++ 関数呼び出し（グラフノード仲介を廃止） |
| モデル固有演算 | 18〜20 命令 | `STATEFUL_CAUSAL_CONV1D`, `GDN_RECURRENCE`, `HYPER_MIX`, `HYPER_APPLY`, `HYPER_INJECT`, `REPEAT_STREAMS`, `MEAN_STREAMS`, `PLE_GATE`, `PLE_BROADCAST_MUL`, `PLE_CONV`, `PLE_STREAM_DOT`, `QSA_KEY_CACHE`, `QSA_SELECT`, `QSA_ROPE`, `LOOPED_WORKSPACE_ENTRY`, `LOOPED_CROSS_PASS_MIXER`, `LOOPED_LORA_ADD`, `LOOPED_CD_HIDDEN` | 各モデル（`qwen35`, `qwen4`）の `runner.hip` から直接モデル固有カーネル関数を呼び出し、IR enum を全廃止 |

### 1-2. 退役対象となる肥大ファイル群

| レイヤ | 主なファイル | 規模 | 退役の根拠 |
| --- | --- | --- | --- |
| グラフ IR・プログラムコンパイラ | `include/shelf/runtime/graph/*`, `src/shelf/runtime/graph/*`<br>`include/shelf/runtime/program/*`, `src/shelf/runtime/program/*` | 約 8,000 行 | 全モデルが明示的 C++ レイヤーループへ移行すれば参照ゼロ |
| 汎用グラフ実行・ディスパッチ層 | `src/shelf/inference/execution/*`（`optimized_dispatch.hip`, `moe_dispatch.hip`, `program_executor.hip`, `paged_attention_dispatch.hip`, `hyper_connection_dispatch.hip`, `qsa_dispatch.hip`, `gdn_*_dispatch.hip`, `looped_qwen_dispatch.hip` 等） | 約 21,750 行（Step 1 後） | 汎用カーネル発射ヘルパーと `cpu_moe.cpp` のみ下位へ救出し、本体を削除 |
| MTP 重複実行器 | `src/shelf/runtime/mtp/mtp_drafter.cpp` (7,569 行) | 7,569 行 | 各モデルの `IModelRunner::draft_propose()` 実装へ吸収 |
| 旧具体状態プール（Step 3 からの保留回収） | `inference/state/{gdn,qsa,ple_conv}_state_pool.{h,cpp}`・`runtime/spec/gdn_spec_history.{h,hip}` | 約 1,800 行 | 全ランナーが `OpaqueStatePool` + モデル固有 `*_slot_view.h` へ移行完了するため一括削除 |
| `kernels/arch/` の単一モデル専用部 | `kernels/arch/{ple,hyper_connection,qsa,mtp}` | 約 3,500 行 | `models/qwen4/kernels/` へ完全帰属（`gdn`・`looped_qwen` のみ `qwen35`/`qwen4` 双方で利用する間は `kernels/arch/` に最小残置） |

---

## 2. 設計仕様

### 2-1. 明示的 C++ `IModelRunner` の標準パターン

各モデルの `runner.hip` は、明示的 C++ レイヤーループと既存 Megakernel の直接呼び出しで記述する。

```cpp
Status HunyuanDenseRunner::forward_step(
    const engine::StepBatch& batch,
    engine::StepOutput& output) {
    if (batch.is_decode_only && batch.total_tokens <= max_megakernel_batch_) {
        return launch_hunyuan_dense_decode_megakernel(weights_, state_, batch, output, stream_);
    }
    kernel::embedding_lookup(weights_.embed, batch.token_ids, ws_.hidden, batch.total_tokens, stream_);
    for (uint32_t l = 0; l < cfg_.num_layers; ++l) {
        const auto& lw = weights_.layers[l];
        kernel::rmsnorm(ws_.hidden, lw.input_norm, ws_.normed, cfg_.rms_eps, stream_);
        kernel::linear_qkv(ws_.normed, lw.qkv_proj, ws_.qkv, stream_);
        kernel::apply_rope_and_kv_append(ws_.qkv, state_.kv_layer(l), batch, stream_);
        kernel::paged_attention(ws_.qkv, state_.kv_layer(l), ws_.attn_out, batch, stream_);
        kernel::linear_add_residual(ws_.attn_out, lw.o_proj, ws_.hidden, stream_);
        kernel::rmsnorm(ws_.hidden, lw.post_norm, ws_.normed, cfg_.rms_eps, stream_);
        kernel::swiglu_mlp_add_residual(ws_.normed, lw.gate_up, lw.down, ws_.hidden, stream_);
    }
    kernel::rmsnorm_gather_lm_head(ws_.hidden, weights_.final_norm, weights_.lm_head, output.logits_device, batch, stream_);
    return Status::make_ok();
}
```

### 2-2. 旧 `ProgramPass` / `Executor` 機能の無劣化再現チェックリスト（移行必須条件）

グラフコンパイラを廃止しても、既存の本番最適化・機能を 1 つも落としてはならない。各モデルの `runner.hip` は該当する以下 5 項目を明示的コードとして確実に再現する:

1. **プロデューサ量子化フュージョン（旧 `GenericFusionPass` 相当）**: FP8 / MXFP4 の SwiGLU・RMSNorm・ResidualNorm 出力と次段 GEMM 入力量子化の融合カーネル呼び出しを、量子化形式（`WeightFormat`）に応じて `runner.hip` 内で直接選択する。
2. **固定アドレス・ワークスペース決定性（旧 `WorkspacePlanningPass` 相当）**: 各モデルが最大バッチサイズに応じた固定レイアウト `WorkspaceBuffer` を `gpu::GpuArena` から起動時に 1 回確保し、HIP Graph キャプチャ用の不変デバイスアドレスを保証する。
3. **DFlash2 向け複数層隠れ状態タップ（`target_hidden_taps`）**: `Qwen35Runner`・`Qwen4Runner` のレイヤーループ内で、指定層インデックスの隠れ状態を DFlash2 コンテキストバッファへ直接コピーする。
4. **`alesha_v3` Looped adapter（中間層ループ・CD hidden）**: `Qwen35Runner`・`Qwen4Runner` のレイヤーループ内で中間層反復と LoRA/CD hidden ミキシングを直接記述する。
5. **CPU MoE ハイブリッド配置（`--moe-cpu`）**: `Qwen4Runner`（`qwen4_exp`）で `shelf_cpu_moe` + `cpu_doorbell` 併用経路を維持する。

### 2-3. 段階移行順序（低リスクから高複雑度へ、`qwen4` は 3 サブ分割）

1. **S5-1**: `hunyuan_dense` → `plamo3` → `muse_glimmer`（小規模 Dense 3 ファミリー）
2. **S5-2**: `qwen35`（GDN + GatedAttention + LoopedAdapter + DFlash2/MTP + TP）
3. **S5-3a**: `qwen4_moe`（Qwen4-35B-A3B Block FP8 routed experts + GDN + QSA + PLE + HyperConnection）
4. **S5-3b**: `qwen4_exp`（Qwen3.8-Flash-Next EXL3/MXFP4 + `alesha_v3` Looped + `--moe-cpu`）
5. **S5-3c**: `qwen4_35b` 協調 Megakernel / GPU-MCU MTP / Tree M13 / Vision / CLEF 統合
6. **S5-4**: グラフ IR・`inference/execution/`・`mtp_drafter.cpp`・旧具体状態プール 3 種・`model_descriptor` / `loaded_model`・`LegacyGraphModelRunner` を一括削除＋`apps/bench/` の完全移行

各マイルストーン直後に、**旧 `LegacyGraphModelRunner` 出力と新 `IModelRunner` 出力の logits 差分（`max_abs_diff < 1e-4` / greedy token 100% 一致）と Prefill / Decode / Verify スループットを実測比較**してから次へ進む。

### 2-4. 最終ディレクトリ構成（Step 5 完了時点）

```text
include/shelf/ & src/shelf/
├── core/          # Status, GPU 基盤, Arena, Stream, hip_graph_cache
├── io/            # Safetensors / ファイル I/O
├── quantization/  # EXL3 / FP8 / MXFP4 / RotG4 フォーマット契約
├── weights/       # 汎用テンソルローダ・quant_tensor_io・シャード読み込み
├── kernels/
│   ├── types/     # 純粋 POD・ABI（上位依存 0）
│   ├── device/    # RDNA4 Wave32 __device__ ヘッダ群
│   ├── optimized/ # 汎用基本カーネル（Linear, RMSNorm, RoPE, PagedAttn, Sampling 等）
│   ├── fused/     # 汎用融合カーネル（EXL3, MoE, RotG4 等）
│   ├── arch/      # 複数ファミリー共有の特殊演算のみ（gdn, looped_qwen）
│   └── cpu/       # CPU 補助カーネル（AVX2 MoE）
├── components/    # 薄い共通部品（sampling, prefix, tp, spec, gpu_mcu）
├── inference/
│   └── state/     # PagedKVPool + OpaqueStatePool（モデル固有プール 0）
├── engine/        # shelf_engine_core (IModelRunner, ModelRegistry, scheduler/, tp/, ServeController)
└── models/
    ├── common/    # model_identity, rope_profile, weight_slot, looped_adapter_io, tensor_partition, moe/
    ├── qwen4/     # config, weights, kernels, ple, qsa, hyper_connection, clef, vision, state, runner
    ├── qwen35/    # config, weights, kernels, state, runner
    ├── mistral5/  # config, state, kernels (p2p_fused 含む), runner
    ├── hy4_flash/ # state, kernels, exec, runner
    ├── plamo3/    # model, weights, kernels, runner
    ├── hunyuan_dense/
    ├── muse_glimmer/
    └── inkling2/
```

---

## 3. ファイル単位の移管・変更・削除マッピング表

| 対象 | 処置 | 備考 |
| --- | --- | --- |
| `models/{hunyuan_dense,plamo3,muse_glimmer}/model/{executor_definition,lower_to_primitives}.*` | 削除し各 `runner.{h,hip}` へ置換 | 既存の `kernels/{decode,megakernel}.hip` を直接呼び出し |
| `models/qwen35/model/{executor_definition,lower_to_primitives,block_lowering,gdn_lowering,gated_attention_lowering}.*` | 削除し `models/qwen35/runner.{h,hip}` へ置換 | DFlash2 `target_hidden_taps` と `alesha_v3` ループを直接記述 |
| `models/qwen4/{model,moe,exp}/{executor_definition,lower_to_primitives,layer_lowering,moe_lowering,qsa_lowering}.*`・`ple/lowering.*`・`hyper_connection/lowering.*` | 削除し `models/qwen4/runner.{h,hip}` へ置換 | 3 サブマイルストーン（`qwen4_moe` → `qwen4_exp` → `qwen4_35b` MCU/Vision/CLEF）で段階切替 |
| `include/shelf/runtime/{graph,program}/*`<br>`src/shelf/runtime/{graph,program}/*` | **全削除** | 全 5 ファミリー移行完了後に一括撤去 |
| `include/shelf/inference/execution/*`<br>`src/shelf/inference/execution/*` | **全削除**（`cpu_moe.{h,cpp}` と汎用 `gemm_lt` / `hipblaslt_abi` / `selectors` 等の再利用部品のみ `kernels/` 側へ救出） | 約 21,750 行の `switch (PrimitiveKind)` 群を撤去 |
| `include/shelf/runtime/mtp/mtp_drafter.h`<br>`src/shelf/runtime/mtp/mtp_drafter.cpp` (7,569 行) | **全削除** | モデル固有 MTP ドラフト実行は各 `*Runner::draft_propose()` へ帰属 |
| `include/shelf/inference/state/{gdn,qsa,ple_conv}_state_pool.h`<br>`src/shelf/inference/state/{gdn,qsa,ple_conv}_state_pool.cpp`<br>`include/shelf/runtime/spec/gdn_spec_history.h`<br>`src/shelf/runtime/spec/gdn_spec_history.hip` | **全削除** | Step 3 で準備した `OpaqueStatePool` + モデル固有 `*_slot_view.h` へ完全切替完了 |
| `include/shelf/models/model_descriptor.{h,cpp}`<br>`include/shelf/models/loaded_model.{h,cpp}` | **削除**（`IModelRunner` + `ModelRegistry` + `ModelRuntimeInfo` へ完全移行） | 1 箇所に全ファミリーを集約する巨大ファイルを解消 |
| `{include,src}/shelf/kernels/arch/{ple,hyper_connection,qsa,mtp}/*` | `models/qwen4/kernels/` 配下へ移管 | 単一ファミリー専用カーネルの最終回収（`gdn`, `looped_qwen` は複数ファミリー共有のため `kernels/arch/` に残置） |
| `src/apps/bench/{executor_build.h,tg.hip,pp.hip,batch.hip,quality.hip}` | 旧 `Executor` / `LoadedModel` 呼び出しを `IModelRunner` へ移行 | `shelf-bench` 全サブコマンド互換維持 |

---

## 4. 同時更新が必須のツール・境界テスト・文書一覧

| ファイル | 更新内容 |
| --- | --- |
| `cmake/targets.cmake` | 1. `shelf_inference_execution`, `shelf_mtp`, グラフ IR・旧具体状態プール 3 種のソース群を削除<br>2. `shelf_kernels_arch` を `gdn`・`looped_qwen` のみに縮小<br>3. `shelf_kernels_correctness` からグラフ実行器依存テストを除去し、単体カーネル検証のみ残す |
| `cmake/tests.cmake` | `PrimitiveGraph` / `ProgramExecutor` / `mtp_drafter` 専用テストを削除し、各 `*Runner` の数値一致・回帰テストへ置換 |
| `tools/check_kernel_spills.py`<br>`scripts/check_mcu_hsaco_static_safety.py` | `kernels/arch/{ple,hyper_connection,qsa,mtp}` から `models/qwen4/kernels/` へ移管した `.hip` のパスキーを更新。増分ビルド時は旧 `.hip.o` を削除 |
| `tests/unit/test_architecture_boundaries.cpp`<br>`tests/unit/architecture/target_graph.cpp` | 以下の最終アーキテクチャ不変条件を追加:<br>1. `include/shelf/runtime/graph`, `include/shelf/runtime/program`, `src/shelf/inference/execution`, `include/shelf/inference/state/{gdn,qsa,ple_conv}_state_pool.h` が **存在しないこと**<br>2. `include/shelf/kernels/` 配下に `ple`, `qsa`, `hyper_connection` が存在しないこと<br>3. 全 `models/<family>/` が相互にリンクしない完全並列 DAG であること |
| `docs/developer/*.md`<br>`docs/mcu/architecture.md`<br>`AGENTS.md` | 最終アーキテクチャ（`IModelRunner` + `OpaqueStatePool` + 明示的 C++ レイヤーループ）と「新規モデル追加チェックリスト」を反映 |

---

## 5. 実装小工程と検証手順

| 小工程 | 作業内容 | 完了状態（Gate） |
| --- | --- | --- |
| **S5-1** | `HunyuanDenseRunner` + `Plamo3Runner` + `MuseGlimmerRunner` を明示的 C++ レイヤーループへ移行し、旧グラフ出力と logits / greedy 完全一致を検証 | 3 モデルで `LegacyGraphModelRunner` 依存ゼロ、全テスト・性能 PASS |
| **S5-2** | `Qwen35Runner`（GDN + GatedAttention + LoopedAdapter + DFlash2 `target_hidden_taps` + MTP `draft_propose`）を明示的 C++ レイヤーループへ移行 | Qwen3.5 の Prefill / Decode / Speculative Decode 数値一致・性能維持 |
| **S5-3a** | `Qwen4Runner`（`qwen4_moe` Block FP8 + GDN + QSA + PLE + HyperConnection）を明示的 C++ レイヤーループへ移行 | Qwen4-35B-A3B FP8 の数値一致・性能維持 |
| **S5-3b** | `Qwen4Runner`（`qwen4_exp` EXL3/MXFP4 + `alesha_v3` Looped + `--moe-cpu` + FlashNext）を明示的 C++ レイヤーループへ移行 | Qwen3.8-Flash-Next の数値一致・性能維持 |
| **S5-3c** | `Qwen4Runner` へ `qwen4_35b` 協調 Megakernel / GPU-MCU MTP / Tree M13 / Vision / CLEF を統合＋`kernels/arch/{ple,hyper_connection,qsa,mtp}` を `models/qwen4/kernels/` へ移管 | Qwen4 全経路テスト・HSACO 静的検査・スピル 0 維持 |
| **S5-4** | `runtime/graph/`, `runtime/program/`, `inference/execution/`, `mtp_drafter.cpp`, 旧具体状態プール 3 種 + `gdn_spec_history`, `model_descriptor.{h,cpp}`, `loaded_model.{h,cpp}`, `LegacyGraphModelRunner` を一括削除＋`apps/bench/` 移行 | 全ビルド・`SHELF_HY4_ONLY=ON`・CPU 必須テスト・Python テスト PASS |
| **S5-5** | 最終境界テスト固定＋`docs/developer/`・`AGENTS.md` 同期＋全受入テスト完走 | 全自動テスト・スピル検査・ISA Waterfall 検査・HSACO 静的検査・サーバー回帰テストが全件 PASS |

### 検証コマンド
```bash
export PATH="/home/zen/.venv/lib/python3.12/site-packages/_rocm_sdk_devel/lib/llvm/bin:$PATH"
cmake --build build --parallel
cmake -S . -B build-hy4 -G Ninja -DSHELF_HY4_ONLY=ON \
  -DCMAKE_CXX_COMPILER=/home/zen/.venv/lib/python3.12/site-packages/_rocm_sdk_devel/lib/llvm/bin/clang++ \
  -DCMAKE_HIP_COMPILER=/home/zen/.venv/lib/python3.12/site-packages/_rocm_sdk_devel/lib/llvm/bin/clang++ \
  && cmake --build build-hy4 --parallel
python3 tools/check_kernel_spills.py --build-dir build
python3 tools/analyze_kernel_isa.py resources --build-dir build --sort waterfall --fail-on-waterfall
python3 scripts/check_mcu_hsaco_static_safety.py --build-dir build
python3 scripts/check_mcu_hsaco_static_safety.py --binary build/shelf-bench
pytest -v tests/python/test_check_mcu_hsaco_static_safety.py
ctest --test-dir build -L '^cpu$' -L '^required$' --output-on-failure
pytest tests/python
git diff --check
```

GPU 環境がある場合は以下を実行し、全 8 モデルファミリーの最終受入検証を完了する:
```bash
CTEST_PARALLEL_LEVEL=1 python3 tests/run_required_acceptance.py --build-dir build
python3 tests/server/run_server_regression.py --build-dir build
```
