# Shelf — ディレクトリ構造・ヘッダ配置リファクタリング方針（確定版）

上位・関連方針: [Shelf_ThinLibrary_Architecture_Principles.md](Shelf_ThinLibrary_Architecture_Principles.md)

## 0. 本文書の位置付けと前提

本書は、ThinLib リファクタリング（Gate 1〜8、完了済み）で切り離された CMake ターゲット・依存関係に合わせて、**リポジトリ全体のディレクトリ構造（`include/shelf/`・`src/shelf/`）とヘッダ配置の境界を正規化するための確定方針**である。

- 実装は Phase A〜D の 4 段階に分けて実施する。各 Phase は個別の手順書を持ち、独立した worktree（`<repo>/.worktrees/`）で単体ビルド・検証・コミットまで完結させる。
- 実装着手前に、[AGENTS.md](../../AGENTS.md)、[docs/developer/architecture.md](../developer/architecture.md)、[docs/developer/workflow.md](../developer/workflow.md)、[tests/unit/test_architecture_boundaries.cpp](../../tests/unit/test_architecture_boundaries.cpp) と実コードの整合を確認する。
- コード内にコメントを残さない。public ヘッダは必ず `<shelf/...>` プレフィックスで include する。
- 構造リファクタリングにアルゴリズム変更・既定値変更・性能退行（Launch 数増・VGPR スピル・Waterfall・ホットパスの動的確保や仮想ディスパッチ）を混在させない。
- 移行完了後、互換 alias や forwarding 専用ヘッダを恒久残存させない。

---

## 1. 確定した設計判断（全 Phase 共通）

曖昧さを残さず実装を一貫させるため、以下の 4 点を確定事項とする。

1. **第 3 層（薄い共通部品層）の名称と namespace 方針**
   - 正式ディレクトリ名は **`include/shelf/components/`** および **`src/shelf/components/`**（1:1 鏡像）とする。
   - 配下は `sampling/`, `prefix/`, `tp/`, `spec/`, `gpu_mcu/` の 5 サブディレクトリとする。
   - `hip_graph_cache.h`（`core/gpu/`）と `quant_tensor_io.h`（`weights/`）は既に自然な層に配置されているため移動しない。
   - **C++ namespace は既存のまま維持する**（`shelf::runtime` / `shelf::inference::prefix` / `shelf::gpu_mcu` 等）。今回のリファクタリングでは物理ディレクトリと include パス（`<shelf/components/...>`）および境界テストのみを正規化し、不要な namespace 一括書き換えによる差分肥大・リスクを避ける。
2. **`kernels/` の階層方針**
   - 既存の `optimized/`・`fused/`・`cpu/`・`correctness/`・`dflash2/` の構造は維持し、**特定アーキテクチャ固有ブロックだけを `kernels/arch/` へ抜き出す**（`primitives/{optimized,fused}` のような余計なネスト増加を避け、既存汎用プリミティブ約 70 本を動かさずに純粋化する）。
   - モデル固有 Megakernel（`qwen4_35b/`, `qwen4_flashnext/`, `plamo3/`, `hunyuan_dense/`）は各 `models/<family>/` へ戻す。
3. **`qwen4/vision/` と `qwen4/clef/` の配置統一**
   - **`include/shelf/models/qwen4/vision/` と `src/shelf/models/qwen4/vision/` の分離へ統一**し、`clef/` と同じ規約に揃える（`src/shelf/models/vision_encoder.cpp` が既に `<shelf/models/qwen4/vision/...>` で参照しているため、public ヘッダ規約とも一致する）。
4. **`inference/` 内のアーキテクチャ固有コードの扱い**
   - `inference/state/`（`gdn_state_pool`, `qsa_state_pool`, `ple_conv_state_pool`）および `inference/execution/`（`gdn_*`, `qsa_*`, `ple_*`, `hyper_connection_*`, `looped_qwen_*`）は共通 `Executor` 内部の実装であり縦切りモデルから参照されないため、**本シリーズのスコープ外**とする。

---

## 2. 現状の 5 つの歪みと目標の 5 層アーキテクチャ

### 2.1 解消する 5 つの歪み

1. **薄い独立ライブラリの配置分散**: Gate 1〜8 で抽出した `shelf_logit_processors`・`shelf_prefix_radix`・`shelf_tp_host`・`shelf_spec_budget`・`shelf_gpu_mcu` が `runtime/`・`inference/` に間借りしており、独立境界がディレクトリ構造から読めない。
2. **`runtime/`（122 ヘッダ）の肥大化・分裂・旧 alias**: ルート直下に 45 ヘッダが平置きされ、`dflash2/` vs `dflash2_*.h`、`spec/` vs `spec_*.h`、`tp/` vs `parallel/` が分裂。さらに同名の二重ファイル（`execution_types.h`）と旧 `using` 転送ヘッダ 4 本が残存している。
3. **`engine/` の重複とモデル名漏れ**: `engine/inference_backend.h` が `runtime/inference_backend.h` と同名重複かつ `models/backend_factory.h` の関数を再宣言しており、`engine/inkling2_generation.h` という具体モデル名ヘッダも残存している。
4. **`kernels/` と `models/` の二重基準**: 縦切りモデルの固有演算（GDP / DSA / MLA / Engram / DSpark）は `models/<family>/` にある一方、Qwen 系の GDN / QSA / PLE / HyperConnection / LoopedQwen やモデル固有 Megakernel が `kernels/` に混在している。
5. **`models/` 内の分割不統一**: `mistral5`（15 本）・`hy4_flash`（18 本）で外部公開入口と内部状態・カーネル群が 1 フォルダに平置きされている一方、`qwen4/vision/` が `src/` 側のみにヘッダを持つ。

### 2.2 目標の 5 層構成

```text
include/shelf/        # src/shelf/ も原則 1:1 鏡像
  # ── 第1層：土台（モデル・実行方式非依存）──
  core/               # Status, GPU 基盤, Arena/Memory, Tuning, hip_graph_cache
  io/                 # safetensors I/O, token_ids
  quantization/       # EXL3 / MXFP4 / FP8 フォーマット・codec
  weights/            # WeightStore, IQuantCodec, quant_tensor_io, TP partition

  # ── 第2層：カーネル層 ──
  kernels/
    optimized/        # 真の汎用プリミティブのみ（GDN / QSA / PLE / streams を除外）
    fused/            # 真の汎用融合プリミティブのみ（モデル固有 Megakernel と Qwen 固有融合を除外）
    arch/             # 特定アーキテクチャのブロック演算（gdn/, qsa/, ple/, hyper_connection/, looped_qwen/）
    dflash2/          # DFlash2 ドラフター専用カーネル
    cpu/              # AVX2 ホスト MoE
    correctness/      # 正しさ検証

  # ── 第3層：薄い共通部品層（全モデルから利用可・runtime/inference/models 非依存）──
  components/
    sampling/         # logit_processor, logit_bias, ja_langmix_guard
    prefix/           # paged_radix_pool, prefix_retention
    tp/               # rank_worker_pool, abortable_barrier, pcie_topology
    spec/             # speculative_budget, spec_dyn_k, spec_stats, spec_sampling_coupling
    gpu_mcu/          # 純粋 GPU-MCU 実行基板 + In-WGP 汎用制御部品

  # ── 第4層：共通 Executor フレームワーク層（Qwen35 / Qwen4 / PLaMo3 / HunyuanDense 等）──
  inference/          # state/, scheduling/, execution/, prefix/（PagedKVPool 結合部）
  runtime/            # コアランタイム + batch/, dflash2/, execution/, graph/, mtp/, program/, spec/, tp/
  engine/             # ComputeSession, ServeController, Speculation, mm_payload（具体モデル名ゼロ）

  # ── 第5層：モデル層 ──
  models/
    common/           # qwen_backbone, qwen_hybrid, moe cache
    qwen4/            # ファミリー分割（model, weights, moe, exp, clef, vision, kernels）
    qwen35/           # ファミリー分割
    mistral5/         # 縦切り中規模（直下=公開入口 + state/ + kernels/）
    hy4_flash/        # 縦切り大規模（直下=公開入口 + state/ + kernels/ + exec/）
    inkling2/         # 縦切り小規模（フラット維持）
    plamo3/           # model/, weights/, kernels/
    hunyuan_dense/    # model/, weights/, kernels/
    muse_glimmer/     # model/, weights/
```

### 2.3 層間の依存ルール（`test_architecture_boundaries` で静的強制）

```text
apps                  -> engine / models（ルート直下の公開入口のみ）
models（縦切り系）     -> components / kernels/{optimized,fused,cpu} / weights / quantization / io / core
models（共通実行系）   -> runtime / inference / components / kernels / weights / quantization / io / core
engine                -> runtime / inference / components / core（具体モデル非依存）
runtime / inference   -> components / kernels / weights / quantization / io / core（具体モデル非依存）
components            -> core / io / quantization（runtime・inference・engine・models への依存禁止）
kernels/{optimized,fused} -> core / quantization（kernels/arch・models への依存禁止）
kernels/arch          -> kernels/{optimized,fused} / core / quantization（models への依存禁止）
```

---

## 3. Phase 構成と実行手順書

各 Phase は必ず前の Phase の完了・テスト通過を確認した上で進める（Phase A → B → C → D の順が最も差分衝突が少ない）。

| Phase | 手順書 | 主対象 | 完了状態 |
| --- | --- | --- | --- |
| **Phase A** | [Shelf_DirLayout_PhaseA_RuntimeEngine_Guide.md](Shelf_DirLayout_PhaseA_RuntimeEngine_Guide.md) | `runtime/` 直下 45 本の仕分け・`parallel/` 統合・`engine/` 純化 | 旧 `using` 転送ヘッダ 4 本と二重ファイル 2 組が消滅し、`dflash2/`・`spec/`・`tp/` が統合され、`engine/` から具体モデル名が消える |
| **Phase B** | [Shelf_DirLayout_PhaseB_ComponentsLayer_Guide.md](Shelf_DirLayout_PhaseB_ComponentsLayer_Guide.md) | 第 3 層 `components/{sampling,prefix,tp,spec,gpu_mcu}` の物理分離 | Gate 1〜8 の薄い独立ライブラリが `components/` へ集約され、Lean 4・HSACO 静的検査・境界テストが全件 PASS する |
| **Phase C** | [Shelf_DirLayout_PhaseC_ModelsLayout_Guide.md](Shelf_DirLayout_PhaseC_ModelsLayout_Guide.md) | `mistral5/`・`hy4_flash/`・`qwen4/vision/` の構造正規化 | 縦切り中〜大規模モデルが循環ゼロの単方向 DAG（公開入口直下＋`state/`＋`kernels/`＋`exec/`）になり、外部からの内部 include が禁止される |
| **Phase D** | [Shelf_DirLayout_PhaseD_KernelsPurity_Guide.md](Shelf_DirLayout_PhaseD_KernelsPurity_Guide.md) | `kernels/arch/` 分離・モデル固有 Megakernel の `models/` 帰属 | `kernels/optimized`・`kernels/fused` から GDN / QSA / PLE / HyperConnection / LoopedQwen とモデル固有 Megakernel が一掃される |

---

## 4. 全 Phase 共通の検証・受入基準

各 Phase は [docs/developer/workflow.md](../developer/workflow.md) に従い、以下を順に満たした時点で完了とする。

1. **ビルド・警告ゼロ**: 通常 Release ビルドおよび `-DSHELF_HY4_ONLY=ON` ビルドで新規警告 0 件。
2. **境界テスト**: `tests/unit/test_architecture_boundaries.cpp`（および `tests/unit/architecture/source_scan.cpp`）を更新・実行し、新設した物理境界を静的に強制する。
3. **CPU 必須テスト・Python テスト**: `ctest --test-dir build -L '^cpu$' -L '^required$' --output-on-failure` および `pytest tests/python` の全件 PASS。
4. **ハードコードパス連動ツールの検査**: `tools/check_kernel_spills.py`、`tools/analyze_kernel_isa.py resources --fail-on-waterfall`、`scripts/check_mcu_hsaco_static_safety.py`、`tests/unit/test_gpu_mcu_lean_verify.py`、`tests/unit/test_mcu_verification_manifest.py` の該当項目をすべて通す。
5. **GPU 必須受入**（`.hip`・HSACO を移動した Phase）: `CTEST_PARALLEL_LEVEL=1 python3 tests/run_required_acceptance.py --build-dir build` を通過し、出力一致・性能に退行がないことを確認する。未実測環境の場合は「未検証」と明記する。
6. **文書・規約同期**: [docs/developer/architecture.md](../developer/architecture.md)（必要に応じて [docs/mcu/architecture.md](../mcu/architecture.md)）を同一コミットで同期し、コード内コメント 0 件と `git diff --check` を確認する。
