# Shelf DirLayout Phase D — `kernels/` 層の純化（モデル固有 Megakernel 帰属と `kernels/arch/` 分離）

上位方針: [Shelf_Directory_Architecture_Guide.md](Shelf_Directory_Architecture_Guide.md)
前提: [Phase C](Shelf_DirLayout_PhaseC_ModelsLayout_Guide.md) 完了済みであること。

## 0. 目的とスコープ

`kernels/optimized/` と `kernels/fused/` から、以下の 2 種類の非汎用カーネルを取り除き、**「第 2 層（純粋プリミティブ）」の定義を一貫させる**。

1. **Step D-1（モデル固有 Megakernel の帰属正常化）**: `kernels/fused/{qwen4_35b,qwen4_flashnext,plamo3,hunyuan_dense}/` を各 `models/<family>/kernels/` へ戻し、縦切りモデル（`mistral5`, `hy4_flash`, `inkling2`）と配置基準を統一する。
2. **Step D-2（特定アーキテクチャ固有ブロックの分離）**: 実質 Qwen ファミリー専用だが共通 `Executor`（`inference/execution`）が直接参照する演算群（GDN / QSA / PLE / HyperConnection / LoopedQwen）を **`kernels/arch/`** へ分離し、`kernels/optimized/`・`kernels/fused/` を 100% 汎用プリミティブのみにする。

- 既存の汎用プリミティブ約 70 本（`linear/`, `attention/paged_*`, `rmsnorm`, `rope`, `exl3/`, `moe/`, `rotg4`, `sampling`, `radix_*` 等）は動かさない。
- `kernels/dflash2/`・`kernels/cpu/`・`kernels/correctness/` はそのまま維持する。
- C++ namespace（`shelf::kernel` 等）・カーネルシンボル名・ABI・HSACO 埋め込みリスト（`SHELF_MCU_IMAGES`）は一切変更しない。

---

## 1. Step D-1：モデル固有 Megakernel の `models/<family>/` への帰属

| 現状のディレクトリ | 移動先 | 所属 CMake ターゲット |
| --- | --- | --- |
| `include/shelf/kernels/fused/qwen4_35b/**`<br>`src/shelf/kernels/fused/qwen4_35b/**` | `include/shelf/models/qwen4/kernels/qwen4_35b/**`<br>`src/shelf/models/qwen4/kernels/qwen4_35b/**` | `shelf_qwen4`（および `shelf_embed_gpu_mcu_worker_hsaco` の 5 イメージ） |
| `include/shelf/kernels/fused/qwen4_flashnext/**`<br>`src/shelf/kernels/fused/qwen4_flashnext/**` | `include/shelf/models/qwen4/kernels/qwen4_flashnext/**`<br>`src/shelf/models/qwen4/kernels/qwen4_flashnext/**` | `shelf_qwen4` |
| `include/shelf/kernels/fused/plamo3/**`<br>`src/shelf/kernels/fused/plamo3/**` | `include/shelf/models/plamo3/kernels/**`<br>`src/shelf/models/plamo3/kernels/**` | `shelf_models`（`plamo3` ソース群） |
| `include/shelf/kernels/fused/hunyuan_dense/**`<br>`src/shelf/kernels/fused/hunyuan_dense/**` | `include/shelf/models/hunyuan_dense/kernels/**`<br>`src/shelf/models/hunyuan_dense/kernels/**` | `shelf_models`（`hunyuan_dense` ソース群） |

注意点:
- 現在 `cmake/targets.cmake` の `shelf_kernels_fused` に登録されている `plamo3/megakernel.hip`, `qwen4_35b/{megakernel,verify_megakernel}.hip`, `qwen4_flashnext/{megakernel,verify_megakernel}.hip`, `hunyuan_dense/decode.hip` は、各所属モデルターゲット（`shelf_qwen4` / `shelf_models`）へ移管する。
- これにより、`shelf_kernels_fused` は一切のモデル固有 Megakernel を持たなくなる（`test_architecture_boundaries` で静的に保証可能）。
- `qwen4_35b` 内の `mcu_batch_mtp_abi.h`・`mcu_symbols.h`（Gate 8 で配置）も自然に `models/qwen4/kernels/qwen4_35b/` 配下に収まる。

---

## 2. Step D-2：特定アーキテクチャ固有ブロックの `kernels/arch/` 分離

以下の 5 ブロックを `include/shelf/kernels/arch/` および `src/shelf/kernels/arch/` へ移管する。CMake ターゲットは既存の `shelf_kernels_optimized` / `shelf_kernels_fused`（または新規 `shelf_kernels_arch` を切り出して `shelf_inference_execution`・`shelf_qwen4` 等からリンク）で管理する。

| ブロック | 現状のファイル（`include/`・`src/`） | 移動先（`kernels/arch/` 配下） |
| --- | --- | --- |
| **GDN** | `include/shelf/kernels/optimized/gdn/{conv1d,recurrence}.h`<br>`src/shelf/kernels/optimized/gdn/{conv1d,recurrence,recurrence_decode,recurrence_prefill,recurrence_v32}.hip`<br>`src/shelf/kernels/optimized/gdn/detail/{gdn_post_device,gdn_prepare_device}.h` | `include/shelf/kernels/arch/gdn/...`<br>`src/shelf/kernels/arch/gdn/...` |
| **QSA** | `include/shelf/kernels/optimized/qsa.h`<br>`include/shelf/kernels/optimized/attention/qsa_sparse.h`<br>`include/shelf/kernels/fused/qsa_key_cache.h`<br>`include/shelf/kernels/fused/detail/qsa_common.h`<br>`src/shelf/kernels/optimized/qsa.hip`<br>`src/shelf/kernels/optimized/attention/qsa_sparse.hip`<br>`src/shelf/kernels/fused/qsa_key_cache.hip` | `include/shelf/kernels/arch/qsa/qsa.h`<br>`include/shelf/kernels/arch/qsa/qsa_sparse.h`<br>`include/shelf/kernels/arch/qsa/qsa_key_cache.h`<br>`include/shelf/kernels/arch/qsa/detail/qsa_common.h`<br>`src/shelf/kernels/arch/qsa/{qsa,qsa_sparse,qsa_key_cache}.hip` |
| **PLE** | `include/shelf/kernels/optimized/ple.h`<br>`include/shelf/kernels/fused/{ple_conv,ple_gather}.h`<br>`src/shelf/kernels/optimized/ple.hip`<br>`src/shelf/kernels/fused/{ple_conv,ple_gather}.hip` | `include/shelf/kernels/arch/ple/{ple,ple_conv,ple_gather}.h`<br>`src/shelf/kernels/arch/ple/{ple,ple_conv,ple_gather}.hip` |
| **HyperConnection** | `include/shelf/kernels/fused/hyper_connection.h`<br>`include/shelf/kernels/optimized/{mean_streams,repeat_streams}.h`<br>`src/shelf/kernels/fused/hyper_connection.hip`<br>`src/shelf/kernels/optimized/{mean_streams,repeat_streams}.hip` | `include/shelf/kernels/arch/hyper_connection/{hyper_connection,mean_streams,repeat_streams}.h`<br>`src/shelf/kernels/arch/hyper_connection/{hyper_connection,mean_streams,repeat_streams}.hip` |
| **Looped Qwen** | `include/shelf/kernels/fused/looped_qwen.h`<br>`src/shelf/kernels/fused/looped_qwen.hip` | `include/shelf/kernels/arch/looped_qwen/looped_qwen.h`<br>`src/shelf/kernels/arch/looped_qwen/looped_qwen.hip` |

---

## 3. 同時更新が必須のハードコードパス・ツール・境界テスト一覧

| ファイル | 更新内容 |
| --- | --- |
| `cmake/targets.cmake` | 1. `shelf_kernels_fused` からモデル固有 `.hip` 6 本を外し、`shelf_qwen4` / `shelf_models` へ移管<br>2. `shelf_qwen4` の `shelf_embed_gpu_mcu_worker_hsaco(...)` 全 5 箇所（`qwen4_verify`, `qwen4_batch_decode`, `qwen4_batch_decode_m16`, `qwen4_mtp_draft`, `qwen4_batch_mtp_draft`）および `gdn_*`/`qsa_*`/`ple_*`/`hyper_connection` のソース・依存パスを更新<br>3. `shelf_kernels_optimized` / `shelf_kernels_fused`（または `shelf_kernels_arch`）のパスを更新 |
| `scripts/check_mcu_hsaco_static_safety.py` | `COOP_ELF_SOURCES` の 6 エントリ（`qwen4_35b/{megakernel,verify_megakernel}.hip`, `qwen4_flashnext/{megakernel,verify_megakernel}.hip`, `plamo3/megakernel.hip`, `hunyuan_dense/decode.hip`）を新パスへ更新 |
| `tests/python/test_check_mcu_hsaco_static_safety.py` | `hunyuan_dense/decode.hip`・`qwen4_35b/mtp_draft_megakernel.hip` の参照パスを更新 |
| `tools/check_kernel_spills.py` | `qwen4_35b/*`, `plamo3/*`, `hunyuan_dense/*`, `gdn/*`, `qsa_sparse.hip`, `looped_qwen.hip`, `hyper_connection.hip` の全キーを新パスへ更新 |
| `tests/unit/test_architecture_boundaries.cpp`<br>`tests/unit/architecture/source_scan.cpp` | 以下の静的禁止ルールを追加:<br>1. `include/shelf/kernels/{optimized,fused}`・`src/shelf/kernels/{optimized,fused}` から `shelf/kernels/arch/` および `shelf/models/` への include 禁止<br>2. `kernels/fused/` 配下に具体モデル名ディレクトリ（`qwen4*`, `plamo3`, `hunyuan_dense`, `mistral5`, `hy4_flash`, `inkling2`）が存在しないことを検証 |
| `docs/developer/architecture.md`<br>`docs/mcu/architecture.md` | カーネル層構成・HSACO ソースパス記述を同期 |

---

## 4. 実装小工程と検証手順

| 小工程 | 作業内容 | 完了状態 |
| --- | --- | --- |
| **PD-1** | Step D-1（モデル固有 Megakernel 4 ディレクトリの `models/` 移管）＋ `cmake/targets.cmake`・`check_mcu_hsaco_static_safety.py`・`check_kernel_spills.py`・テスト更新 | `build/gpu_mcu_images.txt` のエントリ集合が移管前と完全一致し、HSACO 静的検査・スピル検査・CPU テストが PASS |
| **PD-2** | Step D-2（`kernels/arch/{gdn,qsa,ple,hyper_connection,looped_qwen}` 分離）＋ `inference/execution`・`models/`・テストの include 更新 | `kernels/optimized`・`kernels/fused` から 5 ブロックが完全除去され、全ビルド・テストが PASS |
| **PD-3** | `test_architecture_boundaries.cpp` の検査強化＋`docs/developer/architecture.md`・`docs/mcu/architecture.md` 同期 | 境界テスト・静的検査・CPU 必須テスト・Python テストが全件 PASS |

```bash
cmake --build build --parallel
cmake -S . -B build-hy4 -DSHELF_HY4_ONLY=ON && cmake --build build-hy4 --parallel
python3 tools/check_kernel_spills.py --build-dir build
python3 tools/analyze_kernel_isa.py resources --build-dir build --sort waterfall --fail-on-waterfall
python3 scripts/check_mcu_hsaco_static_safety.py --build-dir build
python3 scripts/check_mcu_hsaco_static_safety.py --binary build/shelf-bench
pytest -v tests/python/test_check_mcu_hsaco_static_safety.py
ctest --test-dir build -L '^cpu$' -L '^required$' --output-on-failure
pytest tests/python
git diff --check
```

GPU 環境がある場合は `CTEST_PARALLEL_LEVEL=1 python3 tests/run_required_acceptance.py --build-dir build` を実行し、Qwen4 / PLaMo3 / HunyuanDense / GPU-MCU 協調カーネルテストの全件 PASS と性能・数値決定性の維持を確認する。
