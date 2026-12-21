# Shelf ArchRefactor Step 3 — 不透明状態アリーナ基盤の確立と RDNA4 `kernels/device/` プリミティブ整備（設計書兼手順書）

- 上位方針: [Shelf_Directory_Architecture_Guide.md](Shelf_Directory_Architecture_Guide.md) / [shelf.html](shelf.html)
- 前提: **Step 2（`qwen_backbone`・`qwen_hybrid` 解体）完了済み**であること
- 対象ブランチ / 作業形態: Step 2 マージ後の `refactor_engine` から `<repo>/.worktrees/arch-step3` を作成して作業する

---

## 0. 目的・スコープ・非目標

### 目的
Step 4（`IModelRunner` 確立）および Step 5（`PrimitiveGraph` 退役）へ安全に進むため、**「モデル非依存の状態ライフサイクル管理（不透明状態アリーナ）」**と**「新規ランナー・既存カーネルからゼロオーバーヘッドで使える RDNA4 Wave32 デバイスプリミティブ基盤」**を確立する。

本 Step では、**二重手間（Step 5 で削除するコードの大改修）と性能契約違反（融合ロールバックカーネルやビット一致加算順の破壊）を避けるため、スコープを厳密に限定する**:

1. **新 `IModelRunner` 向け不透明状態アリーナ（`OpaqueStatePool` + `StateSlotSpec`）を `inference/state/` に確立する**:
   - スロット確保・解放・ゼロ初期化・Prefix Cache 向けホスト退避/復元バッファ管理をモデル非依存に提供する
   - **Speculative Decode のロールバック実体は「汎用 `hipMemcpyAsync` バイトコピー」へ強制統一しない**（`mistral5` の O(1) 5-slot ring 切替や `qwen4` の 1-launch GPU-MCU 融合ロールバックを壊さないため、ロールバック実行はモデル側の状態フック／Runner 実装へ委ねる契約とする）
   - Step 5 で退役・削除予定の `inference/execution/`（21,750 行）や `runtime/mtp/mtp_drafter.cpp`（7,569 行）を全面的に `OpaqueStatePool` へ書き換える使い捨て作業は行わず、**共通層への新規モデル状態プール追加を禁止しつつ、Step 4/5 の新 `IModelRunner` から `OpaqueStatePool` を採用し、旧具体プール 3 種（`GdnStatePool`, `QsaStatePool`, `PleConvStatePool`）の最終削除は Step 5（S5-4）の `inference/execution/` 退役と同時に一括完了する**
2. **モデル構造・数値丸め順に中立な RDNA4 Wave32 `__device__` プリミティブ基盤 `include/shelf/kernels/device/` を整備する**:
   - 単体カーネルテストと ISA 静的検証（`spill=0`, `Waterfall=0`, レジスタ非退行）付きで整備する
   - 既存 6.7 万行の Megakernel 群を一括置換して Step 4/5 をブロックすることはせず、**ビット一致契約・VGPR 予算に影響しない純粋な重複箇所から安全に段階適用**する（残りの圧縮は Step 5 完了後の継続トラックで独立実施する）

### 非目標（Step 3 でやらないこと）
- Step 5 で削除予定の `inference/execution/`・`runtime/mtp/mtp_drafter.cpp`・`runtime/executor.hip` の 65 箇所すべてを `OpaqueStatePool` へ書き換えること（使い捨て作業の回避）
- `mistral5` の K-split 加算順・`qwen4_35b` の厳密ビット一致契約や VGPR 収容容量を危険にさらす Megakernel 全面書き換え
- サーブ・スケジューラ 4 系統の統合（Step 4）
- `PrimitiveGraph` の退役（Step 5）

---

## 1. 現状の正確な実態（`e90f9ccf` 時点）

### 1-1. 状態管理の現状と制約

| 状態プール / 履歴 | 規模・利用実態 | 性能・構造上の重要制約（破壊禁止） |
| --- | --- | --- |
| `PagedKVPool` / `SequenceSlotPool` / `ColdPageCodec` / `RotG4FarLru` | 5,867 行（モデル非依存の中核） | そのまま維持し、`OpaqueStatePool` と並列で新 `IModelRunner` から利用 |
| `GdnStatePool` (499 行) + `gdn_spec_history.hip` | `qwen35`, `qwen4`（参照箇所の大半は `inference/execution/`, `runtime/executor.hip`, `runtime/mtp/`） | 検証時のスナップショット・ロールバックを 1-launch 融合カーネルで実行 |
| `QsaStatePool` (828 行) | `qwen4` のみ | pooled keys / partial sums / pool counts / partial counts の 4 面連動構造。GPU-MCU Worker（`mtp_batch_ops.hip`）が固定オフセットで直接操作 |
| `PleConvStatePool` (258 行) | `qwen4` のみ | 固定長 conv1d 履歴リング |
| `mistral5` GDP 5-slot ring | `models/mistral5/state/residency.{h,cpp}` | **コピーを行わずスロットポインタ切替（O(1)）でロールバック** |
| `hy4_flash` MLA compressed KV + SWA | `models/hy4_flash/state/residency.{h,cpp}` | モデル独自の圧縮 KV / SWA レイアウト |

### 1-2. 重複している RDNA4 `__device__` 部品

| 対象 | 主な肥大ファイル | 抽出してもビット一致・VGPR 契約を壊さない純粋部品 |
| --- | --- | --- |
| `qwen4` | `qwen4_35b/detail/common_device.h` (8,198 行)<br>`qwen4_flashnext/detail/common_device.h` (2,357 行) | Wave32 warp/block reduce, BF16/FP8/MXFP4/EXL3 デクオンタイズ補助, WMMA 16x16x16 ラッパー |
| `mistral5` | `ops.hip`, `dsa.hip`, `moe.hip`, `gdp.hip` (計 16,463 行) | Wave32 reduce, WMMA BF16/FP8 ラッパー（加算順固定が必要な経路は個別維持） |
| `hy4_flash` | `attention.hip`, `mla_prefill.hip`, `ops.hip`, `wmma.hip` (計 6,779 行) | Wave32 reduce, Online Softmax 補助, WMMA ラッパー |
| `hunyuan_dense` / `plamo3` | `decode.hip` (1,259 行), `megakernel.hip` (711 行) | Wave32 reduce, RMSNorm, RoPE |

---

## 2. 設計仕様

### 2-1. 不透明状態アリーナ（`OpaqueStatePool` + `StateSlotSpec`）

共通エンジン・`inference/state/` は「各モデルがどんな数学的状態を持つか」を知らず、**アライン済みバイト列スロットの確保・解放・初期化・ホスト退避/復元バッファ確保**だけを管理する。

```cpp
namespace shelf::inference::state {

enum class StateLifetime : uint8_t {
    PerSequenceFixed,   // シーケンス単位の固定長スロット（GDN, PLE conv, GDP ring 等）
    PerSequencePaged,   // ページ単位の動的領域（Paged KV 補助, QSA key cache 等）
};

struct StateSlotSpec {
    uint32_t channel_id = 0;          // モデル定義の論理チャネル ID
    StateLifetime lifetime = StateLifetime::PerSequenceFixed;
    size_t bytes_per_slot = 0;        // PerSequenceFixed 時の 1 スロットあたりバイト数（256B アライン）
    size_t alignment = 256;
    bool prefix_cache_serializable = false; // Prefix Cache 退避/復元対象か
};

struct OpaqueSlotHandle {
    uint32_t channel_id = 0;
    uint32_t slot_index = 0;
    void* device_ptr = nullptr;
    size_t byte_size = 0;
};

}
```

設計契約:
1. 各新 `IModelRunner`（Step 4/5）は初期化時に `std::vector<StateSlotSpec>` を返す（例: `qwen4` は 4 面構造の QSA を必要バイト数まとめたチャネルまたは複数チャネルとして宣言、`mistral5` は 5-slot GDP ring 全体の固定長スロットを宣言）。
2. `OpaqueStatePool`（`include/shelf/inference/state/opaque_state_pool.h`, `src/shelf/inference/state/opaque_state_pool.cpp`）は `gpu::GpuArena` から一括確保し、以下 4 操作をモデル非依存に提供する:
   - `allocate(seq_id)` / `release(seq_id)`
   - `reset_slot(seq_id, stream)`（ゼロ初期化）
   - `copy_slot(dst_seq_id, src_seq_id, stream)`（Prefix Cache 分岐 / fork 用）
   - `export_slot_to_host(seq_id, host_buf, stream)` / `import_slot_from_host(seq_id, host_buf, stream)`（Prefix Cache の状態退避・復元用）
3. **Speculative Decode ロールバック契約**:
   - ホットパスのロールバック（`mistral5` の O(1) リング切替、`qwen4` の GPU-MCU 融合ロールバック）は **`OpaqueStatePool` の汎用コピーを強制せず、各モデルが自身のスロット領域内でゼロコピー／融合カーネルにより完結させる**。
   - モデルが任意で簡易バイトスナップショットを使いたい場合のみ、オプトイン補助として `OpaqueStatePool::copy_slot_range(...)` を提供する。
4. ホットパス（カーネル発射時）では `OpaqueSlotHandle::device_ptr` の生ポインタ配列のみを渡し、**仮想関数呼び出し・型判別・動的確保はゼロ**とする。
5. `GdnStatePool` / `QsaStatePool` / `PleConvStatePool` の新規参照を禁止し、モデル固有オフセット解釈ビュー（`GdnSlotView`, `QsaSlotView`, `PleConvSlotView`）を `models/qwen35/state/`・`models/qwen4/state/` に先行用意する（旧 3 プール本体の削除は Step 5 の `inference/execution/` 退役と同時に実施）。

### 2-2. `include/shelf/kernels/device/` ヘッダオンリー層（ゼロオーバーヘッド契約）

- 配置: `include/shelf/kernels/device/`（CMake INTERFACE ターゲット `shelf_kernels_device`）
- 設計原則:
  - すべて `__device__ __forceinline__` のヘッダオンリー実装（外部呼び出し・仮想関数・動的確保ゼロ）
  - AMD RDNA4 (`gfx1201`) Wave32 前提の低レベル演算のみ収容し、モデル構造・アーキテクチャ固有語は一切持ち込まない
  - 既存カーネルへの適用は **1 ファイル単位で `check_kernel_spills.py`（`spill=0`）および `analyze_kernel_isa.py --fail-on-waterfall`（`Waterfall=0`）と VGPR/SGPR 数・出力ビット一致を検証できた箇所のみ** とし、数値丸め順やレジスタ予算に影響する箇所は無理に置換しない

提供する基本モジュール（6 ヘッダ）:

| ヘッダ | 提供する `__device__ __forceinline__` 部品 |
| --- | --- |
| `include/shelf/kernels/device/wave32_reduce.h` | `wave32_sum`, `wave32_max`, `block_reduce_sum`, `block_reduce_max`, `wave32_topk` |
| `include/shelf/kernels/device/rmsnorm.h` | `rmsnorm_wave32`, `rmsnorm_residual_add`, `qk_rmsnorm_head` |
| `include/shelf/kernels/device/rope.h` | `apply_rope_neox`, `apply_rope_interleaved`, `apply_mrope_3d` |
| `include/shelf/kernels/device/softmax.h` | `online_softmax_update`, `online_softmax_finalize` |
| `include/shelf/kernels/device/quant_dequant.h` | EXL3 コードブック展開、FP8 (E4M3) / MXFP4 スケール付き展開・BF16 パック |
| `include/shelf/kernels/device/wmma_rdna4.h` | `gfx1201` 向け `wmma_f32_16x16x16_bf16`, `wmma_f32_16x16x16_fp8` 補助 |

---

## 3. ファイル単位の移管・新設マッピング表

| パス | 操作 | 所属 CMake ターゲット |
| --- | --- | --- |
| `include/shelf/inference/state/opaque_state_pool.h`<br>`src/shelf/inference/state/opaque_state_pool.cpp` | **新設**（`StateSlotSpec` 駆動の不透明状態スロットアリーナ＋Prefix Cache 退避/復元＋単体テスト `tests/unit/test_opaque_state_pool_cpu.cpp`） | `shelf_inference_state` |
| `include/shelf/models/qwen35/state/gdn_slot_view.h`<br>`include/shelf/models/qwen4/state/{gdn,qsa,ple_conv}_slot_view.h` | **新設**（`OpaqueSlotHandle::device_ptr` を各モデル固有レイアウトとして解釈する軽量 POD ビュー。Step 4/5 の新ランナーから利用） | `shelf_qwen35` / `shelf_qwen4` |
| `include/shelf/kernels/device/{wave32_reduce,rmsnorm,rope,softmax,quant_dequant,wmma_rdna4}.h` | **新設**（RDNA4 Wave32 ヘッダオンリープリミティブ＋単体テスト） | `shelf_kernels_device` (INTERFACE) |
| `src/shelf/models/{plamo3,hunyuan_dense}/kernels/*.hip`<br>および `qwen4`/`mistral5`/`hy4_flash` の安全な純粋重複箇所 | **段階適用**（VGPR/SGPR 非退行・ビット一致を確認できた部分のみ `shelf/kernels/device/*.h` へ切替。残りは Step 5 後の継続改善へ分離） | 各モデルターゲット |

---

## 4. 同時更新が必須のツール・境界テスト・文書一覧

| ファイル | 更新内容 |
| --- | --- |
| `cmake/targets.cmake` | 1. `shelf_kernels_device`（INTERFACE、`shelf_core` のみ依存）を新設し、各モデルターゲットから利用可能にする<br>2. `shelf_inference_state` に `opaque_state_pool.cpp` を追加（`SHELF_HY4_ONLY=ON` ビルド互換のため、Step 4 で `shelf_opaque_state` として独立利用できるよう最小依存に保つ） |
| `cmake/tests.cmake` | `test_opaque_state_pool_cpu` および `kernels/device/` 単体テストを登録 |
| `tests/unit/test_architecture_boundaries.cpp`<br>`tests/unit/architecture/source_scan.cpp` | 以下の静的禁止ルールを追加:<br>1. `include/shelf/kernels/device/` でモデル名・アーキテクチャ固有語（`qwen`, `mistral5`, `hy4`, `plamo3`, `gdn`, `qsa`, `ple`, `gdp`, `hyper_connection`）の出現を禁止<br>2. `include/shelf/inference/state/opaque_state_pool.h`・`src/shelf/inference/state/opaque_state_pool.cpp` で `GdnStatePool`, `QsaStatePool`, `PleConvStatePool`, `shelf/models/` の出現を禁止<br>3. `models/mistral5/`, `models/hy4_flash/`, `models/inkling2/` からの `GdnStatePool`/`QsaStatePool`/`PleConvStatePool` 参照禁止（新規モデルへの汚染防止） |
| `tools/check_kernel_spills.py`<br>`tools/analyze_kernel_isa.py` | `kernels/device/` を適用したカーネル前後で `spill=0`・`Waterfall=0`・VGPR/SGPR 数非退行を確認 |
| `docs/developer/architecture.md` | `OpaqueStatePool`（`StateSlotSpec`）および `kernels/device/` 層の契約を記載 |

---

## 5. 実装小工程と検証手順

| 小工程 | 作業内容 | 完了状態（Gate） |
| --- | --- | --- |
| **S3-1** | `OpaqueStatePool`（`StateSlotSpec`・allocate/release/reset/copy/export/import）実装＋CPU 単体テスト（ASan/UBSan 含む）＋各モデル用 `*_slot_view.h` 作成 | `test_opaque_state_pool_cpu` PASS。モデル非依存の境界テスト PASS |
| **S3-2** | `include/shelf/kernels/device/` 6 ヘッダ新設＋単体テストで数値一致・ISA 検証 | `shelf_kernels_device` ビルド・単体テスト・境界テスト PASS |
| **S3-3** | 低リスク対象（`plamo3`, `hunyuan_dense` および `qwen4`/`mistral5`/`hy4_flash` の純粋 Wave32/WMMA 重複部）へ段階適用し、1 ファミリーごとにスピル・Waterfall・VGPR 数を検証 | 全カーネル `spill=0`・`Waterfall=0`・HSACO 静的検査 PASS、VGPR 退行 0 件 |
| **S3-4** | 境界テスト強化＋ドキュメント同期＋全検証実行 | 境界テスト・全 CPU 必須テスト・Python テスト・`SHELF_HY4_ONLY=ON` ビルドが全件 PASS |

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
ctest --test-dir build -L '^cpu$' -L '^required$' --output-on-failure
pytest tests/python
git diff --check
```

GPU 環境がある場合は `CTEST_PARALLEL_LEVEL=1 python3 tests/run_required_acceptance.py --build-dir build` を実行し、全モデルの数値決定性とスループット維持を確認する。
