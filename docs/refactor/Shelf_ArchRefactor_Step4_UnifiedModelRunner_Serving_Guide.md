# Shelf ArchRefactor Step 4 — 単一 `IModelRunner` 確立と 4 系統サーブ・TP 制御・Prefix 基盤統合（設計書兼手順書）

- 上位方針: [Shelf_Directory_Architecture_Guide.md](Shelf_Directory_Architecture_Guide.md) / [shelf.html](shelf.html)
- 前提: **Step 3（`OpaqueStatePool` 基盤と `kernels/device/` 整備）完了済み**であること
- 対象ブランチ / 作業形態: Step 3 マージ後の `refactor_engine` から `<repo>/.worktrees/arch-step4` を作成して作業する

---

## 0. 目的・スコープ・非目標

### 目的
現状の `shelf` では、**モデル構造に非依存であるべきサーブ・バッチスケジューラ・TP ホスト/P2P リング制御・Prefix Cache・CLI/stdio エントリポイントが 3〜4 系統に重複実装**されている。

- **サーブ / バッチループ 4 系統**: `ContinuousBatcher`（3,967 行）、`ServeController`（4,190 行）、`mistral5/backend.{h,cpp}`（5,466 行）、`hy4_flash/generate.{h,hip}`（3,096 行）
- **TP ホスト/P2P 制御 4 系統**: `runtime/tp/`、`mistral5/state/tp_team.{h,hip}`（3,724 行：ただし融合通信カーネル群を含む）、`components/gpu_mcu/p2p/`、`hy4_flash/{exec/tp_team.h,state/sync.h}`
- **CLI / stdio エントリ 4 系統**: `apps/compute/main.hip` の `argv[1]` 分岐（`hy4`, `mistral5`, `inkling2`）＋専用フロントエンド 3 本＋`src/apps/server/shelf_server.py` のモデル別分岐
- **Prefix Cache 3 系統**: `runtime/prefix_cache.{h,cpp}`、`inference/prefix/prefix_kv_cache.{h,cpp}`、`components/prefix/paged_radix_pool.{h,cpp}`

Step 4 では以下 5 点を達成し、**「新しいモデルを追加するときは `IModelRunner` を 1 つ実装して登録するだけで、CLI・HTTP サーバー・Continuous Batching・Prefix Cache・TP ホスト/P2P 制御・Speculative Decode が自動的に動く」**状態を作る。

1. **本番要件をすべて満たす単一実行契約 `IModelRunner` と `ModelRegistry` を `shelf_engine_core` に確立する**（TP 並列実行・Logit Processor/融合サンプリング・投機検証/ロールバック・Prefix 状態退避/復元・Vision/CLEF を漏れなく設計）
2. **単一 CLI / stdio エントリポイントへ統合する**: `apps/compute/main.hip` の `argv[1]` モデル分岐・`mistral5_compute.cpp`・`hy4_compute.cpp`・`inkling2_compute.cpp`・`shelf_server.py` のモデル固有分岐を廃止し、`classify_model_dir()` 自動判別＋単一 `shelf-compute` プロトコルへ統一する
3. **共通サーブ基盤（BatchScheduler / PrefixManager / P2P リング制御）を一本化する**:
   - **重要（RDNA4 性能契約の厳守）**: `mistral5/state/tp_team.hip` に含まれる **20 本以上のモデル固有融合通信カーネル（WideResidual 融合 AllReduce・MTP Add+RMSNorm 融合・Split-MoE 先行送信・DCP Top-K パック転送・LSE 統合）は汎用 AllReduce へ分解せず、モデル側 `models/mistral5/kernels/p2p_fused.hip` として保持する**。共通 `engine/tp/` に統合するのは「P2P 細粒度リング確保・IPC 交換・バリア世代管理・abort 伝播・非融合汎用 AllReduce」のみとする
4. **`SHELF_HY4_ONLY=ON` の軽量単体ビルドを維持するため、`shelf_engine_core`（モデル・`shelf_runtime` 非依存）とモデル登録層を CMake レベルで分離する**
5. **`apps/bench/`（`tg.hip`, `pp.hip`, `batch.hip`, `quality.hip`, `suite.hip`）を新 `IModelRunner` / `ModelRegistry` 契約へ追従させる**

### 非目標（Step 4 でやらないこと）
- `qwen35` / `qwen4` / `plamo3` / `hunyuan_dense` / `muse_glimmer` 内部の `PrimitiveGraph` 実行器の退役（Step 5）※ Step 4 ではまずこれらを `LegacyGraphModelRunner` として `IModelRunner` の背後に収容し、外部サーブ層を先行統一する
- モデル固有融合通信カーネルや融合サンプリングカーネルの分割（性能劣化は厳禁）

---

## 1. 現状の正確な実態（`e90f9ccf` 時点）

| モデル群 | CLI エントリ | サーブループ / スケジューラ | TP 制御・通信 | Prefix Cache |
| --- | --- | --- | --- | --- |
| `qwen35`, `qwen4`, `plamo3`, `hunyuan_dense`, `muse_glimmer` | `main.hip` → `stdio_server.hip` / `single_request.hip` | `ContinuousBatcher` + `ServeController` | `runtime/tp/` + `components/gpu_mcu/p2p/` | `runtime/prefix_cache` + `inference/prefix/prefix_kv_cache` |
| `mistral5` | `main.hip` (`argv[1]=="mistral5"`) → `mistral5_compute.cpp` (1,474 行) | `mistral5/backend.{h,cpp}` (5,466 行) | `mistral5/state/tp_team.{h,hip}`（ホスト制御＋融合通信カーネル 20+ 本） | `components/prefix/PagedRadixPool` |
| `hy4_flash` | `main.hip` (`argv[1]=="hy4"`) → `hy4_compute.cpp` (698 行) | `hy4_flash/generate.{h,hip}` (3,096 行) | `hy4_flash/{exec/tp_team.h,state/sync.h}` | 独自 KV スロット管理 |
| `inkling2` | `main.hip` (`argv[1]=="inkling2"`) → `inkling2_compute.cpp` (91 行) | `inkling2/backend.cpp` (`IInferenceBackend`) | 単一 GPU | なし |

---

## 2. 設計仕様

### 2-1. 本番要件を完備した単一実行契約 `IModelRunner`（`include/shelf/engine/model_runner.h`）

呼び出し粒度は「1 ステップ（1 バッチの Prefill チャンク / Decode / Verify / Draft）」とし、層ループやカーネル発射の内側には一切仮想関数を置かない。マルチ GPU（TP）時はモデル自身がランク別ワーカー＋ランク別ストリームで並列実行できる契約とする。

```cpp
namespace shelf::engine {

struct MultimodalPayload;

struct BatchSamplingView {
    const scheduling::SamplingConfig* per_seq_configs = nullptr;
    const uint32_t* const* per_seq_grammar_bitmasks = nullptr; // nullable
    const uint64_t* per_seq_rng_seeds = nullptr;               // Gumbel-Max 結合用
    uint32_t num_seqs = 0;
    bool allow_fused_gpu_sampling = true;
};

struct StepBatch {
    const uint32_t* slot_ids = nullptr;        // アクティブシーケンスのスロット ID 配列
    const int32_t* token_ids = nullptr;        // 入力トークン列（パック済み）
    const uint32_t* positions = nullptr;       // 各トークンの位置 ID
    const uint32_t* seq_offsets = nullptr;     // 各シーケンスの開始オフセット（len = num_seqs + 1）
    uint32_t num_seqs = 0;
    uint32_t total_tokens = 0;
    bool is_decode_only = false;
    const BatchSamplingView* sampling = nullptr;      // nullable（logits 取得専用時）
    const MultimodalPayload* mm_payload = nullptr;    // Vision 入力（nullable）
    const void* model_ext_options = nullptr;          // CLEF / Looped 等のモデル固有拡張（nullable）
};

struct TreeVerifySpec {
    const uint32_t* parent_indices = nullptr;  // nullptr なら線形チェイン検証
    uint32_t tree_nodes = 0;
};

struct StepOutput {
    float* logits_device = nullptr;            // already_sampled == false 時の出力（rank 0 またはホスト統合済み）
    int32_t* sampled_tokens_host = nullptr;    // already_sampled == true 時の確定トークン ID
    uint32_t num_output_rows = 0;
    bool already_sampled = false;
};

struct CommitPlan {
    const uint32_t* slot_ids = nullptr;
    const uint32_t* accepted_draft_counts = nullptr; // 各シーケンスの受理下書き数（0..K）
    const uint32_t* new_seq_lengths = nullptr;       // 確定後の有効系列長
    uint32_t num_seqs = 0;
};

struct RunnerCapabilities {
    bool supports_speculative_decode = false;
    bool supports_tree_verify = false;
    bool supports_fused_sampling = false;
    bool supports_prefix_state_snapshot = false;
    bool supports_multimodal = false;
    uint32_t max_tp_size = 1;
};

class IModelRunner {
public:
    virtual ~IModelRunner() = default;

    // 1. 静的メタデータ・能力・必要状態宣言（初期化時のみ）
    virtual const models::ModelRuntimeInfo& runtime_info() const noexcept = 0;
    virtual RunnerCapabilities capabilities() const noexcept = 0;
    virtual std::vector<inference::state::StateSlotSpec> state_specs() const = 0;

    // 2. ライフサイクル・リソース束縛（TP ランク数とデバイス一覧を含む）
    virtual Status bind_resources(
        inference::state::OpaqueStatePool* state_pool,
        tp::P2pRingGroup* p2p_ring,
        std::span<const int> devices) = 0;
    virtual Status shutdown() noexcept = 0;

    // 3. 1 ステップ推論実行（TP 時は内部のランク別ストリームで並列実行）
    virtual Status forward_step(
        const StepBatch& batch,
        StepOutput& output) = 0;

    // 4. Speculative Decode 契約（オプション：提案・検証・確定/ロールバック）
    virtual Status draft_propose(
        const StepBatch& batch,
        uint32_t num_draft_tokens,
        int32_t* out_draft_tokens_host) {
        (void)batch; (void)num_draft_tokens; (void)out_draft_tokens_host;
        return Status::unimplemented("no built-in drafter");
    }

    virtual Status verify_batch(
        const StepBatch& batch,
        const TreeVerifySpec* tree,
        StepOutput& output) {
        (void)tree;
        return forward_step(batch, output);
    }

    virtual Status commit_or_rollback(const CommitPlan& plan) {
        (void)plan;
        return Status::make_ok();
    }

    // 5. Prefix Cache 用：KV ページ以外のモデル固有状態（GDP / GDN / QSA / PLE / SWA）の退避・復元
    virtual Status export_slot_state(uint32_t slot_id, std::vector<uint8_t>& out_blob) {
        (void)slot_id; out_blob.clear();
        return Status::make_ok();
    }

    virtual Status import_slot_state(uint32_t slot_id, std::span<const uint8_t> blob) {
        (void)slot_id; (void)blob;
        return Status::make_ok();
    }
};

}
```

### 2-2. `SHELF_HY4_ONLY=ON` 互換の CMake ターゲット分離と `ModelRegistry`

```text
shelf_engine_core (軽量・モデル非依存・shelf_runtime 非依存)
  ├── IModelRunner, ModelRegistry, BatchScheduler, PrefixManager, ServeController
  ├── engine/tp/p2p_ring (components/tp 上の P2P 細粒度リング確保・バリア世代・abort 管理)
  └── 依存: shelf_core, shelf_gpu, shelf_io, shelf_components (sampling, prefix, tp, spec), shelf_opaque_state

shelf-compute (SHELF_HY4_ONLY=ON 時):
  links: shelf_engine_core + shelf_hy4_model (HY4Runner のみ登録)

shelf-compute (通常ビルド時):
  links: shelf_engine_core + shelf_engine_standard (全 8 ファミリー登録)
```

- これにより、`hy4_compute.cpp` を廃止して単一 `shelf-compute` へ統合した後も、`-DSHELF_HY4_ONLY=ON` ビルドが `shelf_runtime` や他モデルを一切引きずらない超軽量ビルドのまま維持される。

### 2-3. 共通サーブ 3 基盤の統一と線引き

| 共通基盤 | 新配置 | 統合される旧実装 | モデル側に意図的に残す対象（性能契約） |
| --- | --- | --- | --- |
| **BatchScheduler & ServeLoop** | `include/shelf/engine/scheduler/`<br>`src/shelf/engine/scheduler/` | `ContinuousBatcher` + `ServeController` + `mistral5/backend.{h,cpp}` のスケジューラ部 + `hy4_flash/generate.{h,hip}` のループ部 | GPU-MCU 常駐実行ループ投入（`qwen4`）・HIP Graph キャプチャ区間・融合 GPU サンプリング高速経路 |
| **P2pRingGroup（TP ホスト＆リング基盤）** | `include/shelf/engine/tp/`<br>`src/shelf/engine/tp/` | `runtime/tp/` のホスト/リング管理部 + `mistral5/state/tp_team.{h,hip}` のホスト/リング管理部 + `hy4_flash/{exec/tp_team.h,state/sync.h}` | **`mistral5` の融合通信カーネル 20+ 本（`models/mistral5/kernels/p2p_fused.hip` へ分離維持）**、`components/gpu_mcu/p2p/` のデバイス常駐インライン P2P |
| **PrefixManager** | `components/prefix/`（`PagedRadixPool` 中核）＋ `engine/scheduler/prefix_manager.{h,cpp}` | `runtime/prefix_cache.{h,cpp}` + `inference/prefix/prefix_kv_cache.{h,cpp}` | モデル固有状態（GDP / GDN / QSA / PLE / SWA）の退避・復元実体（`export_slot_state` / `import_slot_state` 経由で接続） |

---

## 3. ファイル単位の移管・変更・削除マッピング表

| 現パス | 処置・新パス | 備考 |
| --- | --- | --- |
| `include/shelf/runtime/inference_backend.h`<br>`include/shelf/models/backend_factory.h` | **削除**（`IModelRunner` + `ModelRegistry` へ置換） | Step 1 で残していた `inkling2` も `Inkling2Runner` へ移行して完全廃止 |
| `src/apps/compute/mistral5_compute.cpp` (1,474 行)<br>`src/apps/compute/mistral5_serve_request.h` (127 行)<br>`src/apps/compute/hy4_compute.cpp` (698 行)<br>`src/apps/compute/inkling2_compute.cpp` (91 行) | **削除** | 単一 `stdio_server.hip` / `single_request.hip` が `shelf_engine_core` 経由で全モデルを処理 |
| `src/apps/compute/main.hip` | `hy4` / `mistral5` / `inkling2` の `argv[1]` モデル分岐を削除 | `classify_model_dir()` による自動判別へ統一（必要なら旧サブコマンドは共通経路への薄い警告フォールバックのみ） |
| `src/apps/server/shelf_server.py` | モデル別サブコマンド分岐（`mistral5`, `hy4`, `inkling2`）を削除し、単一 `shelf-compute` 起動＋共通 stdio JSONL プロトコルへ統一 | `tests/server/` 全テストの互換性を維持 |
| `src/shelf/models/mistral5/backend.{h,cpp}` (5,466 行) | モデル固有の重みロード・レイヤー実行のみ `models/mistral5/runner.{h,hip}`（`Mistral5Runner : public IModelRunner`）へ縮約し、重複スケジューラ・リクエスト管理・ホストサンプリングループを削除 | 融合サンプリング高速経路は `already_sampled = true` で維持 |
| `src/shelf/models/mistral5/state/tp_team.{h,hip}` (3,724 行) | ホスト制御・P2P リング確保・バリア管理を `engine/tp/p2p_ring` へ委譲し、**モデル固有融合通信カーネル 20+ 本は `models/mistral5/kernels/p2p_fused.{h,hip}` へ分離維持** | Launch 数・帯域・ビット一致を 100% 維持 |
| `src/shelf/models/hy4_flash/generate.{h,hip}` | `models/hy4_flash/runner.{h,hip}`（`Hy4Runner : public IModelRunner`）へ縮約し、重複生成ループを削除 | `SHELF_HY4_ONLY=ON` 互換維持 |
| `include/shelf/models/hy4_flash/{exec/tp_team.h,state/sync.h}` | `engine/tp/p2p_ring` へ統合し削除 | |
| `src/shelf/models/inkling2/backend.cpp` | `models/inkling2/runner.{h,cpp}`（`Inkling2Runner : public IModelRunner`）へ置換 | |
| `include/shelf/runtime/prefix_cache.h`, `src/shelf/runtime/prefix_cache.cpp`<br>`include/shelf/inference/prefix/prefix_kv_cache.h`, `src/shelf/inference/prefix/prefix_kv_cache.cpp` | **削除**し、`components/prefix/paged_radix_pool.h` + `engine/scheduler/prefix_manager.{h,cpp}` へ一本化 | 3 系統 → 1 系統 |
| `include/shelf/runtime/continuous_batcher.{h,cpp}`<br>`include/shelf/engine/serve.{h,hip}` | `engine/scheduler/batch_scheduler.{h,hip}` + `engine/serve_controller.{h,hip}` へ統合整理 | 1 系統のスケジューラ＋1 系統のサーブ制御器 |
| `src/apps/bench/{tg,pp,batch,quality,suite}.hip` | `hy4_flash/generate.h` 等の直接呼び出しを `IModelRunner` / `ModelRegistry` 経由へ追従 | `shelf-bench` 全サブコマンド互換維持 |

---

## 4. 同時更新が必須のツール・境界テスト・文書一覧

| ファイル | 更新内容 |
| --- | --- |
| `cmake/targets.cmake`<br>`cmake/apps.cmake` | 1. `shelf_engine_core`（`SHELF_HY4_ONLY` ガードより前に定義）と `shelf_engine_standard` を分離<br>2. `shelf-compute` から `mistral5_compute.cpp`, `hy4_compute.cpp`, `inkling2_compute.cpp` を削除<br>3. `SHELF_HY4_ONLY=ON` で `shelf-compute` が `shelf_engine_core` + `shelf_hy4_model` のみリンクすることを検証 |
| `tools/check_kernel_spills.py` | `src/shelf/models/mistral5/state/tp_team.hip` → `src/shelf/models/mistral5/kernels/p2p_fused.hip` へキー更新 |
| `tests/unit/test_architecture_boundaries.cpp`<br>`tests/unit/architecture/target_graph.cpp` | 以下の静的禁止ルールを追加:<br>1. `src/apps/compute/` で `shelf/models/{mistral5,hy4_flash,inkling2,qwen35,qwen4,plamo3,hunyuan_dense}` の直接 include を禁止（`shelf_engine_core` と `model_classification.h` のみ参照）<br>2. `shelf_engine_core` から `shelf_runtime`・`shelf_models` へのリンクを `forbidden_edges` に追加<br>3. `include/shelf/runtime/inference_backend.h`・`runtime/prefix_cache.h`・`inference/prefix/prefix_kv_cache.h` が存在しないことを検証 |
| `tests/server/*.py` | `shelf_server.py` の単一プロトコル起動で既存サーバー回帰テスト全本が PASS することを確認 |
| `docs/developer/architecture.md`<br>`docs/user/README.md`<br>`README.md` / `README.en.md` | 単一 CLI 起動方式と `IModelRunner` による新規モデル追加手順を更新 |

---

## 5. 実装小工程と検証手順

| 小工程 | 作業内容 | 完了状態（Gate） |
| --- | --- | --- |
| **S4-1** | `shelf_engine_core`（`IModelRunner` 完全版 + `ModelRegistry`）新設＋既存標準モデル群（`qwen35`, `qwen4`, `plamo3`, `hunyuan_dense`, `muse_glimmer`）を `LegacyGraphModelRunner` としてラップ登録 | 既存全モデルが `IModelRunner` 経由で動作し、全 CPU/GPU テスト PASS |
| **S4-2** | `engine/tp/p2p_ring.{h,cpp}` 統一＋`mistral5/state/tp_team.hip` を「ホスト/リング制御（共通委譲）」と「融合通信カーネル（`models/mistral5/kernels/p2p_fused.hip`）」に分離＋`hy4_flash` 独自 TP ホスト制御を置換削除 | TP 単体テスト・マルチ GPU 数値一致・融合カーネル Launch 数＆帯域の非退行を確認 |
| **S4-3** | `components/prefix/`（`PagedRadixPool`）ベースの単一 `PrefixManager` 確立（`export_slot_state`/`import_slot_state` 接続）＋旧 `prefix_cache` 2 系統削除 | Prefix Cache ヒット率・数値決定性・メモリリークなし |
| **S4-4** | `Inkling2Runner` → `Hy4Runner` → `Mistral5Runner` の順に `IModelRunner` 実装へ移行し、`ContinuousBatcher` + `ServeController` を単一 `BatchScheduler` へ統合＋`apps/bench/` 追従 | 全 8 ファミリーが単一 `BatchScheduler` 上で動作 |
| **S4-5** | `mistral5_compute.cpp`, `hy4_compute.cpp`, `inkling2_compute.cpp`, `main.hip` モデル分岐, `shelf_server.py` モデル分岐, `IInferenceBackend` 削除＋境界テスト・ドキュメント更新 | `apps/compute/` からモデル固有 include 0 件、`SHELF_HY4_ONLY=ON` 含む全ビルド・全サーバーテスト PASS |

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
ctest --test-dir build -L '^cpu$' -L '^required$' --output-on-failure
pytest tests/python
pytest tests/unit/test_server_*.py
git diff --check
```

GPU 環境がある場合は以下を追加実行し、全モデルのサーブ回帰・スループット・マルチ GPU TP を検証する:
```bash
CTEST_PARALLEL_LEVEL=1 python3 tests/run_required_acceptance.py --build-dir build
python3 tests/server/run_server_regression.py --build-dir build
```
