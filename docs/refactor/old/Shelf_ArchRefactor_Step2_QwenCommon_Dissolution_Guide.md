# Shelf ArchRefactor Step 2 — `qwen_backbone`・`qwen_hybrid` の解体とモデル独立化（設計書兼手順書）

- 上位方針: [Shelf_Directory_Architecture_Guide.md](Shelf_Directory_Architecture_Guide.md) / [shelf.html](shelf.html)
- 前提: **Step 1（死んだ地層の撤去と `kernels/` 逆依存切断）完了済み**であること
- 対象ブランチ / 作業形態: Step 1 マージ後の `refactor_engine` から `<repo>/.worktrees/arch-step2` を作成して作業する

---

## 0. 目的・スコープ・非目標

### 目的
`models/common/qwen_backbone`（4,159 行）および `models/common/qwen_hybrid`（2,036 行）の計 6,195 行は、**特定モデル（主に Qwen4 または Qwen3.5）専用のモデル構造・設定・Lowering を誤って共通層に押し込んだもの**である。さらに `QwenHybridConfig` が `IModelInstance`・`LoadedModel`・`tp_rank_model.h`・`compute_session.hip`・`apps/bench/` にまで浸透し、無関係な `Plamo3Instance`・`HunyuanDenseInstance`・`MuseGlimmerInstance` にダミーの `QwenHybridConfig hybrid_` を捏造させている。

Step 2 では以下 4 点を達成し、「実際に複数モデルが共有するモデル構造非依存の最小部品のみ `models/common/` に残し、モデル構造そのものは各 `models/<family>/` が完結所有する」原則を確立する。

1. **`IModelInstance`・`LoadedModel`・`tp_rank_model.h`・`engine/`・`apps/bench/` から `QwenHybridConfig` 依存を完全撤去する**（`ModelRuntimeInfo` とモデル非依存メソッドへ置換）
2. **`qwen_backbone/`（4,159 行）を解体する**:
   - 単一ファミリー専用（73.1%）の `ple/`・`hyper_connection/`・`qsa/` を `models/qwen4/` へ吸収
   - `qwen35` 専用の `block_lowering.h`・`block_geometry.h` を `models/qwen35/` へ吸収
   - 汎用数学・ヘルパー（`rope/profile.{h,cpp}`, `weight_slot.{h,cpp}`）のみ `models/common/` へ昇格
3. **`qwen_hybrid/`（2,036 行）を解体し、`shelf_qwen_hybrid`・`shelf_qwen_backbone` CMake ターゲットを廃止する**:
   - 実際に `qwen35`・`qwen4` 双方が共有しているモデル構造非依存の I/O・TP 分割部品（`looped_adapter_io.{h,cpp}`, `tensor_partition.{h,cpp}` の純粋スライス計算）は重複コピーせず `models/common/` へ最小抽出する
   - Qwen3.5 固有・Qwen4 固有の Config・Weight 型・Validator はそれぞれ `models/qwen35/` と `models/qwen4/` へ独立所有させる
   - `tests/unit/architecture/target_graph.cpp` の `shelf_qwen35 -> shelf_qwen_hybrid` 強制リンク制約を撤去し、`shelf_qwen35` と `shelf_qwen4` の相互禁止エッジを追加する
4. **ダミー `QwenHybridConfig` メンバー（`Plamo3Instance`, `HunyuanDenseInstance`, `MuseGlimmerInstance`）を全削除する**

### 非目標（Step 2 でやらないこと）
- `PrimitiveGraph` / `Executor` の廃止（Step 5）※ Step 2 では Lowering ファイルの所有先を各モデル配下へ戻すにとどめ、既存の実行経路と数値決定性をそのまま維持する
- 不透明状態アリーナ基盤の整備（Step 3）
- `IModelRunner` によるサーブ統合（Step 4）

---

## 1. 現状の正確な実態（`e90f9ccf` 時点）

### 1-1. `qwen_backbone/`（21 ファイル・4,159 行）の利用実態

| サブモジュール | ファイル（合計行数） | 実際の利用者 | 帰属判定 |
| --- | --- | --- | --- |
| `ple/` | `ple/{table,geometry,input,lowering}.h`, `ple/{table,input,lowering}.cpp` (**2,421 行**) | **100% `qwen4` のみ** | `models/qwen4/ple/` へ移管 |
| `hyper_connection/` | `hyper_connection/lowering.{h,cpp}` (**235 行**) | **100% `qwen4` のみ** | `models/qwen4/hyper_connection/` へ移管 |
| `qsa/` | `qsa/indexer_lowering.h` (**183 行**) | **100% `qwen4` のみ** | `models/qwen4/qsa/` へ移管 |
| `block_lowering.h`<br>`block_geometry.h` | 2 ファイル (**202 行**) | **100% `qwen35` のみ** | `models/qwen35/model/` へ移管 |
| `gdn/` | `gdn/{geometry,lowering}.h` (**285 行**) | `qwen35`, `qwen4`（各モデルのブロック構成に密結合） | `qwen35/model/` と `qwen4/model/` へ必要部分のみ帰属（共有強制を解除） |
| `gated_attention/` | `gated_attention/{geometry,lowering}.h` (**283 行**) | `qwen35`, `qwen4` | 同上（各ファミリーで明示所有） |
| `head_lowering.h` | 1 ファイル (**112 行**) | `qwen35`, `qwen4` | 同上（`lm_head` 構築を各ファミリーへ帰属） |
| `rope/profile.{h,cpp}` | 2 ファイル (**339 行**) | 複数モデル（RoPE 周波数テーブル計算、モデル構造非依存） | **`models/common/rope_profile.{h,cpp}`** へ昇格 |
| `weight_slot.{h,cpp}` | 2 ファイル (**99 行**) | `plamo3`, `hunyuan_dense`, `muse_glimmer`, `qwen35`, `qwen4`（`make_weight_slot()` ヘルパー） | **`models/common/weight_slot.{h,cpp}`** へ昇格 |

### 1-2. `qwen_hybrid/`（18 ファイル・2,036 行）の利用実態

実コードでは `qwen35` だけでなく `qwen4` も **12 ファイル**から `qwen_hybrid/` を参照している。無駄なコピペ肥大を防ぐため、「実共有かつモデル構造非依存の純粋部品」と「モデル固有設定・構造」を明確に仕分ける。

| ファイル群 | 合計行数 | 実際の利用者・役割 | 帰属判定 |
| --- | --- | --- | --- |
| `looped_adapter_io.{h,cpp}` | 405 行 | **`qwen35` と `qwen4`（`qwen4/model/looped_adapter_types.h`, `alesha_v3`）の双方**が利用する Looped アダプタファイル I/O | **`models/common/looped_adapter_io.{h,cpp}`** へ昇格（モデル構造非依存の I/O のみ維持しコピー肥大を回避） |
| `tensor_partition.{h,cpp}`<br>`tensor_parallel_context.{h,cpp}` | 約 420 行 | `qwen35`・`qwen4` の双方が利用する TP スライス分割計算・コンテキスト構築 | モデル構造非依存の純粋 TP 分割ヘルパーのみ **`models/common/tensor_partition.{h,cpp}`** へ最小抽出し、Qwen 固有層名マッピングは各モデルへ帰属 |
| `config.{h,cpp}`, `text_config.{h,cpp}`, `layer_weights.h`, `model_weights.h`, `gdn_state_layout.h`, `mtp_draft_geometry.h` | 720 行 | `qwen35`・`qwen4` のモデル構造・設定定義 | `models/qwen35/{config,weights}/` へ移管し、`qwen4` は自身の `Qwen4Config` / `Qwen4LayerWeights` / `Qwen4GdnStateLayout` を直接所有する（`qwen35` と共有しない） |
| `weight_loader.{h,cpp}`, `weight_validation.{h,cpp}` | 約 490 行 | Qwen ハイブリッド層の Safetensors ロードと不変条件検証 | FFN 非依存の層ロード共通関数は `shelf_weights`（または `models/common/layer_weight_loader`）へ最小化するか、`qwen35/weights/` と `qwen4/weights/` へそれぞれ独立所有させ、`qwen_hybrid/` を廃止 |

### 1-3. `QwenHybridConfig` の共通インターフェース汚染箇所（実コード全量）

| ファイル・行 | 現状コード・参照フィールド | 置換方針 |
| --- | --- | --- |
| `include/shelf/models/model_descriptor.h:122` | `virtual const shelf::qwen_hybrid::QwenHybridConfig& hybrid_config() const noexcept = 0;` | `virtual const ModelRuntimeInfo& runtime_info() const noexcept = 0;` へ置換 |
| `include/shelf/models/loaded_model.h:68` | `hybrid_config()` | `runtime_info()` へ置換 |
| `include/shelf/models/tp_rank_model.h:38` | `rank_hybrid_config(...)` | `rank_runtime_info(...)`（`const ModelRuntimeInfo*`）へ置換 |
| `src/shelf/models/model_descriptor.cpp:1234,1333,1432` | `Plamo3Instance`, `HunyuanDenseInstance`, `MuseGlimmerInstance` のダミー `QwenHybridConfig hybrid_` | **全削除**し、各モデルの正確な `ModelRuntimeInfo` を返却 |
| `src/shelf/engine/serve.hip` / `speculation.hip` / `compute_session.hip:409-410,480,576,733,760,769,1924` | `stop_tokens`（複数 EOS ID）, `vocab_size`, `hidden_size`, `num_key_value_heads`, `attention_head_dim` 等 | すべて `ModelRuntimeInfo` のフィールドへ直接置換 |
| `src/shelf/engine/compute_session.hip:425-426` | `text_config.linear_num_key_heads`, `text_config.linear_num_value_heads`（GDN 状態見積もり専用） | **`ModelRuntimeInfo` へ入れない**。`IModelInstance` にモデル非依存の `virtual std::size_t extra_state_bytes_per_slot(uint32_t tp_size) const noexcept`（または `describe_state_footprint(...)`）を追加し、GDN 計算をモデル実装側へ押し戻す |
| `src/apps/bench/{tg,pp,batch,quality}.hip` | `model.hybrid_config()`, `rank_hybrid_config(...)` | `model.runtime_info()` / `rank_runtime_info(...)` へ置換（GDN 固有ベンチ計測部のみ明示的に対象モデル設定を参照） |

---

## 2. 設計仕様

### 2-1. モデル中立 `ModelRuntimeInfo`（`QwenHybridConfig` 代替 POD）

`include/shelf/models/model_runtime_info.h` を新設し、`IModelInstance::hybrid_config()` を **`virtual const ModelRuntimeInfo& runtime_info() const noexcept = 0;`** へ置換する。

```cpp
namespace shelf::models {

struct ModelRuntimeInfo {
    uint32_t vocab_size = 0;
    uint32_t hidden_size = 0;
    uint32_t num_layers = 0;
    uint32_t num_full_attention_layers = 0;
    uint32_t max_position_embeddings = 0;
    uint32_t num_attention_heads = 0;
    uint32_t num_kv_heads = 0;
    uint32_t head_dim = 0;
    uint32_t page_size = 16;
    uint32_t mtp_num_heads = 0;
    scheduling::StopTokens stop_tokens{};
    bool supports_prefix_cache = true;
    bool supports_hip_graph = false;
    bool has_recurrent_state = false;
};

}
```

- `stop_tokens`（複数 EOS ID 対応の `scheduling::StopTokens`）を正式に含め、`serve.hip`・`speculation.hip`・`compute_session.hip` の全停止判定を無劣化で置換する。
- Qwen 固有フィールド（`linear_num_key_heads`, `linear_num_value_heads`, `gdn_*`, `ple_*`, `qsa_*`, `hyper_connection_*` 等）は **一切 `ModelRuntimeInfo` に入れない**。

### 2-2. `models/common/` の最終構成（最小・モデル構造非依存）

解体後、`include/shelf/models/common/` および `src/shelf/models/common/` に残るものは以下のみとする:
- `model_identity.{h,cpp}`（checkpoint identity allowlist gate）
- `emitter.h`, `geometry_check.h`（Step 5 のグラフ退役まで維持）
- `moe/expert_cache.{h,cpp}`（`shelf_moe`、family 中立の expert residency cache）
- `rope_profile.{h,cpp}`（RoPE 周波数・スケーリング純粋数学）
- `weight_slot.{h,cpp}`（`make_weight_slot()` ヘルパー）
- `looped_adapter_io.{h,cpp}`（モデル非依存 Looped アダプタ I/O）
- `tensor_partition.{h,cpp}`（モデル非依存 TP スライス計算）

`models/common/qwen_backbone/` および `models/common/qwen_hybrid/` ディレクトリは **完全削除**する。

### 2-3. `models/qwen35/` と `models/qwen4/` の完全独立化
- `shelf_qwen35` と `shelf_qwen4` は互いにリンクしない（`target_graph.cpp` で相互禁止エッジを追加）。
- `models/qwen4/` は `ple/`, `hyper_connection/`, `qsa/` を自身の直下に所有し、`models/qwen35/` は GDN + GatedAttention を自身の配下に所有する。

---

## 3. ファイル単位の移管・変更・削除マッピング表

| 現パス | 新パス / 処置 | 所属 CMake ターゲット |
| --- | --- | --- |
| `{include,src}/shelf/models/common/qwen_backbone/ple/*` | `{include,src}/shelf/models/qwen4/ple/*` | `shelf_qwen4` |
| `{include,src}/shelf/models/common/qwen_backbone/hyper_connection/*` | `{include,src}/shelf/models/qwen4/hyper_connection/*` | `shelf_qwen4` |
| `include/shelf/models/common/qwen_backbone/qsa/indexer_lowering.h` | `include/shelf/models/qwen4/qsa/indexer_lowering.h` | `shelf_qwen4` |
| `include/shelf/models/common/qwen_backbone/{block_lowering,block_geometry}.h` | `include/shelf/models/qwen35/model/{block_lowering,block_geometry}.h` | `shelf_qwen35` |
| `include/shelf/models/common/qwen_backbone/{gdn,gated_attention,head_lowering}*` | `models/qwen35/model/` へ移管。`qwen4` が利用する部分は `models/qwen4/model/` へ独立配置 | `shelf_qwen35` / `shelf_qwen4` |
| `{include,src}/shelf/models/common/qwen_backbone/rope/profile.*` | `{include,src}/shelf/models/common/rope_profile.*` | `shelf_model_common` |
| `{include,src}/shelf/models/common/qwen_backbone/weight_slot.*` | `{include,src}/shelf/models/common/weight_slot.*` | `shelf_model_common` |
| `{include,src}/shelf/models/common/qwen_hybrid/looped_adapter_io.*` | `{include,src}/shelf/models/common/looped_adapter_io.*` | `shelf_model_common` |
| `{include,src}/shelf/models/common/qwen_hybrid/tensor_partition.*`（純粋スライス部） | `{include,src}/shelf/models/common/tensor_partition.*` | `shelf_model_common` |
| `{include,src}/shelf/models/common/qwen_hybrid/{config,text_config,layer_weights,model_weights,gdn_state_layout,mtp_draft_geometry,weight_loader,weight_validation,tensor_parallel_context}.*` | `models/qwen35/{config,weights}/` へ移管。`qwen4` 参照部は `models/qwen4/{config,weights}/` へ独立配置し、`models/common/qwen_hybrid/` を削除 | `shelf_qwen35` / `shelf_qwen4` |
| `include/shelf/models/{model_descriptor,loaded_model,tp_rank_model}.h`<br>`src/shelf/models/{model_descriptor,tp_rank_model,model_info}.cpp` | `hybrid_config()` / `rank_hybrid_config()` を削除し、`runtime_info()`（`ModelRuntimeInfo`）および状態見積もりメソッドへ置換。`Plamo3`・`HunyuanDense`・`MuseGlimmer` のダミー `hybrid_` を削除 | `shelf_models` |
| `src/shelf/engine/{compute_session,serve,speculation}.hip`<br>`src/apps/bench/{tg,pp,batch,quality}.hip` | `hybrid_config()` / `rank_hybrid_config()` 参照を `runtime_info()` へ置換（`compute_session.hip:425-426` の GDN 参照は `IModelInstance` メソッドへ委譲） | `shelf_engine` / `shelf-bench` |

---

## 4. 同時更新が必須のツール・境界テスト・文書一覧

| ファイル | 更新内容 |
| --- | --- |
| `cmake/targets.cmake` | 1. `shelf_qwen_backbone` と `shelf_qwen_hybrid` ターゲットを **削除**<br>2. `shelf_model_common` に `rope_profile.cpp`・`weight_slot.cpp`・`looped_adapter_io.cpp`・`tensor_partition.cpp` を登録<br>3. `shelf_qwen4` と `shelf_qwen35` にそれぞれの移管ソースを登録し、リンク先から `shelf_qwen_backbone` / `shelf_qwen_hybrid` を削除 |
| `cmake/tests.cmake` | `shelf_qwen_backbone` / `shelf_qwen_hybrid` を直接リンクしているテストターゲットを `shelf_qwen4`・`shelf_qwen35`・`shelf_model_common` へ変更 |
| `tests/unit/test_architecture_boundaries.cpp`<br>`tests/unit/architecture/source_scan.cpp` | 以下の検証を更新・追加:<br>1. `include/shelf/models/common/qwen_backbone`, `src/shelf/models/common/qwen_backbone`, `include/shelf/models/common/qwen_hybrid`, `src/shelf/models/common/qwen_hybrid` が **存在しないこと**を強制チェック<br>2. `include/shelf/models/common/`・`src/shelf/models/common/` で `qwen`, `Qwen`, `ple_`, `qsa_`, `hyper_connection`, `gdn_` の出現を禁止<br>3. `include/shelf/models/{model_descriptor,loaded_model,tp_rank_model,model_policy}.h`・`src/shelf/engine/` で `QwenHybridConfig` の出現を禁止 |
| `tests/unit/architecture/target_graph.cpp` | 1. 旧 `shelf_qwen_backbone` / `shelf_qwen_hybrid` 関連ルールと `shelf_qwen35 -> shelf_qwen_hybrid` 必須チェックを削除<br>2. `{"shelf_qwen35", "shelf_qwen4"}`・`{"shelf_qwen4", "shelf_qwen35"}` を `forbidden_edges` へ追加<br>3. `shelf_qwen_backbone` / `shelf_qwen_hybrid` ターゲットが `cmake/targets.cmake` に存在しないことを検証 |
| `docs/developer/architecture.md`<br>`docs/developer/qwen35.md`<br>`docs/developer/qwen4exp.md` | `qwen_backbone`・`qwen_hybrid` 廃止後の `models/qwen35/`・`models/qwen4/` 独立構成を反映 |

---

## 5. 実装小工程と検証手順

| 小工程 | 作業内容 | 完了状態（Gate） |
| --- | --- | --- |
| **S2-1** | `ModelRuntimeInfo`（`StopTokens` 含む）導入＋`compute_session.hip:425` の GDN 計算を `IModelInstance` へ押し戻し＋`IModelInstance` / `LoadedModel` / `tp_rank_model` / `engine/` / `apps/bench/` から `hybrid_config()` 撤去＋非 Qwen 3 モデルのダミー `hybrid_` 削除 | `rg "hybrid_config\(" include/ src/` が 0 件。全ビルド・CPU 必須テスト PASS |
| **S2-2** | `qwen_backbone/` 解体（`ple/`, `hyper_connection/`, `qsa/` → `models/qwen4/`、`block_*` → `models/qwen35/`、`rope/profile`・`weight_slot` → `models/common/`）＋ `shelf_qwen_backbone` 削除 | `models/common/qwen_backbone/` が完全消滅。全ビルド・CPU 必須テスト PASS |
| **S2-3** | `qwen_hybrid/` 解体（`looped_adapter_io`・純粋 `tensor_partition` → `models/common/`、その他を `qwen35`・`qwen4` へ独立所有）＋ `shelf_qwen_hybrid` 削除 | `models/common/qwen_hybrid/` が完全消滅。`qwen35` と `qwen4` の相互依存 0 件 |
| **S2-4** | `test_architecture_boundaries.cpp`・`source_scan.cpp`・`target_graph.cpp` 更新＋開発者文書同期 | 境界テスト・全 CPU 必須テスト・Python テスト・`SHELF_HY4_ONLY=ON` ビルドが全件 PASS |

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
git diff --check
```

GPU 環境がある場合は `CTEST_PARALLEL_LEVEL=1 python3 tests/run_required_acceptance.py --build-dir build` を実行し、Qwen3.5 / Qwen4 / PLaMo3 / HunyuanDense / MuseGlimmer の全テスト PASS を確認する。
