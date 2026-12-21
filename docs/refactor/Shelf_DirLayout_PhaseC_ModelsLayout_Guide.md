# Shelf DirLayout Phase C — `models/` 配下の構造正規化

上位方針: [Shelf_Directory_Architecture_Guide.md](Shelf_Directory_Architecture_Guide.md)
前提: [Phase B](Shelf_DirLayout_PhaseB_ComponentsLayer_Guide.md) 完了済みであること。

## 0. 目的とスコープ

`models/` 配下のうち、公開入口と内部実装が 1 フォルダに平置きされている中〜大規模縦切りモデル（`mistral5/`, `hy4_flash/`）を**循環依存ゼロの単方向 DAG** へ整理し、`qwen4/vision/` の配置非対称を解消する。

- `inkling2/`（7 ヘッダ）は小規模モデルのため**フラット構成を正本として維持**し、本 Phase では変更しない。
- `plamo3/`, `hunyuan_dense/`, `muse_glimmer/` の `model/` + `weights/` 構成は本 Phase では変更しない（モデル固有 Megakernel の移動のみ Phase D で行う）。
- すべての対象で `include/shelf/models/<family>/` と `src/shelf/models/<family>/` を 1:1 鏡像とする。
- C++ namespace（`shelf::mistral5`, `shelf::hy4`, `shelf::qwen4`）は維持する。

---

## 1. `mistral5/` の確定移管表（コード分割なし・移動のみで循環ゼロ）

依存方向: **`ルート（外部公開入口） → state/ → config.h`** および **`kernels/ → state/ + config.h`**（`state/` → `kernels/` の逆流ゼロ、`kernels/` 相互依存ゼロ）。

| 区分 | 現状のファイル | 移動先 |
| --- | --- | --- |
| **ルート直下（外部公開入口）** | `config.{h,cpp}`, `cli.h`, `backend.{h,cpp}`, `serve_state.h`, `reference_cpu.{h,cpp}` | **現状維持**（ルート直下） |
| **`state/`**（状態・ロード・TP・グラフ） | `checkpoint.{h,cpp}`<br>`slot_pool.{h,cpp}`<br>`graph.{h,cpp}`<br>`residency.{h,cpp}`<br>`tp_team.{h,hip}` | `models/mistral5/state/checkpoint.{h,cpp}`<br>`models/mistral5/state/slot_pool.{h,cpp}`<br>`models/mistral5/state/graph.{h,cpp}`<br>`models/mistral5/state/residency.{h,cpp}`<br>`models/mistral5/state/tp_team.{h,hip}` |
| **`kernels/`**（モデル固有 GPU 演算） | `ops.{h,hip}`<br>`gdp.{h,hip}`<br>`dsa.{h,hip}`<br>`moe.{h,hip}`<br>`mtp.{h,hip}` | `models/mistral5/kernels/ops.{h,hip}`<br>`models/mistral5/kernels/gdp.{h,hip}`<br>`models/mistral5/kernels/dsa.{h,hip}`<br>`models/mistral5/kernels/moe.{h,hip}`<br>`models/mistral5/kernels/mtp.{h,hip}` |

確認事項:
- `apps/compute/` と `src/shelf/models/model_weights_factory.cpp` が参照しているのは `config.h`, `cli.h`, `backend.h`, `serve_state.h` のみであるため、外部の呼び出しコードは一切変更不要。

---

## 2. `hy4_flash/` の確定移管表（`state/types.h` 抽出で循環ゼロ）

### 2.1 循環解消のための最小分割

現状は `residency.h` → `moe_graph_plan.h` → `linear.h` と `ops.h` → `residency.h` が交差している。これを解消するため、以下を `include/shelf/models/hy4_flash/state/types.h` へ抽出する（型の定義・サイズ・アライメント・POD 契約は一切変更しない）:

- `linear.h` から: `Hy4Route`, `Hy4ExpertBatch`, `Hy4ExpertProjection` など、`moe_graph_plan.h` / `residency.h` が参照する軽量 POD 型
- `moe_graph_plan.h` から: `Hy4MoePlan` および `expert_tile_rows` / `prefill_expert_cap_*` 定数（カーネル関数宣言 `plan_expert_prefill` / `shelf_hy4_expert_prefill` は `kernels/moe_graph_plan.h` に残す）

### 2.2 外部参照の扱い（`apps/bench/suite.hip`, `apps/compute/hy4_compute.cpp`）

現在 `apps/compute/hy4_compute.cpp` が `cli.h`, `generate.h`, `residency.h` を、`apps/bench/suite.hip` が `checkpoint.h`, `generate.h`, `residency.h` を参照している。

- `generate.h`（ルート直下）が既に `residency.h` を include しており、`residency.h` が `checkpoint.h` を include している。
- Phase C では `apps/compute/hy4_compute.cpp` と `apps/bench/suite.hip` の include を `<shelf/models/hy4_flash/generate.h>`（および `cli.h`）経由に揃えることで、**`apps/` からは `hy4_flash/` ルート直下の公開入口（`cli.h`, `backend.h`, `generate.h`）のみを include する**契約を成立させる。

### 2.3 移管マッピング表

依存方向: **`ルート（公開入口） → exec/ → kernels/ → state/ → state/types.h`**（完全単方向 DAG）。

| 区分 | 現状のファイル | 移動先 |
| --- | --- | --- |
| **ルート直下（外部公開入口）** | `cli.h`, `backend.{h,cpp}`, `generate.{h,hip}` | **現状維持**（ルート直下） |
| **`state/`**（データ・状態・同期・グラフ） | （新規抽出）<br>`checkpoint.{h,cpp}`<br>`sync.h`<br>`graph.{h,cpp}`<br>`routes.h`<br>`residency.{h,cpp}`<br>`src/.../slot_pages.h` | `models/hy4_flash/state/types.h`<br>`models/hy4_flash/state/checkpoint.{h,cpp}`<br>`models/hy4_flash/state/sync.h`<br>`models/hy4_flash/state/graph.{h,cpp}`<br>`models/hy4_flash/state/routes.h`<br>`models/hy4_flash/state/residency.{h,cpp}`<br>`src/shelf/models/hy4_flash/state/slot_pages.h` |
| **`kernels/`**（モデル固有 GPU 演算） | `linear.{h,hip}`<br>`moe_graph_plan.h`<br>`ops.{h,hip}`<br>`attention.{h,hip}`<br>`absorbed.{h,hip}`<br>`mla_prefill.{h,hip}`<br>`persistent.{h,hip}`<br>`src/.../{wmma,prefill_wmma,moe,engram}.hip` | `models/hy4_flash/kernels/linear.{h,hip}`<br>`models/hy4_flash/kernels/moe_graph_plan.h`<br>`models/hy4_flash/kernels/ops.{h,hip}`<br>`models/hy4_flash/kernels/attention.{h,hip}`<br>`models/hy4_flash/kernels/absorbed.{h,hip}`<br>`models/hy4_flash/kernels/mla_prefill.{h,hip}`<br>`models/hy4_flash/kernels/persistent.{h,hip}`<br>`src/shelf/models/hy4_flash/kernels/{wmma,prefill_wmma,moe,engram}.hip` |
| **`exec/`**（実行オーケストレーション） | `tp_team.h`<br>`decoder.h`<br>`target.h` | `models/hy4_flash/exec/tp_team.h`<br>`models/hy4_flash/exec/decoder.h`<br>`models/hy4_flash/exec/target.h` |

---

## 3. `qwen4/vision/` の配置対称化

| 現状のファイル | 移動先 | 理由 |
| --- | --- | --- |
| `src/shelf/models/qwen4/vision/vision_encoder.h`<br>`src/shelf/models/qwen4/vision/vision_weights.h` | `include/shelf/models/qwen4/vision/vision_encoder.h`<br>`include/shelf/models/qwen4/vision/vision_weights.h` | `qwen4/clef/` と同じ `include/`・`src/` 分離規約へ統一（`src/shelf/models/vision_encoder.cpp` の `<shelf/models/qwen4/vision/...>` 参照と完全一致） |

---

## 4. 同時更新が必須のハードコードパス・ツール・境界テスト一覧

| ファイル | 更新内容 |
| --- | --- |
| `cmake/targets.cmake` | `shelf_hy4_wmma`, `shelf_hy4_flash`, `shelf_hy4_model`（`SHELF_HY4_ONLY` ガードより前の定義を含む）, `shelf_mistral5_model` の全ソースパスを更新 |
| `tools/check_kernel_spills.py` | `src/shelf/models/mistral5/{ops,gdp,dsa,moe,mtp}.hip` → `kernels/`、`tp_team.hip` → `state/`、`src/shelf/models/hy4_flash/{persistent,prefill_wmma,wmma}.hip` → `kernels/` へ更新 |
| `tests/python/test_mistral5_reference.py` | L45 の `src/shelf/models/mistral5/ops.hip` → `src/shelf/models/mistral5/kernels/ops.hip` |
| `tests/unit/test_architecture_boundaries.cpp` | 以下の静的禁止ルールを追加:<br>1. `src/apps/` から `shelf/models/mistral5/{state,kernels}/` および `shelf/models/hy4_flash/{state,kernels,exec}/` の直接 include 禁止<br>2. `mistral5/state/` → `mistral5/kernels/` 禁止<br>3. `hy4_flash/state/` → `hy4_flash/{kernels,exec}/` 禁止、`hy4_flash/kernels/` → `hy4_flash/exec/` 禁止 |
| `tests/unit/test_mistral5_*.cpp`, `tests/kernels/*hy4*`, `tests/unit/test_hy4_*.cpp` | 単体テストからの内部ヘッダ include パスを新配置へ追従 |
| `docs/developer/architecture.md` | `models/` 構成記述の同期 |

---

## 5. 実装小工程と検証手順

| 小工程 | 作業内容 | 完了状態 |
| --- | --- | --- |
| **PC-1** | `mistral5/` の移管＋`cmake/targets.cmake`・`check_kernel_spills.py`・`test_mistral5_reference.py`・テスト追従 | `mistral5` CPU テスト・スピル検査・Python テストが PASS |
| **PC-2** | `hy4_flash/state/types.h` 抽出と `hy4_flash/` の移管＋`apps/`・`cmake/targets.cmake`・`check_kernel_spills.py`・テスト追従 | 通常ビルドおよび `-DSHELF_HY4_ONLY=ON` ビルド・`hy4` CPU テスト・スピル検査が PASS |
| **PC-3** | `qwen4/vision/*.h` の `include/` 移管＋`test_architecture_boundaries.cpp` 強化＋文書同期 | 全境界テスト・CPU 必須テスト・Python テストが PASS |

```bash
cmake --build build --parallel
cmake -S . -B build-hy4 -DSHELF_HY4_ONLY=ON && cmake --build build-hy4 --parallel
python3 tools/check_kernel_spills.py --build-dir build
python3 tools/analyze_kernel_isa.py resources --build-dir build --sort waterfall --fail-on-waterfall
ctest --test-dir build -L '^cpu$' -L '^required$' --output-on-failure
pytest tests/python
git diff --check
```

GPU 環境がある場合は `CTEST_PARALLEL_LEVEL=1 python3 tests/run_required_acceptance.py --build-dir build` で `mistral5`・`hy4_flash`・`qwen4` の GPU 必須受入 PASS を確認する。
