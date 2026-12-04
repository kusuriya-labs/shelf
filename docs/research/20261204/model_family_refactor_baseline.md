# Model family 整理 Gate 0 baseline

## 基準

- 基準コミット: `2d5f41436f8cc6c5237fbec988c166370ec3d438`
- 着手時 HEAD: `1e7af9cd0e246e3df5246da8fbbd49e48f05363a`
  （基準からの差分は qwen35moe routed expert の host offload 追加のみ）
- branch: `feature/qwen4-35b-fp8`
- build: Release / Ninja / gfx1201 / `SHELF_BUILD_TESTS=ON`
- ROCm root: `/opt/zen/.venv/lib/python3.12/site-packages/_rocm_sdk_devel`
- test 総数: 304（`ctest -N`）
- 実行環境: RDNA4 1 台（R9700）、GPU はテスト実行時に確保する

## 利用可能 checkpoint

| dir | model_type | family |
| --- | --- | --- |
| `models/Qwen/Qwen3.8-27B` | `qwen3_5` | Qwen3.5 Dense（BF16） |
| `models/kusuriya-labs/Qwen3.8-27B-EXL3-INT8-4bpw` | `qwen3_5` | Qwen3.5 Dense（EXL3） |
| `models/kusuriya-labs/Qwen3.8-27B-DFlash2-EXL3-INT8-4bpw` | `qwen3_5` | Dense + DFlash2 |
| `models/kusuriya-labs/Qwen3.8-Flash-Next-EXL3-INT8-3.05bpw` | `qwen4_exp` | Qwen4Exp |
| `models/Qwen/Qwen4-35B-A3B-FP8` | `qwen4_moe` | Qwen4MoE |
| `models/kusuriya-labs/Hy4-flash-EXL3-INT8-4bpw` | `hy4` 系 | Hy4 |

Qwen3.5 MoE（`qwen3_5_moe`）の実 checkpoint は手元に無い。family の正しさは
`tests/unit/moe_expert_fixture.h` の合成 MXFP4 / EXL3 fixture で検証する。

## 現行構造

- `models/common/qwen_hybrid/` — Qwen35 Dense/MoE が共有する backbone と、
  runtime 再公開 alias (`executor.h`) が混在
- `models/common/qwen4_hybrid/` — Qwen4Exp / Qwen4MoE の共有部
- `models/common/moe/expert_cache.*` — family 中立 expert cache
- `models/qwen35/` — Dense
- `models/qwen35moe/` — MoE（兄弟 family 扱い）
- `models/qwen4exp/` / `models/qwen4moe/` — checkpoint 別 family
- `models/{plamo3,hunyuan_dense,hy4_flash,inkling2}/`

## 現行 CMake target

```text
shelf_qwen_hybrid    -> shelf_weights shelf_io shelf_quant_bundle
shelf_qwen35         -> shelf_dflash2 shelf_qwen_hybrid + ...
shelf_qwen35moe      -> shelf_moe shelf_qwen_hybrid + ...
shelf_moe            -> shelf_core shelf_weights shelf_gpu
shelf_qwen4_hybrid   -> shelf_moe shelf_qwen_hybrid + ...
shelf_qwen4exp       -> shelf_qwen4_hybrid shelf_qwen_hybrid + ...
shelf_qwen4moe       -> shelf_qwen4_hybrid shelf_qwen4exp shelf_qwen35_runtime + ...
shelf_qwen35_runtime -> shelf_dflash2 shelf_mtp shelf_qwen35 + ...
shelf_models         -> shelf_moe 全 family shelf_gpu
```

問題: `shelf_qwen4moe -> shelf_qwen4exp` と `shelf_qwen35_runtime`、
`shelf_mtp -> shelf_qwen_hybrid` など、世代・checkpoint variant をまたぐ link がある。

## baseline の正しさ

`qwen4moe`（EP4）と `qwen4exp`（host expert 384）の greedy 8 token:
`11751,13,561,6511,314,9564,369,19241`（参照と一致）。

Qwen3.5 MoE は fixture の executor 生成 token（bucket 16: `1 5 6`）と、
host offload 有無の一致を確認済み。

## 未取得

- `docs/perf/current.md` の再計測は未実施。Gate 7 の性能受入で条件を固定して測る。
- Qwen3.5 MoE 実 checkpoint の prefill/decode と TP/EP/PP baseline は未取得
  （checkpoint 不在）。
- 304 テストの全 required 実行は各 Gate 完了時に実施する。

## 移行台帳（要約）

| 現行 | 分類 | 移行先 |
| --- | --- | --- |
| `common/qwen_hybrid/executor.h` | runtime 再公開 alias | 削除（呼び出し側を `shelf::runtime` / `shelf::state` へ） |
| `qwen35/runtime/*` の純 alias ヘッダ | alias | 削除（正本 `shelf/runtime/*` へ） |
| `runtime/executor.h` の `QwenHybridConfig*` | 複合責務 | family 非依存 geometry へ |
| `common/qwen_hybrid/*_geometry.h`, `*_lowering.h` | Qwen backbone | `common/qwen_backbone/` |
| `common/qwen4_hybrid/*` | 世代固有 | `qwen4/` と `common/qwen_backbone/` |
| `qwen35moe/` | 同じ世代の MoE | `qwen35/moe/` |
| `qwen4exp/`, `qwen4moe/` | checkpoint variant | `qwen4/`（moe は `qwen4/moe/`） |
| `ModelFamily::{Dense,Moe,Qwen4Exp,Qwen4Moe}` | 世代/FFN/variant 混在 | `ModelFamily` + `FfnKind` + checkpoint adapter |
