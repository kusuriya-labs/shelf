# Gate 9-G / 9-H 受入記録 — 文書整合と GPU / HIP Graph OFF 検証

- 実施日: 2025-12-05
- 基点 commit: `2b40c9ed`（G9-C / G9-E）
- build: `build-gate9`（HIP Graph ON）、`build-gate9-nograph`（OFF）

## 1. G9-G: 文書・tools・README の参照整合

`docs/`, `docs/user/`, `docs/developer/`, `README*.md`, `AGENTS.md`, `tools/` を
旧 path / namespace / target で検索した。

### 1.1 修正したもの

**`docs/developer/qwen35moe.md`** が旧独立 family の記述を保持していた。

| 項目 | 旧 | 新 |
|---|---|---|
| namespace | `shelf::qwen35moe` | `shelf::qwen35::moe` |
| headers | `include/shelf/models/qwen35moe/` | `include/shelf/models/qwen35/moe/` |
| sources | `src/shelf/models/qwen35moe/` | `src/shelf/models/qwen35/moe/` |
| CMake target | `shelf_qwen35moe` | 独立 target なし（`shelf_qwen35` の source list） |
| コード例の path | `models/qwen35moe/weights/...` | `models/qwen35/moe/weights/...` |

**`docs/developer/architecture.md`** の builder 名を現行へ更新した。

- `qwen35::build_model_definition`
- `qwen35::build_tp_rank_model` / `qwen35::build_pipeline_stage_model`
- `qwen35::moe::build_tp_rank_model` / `qwen35::moe::build_model_definition`（対称）

`docs/developer/{runtime,qwen35}.md` の `models/qwen35/runtime/` 参照も
`shelf/runtime/` / `shelf/inference/execution/` へ直した（G9-A で実施済み、本 Gate で確認）。

### 1.2 意図的に残したもの

以下は実装の path ではなく、checkpoint 種別の呼称または維持対象の識別子である。

| 文字列 | 残した理由 |
|---|---|
| `qwen35moe` / `qwen4exp` / `qwen4moe`（docs/user 内） | モデル種別の呼称。CLI flag / env var の説明で利用者が見る名前 |
| `tests/fixtures/qwen35moe/` | 実在する fixture。`test_moe_layer_e2e` が参照 |
| `tools/moe_layer_oracle_fixture.py` の `--out-dir` 既定値 | fixture 生成先。テストと一致させる必要がある |
| `test_qwen35moe_*` test 名 | ガイド §5.2 で「原則維持」 |
| `validate_qwen35moe_weights` / `load_qwen35moe_weights` / `Qwen35MoeModelWeights` | 現行の公開 symbol 名 |
| `qwen3_5_moe`（`model_type`） | checkpoint identity |

### 1.3 tools / CLI 文書

```text
$ python3 tools/gen_cli_docs.py --check --sources cpp --build-dir build-gate9
cli docs are in sync
```

`tools/` に旧 family / 旧 target の参照は無い（fixture の path のみ）。

## 2. G9-H: GPU / HIP Graph OFF 検証

### 2.1 GPU2 / GPU4（HIP Graph ON、`build-gate9`）

| label | passed | skipped | failed |
|---|---:|---:|---:|
| `gpu2` | 4 | 3 | 1（`test_qwen4exp_load`、worktree に `models/` が無い） |
| `gpu4` | 1 | 0 | 0 |

`test_qwen4exp_load` は環境変数で checkpoint を渡すと rc=0。

```text
SHELF_QWEN4EXP_MODEL_DIR=.../Qwen3.8-Flash-Next-EXL3-INT8-3.05bpw
→ rc=0, "EXL3 expert TP rejects an unaligned N/K split"
```

### 2.2 HIP Graph OFF（`build-gate9-nograph`）

```bash
cmake -S . -B build-gate9-nograph -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSHELF_ROCM_ROOT=... -DCMAKE_PREFIX_PATH=... \
  -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DSHELF_BUILD_TESTS=ON -DSHELF_HIP_GRAPH=OFF
cmake --build build-gate9-nograph --parallel 16
```

| 項目 | 結果 |
|---|---|
| configure / build | 856/856 成功（rc=0） |
| error | 0 |
| warning | 8（既存の `hipError_t` nodiscard / `post_create` / 未使用引数） |
| `SHELF_HIP_GRAPH` define | 0 件（`compile_commands.json` で確認、OFF が有効） |
| `test_architecture_boundaries` | passed=3541, failed=0 |
| CPU suite | 172 passed / 1 skip / 1 failed（`test_fp8_kernel_spill_contract`、base でも失敗） |

### 2.3 実 checkpoint の ON / OFF 比較

Qwen3.8-27B-EXL3-INT8-4bpw、16 token。

| 項目 | HIP Graph ON | HIP Graph OFF |
|---|---|---|
| ARENA_USED_GB | 30.983 | 30.983 |
| KV_POOL_RESERVED_BYTES | 18541969408 | 18541969408 |
| DECODE_TOKENS_PER_SEC | 32.87 | 32.23 |
| GENERATED_IDS | 16 token | **同一** |

DFlash2（`--dflash2-model-dir`）も OFF で動作した。

| 項目 | OFF |
|---|---|
| DFLASH2_ACCEPTED_DRAFTS | 2 |
| DECODE_TOKENS_PER_SEC | 29.07 |
| GENERATED_IDS | ON と同一 |

ON / OFF で token と memory plan が一致し、decode 速度は OFF が約 2% 低い
（Graph replay を使わないため）。これは既存の設計どおりで、構造変更による差ではない。

## 3. 検証まとめ

| 項目 | 結果 |
|---|---|
| `build-gate9`（ON） CPU / GPU1 / GPU2 / GPU4 | G9-A/H で確認済み |
| `build-gate9-nograph`（OFF） build / CPU / 境界 | PASS |
| 実 checkpoint ON / OFF | token・arena・KV 一致 |
| DFlash2 OFF | PASS（token 一致） |
| CLI docs sync | in sync |
| docs 旧実装参照 | 0（model 種別名と fixture のみ残存） |
| `test_architecture_boundaries` | passed=3541 failed=0 |

## 4. 未検証

- MTP 実 checkpoint の投機実行（VRAM 不足で BLOCKED、G8-E から継続）。
- multi-request / mixed batch、cancel / 部分失敗の drain。
- 各 state の commit 後 state と逐次 Decode reference の全方式比較。
- serve（`shelf-server`）経由の protocol 検証。
- Gate 5 failure injection、Gate 6-H 未検証項目。
- 命名統合 2 件（`build_moe_model_definition` / `build_qwen4exp_model_definition`）は
  Gate 10 で確定。

## 5. 判定

docs/developer の旧 family path / namespace / target 記述を現行実装に合わせ、
意図的に残す文字列（model 種別名、fixture path、test 名、identity）を区別して記録した。
G9-H として GPU2 / GPU4 suite と HIP Graph OFF build・CPU suite・実 checkpoint を
検証した。ON / OFF で token と memory plan が一致し、DFlash2 も OFF で動作した。
G9-G / G9-H の範囲は PASS。MTP 実 checkpoint と multi-request / cancel が未検証のため
Gate 9 全体は **未検証**。
