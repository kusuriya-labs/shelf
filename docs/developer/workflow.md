# 開発・検証・計測ワークフロー

本ドキュメントは、Shelf の変更を安全かつ再現性高く進めるための**標準的な開発・検証・計測プレイブック**である。
テスト一覧・GPU 予約・品質ゲートの詳細は [testing.md](testing.md)、カーネル最適化の個別手順は [kernel_optimization_and_fusion.md](kernel_optimization_and_fusion.md)、GPU-MCU の形式検証仕様は [gpu_mcu_formal_verification.md](gpu_mcu_formal_verification.md)、計測原則の正本は [../perf/methodology.md](../perf/methodology.md) を参照する。

## 必須の安全線（Must）と推奨プラクティス（Recommended）

本ドキュメントでは、すべての変更で必ず守るべき契約（**Must**）と、品質・再現性・作業効率を高めるための任意の指針（**Recommended**）を明確に分ける。

- **必須の安全線（Must）**
  - Release ビルドで警告を増やさず、対象範囲の `required` テスト（`tests/run_required_acceptance.py`）を通過すること（required acceptance では skip も失敗として扱う）。
  - 全製品 GPU カーネルで `tools/check_kernel_spills.py` が `spill == 0`、`private == 0`、`uses_dynamic_stack == false` を満たすこと。
  - GPU-MCU / 協調メガカーネル変更時は `scripts/check_mcu_hsaco_static_safety.py` と CPU 事前防御ゲートを通過し、新規の協調・常駐 AQL テストへ `RESOURCE_LOCK qwen4_megakernel` を付与すること。
  - テストのしきい値緩和やスキップで通さないこと。
  - CLI オプション変更時は `tools/gen_cli_docs.py` で `docs/user/` のオプション表を同期し、既定ポリシーに影響する最適化後は [default_policies.md](default_policies.md) を確認・同期すること。
- **推奨プラクティス（Recommended・任意）**
  - GPU 実機へ投入する前に CPU-First の静的検査・単体テスト・サニタイザーで不具合を落とすこと。
  - 同一 GPU 実機での交互測定（ABAB）とウォームアップ分離で性能を比較すること。
  - 実装とは独立したコンテキストによるクロス監査を取り入れること。

---

## 1. 変更種別ごとの推奨ゲート表

変更内容に応じて、最低限通すべきゲートと推奨検証を選択する。

| 変更種別 | 必須ゲート（Must） | 推奨検証（Recommended） |
| --- | --- | --- |
| **ドキュメントのみ** | 相対リンク・アンカー切れなし、CLI フラグ・環境変数・スクリプトパスの実在確認、`git diff --check` | 変更した手順・コマンドの再現確認 |
| **CPU ロジック**（CLI / スケジューラー / サーバー / 量子化器等） | Release ビルド + `ctest -L '^cpu$' -L '^required$'` + 該当 Python テスト（`pytest tests/python` 等）。CLI 変更時は `tools/gen_cli_docs.py --build-dir build --check` | 境界処理・状態機械変更時の ASan + UBSan + LSan 実行、`tests/server/run_server_regression.py`（サーバー変更時） |
| **GPU カーネル・量子化** | Release ビルド + `tools/check_kernel_spills.py --build-dir build` + `tests/run_required_acceptance.py`（単一 GPU の `ctest -L '^gpu1$'` は `-j 1`） | 変更前の `rocprofv3` 律速確認、実機交互測定（ABAB）、`scripts/check_real_model_kld_smoke.py` / `shelf-bench quality`、既定値見直し（[default_policies.md](default_policies.md)） |
| **GPU-MCU・協調カーネル** | 上記 GPU ゲートに加え、`scripts/check_mcu_hsaco_static_safety.py`（`--build-dir` および `--binary`）、CPU 事前防御ゲート（`test_gpu_mcu_fsm_fault_injection_cpu` / `test_gpu_mcu_bounds_fuzz_cpu` / `test_gpu_mcu_policy_cpu` / `test_mcu_hsaco_static_safety`）、新規 GPU テストへの `RESOURCE_LOCK qwen4_megakernel` 付与 | ASan + UBSan 単独ビルド検証、`formal/gpu_mcu/` 契約変更時の Lean 4 形式検証、`scripts/check_real_model_kld_smoke.py --mode quality+compute` |
| **投機デコード**（MTP / DFlash2 / DFly2 / N-gram） | Release ビルド + `tools/check_kernel_spills.py` + `tests/run_required_acceptance.py` + 関連する回帰試験（ロールバック・状態整合） | 実モデルでの `ms/round`・受理回数（`accepted`）・平均受理長（`tok/round`）・`tok/s` のセット記録、出力 ID 一致・KLD 確認、終了時リーク `(0, 0, 0)` 確認 |

---

## 2. CPU-First 検証順序（GPU 投入前にバグを落とす）

GPU 実機でのハングや長時間のデバッグを避けるため、以下の順序で CPU 側から段階的に不具合を落とすことを推奨する。

### ステップ 1: Release ビルド（0 warning・`ccache` 推奨）

ビルド要件と ROCm 設定の詳細は [../user/build.md](../user/build.md) を参照。再ビルド時間を短縮するため、`ccache` の利用を推奨する。

```bash
export ROCM_PATH="$(rocm-sdk path --root)"

cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
  -DCMAKE_HIP_COMPILER_LAUNCHER=ccache \
  -DSHELF_ROCM_ROOT="${ROCM_PATH}" \
  -DCMAKE_PREFIX_PATH="${ROCM_PATH}" \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT="${ROCM_PATH}" \
  -DCMAKE_HIP_ARCHITECTURES=gfx1201
cmake --build build --parallel
```

### ステップ 2: カーネル ISA 資源検査（`tools/check_kernel_spills.py`）

全製品カーネルについて `VGPR` / `SGPR` スピル、`private_segment_fixed_size`、`uses_dynamic_stack` がすべて `0` / `false` であることを確認する。特に GPU-MCU Verify や協調メガカーネルでは VGPR 予算（RDNA4 の割り当て単位と同時常駐上限）を厳守する。

```bash
python3 tools/check_kernel_spills.py --build-dir build
```

### ステップ 3: GPU-MCU / 協調 ELF 静的安全性検査（MCU 変更時）

GPU-MCU の HSACO や協調メガカーネルを変更した場合は、実機実行前に同時常駐 CTA 数・VGPR 上限・非一様バリア不在・ポーリングループ脱出エッジを静的に検査する。詳細は [testing.md](testing.md#gpu-mcu-の完全-cpu-事前防御ゲート) を参照。

```bash
python3 scripts/check_mcu_hsaco_static_safety.py --build-dir build
python3 scripts/check_mcu_hsaco_static_safety.py --binary build/shelf-bench
pytest -v tests/python/test_check_mcu_hsaco_static_safety.py
```

### ステップ 4: CPU 単体テスト・Python テスト

```bash
ctest --test-dir build -L '^cpu$' --output-on-failure
pytest tests/python
```

### ステップ 5: サニタイザー検証（FSM / メモリ境界変更時・Recommended）

GPU-MCU の FSM ライフサイクル、引数・スクラッチ境界計算、パーサーやバッファ管理を変更した場合は、ASan + UBSan + LSan（`-fsanitize=address,undefined -fno-sanitize-recover=all`、`ASAN_OPTIONS=detect_leaks=1:abort_on_error=1:halt_on_error=1`、`UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1`）でエラー 0 件を確認する。具体的な対象と手順は [testing.md](testing.md#gpu-mcu-の完全-cpu-事前防御ゲート) を参照。

### ステップ 6: Lean 4 形式検証（`formal/` 該当変更時）

`formal/gpu_mcu/` の契約や対応する計画生成ロジックを変更した場合は、CPU のみで証明の健全性とフィクスチャ検証を通す。コマンド全体の正本は [gpu_mcu_formal_verification.md](gpu_mcu_formal_verification.md#実行手順) を参照。

```bash
(cd formal/gpu_mcu && lake clean && lake build)
python3 tools/check_lean_hygiene.py --axioms --verbose
pytest tests/unit/test_gpu_mcu_lean_verify.py
```

### ステップ 7: GPU 実機テスト（CPU ゲート通過後）

CPU 側の検査がすべて通った後に GPU テストを実行する。単一 GPU 上の `gpu1` スイートは **`-j 1` を厳守**する（[セクション 5](#5-既知の落とし穴地雷チェックリスト) を参照）。

```bash
ctest --test-dir build -L '^gpu1$' -j 1 --output-on-failure
python3 tests/run_required_acceptance.py --build-dir build
```

---

## 3. 性能・品質計測で見るべき数値セット

測定原則の正本は [../perf/methodology.md](../perf/methodology.md)、現在の基準値は [../perf/current.md](../perf/current.md) にある。ここでは日常的な開発判断で見落とさないための必須セットをまとめる。

### 速度比較の基本原則（Recommended）

- **同一 GPU 実機での交互測定（ABAB）**: baseline と candidate を交互に計測し、個体差・温度ドリフト・クロック遷移の影響を相殺する（cross-GPU 比較は行わない）。
- **ウォームアップ分離と他プロセス隔離**: 初回実行のクロック立ち上がりを除外し、`1 GPU = 1 bench process` を守る（共有ホストでは `flock` 等で排他ロックを取る）。
- **1 モデルロードでの集約計測**: 条件ごとの比較は `shelf-bench suite` にまとめて実行し、ロード時間の揺らぎや手間を減らす（[../user/bench.md](../user/bench.md#suite)）。

### 投機デコード（MTP / DFlash2 / DFly2 / N-gram）の評価セット

投機デコードの変更では **`tok/s` 単体で採否を判断しない**。純粋なカーネル時間短縮と、受理長の変動や出力トークン列の分岐を切り分けるため、以下の 4 指標を必ずセットで記録する。

| 指標 | 確認する意味 |
| --- | --- |
| **`ms/round`** | ドラフト＋検証 1 ラウンドあたりの純粋な実行時間（カーネル最適化の直接効果） |
| **受理回数（`accepted`）** | 検証を通過したドラフトトークン総数（ドラフト品質・整合性の確認） |
| **平均受理長（`tok/round` = `emitted/round`）** | 1 ラウンドあたりの平均出力トークン数（受理長の変化による見かけの `tok/s` 増減を切り分け） |
| **`tok/s`** | エンドツーエンドの生成スループット |

### 品質・メモリ健全性の確認セット

- **同一入力 KLD / Top-1 一致率**: `scripts/check_real_model_kld_smoke.py`（[testing.md](testing.md#実モデル同一入力-kld--ロジットパリティスモークゲート)）や `shelf-bench quality` / `tools/quality_gate.py`（[testing.md](testing.md#quality-regression)）で、基準経路に対する分布乖離（`mean_kld` / `max_kld`）・Top-1 一致率・貪欲生成 ID 一致を確認する。
- **終了時リソースリーク `(0, 0, 0)`**: 推論終了時に KV ページ・シーケンス・GDN 状態の残留使用数が `(0, 0, 0)` に戻っていることを確認する。

### カーネル最適化着手前のプロファイル確認

カーネルの書き換えに入る前に、`rocprofv3` によるカーネルトレースと静的バイトモデルで、対象 GPU の理論メモリ帯域（例: Radeon AI PRO R9700 は GDDR6 公称 **640 GB/s**）に対する実効帯域効率と全体時間に占める割合（share）を確認する。律速分類（DRAM 帯域 / L3・pass / レイテンシ・並列不足 / launch）と有効な最適化レバーの選定は [kernel_optimization_and_fusion.md](kernel_optimization_and_fusion.md#2-律速の-4-分類) に従う。

最適化により Verify / AllReduce / Megakernel / KV / Prefix Cache 等の性能バランスが変わった場合は、[default_policies.md](default_policies.md) を確認し、既定ポリシーの再評価結果を記録する。

---

## 4. 独立クロス監査の推奨パターン

大規模な実装変更や低レベルな GPU カーネル・並行制御の変更では、**実装を行ったコンテキストとは独立した別のコンテキスト**（可能であれば異なるレビュー視点・異なるエージェントまたは別のレビュアー）でゼロトラスト監査を行うワークフローを推奨する。

1. **実装フェーズ**: 設計・実装に加え、CPU-First 検証と代表的な実機スクリーニングを完了させ、変更意図・根拠・実測ログを簡潔にまとめる。
2. **独立監査フェーズ**:
   - 実装側の前提や報告を鵜呑みにせず、差分・境界条件・エラー経路・リソース解放・ドキュメント整合を一次ソースから検証する。
   - **指摘して差し戻すだけで終わらせず**、発見した不具合や軽微なテスト・文書・コードの不備はその場で直接修正し、再ビルドと最終バイナリによる一括検証まで完了させる。
3. **最終確認**: 修正後の差分・検証結果・未検証条件（ある場合）を明示して統合する。

---

## 5. 既知の落とし穴（地雷チェックリスト）

- **単一 GPU の `ctest -L '^gpu1$'` は必ず `-j 1` で実行する**
  - 協調メガカーネル試験と常駐 AQL / GPU-MCU 試験が同一 GPU 上で同時に走ると、グリッド同期や WGP 常駐の競合でハングする恐れがある。
  - 新規に協調カーネルまたは常駐 AQL を使う GPU テストを追加する場合は、`cmake/tests.cmake` で必ず `PROPERTIES RESOURCE_LOCK qwen4_megakernel` を付与する（[testing.md](testing.md#qwen4-35b-のメガカーネル試験)）。
- **テストしきい値の緩和・スキップでのパスは禁止**
  - `required` テストで一時的な失敗を許容値緩和や条件スキップで隠してはならない。`tests/run_required_acceptance.py` では exit 77（skip）も失敗として扱われる。
- **GPU 負荷実行中の SMU メトリクス取得を避ける**
  - 高負荷実行中に `rocm-smi` / `amd-smi metric` / `gpu_metrics` をポーリングすると SMU 応答不能による異常終了を起こすことがある。温度計測は必ず負荷の**直前と直後のみ** `amd-smi metric -t` で行う（[testing.md](testing.md#gpu-負荷をかけている間の監視制約)）。
- **CLI オプション表は手編集しない**
  - `docs/user/` のオプション表は `tools/gen_cli_docs.py --build-dir build` が正本である。CLI を変更したら必ず再生成し、`test_cli_docs_sync` を通す（[testing.md](testing.md#cli-option-表の同期)）。
- **診断フラグ付きの実行時間を性能値にしない**
  - `SHELF_OP_DUMP=1` や `SHELF_POISON_WORKSPACE_7F=1` 等のデバッグ設定を有効にした計測値は性能比較に使わない（[kernel_optimization_and_fusion.md](kernel_optimization_and_fusion.md#時間計測の禁則)）。
- **standalone マイクロベンチだけで E2E を断定しない**
  - L3 キャッシュ再利用で順位が反転しうるため、最終的な採否は実モデルの交互 E2E 測定で確定する。

---

## 関連ドキュメント

- [testing.md](testing.md) — `required` / `optional` / `quality` / `server regression`・GPU-MCU CPU 事前防御ゲート・KLD スモークゲート
- [kernel_optimization_and_fusion.md](kernel_optimization_and_fusion.md) — RDNA4 カーネル最適化・VGPR 予算・律速分類・融合ルール
- [gpu_mcu_formal_verification.md](gpu_mcu_formal_verification.md) — GPU-MCU の Lean 4 形式検証（Stage A / B / C）
- [default_policies.md](default_policies.md) — モデル系統 × GPU 数 × 並列構成ごとの既定ポリシー正本表
- [../perf/methodology.md](../perf/methodology.md) — 性能測定原則・4 トラック統一ベンチマーク仕様
