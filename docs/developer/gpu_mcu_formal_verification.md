# GPU-MCU 形式検証（Lean 4 Stage A）

`formal/gpu_mcu/` は、GPU-MCU ランタイムにおけるデッドロック・周回判定破綻・協調起動競合・kernarg ABI 衝突を **CPU-only・Mathlib 非依存** で機械検証するための Lean 4 証明ライブラリおよび Verified Plan/ABI Checker（`shelf-mcu-cert`）である。

---

## 1. 構成と設計方針

- **ツールチェーン**: `leanprover/lean4:v4.36.0`（`formal/gpu_mcu/lean-toolchain` に固定）
- **依存関係**: **Mathlib 不使用**（コア Lean 4 の `Init` / `Std` / `Lean.Data.Json` のみ）。クリーンビルドは CPU 単体で数秒〜十数秒で完了する。
- **衛生・公理規約**:
  - `sorry` = 0、`admit` = 0、`native_decide` = 0、カスタム `axiom` = 0。
  - 全公開定理の依存公理は Lean 4 標準 3 公理 `{propext, Classical.choice, Quot.sound}` のみ（`Lean.ofReduceBool` や `_native.*` も禁止）。
  - `ShelfMcu/AxiomAudit.lean` が `lake build` 内で `Lean.collectAxioms` を自動実行し、違反があればビルド自体を失敗させる。さらに `tools/check_lean_hygiene.py --axioms` が `ShelfMcu/` 配下の全公開定理を自動抽出して `#print axioms` で独立検査する。

### ディレクトリ構成

| パス | 役割 |
|---|---|
| `formal/gpu_mcu/lean-toolchain` | Lean バージョン固定（`leanprover/lean4:v4.36.0`） |
| `formal/gpu_mcu/lakefile.toml` | ライブラリ `ShelfMcu` とネイティブ CLI `shelf-mcu-cert` の定義 |
| `formal/gpu_mcu/ShelfMcu/Constants.lean` | `include/shelf/runtime/gpu_mcu/` と 1 対 1 対応する ABI・上限定数 |
| `formal/gpu_mcu/ShelfMcu/AqlRingSafety.lean` | AQL リング状態機械のデッドロック不在・停止後書込み禁止・終了前 Doorbell 0 保証 |
| `formal/gpu_mcu/ShelfMcu/WraparoundArith.lean` | 32-bit 外部完了番号周回および 64-bit `chain_counter` 半周比較の厳密証明 |
| `formal/gpu_mcu/ShelfMcu/CuPartitionCoop.lean` | RDNA4 WGP 分割・協調起動上限・R9700 `124 < 128` 競合検出・64-CU WGP ペアマスク |
| `formal/gpu_mcu/ShelfMcu/PlanAndAbiChecker.lean` | 実行可能検証器 `checkPlan` と健全性定理 `checkPlan_sound` |
| `formal/gpu_mcu/ShelfMcu/AxiomAudit.lean` | `lake build` 統合型 `collectAxioms` 監査ゲート |
| `formal/gpu_mcu/Main.lean` | ネイティブ実行ファイル `shelf-mcu-cert` の CLI エントリポイント |
| `formal/gpu_mcu/fixtures/` | 正例プラン（Qwen4-35B MTP 相当）および A-376 バグ再現負例 JSON |
| `tools/check_lean_hygiene.py` | 静的禁止構文検査＋全公開定理 `#print axioms` 監査スクリプト |
| `tests/unit/test_gpu_mcu_lean_verify.py` | 定数ドリフト照合・衛生検査・`shelf-mcu-cert` 統合テスト（CPU-only） |

---

## 2. 使い方（CPU-only）

### 2.1 Lean 証明ビルドとネイティブ検証器生成

```bash
cd formal/gpu_mcu
lake build
```

`lake build` は全定理の型検査、`ShelfMcu.AxiomAudit` による全 40 定理の公理監査、およびネイティブ実行ファイル `.lake/build/bin/shelf-mcu-cert` の生成を一括実行する。

### 2.2 衛生・公理監査ゲート

```bash
# 静的検査のみ（lean/lake 未導入環境でも実行可能）
python3 tools/check_lean_hygiene.py

# 全公開定理のカーネル公理監査（lake が必要）
python3 tools/check_lean_hygiene.py --axioms --verbose
```

### 2.3 `shelf-mcu-cert` によるプラン JSON 検証

```bash
# 単一プラン JSON を検証（標準入力の場合は `-`）
./formal/gpu_mcu/.lake/build/bin/shelf-mcu-cert verify formal/gpu_mcu/fixtures/qwen4_35b_mtp_k2_valid.json

# 複数プランを一括検証
./formal/gpu_mcu/.lake/build/bin/shelf-mcu-cert verify-batch formal/gpu_mcu/fixtures/qwen4_35b_mtp_*.json

# Lean 側の ABI 定数を JSON 出力
./formal/gpu_mcu/.lake/build/bin/shelf-mcu-cert constants
```

終了コード:
- `0`: プラン検証合格（`checkPlan_sound` により `PlanSafe` が保証される）
- `1`: 契約違反による拒否（`REJECTED ...` を標準エラー出力）
- `2`: JSON パースエラーまたは引数不正

### 2.4 テスト実行と CMake / CTest 統合

```bash
# 静的チェック＋C++↔Lean 定数ドリフト照合のみ（lean/lake 不要）
python3 tests/unit/test_gpu_mcu_lean_verify.py --static-only

# フル検証（lake build + 公理監査 + フィクスチャ全件）
python3 tests/unit/test_gpu_mcu_lean_verify.py --require-lake
# または pytest
pytest tests/unit/test_gpu_mcu_lean_verify.py
```

`cmake/tests.cmake` での登録方針:
- `test_gpu_mcu_lean_static`（`LABELS "cpu;required"`）: 常に登録。`lean`/`lake` 未導入環境でも Python のみで静的衛生と C++↔Lean 定数一致を検証する。
- `test_gpu_mcu_lean_verify`（`LABELS "cpu;formal"`）: `find_program(SHELF_LAKE_EXECUTABLE lake ...)` で `lake` が検出された環境でのみオプショナル登録。`lean`/`lake` が無いビルド環境を一切破壊しない。

---

## 3. 主要定理一覧と A-376 バグクラスとの対応

全 40 件の公開定理が `ShelfMcu.AxiomAudit` および `tools/check_lean_hygiene.py --axioms` で常時検証される。

| モジュール | 対象バグクラス（A-376） | 主要定理 |
|---|---|---|
| `Constants` | C++ ヘッダ定数との不整合 | `mcuChainRecOffset_aligned`, `mcuChainSlotMinStride_eq`, `aqlKernargSlotStride_le_chainRecOffset_implies_input_lt` |
| `AqlRingSafety` | `queue_ahead_depth > ring_cap` デッドロック（High #6）、停止後パケット書込み、未通知 Doorbell 残存 | `ringStep_preserves_wellFormed`, `ring_no_deadlock_if_depth_le_cap`, `ring_global_progress`, `ring_depth_gt_cap_counterexample`, `ring_unflushed_doorbell_deadlock_counterexample`, `no_normal_write_after_stop`, `no_ahead_write_after_stop`, `stopped_forbids_all_writes_reachable`, `done_requires_zero_pending_doorbell` |
| `WraparoundArith` | 32-bit 外部完了番号の `<` 周回破綻（Med #7）、64-bit 連鎖カウンタ周回判定 | `epoch32_lt_fails_at_wraparound`, `epoch32_eq_wrap_safe`, `epoch32_ne_for_nonzero_delta`, `mcuChainPending_eq_not_reached`, `chain64_pending_before_target`, `chain64_reached_at_or_after_target`, `chain64_wrap_boundary_concrete`, `mcuChainPendingBV_iff_ge_half` |
| `CuPartitionCoop` | 1 WGP 隔離下の 128 ブロック協調起動デッドロック（High #1） | `checkCoopLaunch_iff_safe`, `coop_launch_unsafe_of_gt_cap`, `partition_cu_conservation`, `r9700_worker_cap_eq_124`, `r9700_coop_128_violates_safety`, `r9700_coop_124_is_safe`, `r9700_masks_valid` |
| `PlanAndAbiChecker` | プラン全体・`kernarg [0, 384)` vs `McuChainRec [384, 416)` 衝突・`barrier=0` 連鎖保存・ノード数 `> 16384` | `checkPlan_sound`, `checkPlan_chain_wraparound_sound`, `checkPlan_kernarg_intervals_disjoint`, `checkPlan_rejects_a376_queue_ahead_overflow`, `checkPlan_rejects_a376_kernarg_392_collision`, `checkPlan_rejects_a376_r9700_coop_128`, `checkPlan_rejects_a376_barrier0_without_chain` |

---

## 4. TCB（Trusted Computing Base：信頼境界）

### 機械証明で保証する範囲（Verified）
- `AqlRingSafety` 状態機械における `queue_ahead_depth <= ring_cap` ＋事前 Doorbell フラッシュ下のデッドロック不在、停止遷移後の通常・先読み双方のパケット書込み禁止、`done` 発行前の未通知 Doorbell ゼロ保証。
- `WraparoundArith` における 32-bit 等値比較および 64-bit `(done - target) < 2^63`（`mcu_chain_pending`）の周回跨ぎ正当性。
- `CuPartitionCoop` における協調起動ブロック上限および R9700 (`32 - 1 = 31 WGP × 4 = 124 < 128`) の反例検出。
- `PlanAndAbiChecker.checkPlan_sound` による、受理プランの 5 大不変条件（キュー深さ、ノード数 `≤ 16384`、`kernarg` vs `McuChainRec` 非衝突、協調起動容量、`barrier=0` 連鎖カウンタ保存＋64-bit 周回安全域）の健全性。

### 信頼境界（TCB — 最小化対象）
1. **Lean 4 カーネル (`v4.36.0`) および標準 3 公理** `{propext, Classical.choice, Quot.sound}`。
2. **Lean 4 コンパイラおよび `Main.lean` の JSON パーサ**（`Lean.Data.Json` から `PlanSpec` への変換部。`checkPlan` の健全性自体はカーネル証明済み）。
3. **C++ ランタイム実装と形式モデルの対応（Refinement Gap）**:
   - 定数（`kMcuChainRecOffset=384`, `sizeof(McuChainRec)=32`, `kMcuMaxNodes=16384` 等）は `tests/unit/test_gpu_mcu_lean_verify.py` が C++ 実ヘッダと Lean 定義／`shelf-mcu-cert constants` 出力を自動照合することでドリフトを防止する。

### 明示的な範囲外（Non-Goals）
- AMDGPU LLVM コンパイラのコード生成正当性および GPU シリコンの弱メモリモデル（`__ATOMIC_RELEASE`/`ACQUIRE`, `s_dcache_inv` のハードウェア動作）。これらは GPU 実機テスト（`test_gpu_mcu_scalar_cache.hip` 等）で担保する。
- 浮動小数点・量子化計算の数値パリティおよび KLD 品質評価。
