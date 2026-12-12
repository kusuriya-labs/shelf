# 既定ポリシー正本表（Default Policies）

本ドキュメントは、`shelf` の推論・投機デコード・並列実行における **既定ポリシー値の正本** である。
Verify / AllReduce / Megakernel / KV / Prefix Cache の性能改善を行った際は、本表の既定値・最終チューニング SHA・見直し候補を確認し、再評価が必要かを判断する。

> [!NOTE]
> 本表に記載する SHA と日付は、各既定値が最後にチューニング・確定された時点を追跡する基準契約（ドリフト監査用ベースライン）である。コード上の既定値を変更した場合は本表も同一コミットで同期する。

---

## 1. モデル系統 × GPU 数 × 並列構成ごとの既定値一覧

| モデル系統 | GPU 数 / 構成 | `default_mtp_drafts (K)` | `auto_verify_budget (B)` | `k1_min / ar_min`（既定） | DFlash2 / DFly2 `B` 上限・`K` 上限 | `SHELF_TP_HIP_GRAPH_VERIFY` / Graph 既定 | Megakernel 既定 | 最終チューニング SHA・日付 | 今後の見直し候補 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Qwen4-35B-A3B** (`qwen4`) | **1 GPU** (`TP=1, EP=1`) | `2`（1 層 MTP） | MTP: `64`（ROTG4 かつ Verify MK ON 時、`c >= 33` で自動 AR）<br>BF16 KV / MK OFF 時: `0` | `wide_verify=true`: `17 / 25`（ROTG4 時、`B=64` 予算が優先）<br>`wide_verify=false`: `3 / 7` | DFlash2: `B = min(hw, max_batch, 32)`（最大 `32`）<br>`dflash2_max_drafts = 6`（EXL3/BF16、FP8 MoE は `0`＝無制限）、`verify_draft_cap = 7` | TP Graph: N/A（1 GPU）<br>単一 GPU Verify Graph: `qwen3_5_qsa` の DFlash2 target で既定 ON（`SHELF_GRAPH_VERIFY` で上書き可） | **ON**（`SHELF_QWEN4_35B_MEGAKERNEL=1`・`BATCH=1`・`VERIFY=1`）<br>ROTG4: Decode/Batch/Verify `M <= 64`<br>BF16: Batch `M <= 16`・Verify `M <= 8` | `2e6e1c7b` / `db55ac7a` (2026-12-11)<br>`3b22c66f` (2026-12-06) | DFlash2 自動 `B` 上限の `32 → 64` 再評価（ROTG4 Verify MK `M <= 64` の余力活用） |
| **Qwen4-35B-A3B** (`qwen4`) | **2 GPU** (`TP=2, EP=1`) | `2`（1 層 MTP） | MTP: `0`（`tp_size != 1` ガードで無効） | `wide_verify=false`, `multi_rank_async=true` (`Extended`, `world=2`):<br>`K >= 2`: `17 / 17`<br>`K = 1`: `9 / 9` | DFlash2: `min(hw, max_batch, 32)`（ROTG4 時最大 `32`）、`dflash2_max_drafts = 6` | **ON（既定 `64` 行まで）**<br>`SHELF_TP_HIP_GRAPH=1` | **ON**（2 GPU P2P fine-grained inbox 経由で Decode/Batch/Verify 対象、ROTG4 `M <= 64` / BF16 Batch `M <= 16`・Verify `M <= 8`） | `4e868905` (2026-12-12)<br>`db55ac7a` (2026-12-11)<br>`5b18cfbc` (2026-12-09) | **Qwen4-35B TP2 の `auto_verify_budget = 64` 化**（2 GPU Verify MK `M <= 64` 対応済みだが `tp != 1` で `B=0` のまま） |
| **Qwen4-35B-A3B** (`qwen4`) | **2 GPU** (`TP=1, EP=2`) | `2`（1 層 MTP） | MTP: `64`（ROTG4 時、`ep_size == 2` 許可、`c >= 33` で自動 AR）<br>BF16 KV 時: `0` | `wide_verify=false`, `multi_rank_async=true` (`Extended`, `world=2`):<br>`K >= 2`: `17 / 17`（`B=64` 有効時は予算優先）<br>`K = 1`: `9 / 9` | DFlash2: `min(hw, max_batch, 32)`（ROTG4 時最大 `32`）、`dflash2_max_drafts = 6` | **ON（既定 `64` 行まで）**<br>`axes_overlap_` により TP Segment Graph 経路を使用 | **ON**（`ep2` 分岐＋2 GPU P2P fine-grained inbox、ROTG4 `M <= 64`） | `4e868905` (2026-12-12)<br>`db55ac7a` (2026-12-11) | EP2 vs TP2 の高同時数（`c=8..16`）比較と `B=64` 下での `Concentrate` / `Balanced` 切替点の再確認 |
| **Qwen3.8-Flash-Next** (`qwen4`) | **4 GPU** (`EP=4, TP=1` / `--backbone-tp 2`) | `2`（1 層 MTP） | MTP: `0`（`verify_batch_row_budget = nullptr` かつ `ep_size == 4` で無効） | `wide_verify=false`, `multi_rank_async=true` (`FlashNext`, `world=4`):<br>`K = 2, 3`: `17 / 17`<br>その他 `K`: `4 / 4` | DFlash2: `0`（`hw_verify_row_budget == 0`）、`dflash2_max_drafts = 6`、`verify_draft_cap = 0` | **ON（既定 `64` 行まで）**<br>`SHELF_TP_HIP_GRAPH=1` | **対象外（OFF）**（Flash-Next 永続 MK は `tp_size == 1` または `tp_size == 4` のみ対象） | `4e868905` (2026-12-12)<br>`93a800b7` (2026-12-12) | **Flash-Next 4 GPU の `auto_verify_budget = 64` 化検討**、および `TP=4` 永続 MK との比較・推奨トポロジ見直し |
| **Qwen3.8-Flash-Next** (`qwen4`) | **4 GPU** (`TP=4, EP=1`) | `2`（1 層 MTP） | MTP: `0`（`verify_batch_row_budget = nullptr` かつ `tp_size == 4` で無効） | `wide_verify=false`, `multi_rank_async=true` (`FlashNext`, `world=4`):<br>`K = 2, 3`: `17 / 17`<br>その他 `K`: `4 / 4` | DFlash2: `0`（`hw_verify_row_budget == 0`）、`dflash2_max_drafts = 6`、`verify_draft_cap = 0` | **ON（既定 `64` 行まで）**<br>（MK 対象外 `M > 16` やフォールバック時に適用） | **ON**（`SHELF_FLASHNEXT_MEGAKERNEL=1`・`BATCH=1`・`VERIFY=1`）<br>4-rank P2P (`fg4`) 永続 MK、ROTG4/BF16 とも `M <= 16` | `5f697658` (2026-12-13)<br>`4e868905` (2026-12-12) | **TP4 永続 MK の `M <= 16 → 64` 拡張・`auto_verify_budget` 導入**、日次 4 GPU ベンチ（現在 EP4 のみ計測）への TP4 追加 |
| **Hy4-Flash** (`hy4_flash`) | **4 GPU** (`EP=4` / `TP=4` / `EP=2, TP=2`) | DFly2 既定 `4`（設定可能範囲 `2..5`） | DFly2: `192`（`Hy4GroupedPlan::max_rows`、`c >= 97` で自動 AR） | `default_adaptive_ar_min = 0`（同時数による強制 AR 無効、`SHELF_HY4_DFLY_ADAPTIVE=1` で受理率 EMA による動的 K / AR 切替＋`c > 16` で `K <= 4` クランプ） | DFly2: `B = 192`（`default_dfly2_auto_verify_budget(192)`）、`max_draft_tokens = 5` | TP Segment Graph: N/A<br>専用 HIP Graph: **ON**（`SHELF_HY4_GRAPH=1`・`SHELF_HY4_DRAFT_GRAPH=1`、全 peer P2P かつ `tp in {1,2}` または `tp=4,ep=1`） | なし（専用 HIP Graph + `Hy4GroupedPlan` 融合カーネル、`SHELF_HY4_DFLY_HEAD_SCREEN` は `tp <= 2 \|\| dfly_single_gpu` で既定 ON） | `2e6e1c7b` / `db55ac7a` (2026-12-11)<br>`158af78e` (2026-12-08) | 高同時数（`c=16..32`）での `adaptive_ar_min`・`B=192` 上限（`B=64/96/128` 比較）および `EP4` vs `TP4` トポロジ再評価 |

### 事前充填の通信と MoE

| 設定 | 既定値 | 適用条件 | 最終調整 |
| --- | --- | --- | --- |
| `SHELF_TP_PREFILL_TI8` | `1` | 全方向 P2P、BF16、65 行以上。4 ランクは対称な 2 ペア間で ti8 圧縮、2 ランクは非圧縮。[通信条件](multi-gpu.md) | `af4abb96`（2026-12-13） |
| `SHELF_MOE_DOWN_COMBINE_FUSE` | `1` | [EXL3 grouped の出力領域再利用](quantization.md)と、4 ランクの 2-Shot への MoE 入力融合 | `af4abb96`（2026-12-13） |

### 補足: その他のモデル系統（Qwen3.5 Dense / Qwen3.5 MoE 等）

- `default_mtp_drafts (K)`: `7`（`include/shelf/models/model_descriptor.h:68`）。Qwen4 系統で `mtp_num_hidden_layers != 1` の場合も `7`。
- `auto_verify_budget (B)`: `0`（`verify_batch_row_budget` フック未登録）。
- `k1_min / ar_min`（`AsyncVerifyProfile::Standard`）:
  - 1 GPU（`wide_verify=false`）: `k1_min = 3`, `ar_min = 7`。
  - 複数 GPU（`multi_rank_async=true`）: `world_size >= 4` は `5 / 5`、`world_size < 4` は `K >= 3` で `17 / 17`・`K < 3` で `9 / 9`。
- `dflash2_max_drafts`: `0`（モデル側の上限なし）。

---

## 2. 実装上の参照元（Single Source of Truth）

各既定値は以下のソースファイルで定義されている。既定値を変更する際は該当箇所と本表を必ず同期すること。

- **Verify 行数予算 (`auto_verify_budget`)・自動 AR フォールバック (`B < 2 * active_sessions`)・`SpecBudgetPolicy`**:
  - `src/shelf/runtime/speculative_budget.cpp`（`default_mtp_auto_verify_budget`・`default_dflash2_auto_verify_budget`・`default_dfly2_auto_verify_budget`・`spec_auto_ar_fallback_triggered`）
  - `src/shelf/engine/serve.hip`（`MtpServeContext::wide_verify`・`auto_verify_budget`・`mtp_effective_verify_budget`）
  - `src/shelf/runtime/continuous_batcher.cpp`（DFlash2 予算適用）
  - `src/shelf/models/hy4_flash/generate.hip`（DFly2 `Hy4GroupedPlan::max_rows = 192` 適用）
- **MTP 適応しきい値 (`k1_min` / `ar_min`)・`AsyncVerifyProfile`**:
  - `src/shelf/runtime/mtp/mtp_drafter.cpp`（`mtp_adaptive_drafts`・`SHELF_MTP_ADAPTIVE_K` / `SHELF_MTP_ADAPTIVE_K1_MIN` / `SHELF_MTP_ADAPTIVE_AR_MIN`）
  - `include/shelf/models/qwen4/model/mtp_verify.h`（`mtp_async_verify_profile`: `hidden=2560, layers=48, experts=512, topk=10` を `FlashNext`、他 Qwen4 を `Extended` へ分類）
- **モデル別 MTP / DFlash2 / DFly2 ドラフト長既定値**:
  - `src/shelf/models/model_descriptor.cpp`（`make_qwen4_capabilities`: `default_mtp_drafts`, `dflash2_max_drafts`）
  - `include/shelf/models/hy4_flash/residency.h`・`src/shelf/models/hy4_flash/residency.cpp`（`default_draft_tokens = 4`, `default_adaptive_ar_min = 0`）
- **HIP Graph 既定値**:
  - `src/shelf/runtime/executor.hip`（`tp_segment_graph_enabled`: `SHELF_TP_HIP_GRAPH` 既定 ON、`tp_segment_graph_verify_max_rows`: `SHELF_TP_HIP_GRAPH_VERIFY` 既定 `64`、`default_verify_graph_cache`）
  - `src/shelf/models/qwen4/exp/executor_definition.cpp`（`default_verify_graph_cache = (identity == "qwen3_5_qsa")`）
  - `src/shelf/models/hy4_flash/generate.hip`・`include/shelf/models/hy4_flash/graph.h`（`SHELF_HY4_GRAPH`・`SHELF_HY4_DRAFT_GRAPH`・`graph_topology`）
- **Megakernel 既定値・対象行数上限**:
  - `src/shelf/models/qwen4/exp/executor_definition.cpp`・`src/shelf/models/qwen4/moe/executor_definition.cpp`（`verify_batch_row_budget`・`verify_draft_cap`・`max_decode_graph_requests`）
  - `src/shelf/models/qwen4/model/megakernel_dispatch.hip`（`qwen4_35b_verify_batch_row_budget`・`qwen4_35b_megakernel_eligible`・`kQwen4_35bVerifyMaxM = 64`）
  - `src/shelf/models/qwen4/exp/megakernel_dispatch.hip`（`qwen4_flashnext_megakernel_eligible`・`kQwen4FlashNextVerifyMaxM = 16`）

---

## 3. 環境変数オーバーライド優先順位の要点

- **MTP 適応制御 vs `auto_verify_budget`**:
  - `SHELF_MTP_ADAPTIVE_K=0`、または `SHELF_MTP_ADAPTIVE_K1_MIN` / `SHELF_MTP_ADAPTIVE_AR_MIN` を明示指定した場合、`mtp_effective_verify_budget()` は `0` を返し、自動 `auto_verify_budget` は無効化される（明示 `--spec-verify-budget` 指定時はそちらを優先）。
- **TP Segment Graph Verify**:
  - `SHELF_TP_HIP_GRAPH_VERIFY` 未設定時は `64` 行まで ON。`0` で無効、`0` 以外の非空文字列で上限解除（`UINT32_MAX`）。
- **Hy4-Flash DFly2**:
  - `--spec-verify-budget` または `--spec-budget-policy`（`auto` 以外）を明示指定した場合、`adaptive_ar_min` は `0` として扱われ予算制御が優先される。

---

## 4. Prefix Cache / KV-Tier・マルチターンベンチ既定値

| 項目 | 既定値 | 参照元 | 備考 |
| :--- | :--- | :--- | :--- |
| `--prefix-cache-save-interval` | 4,096 トークン（`0` で定期保存を停止） | [保存と保持の条件](prefix_cache.md)・`0bb08b7e`（2026-12-13） | 長文でのホスト使用量、保存時のコピー量、分岐後に再計算するトークン数を併せて見直す |
| `shelf-bench multi-turn --mtp` | **OFF**（`--mtp` / `--mtp-drafts N` 指定時のみ ON、`N` 省略時はモデルの `default_mtp_drafts`） | `src/apps/bench/kv_tier_common.h`・`src/apps/bench/multi_turn.hip` | 既存 AR ベンチ CLI 互換を維持。MTP ドラフト長（Qwen4-35B-A3B `K=2`）・`auto_verify_budget`（`B=64`）は第 1 節の正本値から変更なし |
| `ColdPageCodec` バッチ上限（`PrefixCache` 経由） | `256` ページ／回（2 スロット非同期ステージング） | `src/shelf/runtime/prefix_cache.cpp`・`src/shelf/inference/state/cold_page_codec.hip` | `kv-tier` L2/L3 オフロード・復元での GPU パック／アンパックと D2H/H2D を二重バッファ化 |
| `KvTierAdapter` pinned 転送バッファ | 2 スロット × 最大 `32 MiB`（遅延確保・復元間再利用、`shutdown()` で解放） | `src/shelf/runtime/kv_tier_adapter.cpp` | 復元ごとのページング可能一時バッファ確保と二重 `lookup_prefix` を排除 |
| MTP Prefix Cache 併用時 `MtpSnapshotCache` 上限 | 最大 256 件かつ保存データ合計 1 GiB | `src/shelf/engine/serve.hip`・`src/shelf/runtime/mtp/mtp_drafter.cpp` | KV リング、隠れ状態、トークン列の合計で判定する。件数か容量が上限を超えると、最後の参照が古いものから削除する |
| RotG4 L2 ホスト KV 併用時の Prefix Cache 定期保存 | `prefix_cache_->save_interval()`（既定 `16384` トークン）を維持（従来抑止を解除） | `src/shelf/runtime/continuous_batcher.cpp`・`src/shelf/inference/prefix/prefix_kv_cache.cpp` | VRAM→Host マイグレーション・アイドル降格により階層 KV 下でも定期保存・L1/L2/L3 復元が安全に同時稼働するため既定間隔へ統一 |
| RotG4 L2 ホスト KV メモリ余裕ガード | `MemAvailable` に対し `max(4 GiB, 10%)` を確保（`SHELF_KV_HOST_ALLOW_OVERCOMMIT=1` で解除可） | `src/shelf/runtime/memory_plan.cpp`・`src/shelf/runtime/tp/tensor_parallel.cpp` | TP/EP 全ランク合計の Pinned Host KV による OOM を起動時に防止する |
