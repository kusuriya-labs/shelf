# `IModelRunner` 契約補強・Step 5 移行 抜け漏れ監査メモ

- 基準コミット: `main` = `25ac2089`（ThinLib Gate 1〜8 + DirLayout Phase A〜D + ArchRefactor Step 1〜4 + S5-1〜S5-3a/b 共存、413/413 必須受入 PASS）
- 目的: ステップ 2（`IModelRunner` 共通契約の先行補強）および後続の `Qwen4Runner` / `Qwen35Runner` / `ComputeSession` / `ServeController` / `shelf-bench` 移行で、現行本番機能・最適化・安全ガード・診断口を 1 つも取りこぼさないための完全棚卸しメモ。

---

## 1. MoE Expert オフロード・配置（Hot/Cold・CPU MoE・Placement）

> **重要**: MoE オフロードは単一機構ではなく、リポジトリ内に **3 種類の実装** が存在する。

1. **周波数ベース VRAM ↔ Pinned Host 動的スワップ（`ExpertCache` + `PcieBudget`）**
   - 参照: `include/shelf/models/common/moe/expert_cache.h`, `src/shelf/models/common/moe/expert_cache.cpp`, `include/shelf/core/pcie_budget.h`, `include/shelf/models/qwen4/moe/expert_residency.h`
   - 仕様:
     - `--moe-host-experts N` で `vram_experts` を VRAM、`host_experts` を pinned host memory に配置。
     - `slot_map`（`>= 0` VRAM slot / `-1 - slot` host slot）と `route_freq` を参照し、ミス Expert は GPU が PCIe 経由で直接読み取る（CPU matmul なし）。
     - **ステップ後フック（旧 `Executor::after_batch` → `ExpertCache::step(stream)`）** が必須。Prefill 級バッチでは全 pending スワップを完了させ、Decode では `budget_` と `PcieBudget` 内で漸進スワップしてレイテンシ悪化を防ぐ。
2. **CPU AVX2 Cold Experts ハイブリッド実行（`--moe-cpu` + `CpuMoe` + `cpu_doorbell`）**
   - 参照: `include/shelf/inference/execution/cpu_moe.h`, `src/shelf/kernels/fused/moe/cpu_doorbell.hip`, `SHELF_MOE_CPU_THREADS`
   - 仕様・排他制約:
     - ホスト側 AVX2 スレッドで Cold Experts を計算し GPU と `cpu_doorbell` で同期する。
     - `cpu_moe` 有効時は **HIP Graph・device pipeline を無効化**し、同期に `hipStreamSynchronize` ではなく **`hipEventSynchronize`** を使う必要がある（デッドロック防止）。
     - `quantization/weight_format.h` の `supports_cpu_moe_repack` および `host_offload_expert_bytes()` がメモリ計画に効いている。
3. **Hy4-flash の層別配置（`--placement`）と Engram オフロード**
   - 参照: `src/apps/compute/hy4_compute.cpp`, `src/shelf/models/hy4_flash/exec/engram.hip`
   - 仕様: JSON の `--placement` による層・Expert 配置計画および `--engram-dir` 読み込み。
4. **MoE 並列補助ストリーム（`MoeAuxStream moe_aux`）**
   - 参照: `include/shelf/runtime/executor.h`
   - 仕様: Shared expert / Routed expert 等のオーバーラップ実行用補助ストリーム管理。

---

## 2. メモリ計画・Arena・ホストメモリ・共有 FD（2 段階計画の欠落）

1. **2 段階メモリ計画（Plan → 残り VRAM を KV へ自動配分 → Bind）**
   - 参照: `include/shelf/runtime/memory_plan.h`, `include/shelf/runtime/executor.h` (`ExecutorPlan`), `include/shelf/core/memory/auto_arena_budget.h`
   - 問題点: 現行 `IModelRunner::open()` は単発で重みと KV を内部確保してしまうため、`ComputeSession` の **`ArenaBudgetMode`（`Auto` / `Fixed` / `TotalMinus`）・`working_set_reserve_bytes`・`--max-seq-len auto`・ドラフター予約（MTP / DFlash2）・Prefix Cache 予約・`host_offload_expert_bytes()` を差し引いた残り VRAM をすべて KV 予算に割り当てる** 計画が成立しない。
   - 対策: `IModelRunner`（または `ModelRegistry`）に **事前見積り（footprint / reserve 計算）と外部 `GpuArena` / `hipStream_t` 借用（`create_borrowed` + `arena->rewind` 対応）** の契約が必要。
2. **GPU VMM とホストメモリ設定**
   - `SHELF_ARENA_VMM`（`arena_committed_bytes` vs `arena_capacity_bytes`）、`SHELF_KV_HOST_ALLOW_OVERCOMMIT`、`PinnedHostArena`（`include/shelf/weights/pinned_host_arena.h`）、`serve_host_memory.h`（`HSA_USERPTR_FOR_PAGED_MEM=0` / `HSA_USE_SVM=0`）。
3. **PLE 共有 FD（`SHELF_PLE_SHARED_FD`）— マルチレプリカ間の巨大テーブル共有**
   - 参照: `src/shelf/models/qwen4/ple/table.cpp`
   - 仕様: 約 9.8GB の PLE テーブルを複数レプリカ（`replica_router`）間で重複確保しないための共有 FD 受け渡し。新 `Qwen4Runner` でも必ず維持する。
4. **Private Target Weights（`private_target_weights` / `private_target_lm_head`）**
   - 参照: `include/shelf/models/private_target_weights.h`

---

## 3. KV キャッシュ・Prefix Cache・Far LRU・KV Tier（所有権分裂）

1. **物理 KV プールと `PrefixManager` の所有権分裂**
   - 参照: `include/shelf/engine/scheduler/prefix_manager.h`, `include/shelf/components/prefix/paged_radix_pool.h`
   - 問題点: `PrefixManager` が論理ページ番号を管理する一方、各 Runner が内部に物理 `PagedKVPool` を閉じて持っており、ページテーブル・CoW ページコピー（`make_tail_writable`）が切断されている。
   - 推奨境界: 物理 KV レイアウト（BF16 / FP8 / RotG4 `k4v4`・`k5v4` / Octave / MLA / DSA / GDN+QSA+PLE）を上位へ漏らさず、**各 Runner が `shelf_prefix_radix` + `OpaqueStatePool` を内部で合成し、`IModelRunner` はトークン列ベースの `prefix_restore` / `prefix_capture` / `prefix_evict` / `kv_capacity_snapshot` を提供する**。
2. **RotG4 Far LRU（Host L2 オフロード）＋ Cold Page Codec**
   - 参照: `include/shelf/inference/state/rotg4_far_lru.h`, `include/shelf/inference/state/cold_page_codec.h`
   - 項目: `--kv-vram-tokens`, `kv_vram_sink_tokens`, `--kv-l2-cache-mb`, `FarLruStats`（`hits`, `misses`, `overflow_fallbacks`, `total_lookups`）。
3. **KV Tier（NVMe L2/L3 階層キャッシュ）**
   - 参照: `include/shelf/runtime/kv_tier_adapter.h`, `src/shelf/runtime/prefix_cache.cpp`
   - 項目: `--kv-tier-dir`, `kv_tier_l2_bytes`, `kv_tier_l3_bytes`, `kv_tier_tenant_id`, `kv_tier_shared_namespace`, `kv_tier_two_hit_admission`, `kv_tier_cleanup_l3_on_drop`, `shared_kv_tier`, `drain_kv_tier_l2_to_l3()`, `evict_hot_prefix_cache()`, `KvTierStats`（`active_leases`, `crc_failures`, `tier_offloads`）。
4. **Prefix Cache ポリシー・途中保存ヒント**
   - 項目: `prefix_cache_strategy`（Radix）, `prefix_cache_policy`（`geometric` / `keep-all` / `tip-only`）, `prefix_cache_checkpoints` (`auto` / N), `prefix_cache_save_interval`, `prefix_cache_save_hint`, `restored_tokens`, `restore_tier`, `cache_checkpoint_tokens`, `KVBanker`（`banker_safe`, `overcommit_pages`）。

---

## 4. GPU サンプリング・Logit 処理・制約生成

1. **ゼロ D2H GPU サンプリングと `BatchSamplingView` / `StepOutput` の不足**
   - 必須追加項目:
     - `per_seq_sample_indices`（`uint64_t`：固定シード決定性の `SamplingRequest::sample_index`）
     - **GPU Presence Penalty ビットセット + 増分更新**（旧 `Executor` の `presence_bitsets`, `PresenceTokenUpdate`, `PresenceSlotSyncState` — 毎回全履歴を CPU へ戻さず O(1) 更新）
     - `output_row_indices` / `output_row_count`（Verify の `K+1` 行 / Tree `N` 行、Chunked Prefill の途中チャンク出力省略、`quality --dump-prefill` 対応）
     - `compute_logits` フラグ / `sampled_ids_only` / `require_exact_logits`
     - `sampled_tokens_device`（HIP Graph / デバイス・パイプライン `token_device_src` で D2H なしに次ステップへ渡す用）
     - `hidden_device`（CLEF Head 用の最終層/指定層隠れ状態）
     - `stochastic_topk_*` スクラッチによる分割 Top-K GPU サンプリング
2. **ガード・バイアス・制約サンプリング**
   - `logit_bias_file`（`shelf_logit_processors`）
   - `ja_langmix_guard`（`langmix_guard_flags` + リクエストごとのガード状態）
   - `xgrammar` token bitmask（`apply_token_mask`, `graph_token_bitmask_staging`, `waiting_for_mask`, `all_waiting_for_mask`）
   - 遅延 grammar（`grammar_after_reasoning`, `grammar_delayed`, `grammar_close_token`, `activate_grammar`）
   - `ThinkingBudget`（`reasoning_open_token`, `reasoning_close_token`, soft close）＋ `PostThinkingSampling`（`stop_after_token`）
   - In-WGP 制約サンプリング（GPU-MCU 内での Presence / DRY / 圧縮 JSON DFA / Gumbel-Max）
   - `SHELF_SPEC_SAMPLING_COUPLING`（投機サンプリング結合モード）

---

## 5. 投機デコード・GPU-MCU 自律バースト・DFlash2・DFly2

1. **GPU-MCU 自律バースト（Qwen4-35B 主力高速パス）**
   - 問題点: `draft_propose / verify_batch / commit_or_rollback` の 1 ラウンド固定 API では、GPU-MCU C1/M16（最大 8 ラウンド自律実行・ホスト介入なし）を表現できない。
   - 必要契約:
     - オプショナル自律口（例: `step_speculative()`）：`remaining_tokens`, `stop_after_token`, `ignore_eos`, `spec_verify_budget`, `SpecBudgetPolicy`（`Auto` / `Concentrate` / `Balanced`）, `OnlineNgram` 履歴スパンを受け取り、可変個数の確定トークンと `ServeSpecStats` 差分（`serve_mcu_mtp_rounds`, `serve_mcu_mtp_tokens`, `serve_mcu_mtp_verify_rounds`, `serve_mcu_ngram_{replace,extend,full_skip}_hits`）を返す。
     - **永続 FSM のライフサイクル管理**（旧 `Executor::release_resident_decode()` / `release_resident_batch_decode()` / `release_resident_mcu_mtp()` / `is_resident_mcu_mtp_active()` — アイドル時・キャンセル時・AR 切替時の確実な解放）。
     - **Display Output 検出**（`include/shelf/core/gpu/display_output.h` — Headless vs ディスプレイ接続 GPU の安全ゲート）および `SHELF_MCU` / `SHELF_MCU_MTP` / `SHELF_MCU_BATCH_DECODE` / `SHELF_MCU_SHARED_WGP` / `SHELF_MCU_BATCH_MTP` / `SHELF_MCU_TP_P2P`。
     - **Head Screen**（`head_screen_codes` / `head_screen_scales` / `HeadScreenMode` / `head_screen_hot` — ドラフト語彙剪定）。
     - **Tree M13 Verify** および C1 auto-promotion（`mtp_c1_auto_drafts`, `mtp_c1_dyn_k_active`）。
2. **DFlash2（Qwen3.5・Qwen4 外部ドラフター）**
   - `IModelRunner::set_target_hidden_taps()` の正式契約化（`kMaxTargetHiddenTaps`）。
   - Tree Verify（`dflash2_tree`, `dflash2_tree_extra`, `dflash2_tree_budget`, `dflash2_tree_budget_auto`, `tree_anc_offsets` / `tree_anc_positions` / `tree_committed_end_rows` / `tree_row_parent`）。
   - `dflash2_adaptive` / `dflash2_max_sessions` / `dflash2_host_token_ids` / `DFlash2RequestStats`。
   - **Structured DFlash2**（`Event::Draft`, `draft_mask_request`, `apply_draft_masks`, `DraftMaskState`）。
3. **Standalone / Hybrid Online N-gram**
   - `--ngram-cache`（単独 N-gram）、`--ngram` / `--no-ngram`（MTP ハイブリッド）、`OnlineNgramStats`。
4. **DFly2（Hy4-flash ドラフター）**
   - `--dfly-dir`, `--dfly-drafts`, `--dfly-adaptive`, `spec_mode="dfly2"`。
5. **ロールバック情報（`CommitPlan` の補強）**
   - GDN / QSA / PLE 履歴ロールバック（`gdn_spec_history` / `qsa_spec_state_replay` / `ple_conv_history`）および MTP ドラフター hidden キャッシュ更新に必要な採択行インデックス・ボーナス位置情報。

---

## 6. モデル固有サブシステム・最適化経路

1. **Qwen4 系（`qwen4_35b` / `qwen4_flashnext` / `qwen4_moe` / `qwen4_exp`）**
   - **Megakernel 直呼び**: `qwen4_35b`（decode / batch / verify / QSA / TP）、`qwen4_flashnext`（decode / verify）。
   - **PLE 非同期先読み**: `ITokenPrefetcher`（`PlePrefetchWorker`）・`--ple-dir`・device row-id / device slice ローダ（`external_input_mcu_ple_provider` / `external_input_mcu_ple_advance`）。
   - **CVec（Control Vector / Steering Vector）**: `include/shelf/runtime/cvec.h`（`CvecHostTable` / `CvecDeviceTable` / `CvecDeviceView`）。
   - **`alesha_v3` Looped Adapter**: `--loop-adapter`, `--loop-depth`, `loop_gate` (`Think` 等), `loop_cd_alpha`, GPU 状態テンソル `loop_think_state` / `loop_think_mask`。
   - **Vision（SHLFMM02 GPU / SHLFMM01 CPU）**: `--vision` / `--no-vision` / `--vision-device`、`MmPayloadHostData`、Decode 時の **`per_seq_mrope_delta`**。
   - **CLEF Head / SystemOne**: `clef_decide()`, `clef_max_prompt_tokens()`, `systemone_active()`, `hidden_device` 取得。
   - **QSA インデクサ設定**: `SHELF_QSA_INDEX_DTYPE`、`QsaTwoStageGraphKey`。
   - **プロデューサ量子化融合（旧 `GenericFusionPass`）**: FP8 / MXFP4 の SwiGLU・RMSNorm・ResidualNorm 出力と次段量子化の融合呼び出し。
2. **Qwen3.5 系**
   - GDN + GatedAttention、プロデューサ量子化融合、`alesha_v3` Looped、`rotg4` KV、DFlash2 `target_hidden_taps`、MTP、TP、HIP Graph、`SHELF_QWEN35_KERNEL_MODE`、`SHELF_QWEN35_PERF_STATS`。
3. **Dense 3 ファミリー（`hunyuan_dense`, `plamo3`, `muse_glimmer`）**
   - `hunyuan_dense` / `plamo3` の Megakernel（EXL3 / BF16）＋ HIP Graph＋GPU サンプリング、`plamo_max_seq_len`、`muse_glimmer` 固有停止トークン／チャットプロトコル。
4. **縦切り 3 ファミリー（`hy4_flash`, `mistral5`, `inkling2`）**
   - `hy4_flash`: MLA / Absorbed / Engram / DFly2 / Placement / Octave KV / `SHELF_HY4_LM_HEAD_TP` / `SHELF_HY4_TP_TRANSPORT`。
   - `mistral5`: DSA / GDP / MoE / `--dcp`（Decode Context Parallelism） / `--mtp-kv-cache-dtype` / `--dyn-k` / CPU `SHLFMM01` Vision / `SHELF_MISTRAL5_*` 群。
   - `inkling2`: DSpark / EXL3 Decode / GPU-MCU HSACO（`gpu_mcu_inkling2_exl3_decode.elf.hsaco`）。

---

## 7. HIP Graph・マルチ GPU（TP）・異常系・ライフサイクル

1. **HIP Graph の 4 系統キャッシュ**
   - 単体 decode row-bucket キャッシュ（`ProgramSet::kRowBucketCount`）、DFlash verify キャッシュ、batch graph キャッシュ、**TP セグメント間グラフキャッシュ（`TpSegmentGraphCache`, `SHELF_TP_HIP_GRAPH`）**。
   - `cpu_moe` / `after_batch` 有効時のグラフ無効化または分離制約。
2. **マルチ GPU（TP = 2〜4）契約**
   - `P2pRingGroup*` を全 TP 対応 Runner が `bind_resources()` で実際に受け取り保持すること。
   - `tp_combine_f32`、`SHELF_TP_TRANSPORT`（`Push` / `Peer` / `Host`）、分散 argmax / 分散 Top-P サンプリング、`sync_all_ranks()`、`begin_parallel_case()` / `finish_parallel_case()`。
   - **P2P 異常時 abort 伝播（`test_p2p_aborted_zombie.py`）**: ランク異常終了時に `P2pRingGroup::abort()` で他ランクを即座に解除しゾンビ・ハングを防止。
   - **`--resolve-parallel`**: GPU 初期化前にモデルディレクトリから推奨 TP を JSON 出力して終了する契約。
3. **必須ライフサイクルメソッドの欠落**
   - **`IModelRunner::release_slot(uint32_t slot_id)` / `reset_slot(uint32_t slot_id)`**（現行 `model_runner.h` に存在しない！）
   - **`IModelRunner::warmup()`**（起動時の初回 TTFT スパイク・遅延初期化防止）
   - **`IModelRunner::after_step()`**（または `forward_step` / `step_speculative` 末尾での `ExpertCache::step(stream)` 実行）
   - **`IModelRunner::release_resident()`**（GPU-MCU 永続 FSM の明示停止）
   - **`IModelRunner::synchronize()` / `sync_all_ranks()`**
   - 決定論的 `shutdown()`（cleanup 途中で失敗しても残りを解放、`AGENTS.md` リソースライフサイクルルール準拠）。

---

## 8. スケジューリング・stdio `pong` / `stats`・診断・ベンチ契約

1. **スケジューリング制御**
   - **Chunked Prefill**: `max_num_batched_tokens` / `--prefill-chunk` 分割と `ServePrefillHooks`（`report` 進捗通知＋`should_stop` によるチャンク間キャンセル）。
   - **`prefill_decode_interval`**: N 回連続 prefill 後に decode を優先。
   - **`defer_parallel_requests`** / **`quarantined` スロット隔離** / **`abandon_inflight`** / **`is_recent_terminal`**。
2. **stdio `pong` `capabilities`・`stats` 用の実効ランタイム情報**
   - 起動後実効値として上位へ返すべき項目: `max_seq_len`（auto 解決後）, `max_seq_len_auto`, `kv_cache_dtype`, `kv_cache_dtype_auto`, `mtp_kv_cache_dtype`, `kv_tier`, `mtp_enabled`, `mtp_auto`, `mtp_drafts`, `mtp_c1_auto_drafts`, `mtp_c1_dyn_k`, `spec_mode`, `spec_drafts`, `spec_adaptive`, `ngram_enabled`, `systemone`, `clef_max_prompt_tokens`, `vision_supported`, `vision_gpu`, `vision_payload_format`（`"SHLFMM02"` / `"SHLFMM01"` / `"none"`）, `prefix_cache_host_bytes`, `prefix_cache_policy`, `prefix_cache_checkpoints`。
   - `stats` 用: `PoolUsage`, `KVCapacitySnapshot`, `ServeStats`, `ServeSpecStats`, `PrefixCacheStats`, `KvTierStats`, `FarLruStats`, `OnlineNgramStats`。
3. **デバッグ・品質・ベンチ専用口（通常経路ゼロオーバーヘッド）**
   - `--dump-logits`, `--hidden-taps`, `copy_logits()` / `copy_hidden()` / `copy_target_hidden()`, `SHELF_DEBUG_HIDDEN_FILE`, `SHELF_BATCH_TRACE`, `ValueTraceSink`, `layer_override_*`, `MemoryDebugInfo`, `--perf-stats-output`（`decode_perf_stats`）, `verify_weights`（CRC32）, `debug_ring`。
   - 外部 `hipStream_t` 注入（`shelf-bench` の HIP event 純粋 GPU 時間計測に必須）。

---

## 9. 設計上の原則（過抽象化を避ける境界の切り方）

`AGENTS.md` の原則（「少ない抽象化・モデル固有最適化優先・ホットパスに不要な仮想ディスパッチやコピーを入れない」）に従い、上記すべてを 1 つの巨大な `IModelRunner` 基底クラスに詰め込まない。

- **共通コア契約（`IModelRunner` に載せるもの）**:
  - ライフサイクル（`plan_memory` / `bind_resources(..., stream)` / `warmup` / `release_slot` / `release_resident` / `synchronize` / `shutdown`）
  - 実行（`forward_step`：`output_row_indices`・`mrope_delta`・GPU サンプリング・`sampled_tokens_device`・`hidden_device`・`ExpertCache::step` 実行）
  - 能力・統計（`runtime_info` 実効値・`capabilities`・`pool_usage`・`kv_capacity_snapshot`）
  - オプショナル境界 3 つ:
    1. **自律投機口**（`step_speculative` + `set_target_hidden_taps` + `draft_propose / verify_batch / commit_or_rollback`）
    2. **Prefix / KV 階層境界**（トークン列ベースの `prefix_restore / prefix_capture / prefix_evict / kv_tier_drain`）
    3. **診断オンデマンド口**（`copy_logits / copy_hidden / copy_target_hidden`）
- **モデル固有のまま内部に閉じるもの（上位へ漏らさない）**:
  - `ExpertCache`（Hot/Cold スワップ）と `CpuMoe`（AVX2 Cold Experts）の具体制御
  - 物理 KV ページ配置（RotG4 / FarLRU / Octave / MLA / DSA / GDN / QSA / PLE）
  - GPU-MCU Worker HSACO・Micro-FSM・Head Screen・Tree M13・CVec・PLE 共有 FD・`alesha_v3` `loop_think_state`
  - 縦切り固有設定（Hy4 の Engram / DFly2 / Placement、Mistral5 の DCP / `mtp_kv_cache_dtype`）

---

## 10. EXL3-INT8（`mul24`）Prefill 高速バックエンド & 層境界遅延融合（追加監査）

> 現状の新 `*Runner`（`qwen4/runner.hip`, `qwen35/runner.hip`, Dense 3 ランナー）および `models/common/direct_ops.h` では **参照 0 件** となっており、このまま旧 `inference/execution/` を削除すると EXL3 の Prefill（PP）および非 Megakernel 経路が大幅に退行する。

1. **EXL3 Prefill バックエンド選択（recon + dense WMMA）**
   - 参照: `include/shelf/inference/execution/exl3_dispatch_decision.h`, `include/shelf/runtime/exl3_dense_workspace.h`
   - 仕様: `rows >= dense_min_rows` かつ dense workspace が利用可能な場合、Direct `mul24` から **recon + dense WMMA（`exl3_mul24_use_dense` / `exl3_prefill_rb32` / `exl3_prefill_swiglu`）** へ切り替える。
2. **EXL3 層境界・最終段の遅延回転・INT8 量子化融合**
   - `src/shelf/inference/execution/launch_boundary.hip` / `launch_boundary_fast.hip` / `include/shelf/inference/execution/boundary_deferred.h` / `include/shelf/runtime/program/int8_activation_workspace.h`:
     - 前段 split-K `yprime` 還元＋`svh` 出力回転＋Residual Add＋次段 RMSNorm（＋次段 `suh` 入力回転・INT8 量子化）の境界融合。
   - `src/shelf/inference/execution/launch_final_rotate.hip` / `include/shelf/inference/execution/final_producer.h`:
     - Output Gather＋Final RMSNorm＋`suh` 回転量子化＋split-K `reset_ctl` クリアの 1 カーネル融合。
3. **GDN / QK 融合カーネルとその他の線形量子化契約**
   - `src/shelf/inference/execution/fixedcost_lucebox.hip`: `gdn_norm_gate` / `gdn_qk_norm` 融合。
   - `src/shelf/inference/execution/optimized_dispatch.hip`: `launch_weightless_qk_norm_rope_d128_bf16`（weightless QK Norm + RoPE 融合）。
   - `include/shelf/runtime/program/linear_quant_contract.h` / `include/shelf/inference/execution/fp8_ptpc_dispatch.h`: `Fp8PerChannel`（PTPC）および `Int8W32` 分岐。

---

## 11. MTP・DFlash2・Online N-gram の内部オーケストレーション機構（追加監査）

1. **MTP ドラフターの本番 5 大機構（`include/shelf/runtime/mtp/mtp_drafter.h`）**
   - **独立 KV dtype + Sliding Window + Attention Sink**: ターゲットが `rotg4` でも MTP ドラフターは `FP8` KV を使い、`mtp_window = 4096` + `mtp_sink = 64` のリングページ＋ブロックマスク（`input_mask`, `ring_pages`, `mask_staging_pinned`）で省 VRAM 実行する。
   - **`MtpDraftShared` & `MtpSpecBatchContext`**: 連続バッチ内の全リクエストで 1 つのドラフター実行器とコンパクト履歴を共有し、`pause()` / `step()` で切り替える。
   - **`MtpSnapshotCache` & 遅延ウォームアップ**: Prefix Cache 保存・復元と連動して MTP ドラフター側の KV / GDN / 境界 hidden（`MtpDraftSnapshot`, `save_before_suffix`, `mtp_seed_drafter_after_restore`）も保存・復元し、高並列 AR レジーム中はドラフターのウォームアップを遅延（`mtp_flush_deferred_warmups`）する。
   - **TP 分散 MTP**: `MtpShardedHeadInfo` / `MtpShardedArgmaxSync` / `MtpDraftPeer` / `execute_aux_ranks`。
   - **`AsyncVerifyProfile`（`Standard` / `Extended` / `FlashNext`）**。
2. **DFlash2 のマルチ GPU・セッションプール・Prefix 同期（`include/shelf/runtime/dflash2/`）**
   - `DFlash2TpProposal` / `ProposalShardBuffers`（TP 時のプロポーザル配布）。
   - `DFlash2SessionPool`（同時投機セッション上限 `min(max_concurrent_requests, 8)` の貸出管理）。
   - `DFlash2InlineTailCapture` / `DFlash2TargetSnapshot`（Prefix Cache 復元との同期）および `DFlash2BatchGraphEntry`。
3. **リクエスト横断の共有 N-gram キャッシュ（`SharedNgramCache`）**
   - 参照: `include/shelf/runtime/spec/online_ngram.h`
   - 単一リクエスト内の 128K 窓（`OnlineNgramMatcher`）に加え、複数リクエスト間で 8-gram prefix → 15-gram suffix を共有する `SharedNgramCache`。
4. **投機デコード用の 3 系統ステップ巻き戻し履歴（`OpaqueStatePool` 単体には未内蔵）**
   - GDN: `include/shelf/runtime/spec/gdn_spec_history.h`（`GdnSpecHistory` / `GdnChainCommit` / `compact_delta, compact_k, compact_a`）
   - QSA: `qsa_history_rows` / `partial` / `count` / `journal` ストライドによるキーキャッシュ巻き戻し（`test_qsa_spec_state_replay`）
   - PLE Conv: `ple_conv_history_store` / `ple_conv_history_rows`

---

## 12. 長文 Prefill 制限・Sink 分離・マルチランク同期・モデル細部（追加監査）

1. **QSA 長文 Prefill 行タイル分割と最大行数上限**
   - `include/shelf/runtime/program/qsa_mask_policy.h`: `rows <= kQsaFullBitmaskMaxRows` と short bitmask の切替、および `kQsaTopkWorkspaceBytes` 上限内に収める `qsa_multi_window_dense_row_tile`。
   - `include/shelf/inference/execution/selectors/selector_limits.h`: `kOptimizedMaxRows = 8192u` を超える長文チャンクの分割保証。
2. **RotG4 Attention Sink 分離保持**
   - `include/shelf/inference/state/cold_page_codec.h`: `ColdPageCodec::SinkStorage::Separate`（先頭 `kv_vram_sink_tokens` を L2 オフロード対象から除外し VRAM 常駐）。
3. **TP マルチランクの `SequenceMirrors` と `StreamSignal`**
   - `include/shelf/runtime/tp/sequence_mirrors.h`: 全ランクの KV ページ割当・スロット確保/解放・Prefix 復元を同期ミラーリング。
   - `include/shelf/runtime/stream_bridge.h`: `ExtSignal` / `HostCoherent` / `HostMapped` / `Device` による 32-bit ストリーム wait/write。
4. **`ModelRegistry` の JSON 抽出・セキュリティ検査・モデル数値細部**
   - `src/shelf/engine/model_registry.cpp`: 手書き文字列検索 `extract_json_string_field("model_type")` を正規 JSON 解析＋`shelf::models::check_config_identity` へ置き換えること。
   - `src/shelf/models/model_descriptor.cpp`: シャード相対パスのトラバーサル防止（`is_safe_relative_shard_path`）と量子化 manifest の alias チェーン解決（最大深さ 8）を維持すること。
   - モデル数値細部: MoE の `swiglu_limit`（クリッピング上限）、PLaMo3 `sliding_window_pattern` / MuseGlimmer `sliding_window`、`final_logit_softcapping`、`tie_word_embeddings` の TP パーティション整合、およびロード直後の `validate_host_weight_slot`（`include/shelf/inference/execution/weight_slot_validation.h`）。

---

## 13. スコープ再評価：なぜ膨大になったか・現実的にやり切る方針

旧 `refactor_engine` の Step 4〜5 が破綻しかけた原因は、**本来別物である 2 つの巨大変更を同時にやろうとしたこと**にある:

1. **変更 X**: 38 命令のグラフ IR（`PrimitiveGraph` / `Program` / `ProgramExecutor`）を、モデル別の明示的 C++ レイヤーループ＋共通カーネルヘルパー呼び出しへ置き換える。
2. **変更 Y**: すでに本番で完成・実証済みの周辺エンジン一式（`ComputeSession` / `ServeController` 3,978 行 / `MemoryPlan` / `PrefixCache` / `KvTier` / `FarLru` / `MtpDrafter` 共有・window・snapshot / `DFlash2` / `SequenceMirrors` / `shelf-bench`）まで全部捨てて、140 行の `IModelRunner` + `BatchScheduler` の外側にゼロから書き直す。

### 現実的な 2 つの選択肢

- **方針 1（強く推奨：変更 Y をやめ、変更 X のみに集中する）**
  - `ComputeSession`・`ServeController`・`MemoryPlan`・`PrefixCache`・`MtpDrafter`・`DFlash2`・`shelf-bench` は **捨てずにそのまま活かす**。
  - `Executor` の内部で `ProgramExecutor`（`switch (PrimitiveKind)` のグラフ解釈部）を呼んでいる実行コアだけを、各モデルの明示的 C++ `forward`（＋EXL3/FP8/MXFP4 融合ヘルパー）に差し替える。
  - これにより、本メモの第 1〜9・11〜12 節の周辺機構をゼロから再実装する必要がなくなり、リスクと工数が 1/5 以下に激減する。
- **方針 2（現状の `main` 成果で一度区切る）**
  - 薄い共通部品化（Gate 1〜8）・5 層ディレクトリ正規化（Phase A〜D）・死んだ抽象層と `qwen_backbone`/`qwen_hybrid` の解体（Step 1〜3）はすでに `main` で 413/413 PASS で完了しており、新規縦切りモデル（`hy4_flash`, `mistral5`, `inkling2`）はグラフ IR 非依存で開発できている。
  - 既存 Qwen4 / Qwen3.5 の高速 Decode / Verify もすでに Megakernel / GPU-MCU 直呼びになっているため、未接続の重複 `*Runner` だけ整理して本番開発（性能改善・新機能）へ戻る。
