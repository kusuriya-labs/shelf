# `shelf-poc-mcu_launch` 改訂設計書：WGP 常駐 SIMD コ・コントローラ & HIP Baseline 超えロードマップ

対象ベースライン: `shelf-poc-mcu_launch`（最新コミット：`kMcuNodeWaitChain` + VRAM Agent-Scope `fast_agent` 適用後）  
対象実機・モデル: 1× R9700 (`gfx1201`, 64 CU / 32 WGP) / `Qwen4-35B-A3B-EXL3-INT8-4bpw` (`rotg4:k4v4`)

## 1. 最新実測ベースラインと「採否から得た設計制約」

最新コミットで `co_marker` 廃止（`kMcuNodeWaitChain` + `kMcuNodeChainSignal`）、`signals_dev` / `device_run_ctx` の VRAM 化（Agent Scope）、`fast_agent` モードによる PCIe 書込削減、`cached_read`、`s_sleep(1)` 化を適用した結果、大幅な改善が確認されています。

| 条件 | HIP baseline (`MK=0`) | GPU-MCU 最適化前 (`21b370aa`) | GPU-MCU 最新（最適化後） | 残り差分（vs HIP） |
| :--- | ---: | ---: | ---: | ---: |
| `tg` (`B=1`, `ctx=128`, `tok=16`) | `9843.5 us` (`101.6 tok/s`) | `13754.4 us` (`72.7 tok/s`) | **`12008.0 us` (`83.3 tok/s`)** | **`+2164.5 us/tok`** |
| `batch` (`requests=4`, `steps=71`) | `1832.4 ms` | `2135.1 ms` | **`2076.8 ms`** | **`+244.4 ms`** |
| `batch` (`requests=16`, `steps=275`) | `4725.0 ms` | `5660.5 ms` | **`5328.9 ms`** | **`+603.9 ms`** |

- レジスタ状況: `shelf_gpu_mcu_fsm_kernel` は `sgpr_count=107`, `vgpr_count=174`, `private_segment_fixed_size=0`（`spill=0` 維持）。

### 棄却実験から確定した重要制約（アンチパターン）
`GpuMcuFsmState` 全体の VRAM ミラー化＋`bridge_kernel` 側での 2 段 `chain_counter` 待機は、`tg B=1` で `+597 us`、`r=4` で `+405 ms`、`r=16` で `+696 ms` の悪化を招き棄却されました。ここから次の 2 つのハードウェア制約が確定しています。

1. **`s_dcache_inv` による K$（スカラーキャッシュ）全消去ペナルティを最小化する**: `s_dcache_inv` を撃つたびに、後続で読む `GpuMcuFsmState` や各種テーブルのスカラーロードがすべてキャッシュミスして VRAM 再読込に落ちます。**ホットな定数テーブルは LDS に常駐させ、そもそも `s_dcache_inv` を撃たなくて済む構造（In-WGP 実行）を優先すべき**です。
2. **間接ポインタと 2 段待機を増やさない**: `bridge_kernel` 側に同期ロジックを分散させるほどキャッシュミスと同期ジッタが増えます。制御は MCU WGP へ一元化し、最終的には **40 回の `bridge_kernel` 自体を 1 回/step に潰す** のが正攻法です。

## 2. 残り `+2.16 ms/tok` の内訳と逆転への 3 本柱

`tg B=1` で HIP baseline（`9.84 ms`）を超えるための残り差分（`+2.16 ms/tok`）と、`batch r=4/16` で逆転するための打ち手は明確に 3 つに分解できます。

| 優先順 | 施策 | 狙うボトルネック | 期待効果（見込み） |
| :-: | :--- | :--- | :--- |
| **Phase 1** | **`B=1` / Split-K `gate_up_swiglu` バリアントの MCU 登録** | `B=1` で 32 blocks しか使えず 62 Worker CU の半分が遊んでいる問題（約 `0.8 ms/tok`） | `tg B=1` の CU 占有率差（~`0.8 ms`）を即時回収。既存の `McuMoEDynamicRule::sparse_variant` 機構をそのまま利用可能 |
| **Phase 2** | **In-WGP `moe_decode_plan`（`<<<1, 256>>>`）＋Shared Expert 並走** | 1 ブロックの `router` を Worker キューへ投げる往復＋**`s_dcache_inv` による K$ 消去**＋隔離 1 WGP（2 CU・128 KB LDS）の死蔵 | `router` 起動・`chain_counter` 待機・**`s_dcache_inv` を全廃**。Shared Expert（62 CU）の裏に 2 CU のルーター計算を完全に隠蔽 |
| **Phase 3** | **層間統合（40 回 Bridge → 1 回/step Single-Entry Persistent Region）** | 40 層分の `bridge_kernel` 往復（約 `1.3 ms/tok`）＋Attention/GDN/HC/PLE/Combine 間の HIP バリア | `1.3 ms/tok` のブリッジ往復を消滅させ、全層 `barrier=0` + `coalesce` で **HIP baseline（`9.84 ms`）を明確に下回る** |

## 3. Phase 1 詳細：`B=1` / Split-K バリアント登録（即効回収）

現状の `mcu_moe_dispatch.hip` は `co_gateup` として 16 行汎用タイル（`workgroup_count_x = 4`, `active_groups = 8` → 計 **32 blocks**）の 1 バリアントしか登録していません。62 基の Worker CU に対して半分しか埋まらず、`B=1` で約 `0.8 ms/tok` の損失になっています。

- **変更内容**:
  1. HIP 経路が使っている `B=1` 専用 `gate_up_swiglu`（64 blocks）または 4-way split-K 版（128 blocks）を HSACO バリアントとして `McuMoeDeviceRuntime` に追加ロードする。
  2. `McuMoEDynamicRule` の `sparse_variant[0]` に 64〜128 blocks 版、`dense_variant[0]` に従来の 16 行汎用版（32 blocks）を割り当て、`dense_row_threshold = 2`（または `active_rows == 1` 判定）で自動切替させる。
  3. 同様に `down` についても `B=1` で 62 CU を埋め切れるグリッド構成を `sparse_variant[1]` として登録する。
- **意図**: MCU 側のコード構造を一切複雑化せず、`spill=0` を保ったまま `B=1` の CU 占有率ギャップ（約 `0.8 ms/tok`）を最初に確実に潰す。

## 4. Phase 2 詳細：1 WGP 常駐 SIMD コ・コントローラ（In-WGP Router）

`co_router*`（256〜512 スレッド・1 ワークグループ・LDS 2.6 KB）は隔離済みの MCU 用 1 WGP（2 CU・128 KB LDS）に丸ごと収まります。これを MCU 自身のスレッドでインプレース実行することで、**「棄却実験で問題になった `s_dcache_inv` による K$ 消去」自体を MoE 経路から根絶**できます。

### 4.1 1 層の並走タイムライン（MCU 2 CU || Worker 62 CU）

| 時刻 | MCU WGP（2 CU / `<<<1, 256>>>` / 128 KB LDS） | Worker 62 CU（AQL Queue） |
| :---: | :--- | :--- |
| T0 | **Wave 0**: ルーター非依存の `Shared Gate/Up`（および `Shared Scale`）を Worker キューへ即時投入（`doorbell` 通知） | `Shared Gate/Up` を 62 CU で開始 |
| T1 | **全 8 Wave（256 threads）**: `__noinline__` の In-WGP `moe_decode_plan` を実行（Softmax + Top-K + 16bit マスク集約 + `row_token`/`hit_*` 書込 + `max_rows` 並列リダクション）。結果を **LDS メールボックス** へ格納 | `Shared Gate/Up` 実行中 |
| T2 | `__syncthreads()`（約 20 サイクル）。**Wave 0**: LDS から `active_groups` / `max_rows` を直読み（**`s_dcache_inv` 不要、VRAM 読戻し不要**） | `Shared Gate/Up` 実行中／完了 |
| T3 | **Wave 0**: `Routed gateup` → `Routed down`（→ `moe_combine`）を `barrier=0` + `coalesce` で連続投入。Wave 1〜7 はハードウェアバリア（`s_barrier`）上で電力・SIMD 消費ゼロ待機 | `Routed gateup` → `down` → `combine` を `barrier=0` 連鎖実行 |

### 4.2 レジスタ予算（`sgpr=107, vgpr=174, spill=0`）の維持方針
現行の `shelf_gpu_mcu_fsm_kernel` は `sgpr_count=107, vgpr_count=174` と上限付近まで使っています。`<<<1, 256>>>` 化してもスピルさせないため、以下を厳守します。

- `gpu_mcu_fsm_kernel` には `__launch_bounds__(256, 1)` を明示し、1 WGP（2 CU）のレジスタファイル全体（4 SIMD × 1536 VGPR 相当）を 8 Wave で潤沢に使えるようにする。
- FSM 本体（`mcu_run_once`）と In-WGP ルーター（`mcu_in_wgp_moe_decode_plan`）を互いに **`__noinline__`** で完全分離し、外側ループは「LDS メールボックス経由のコマンドブロードキャスト → `__syncthreads()` → 分岐実行 → `__syncthreads()`」の最小骨格のみにする。
- ホットな AQL テンプレート（4 KB）と `McuWgpMailbox`（256 B）、ルーター用スクラッチ（8 KB）をすべて 128 KB LDS に配置し、残り約 115 KB を将来の PLE 先読みバッファ／DRY ペナルティ履歴／投機推論ステート用に確保する。

### 4.3 `top_k = 10` / 512 Experts 対応の整理
`mcu_moe_dispatch.hip` の対象条件を `experts <= 512u && top_k <= 16u` に拡張し、In-WGP ルーターも `moe_decode_plan_512_ep` ベースで共通化します（`Qwen4-35B-A3B` の `top_k=10` 構成をカバー）。

## 5. Phase 3 詳細：40 回 Bridge 脱却（Single-Entry Persistent Region）

最新実測で残る最大要因（約 **`1.3 ms/tok`**）は、40 層ごとに `gpu_mcu_moe_bridge_kernel` で HIP ↔ MCU を往復している構造そのものです。

### 段階的な統合ステップ
1. **Step 3a（MoE サブブロック完全吸収）**: まず 1 層内の `Router Linear + Shared Gate/Up/SwiGLU/Down + In-WGP Router + Routed GateUp/Down + MoE Combine` を 1 つの MCU プランに収める。これにより T0〜T3 の Shared Expert 並走が完成する。
2. **Step 3b（全 40 層 Single-Entry 化）**: Attention / GDN / HC / PLE / MoE を全 40 層ぶん 1 本の静的＋動的混在プラン（`kMcuMaxNodes = 16384` に余裕で収まる）へ展開し、`bridge_kernel` の起動を **40 回/tok → 1 回/tok** に削減する。
   - この段階で `doorbell_mode = coalesce`（`doorbell_batch = 4〜8`、初回即時通知）と `queue_ahead_depth = 16〜32` が層を跨いでフルに効くようになり、HIP baseline（`9.84 ms`）を確実に下回る領域に入る。
3. **Step 3c（空き WGP スレッドの高度活用）**: 全層が 1 本の MCU ループに入った段階で、空いている WGP スレッド＋115 KB LDS へ以下を順に載せる。
   - **PLE 先読み（`McuWgpOp::ple_gather`）**: Layer `L` 実行中に Layer `L+1` の PLE 行（数百 B〜数 KB）を Pinned Host Memory から VRAM ダブルバッファへ直接先読み。
   - **投機推論クローズドループ（`McuWgpOp::spec_reject_sample`）**: Draft → Verify → Rejection Sampling → `kv_pos` 更新／ロールバックまでを CPU 往復ゼロで GPU 内完結。

## 6. 各 Phase のゲート基準（計測原則準拠）

| Phase | 必須通過ゲート | 目標指標（`Qwen4-35B-A3B`, 1× R9700, `rotg4:k4v4`） |
| :--- | :--- | :--- |
| **Phase 1** | `GREEDY_TOKEN_SUM=23062` 完全一致、`spill=0`、`test_gpu_mcu_*` 全 PASS | `tg B=1`: `12.01 ms` → **`11.1〜11.2 ms`**（`-0.8 ms`） |
| **Phase 2** | 上記に加え `s_dcache_inv` 呼出回数 0（MoE 経路）、`__launch_bounds__(256, 1)` 下で `spill=0` | `tg B=1`: **`10.5〜10.8 ms`**、`batch r=4/16`: HIP baseline 肉薄〜逆転圏 |
| **Phase 3** | 全 40 層 Single-Entry で `mid_region_queue_empty_count == 0`、`spill=0`、出力完全一致 | `tg B=1`: **`< 9.5 ms`（HIP `9.84 ms` 超え）**、`batch r=4/16`: HIP baseline を明確に上回る |