# `shelf` MoE 動的ディスパッチ × Persistent GPU-MCU 詳細設計書

対象リポジトリ: `shelf`（`router.hip` / `moe_dispatch.hip` / `moe_plan_scratch.h`）＋ `project-pick` GPU-MCU（`micro_fsm_run_once.h`）  
対象アーキテクチャ: AMD RDNA4 (`gfx1201` / Radeon AI PRO R9700)  
対象ワークロード: Qwen3.5 / Qwen4-35B-A3B（`num_experts = 256 / 512`, `top_k = 8 / 10`, `B = 1 / 4 / 16` Decode）

## 1. 背景・目的と既存資産との棲み分け

`shelf` の現行 MoE 実装を精査すると、ルーター単体の計算効率はすでに高く、真のボトルネックは **「ルーティング結果が確定した後のディスパッチ構造」** にあります。

- **既存の強み（活かす資産）**
  - `src/shelf/kernels/fused/moe/router.hip` の小バッチ融合ルーター（`launch_moe_decode_plan` / `launch_moe_decode_plan_512_ep`）は、1〜16 行の Softmax・Top-K 選択・16bit マスク集約・`MoePlanArrays`（`hit_slot`, `hit_rows`, `hit_base`, `hit_count`, `row_token`）構築までを **1 dispatch**（`VGPR=43, SGPR=52, spill=0`、40 層合計 0.18〜0.22 ms）で完了している。
  - `B=1, top_k=8` の単一 GPU 環境では、`Persistent-M1` メガカーネル（64 CTA 常駐で MoE サブブロック 16 dispatch を統合、+20.6% 高速化）がすでに高効率に動作している。
- **現行の 3 つのギャップ（Persistent MCU で解消する対象）**
  1. **`group_capacity` 上限での空ブロック過剰投入**: `moe_dispatch.hip`（417 行目・2798 行目）は HIP Graph の固定グリッド制約のため、実際のアクティブグループ数 `*hit_count` ではなく最悪ケース上限 `plan.group_capacity` を `grid_z` に指定し、カーネル先頭の `resolve_group_plan()`（134 行目）で余剰ブロックを早期 `return` して捨てている。
  2. **`top_k == 10` 単一 GPU および `B = 4〜16` の高速経路漏れ**: `moe_b1_gate_up`（367 行目）と単一 GPU 版 `try_launch_moe_b1_persistent`（3531 行目）は `plan.top_k != 8u` で弾かれ、`B > 1`（`c=4 / c=16`）は全モデルで通常の多段 grouped GEMM 経路（router → gate → up → SwiGLU → down → shared → combine）に落ちる。
  3. **疎・密 Expert 混在に対する固定カーネル選択**: `B=4〜16` では 1 行しか当たらない Expert と複数行が衝突する Expert が混在するが、一律に `kMxfp4GemmRowTile = 16` のグループ枠・同一カーネルバリアントで処理される。

### 既存資産との役割分担方針

| 実行条件 | MoE サブブロックの実行方式 | Persistent MCU の役割 |
| :--- | :--- | :--- |
| `B=1` かつ `Persistent-M1` 適用可能 | 既存の `Persistent-M1` をそのまま 1 ノードとして起動 | Attention（RMSNorm / QKV / RoPE / PagedAttn / O-proj）と MoE 間の全境界を `barrier=0` Chained Launch で直結 |
| `B=4〜16`（および `Persistent-M1` 非適用な `top_k=10` 単一 GPU） | 融合ルーター（`moe_decode_plan*`）＋動的 grouped 経路 | ルーター完了後に MCU が `*hit_count` / `hit_rows[]` を読み取り、**実数 `grid_override_z` 設定・0 ヒット時スキップ・バリアント切替・`barrier=0` 連鎖投入**を実行 |
| `B > 16` / Prefill | 従来の多段ルーター＋通常 grouped GEMM | `active_rows > chain_max_rows (32)` により自動で `barrier=1` 静的ディスパッチへフォールバック |

## 2. 1 層分の実行タイムラインと同期境界設計

MoE 動的ディスパッチでは、**「ルーターが VRAM に書いた `*hit_count` を MCU が読んで次パケットの `grid_z` を決める」** ため、ルーター直後に 1 回だけ MCU 側のデータ依存同期が入ります。この同期コストを最小化しつつ、後段の Expert 演算群を `barrier=0` で途切れなく流し込みます。

### 1 層のノード構成（`B=4〜16` Decode 例）

| 順序 | ノード種別 | AQL `barrier` | MCU の動作 | 意図 |
| :---: | :--- | :---: | :--- | :--- |
| 1 | Attention 列（RMSNorm → QKV → RoPE → PagedAttn → O-proj） | `0`（チェーン） | 先読みしつつ `coalesce` バッチ投入 | 層間の CP バリアを排除 |
| 2 | Router Linear (`hidden → num_experts`) + Shared Gate Linear | `0`（チェーン） | そのまま連続投入 | Attention 出力から途切れず実行 |
| 3 | `moe_decode_plan*`（融合ルーター、`kMcuNodeSyncChain` 付与） | `0`（チェーン） | 発行後、**即座に doorbell をフラッシュ**し、先読みを停止 | MCU が結果を待つ前に CP へ確実に届け、デッドロックを防ぐ |
| 4 | **MCU 動的解決フェーズ**（カーネル起動なし） | — | `chain_counter >= router_end_target` を待機 → `agent acquire` + `s_dcache_inv` → `*hit_count` / `hit_rows[]` を読取 → 後続ノードの `runtime_bindings` を更新 | CPU 往復ゼロ・約 1〜2 µs で実グリッド数とバリアントを確定 |
| 5 | Shared Expert (`shared_gate_up` → `SwiGLU` → `shared_down`) | `0`（チェーン） | `*hit_count == 0` でも常に投入 | Routed Expert 群と同一チェーンまたは並行パイプラインで実行 |
| 6 | Routed `gate_up_swiglu`（`kMcuNodeDynamicMoE`） | `0`（チェーン） | `*hit_count == 0` なら `enabled = 0` でスキップ。非 0 なら `grid_override_z = *hit_count`、選択した `variant_override` で投入 | 空ワークグループの起動コストを完全排除 |
| 7 | Routed `down`（`kMcuNodeDynamicMoE`） | `0`（チェーン） | 同上（`grid_override_z = *hit_count`） | `gate_up_swiglu` 完了と `barrier=0` で重畳起動 |
| 8 | `moe_combine` + Residual Add | `0`（チェーン） | 通常通り 1 発投入し、次層の Attention へ連結 | MoE 出口から次層入口までの隙間をゼロ化 |

### 設計上の最重要ポイント：`prepared_enabled`（先読み）との干渉防止
`project-pick` の `micro_fsm_run_once.h`（414〜544 行目）は、`prepared_enabled != 0` のときに次ディスパッチの kernarg と AQL パケットを先行構築します。もし先読みスキャンが **`moe_decode_plan*` を跨いで `gate_up_swiglu` のパケットを先に組んでしまうと、更新前の古い `grid_override_z` で AQL パケットが確定してしまう** バグが起きます。

これを防ぐため、先読みスキャン（415 行目のループ）に以下の 2 条件を追加します。
1. 現在実行中のノードに `kMcuNodeSyncChain` が立っている場合、先読みを禁止する。
2. スキャン先の候補ノードに `kMcuNodeDynamicMoE` が立っている場合、その手前で先読みを打ち切る。

## 3. データ構造とメモリ契約

### 3.1 `shelf` 側 `MoePlanScratch` とのアドレスバインド
`include/shelf/runtime/program/moe_plan_scratch.h` のオフセット定義（すべて `uint32_t` 単位）をそのまま利用します。ホスト側のプラン構築時に各層の `MoePlanScratch` ベースアドレス `scratch_u32` から以下のポインタを解決し、MCU 側テーブルへ渡します。

- `hit_count_ptr = scratch_u32 + scratch.hit_count_offset`（`const uint32_t*`, 1 要素）
- `hit_rows_ptr  = scratch_u32 + scratch.hit_rows_offset`（`const uint32_t*`, 最大 `group_capacity` 要素）
- `hit_slot_ptr  = scratch_u32 + scratch.hit_slot_offset`（`const uint32_t*`, 最大 `group_capacity` 要素）
- `sel_expert_ptr = scratch_u32 + scratch.sel_expert_offset`（`const int32_t*`, `B=1` 最適化用）
- `sel_weight_ptr = scratch_u32 + scratch.sel_weight_offset`（`const float*`, `B=1` 最適化用）

※ EP / オフロードを使わず全 Expert が VRAM 常駐の場合、`launch_moe_decode_plan*` は `hit_count` と `group_count` の双方に同一値を書き込みます。オフロード併用時（`launch_moe_slot_scan_split`）でも VRAM 側 GEMM の実グループ数は `hit_count` に入るため、MCU は常に **`hit_count_ptr`** を正として参照します。

### 3.2 `fsm_contract.h` への追加契約

```cpp
// McuPlanNode::flags への追加ビット
enum : uint32_t {
    kMcuNodeDispatch      = 1u << 0,
    kMcuNodeWait          = 1u << 1,
    kMcuNodeEnd           = 1u << 2,
    kMcuNodeChainCapable  = 1u << 3,
    kMcuNodeForceBarrier  = 1u << 4,
    kMcuNodeDynamicMoE    = 1u << 5,  // grid_override_z / variant_override が動的に書き換わるノード
    kMcuNodeSyncChain     = 1u << 6,  // このディスパッチ完了を MCU 自身が待ってから MoE 解決を実行
};

// 1 層の MoE 動的解決記述子（GpuMcuFsmState に配列として保持）
struct alignas(16) McuMoEDynamicRule {
    const uint32_t* hit_count_ptr = nullptr;   // MoePlanScratch::hit_count
    const uint32_t* hit_rows_ptr  = nullptr;   // MoePlanScratch::hit_rows[0..hit_count-1]
    uint32_t group_capacity = 0;               // 上限クランプおよび異常検知用
    uint32_t dense_row_threshold = 4;          // max_rows >= threshold なら dense バリアント選択

    // このルールが書き換える対象ノード（最大 4 ノード: gate, up, swiglu, down 等）
    uint32_t target_count = 0;
    uint32_t target_pc[4] = {0, 0, 0, 0};

    // 各対象ノードに対応する疎/密バリアント ID（0xFFFF なら切替なし）
    uint16_t sparse_variant[4] = {0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu};
    uint16_t dense_variant[4]  = {0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu};
};
```

- `McuPlanNode::input_slot`（`kMcuNodeSyncChain` が立っているルーターノードでは未使用）に `McuMoEDynamicRule` 配列のインデックスを格納すれば、`McuPlanNode` の構造体サイズ（28 B）を 1 バイトも増やさずに済みます。

## 4. MCU 内の動的解決アルゴリズム（段階別設計）

レジスタスピル（`sgpr=85, vgpr=191, spill=0`）を守るため、動的解決ロジックはすべて `__noinline__` 関数 `mcu_resolve_moe_dynamic_rule()` に隔離します。

### Phase A（必須の最小構成）：`*hit_count` による実グリッド数設定と 0 ヒットスキップ
1. **Doorbell フラッシュと完了待機**:  
   `kMcuNodeSyncChain` を持つ `moe_decode_plan*` を発行した直後、`coalesce` モードの未通知 doorbell を即座にフラッシュし、`chain_counter >= expected_router_blocks` を `s_sleep(1)` でポーリングする（`chain_enabled == 0` の場合は `completions[node.completion_slot]` 完了で待機）。
2. **`gfx1201` メモリ可視化**:  
   待機完了後、MCU 側で以下を実行してから VRAM を読む。
   ```cpp
   __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
   #if defined(__GFX12__)
   asm volatile("s_dcache_inv\n\ts_wait_kmcnt 0x0" ::: "memory");
   #endif
   ```
   ※ `moe_decode_plan*` がベクターストアで書いた `*hit_count` を MCU がスカラーロード（`s_load`）で読むため、`s_dcache_inv` を省略すると前層または前ステップの古い `*hit_count` を掴む致命的バグになる。
3. **バインディング更新**:  
   `uint32_t active_groups = *rule.hit_count_ptr;` を読み出し、異常値ガード `if (active_groups > rule.group_capacity) active_groups = rule.group_capacity;` を適用した上で、各 `target_pc[i]` の `runtime_bindings[pc]` を更新する。
   - `active_groups == 0u`: `binding.enabled = 0u`（EP ランクで自ノード担当 Expert が 0 個の層を丸ごとスキップ）。
   - `active_groups > 0u`: `binding.enabled = 1u`、`binding.workgroup_count_z = active_groups`（`x, y` はテンプレート値を維持するため `0` または既存値を保持）。
   - **重要**: 書き換えた `runtime_bindings[pc]` を後続の通常パスで読む際、`mcu_override_geometry()` が AQL パケットの `grid_size_z` と kernarg 内の launch metadata / hidden args の `block_count_z` を更新するため、Worker 側カーネルの変更は原則不要（ただし `mcu_chain_done()` の単一出口不変条件を満たすため、早期 `return` していた `resolve_group_plan()` 失敗パスは `mcu_chain_done()` へ合流させる）。

### Phase B（`B=4〜16` 向け拡張）：`hit_rows[]` スキャンによる疎密バリアント切替
Phase A と同じ同期点の中で、`hit_rows_ptr[0 .. active_groups - 1]` を走査して `max_rows` を算出します。

- **スキャンコスト**: `B=16, top_k=10` でも `active_groups <= 160` なので、MCU の 32 レーン（全レーンを使うか、単一レーンでも 160 回ループは L1 キャッシュヒットで数百サイクル ≒ 0.3 µs）で瞬時に終わります。
- **バリアント選択**:
  - `max_rows < rule.dense_row_threshold`（例: 全グループが 1〜3 行しか当たっていない疎な層）→ `binding.variant_override = rule.sparse_variant[i]`（メモリ帯域特化・細粒度タイル版）。
  - `max_rows >= rule.dense_row_threshold`（複数トークンが衝突して密になった層）→ `binding.variant_override = rule.dense_variant[i]`（WMMA 16 行タイル版）。
- **将来拡張（2 バケット分割）**: 同一層内に「1 行の Expert が 40 個」と「8 行の Expert が 5 個」が混在するケースでは、融合ルーター側で `hit_rows` を「疎グループ配列（`< threshold`）」と「密グループ配列（`>= threshold`）」の 2 本に分けて出力し、MCU がそれぞれ別バリアント＋実カウント `grid_override_z` で 2 発連続投入する構成へ自然に拡張できます。

### Phase C（`B=1, top_k=10` 単一 GPU 向けの設計選択）
`B=1, top_k=10` 単一 GPU では、以下の 2 案を比較検証します。

| 比較項目 | 案 1：`Persistent-M1` の `top_k=10` 拡張＋MCU 層間連結 | 案 2：MCU 内で Top-10 選択＋重み実アドレス直埋め GEMV |
| :--- | :--- | :--- |
| 動作構造 | 既存の 64 CTA 常駐メガカーネルの `top_k == 8` 制限を `10` まで拡張し、MCU は Attention〜MoE 間の層間連結のみ担当 | Router Linear 完了後に MCU 32 レーンで Softmax + Top-10 を計算し、選んだ 10 Expert の重みアドレスを kernarg に直埋めして直接 GEMV を投入 |
| 強み | 64 CTA 内で Shared Expert と Routed Expert を完全並列実行でき、すでに `+20.6%` の実績がある | `Persistent-M1` のようなモデル形状ハードコード（`H=2048, I=512`）が不要で、任意の量子化形式・`top_k` に汎用適用可能 |
| 懸念点 | モデル形状ごとに専用メガカーネルの保守が必要 | 10 Expert を個別ディスパッチにすると 1 Expert あたりのグリッドが小さく（`I=512` だと 4〜8 ブロック）、`barrier=0` で重ねても CU 占有率に注意が必要 |
| 推奨優先度 | **`B=1` 最速化の本命（優先実装）** | **汎用モデル・新規量子化形式のフォールバック本命** |

## 5. Worker カーネル側の必須調整点（`shelf` 側）

`barrier=0` Chained Launch と動的 `grid_override_z` を組み合わせる際、`shelf` の grouped MoE カーネル側で守るべき不変条件は 2 点だけです。

1. **単一出口不変条件（早期 `return` の除去）**:  
   `moe_dispatch.hip` 134〜141 行目の `if (!resolve_group_plan(...)) return;` のような早期リターンが `mcu_chain_wait()` と `mcu_chain_done()` の間に残っていると、早期リターンしたワークグループが `chain_counter` を加算せず後続カーネルが永久待機します。
   - **対処**: `if (resolve_group_plan(...)) { /* 本処理 */ }` の形に書き換え、全ワークグループが必ず末尾の `mcu_chain_done()` を通過してから終了する構造にします。
2. **`kMcuNodeSyncChain` ルーターカーネルの完了可視化**:  
   `moe_decode_plan*` は末尾で `mcu_chain_done()`（`__builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent")` → `__syncthreads()` → `atomic_fetch_add(ctr, 1, RELEASE, AGENT)`）を実行します。これにより、`*hit_count` / `hit_rows[]` への書き込みが `chain_counter` の加算より前にエージェントスコープへ公開されることが保証されます。

## 6. 安全性・フェイルセーフと検証計画

### 安全ガード
- **スピンタイムアウト**: MCU の `chain_counter` 待機ループに `kMcuCompletionSpinLimit` と `state->stop_requested` チェックを入れ、Worker 異常時に GPU がハングしないようにする。
- **範囲外クランプと Fault 記録**: `*hit_count_ptr > rule.group_capacity` を検知した場合、デバッグビルドでは `mcu_fault(state, McuFaultCode::invalid_node, ...)` で即停止、リリースビルドでは `group_capacity` へクランプしつつログへ記録する。
- **レジスタスピル回帰防止**: `mcu_resolve_moe_dynamic_rule()` を `__noinline__` とし、`tools/check_kernel_spills.py` で Persistent Supervisor の `scratch_segment_size == 0` を CI ゲート化する。

### 段階的検証ステップ
1. **Step 1（単層 E2E 正当性・ビット一致）**: `test_moe_layer_e2e` 相当の 1 層 MoE（`B=1, 4, 16`, `top_k=10`）で、MCU 動的 `grid_override_z = *hit_count` 経路と既存 HIP Graph 経路の出力が `max_abs = 0`（ビット一致）であることを確認。
2. **Step 2（`gfx1201` スカラーキャッシュ耐久テスト）**: 毎反復で異なる `*hit_count`（`0, 1, 10, 40, 120` 等）を生成する合成ルーターを 5,000 回連続実行し、MCU が古い `*hit_count` を掴まないこと（`s_dcache_inv` の有効性）を確認。
3. **Step 3（実モデル性能計測）**: Qwen4-35B-A3B（R9700 × 1、`c=1 / c=4 / c=16`）で以下を比較計測する。
   - `rocprofv3` による MoE サブブロック内の空ブロック削減率（投入ワークグループ総数の減少量）
   - `wall_clock64()` によるルーター同期点での MCU 待機時間（`sync_wait_us`）
   - E2E `tok/s`（特に `c=4` 392.0 tok/s → Radiance 519.3 tok/s、`c=16` 574.7 tok/s → Radiance 754.0 tok/s のギャップ縮小幅）
