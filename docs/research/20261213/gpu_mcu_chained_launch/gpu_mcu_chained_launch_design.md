# Persistent GPU-MCU `barrier=0` Chained Launch & `doorbell_batch` 最適化 設計書

対象ベースライン: `project-pick`（PhaseShift GPU-MCU ランタイム）  
対象アーキテクチャ: AMD RDNA4 (`gfx1201`)  
関連パッチ: `gpu_mcu_chained_launch_and_doorbell.patch`

## 1. 目的と設計方針（なぜこの変更を行うか）

RDNA4 における LLM Decode（小バッチ・高頻度ディスパッチ）では、1 トークンあたり 500〜1,000 回以上のカーネルが連続起動します。`project-pick` の Persistent GPU-MCU はホスト介入を排除し、32 層 static region で Host HIP 比 26.9% の高速化（22.90 ms → 16.739 ms）を達成していますが、現行の `micro_fsm_run_once.h` には以下の 3 つのボトルネックおよび不具合が残っています。

1. **全ディスパッチ一律の AQL `barrier=1` による CP/MEC ドレイン遅延**  
   現行コードは `state->barrier != 0u` を全ノード一律に適用しており、Command Processor (CP/MEC) が前カーネルの全ウェーブ完了を待ってから次カーネルを投入します。Radiance の実測（`r4d_chain.h`）では、このハードウェアバリアを解除（`barrier=0`）して Worker 側のエージェントスコープ・アトミックカウンタ待機へ移すことで、31B DFlash2 ステップ（14 ms）から約 1.3 ms（約 9〜10%）を削減できています。
2. **`doorbell_mode = coalesce` におけるデッドロックおよび終了順序バグ**  
   現行の `micro_fsm_run_once.h` には、`coalesce` モードで `doorbell_batch > 1` を使うと致命的な不具合を起こす 2 箇所があります。
   - **デッドロック**: 312 行目および 507 行目の `mcu_make_queue_space()` が、`pending_doorbell > 0`（未通知パケットあり）のまま `read_index` の前進をスピン待機します。未通知パケットが `queue_ahead_depth` 枠を占めていると CP が消費できず永久停止します。
   - **完了通知の順序逆転**: 645〜661 行目の `kMcuNodeEnd` 終了処理で、`mcu_publish_done()` を呼んだ**後**に `ring_aql_doorbell()` を実行しています。外部監視側が完了を検知した時点で最終バッチの doorbell がまだ押されていない競合状態を生みます。
3. **`prepared_enabled`（次ノード先読み）との状態不整合**  
   現行の `micro_fsm_run_once.h` は通常パス（226〜343 行目）と先読みプリフェッチパス（433〜544 行目）の 2 経路で kernarg 構築とパケットステージングを行います。ノード単位の `barrier=0` 判定と累積ブロック数カウンタを両経路で統一管理しないと、先読み有効時に `target` 値がズレてデッドロックします。

本設計は、**既存の `barrier=1` 動作と完全な後方互換を保ちつつ**、`barrier=0` Chained Launch と安全な `doorbell_batch` 最適化を最小差分かつ **Supervisor のレジスタスピル 0（`spill=0`）を維持** したまま組み込むことを意図しています。

## 2. 変更ファイル一覧と設計意図マトリクス

| ファイル | 変更内容（どのように / How） | 設計意図（なぜ / Intent） |
| :--- | :--- | :--- |
| `include/.../infrastructure/mcu_chain.h`（新規） | `McuChainRec`（32B）、定数（`kMcuChainRecOffset = 384u`, `kMcuChainMagic`, `kMcuChainCheckSalt`）、Worker 用 `mcu_chain_wait<UsesScalarDataCache>()` / `mcu_chain_done()` を定義 | Supervisor と Worker が同一のレイアウト契約を共有しつつ、Worker 側で追加引数や VGPR を一切消費せずにチェーン同期を行えるようにするため |
| `include/.../execution/fsm_contract.h` | `McuPlanNode::flags` に `kMcuNodeChainCapable` (`1<<3`) と `kMcuNodeForceBarrier` (`1<<4`)、`McuDispatchRecord::flags` に `kMcuRecordChained` (`1<<6`) を追加 | 全カーネル一律ではなく、ノード単位でチェーン可否と境界バリア強制を制御し、デバッグトレースで `barrier=0` 発行を観測可能にするため |
| `include/.../execution/micro_fsm.h` | `GpuMcuFsmRunContext` に `chain_issued_blocks` / `chain_prev_was_chained`、`GpuMcuFsmState` と `GpuMcuFsmConfig` に `chain_counter` / `chain_enabled` / `chain_max_rows` / `active_rows` を追加 | セッション通算の単調増加ブロックカウンタを永続コンテキストに保持し、`rows > 32` 時の自動フォールバックをホスト／GPU ルーターから動的制御するため |
| `src/.../execution/detail/micro_fsm_host.h` | `GpuMcuFsm::configure()` でチェーン設定を `GpuMcuFsmState` へ転記し、`chain_enabled != 0` 時に `chain_counter != nullptr` と `kernarg_slot_stride >= kMcuChainRecOffset + sizeof(McuChainRec)` および各バリアントのメタデータ末尾との非重複を検証 | レイアウト違反による kernarg 破壊やヌルポインタ参照を起動前（ホスト設定時）に確実に弾くため |
| `src/.../execution/detail/micro_fsm_run_once.h` | `__noinline__ mcu_apply_chain_record()` と `__forceinline__ mcu_flush_doorbell()` を追加。通常・先読み両パスでチェーン記録と `barrier` 決定を統一。`mcu_make_queue_space()` 直前・`kMcuNodeEnd` の `mcu_publish_done()` 直前・`fault`/`stopping` 時にフラッシュを追加。初回発行（`run_issues == 0`）を即時 doorbell 化 | 1) Persistent Supervisor の `spill=0` を維持する 2) `coalesce` デッドロックと完了通知の順序逆転を根絶する 3) 初回パケットのコールドスタート遅延を消すため |

## 3. Kernarg メモリレイアウトと `McuChainRec` の設計（How & Intent）

### どのように配置するか
全バリアント共通の kernarg スロット内で、固定バイトオフセット `kMcuChainRecOffset = 384u` に 32B の `McuChainRec` を配置します。

| オフセット範囲 | 内容 | 書き込み主体 |
| :--- | :--- | :--- |
| `0 .. explicit_args_bytes - 1` | カーネル明示引数 | `mcu_build_kernarg()` |
| `align8(explicit) .. +23` | HSA Hidden Args（24B、必要時） | `build_aql_hidden_args()` |
| `align16(kernarg_segment_size) .. +15` | AQL Launch Metadata（16B） | `build_aql_launch_metadata()` |
| `kMcuChainRecOffset (384) .. +31` | **`McuChainRec`（32B, 16B align）** | `mcu_apply_chain_record()` |

```cpp
struct alignas(16) McuChainRec {
    uint64_t magic;   // 0x5053434841494E31ull ("PSCHAIN1")
    uint64_t target;  // このディスパッチ開始前に完了しているべき累積ブロック数
    uint64_t* ctr;    // Agent-scope 単調増加 64bit カウンタ（VRAM）
    uint64_t check;   // magic ^ target ^ (uintptr_t)ctr ^ kMcuChainCheckSalt
};
```

### どんな意図か
1. **固定オフセットにする意図**: Worker カーネルは自身の `kernarg_segment_size` を実行時に参照せず、`(const McuChainRec*)((const char*)__builtin_amdgcn_kernarg_segment_ptr() + kMcuChainRecOffset)` の 1 スカラー命令で読み出せます。これにより既存カーネルの関数シグネチャを一切変更せずに済みます。
2. **`magic` + XOR `check` を設ける意図**: 同一カーネルバイナリを「通常の HIP Launch（チェーンレコード無し）」と「GPU-MCU 経由の Chained Launch」の両方で共用できるようにするためです。通常起動時はオフセット 384B にランダム値や 0 が入っているため、64bit マジック値と 4 要素 XOR チェックの両方が一致しない限り no-op として安全に素通りします。
3. **非チェーン時に `rec->magic = 0ull` を明示クリアする意図**: MCU の kernarg スロットリングは複数反復で再利用されます。前回の反復で同じスロットに書かれた有効な `McuChainRec` が残っていると、非チェーン実行時に Worker が古い `target` を誤認して待機・加算してしまうため、非チェーン経路では必ず `magic = 0ull` で無効化します。

## 4. `barrier=0` 状態遷移とプリフェッチ整合の設計（How & Intent）

### どのように判定・遷移するか
`mcu_apply_chain_record()` がノードごとのチェーン適格性と AQL `barrier` ビットを決定します。

1. **適格条件 (`eligible`)**:
   - `state->chain_enabled != 0u`
   - `state->chain_counter != nullptr`
   - `state->active_rows <= state->chain_max_rows`（デフォルト上限 32）
   - `(node.flags & kMcuNodeChainCapable) != 0u`
   - `(node.flags & kMcuNodeForceBarrier) == 0u`
2. **ブロック数計算**: `grid_override_{x,y,z}` が非 0 なら上書き値、0 なら `state->variants[node.variant_id].workgroup_count_{x,y,z}` を採用し、`blocks = gx * gy * gz` を算出します。
3. **状態遷移表**:

| 直前ディスパッチ (`chain_prev_was_chained`) | 現在ディスパッチ (`eligible`) | `McuChainRec` 書込 | AQL `barrier` ビット | `chain_issued_blocks` 更新 |
| :--- | :--- | :--- | :--- | :--- |
| `0`（非チェーン／先頭／`Wait` 直後） | `true` | 有効書込 (`target = issued`) | **`1`（有効）** | `issued += blocks` |
| `1`（チェーン中） | `true` | 有効書込 (`target = issued`) | **`0`（解除）** | `issued += blocks` |
| `1`（チェーン中） | `false` | `magic = 0ull` | **`1`（有効）** | 変更なし |
| `0`（非チェーン） | `false` | `magic = 0ull` | **`1`（有効）** | 変更なし |

4. **`prepared_enabled` プリフェッチ経路の整合**:  
   ローカル変数 `bool prepared_barrier_zero = false;` を追加し、先読みパスで `mcu_apply_chain_record()` の戻り値を保存します。次の反復で `if (prepared)` を通った際は、再計算せず `node_barrier_zero = prepared_barrier_zero;` をそのまま `gpu_mcu_aql_commit_packet()` へ渡します。

### どんな意図か
1. **「非チェーン → チェーン」の 1 発目だけ `barrier=1` にする意図**: 直前の非チェーンカーネルは `chain_counter` を加算しません。もし 1 発目のチェーンカーネルを `barrier=0` で出すと、前段の非チェーンカーネル完了前に走り出してデータ競合を起こします。1 発目のみ HW バリアで前段を確定させつつ自身の終了時に `chain_counter` を加算させることで、2 発目以降を安全に `barrier=0` で連結できます。
2. **`chain_issued_blocks` をプランや `kMcuNodeWait` でリセットしない意図**: 64bit 単調増加カウンタにすることで、ホスト側で毎ステップ `hipMemsetAsync(chain_counter, 0)` を挟む同期コストを排除できます。また、`prepared_enabled` の先読みスキャン（414〜432 行目）は `kMcuNodeWait` を跨いで次のディスパッチを先読みする構造ですが、カウンタが単調増加であれば先読み時点の `target` が `kMcuNodeWait` 通過後もそのまま有効であり続けます。ただし `kMcuNodeWait` 通過後は外部カーネルが割り込む可能性があるため、`ctx.chain_prev_was_chained = 0u` に戻して次ディスパッチの 1 発目を安全側に倒します。
3. **`active_rows > 32` で自動フォールバックする意図**: Prefill や大バッチ時は後続カーネルのブロック数が膨大になり、`barrier=0` で先行起動した待機ブロックが全 CU/WGP を埋め尽くして前段カーネルの実行を阻害（ライブロック／著しい減速）します。Radiance の知見に合わせて `chain_max_rows = 32` を上限とし、超過時は自動的に `barrier=1` へ落とします。
4. **`mcu_apply_chain_record()` を `__noinline__` にする意図**: `full_transformer_static_region.md` の実績値（`sgpr=85, vgpr=191, spill=0`）が示す通り、Persistent Supervisor のメインループはレジスタ余裕が極めて少ない状態です。64bit 乗算や XOR 計算、バリアント参照をインライン展開すると VGPR スピルが発生し、ディスパッチループ全体が遅くなるため、既存の `mcu_build_kernarg` と同様に `__noinline__` で隔離します。

## 5. `doorbell_batch` 最適化と 2 つのバグ修正（How & Intent）

### どのように変更するか
1. **共通フラッシュ関数 `mcu_flush_doorbell()` の導入**: 570 行目と 646 行目に重複していたフラッシュ処理を共通化します。
2. **`mcu_make_queue_space()` 直前の先読みフラッシュ（通常パス・プリフェッチパス両方）**:  
   `pending_doorbell != 0u && doorbell_mode == McuDoorbellMode::coalesce` の状態で `(queue_slot - mcu_read_index(queue)) >= effective_limit` が成立していたら、`mcu_make_queue_space()` に入る前に `mcu_flush_doorbell()` を呼び出します。
3. **初回パケットの即時 doorbell**:  
   `McuDoorbellMode::coalesce` の判定を `if (!issued_any || pending_doorbell >= doorbell_batch)` に変更します。
4. **`kMcuNodeEnd` / `faulted` / `stopping` 終了時のフラッシュ順序修正**:  
   - 正常終了（`kMcuNodeEnd`）では **`mcu_flush_doorbell()` → `region_end_ts` 記録 → `mcu_publish_done()`** の順に実行します。
   - `faulted` / `stopping` 経路でも、既に AQL パケットを commit 済みの未通知分（`pending_doorbell != 0u`）があれば `mcu_publish_done()` より前にフラッシュします。

### どんな意図か
1. **`mcu_make_queue_space()` 直前フラッシュの意図**: `queue_ahead_depth` と `doorbell_batch` の組み合わせに関わらず、「未通知パケットがキュー枠を塞いで `read_index` が進まない」デッドロックを構造的に不可能にします。
2. **初回パケット即時 doorbell の意図**: `doorbell_batch = 8` のまま 1 発目のパケットから溜め込むと、GPU ワーカーは 8 パケット分の kernarg 構築が終わるまで完全にアイドル状態になります。1 発目だけ即座に CP を起こしてワーカーを走らせ、2 発目以降を 4〜8 パケット単位で束ねることで、起動レイテンシと doorbell オーバーヘッドの両方を最小化します。
3. **終了順序修正の意図**: ホスト側が `external_done_signal` の更新を見て即座に後続ストリーム投入や結果読み出しを行うケースで、最終バッチの doorbell 未通知によるハングや遅延を防ぎます。

### 推奨チューニングパラメータ（32〜64 層 Decode 向け）
- `doorbell_mode = static_cast<uint32_t>(McuDoorbellMode::coalesce)`
- `doorbell_batch = 4〜8`
- `queue_ahead_depth = 16〜32`（制約: `queue_ahead_depth >= 2 * doorbell_batch`、かつ `kernarg_slot_count >= queue_ahead_depth + 4`）

## 6. Worker カーネル側（`gfx1201`）同期プロトコルの設計（How & Intent）

`include/phaseshift/runtime/gpu_mcu/infrastructure/mcu_chain.h` に以下を実装します。

### どのように同期するか
- **入口 (`mcu_chain_wait<UsesScalarDataCache>()`)**:
  1. `__builtin_amdgcn_kernarg_segment_ptr() + kMcuChainRecOffset` から `McuChainRec` を取得し、`magic` と `check` を検証。不一致なら即リターン。
  2. `threadIdx == (0,0,0)` のみが `r->ctr` を `RELAXED / AGENT` でポーリングし、`*r->ctr >= r->target` を待機。最初の 8 回は `s_sleep(1)`、以降はグリッド総ブロック数に応じて `<=16: s_sleep(1)`、`<=64: s_sleep(4)`、`>64: s_sleep(16)` でバックオフ。
  3. `__syncthreads()` でブロック内全スレッドを揃えた後、`__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent")` を実行。
  4. `__GFX12__` かつ `UsesScalarDataCache == true` の場合、`asm volatile("s_dcache_inv\n\ts_wait_kmcnt 0x0" ::: "memory");` を発行。
- **出口 (`mcu_chain_done()`)**:
  1. `__builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent")` と `__syncthreads()` でブロック内全書き込みをエージェントスコープへ可視化。
  2. `threadIdx == (0,0,0)` が `mcu_chain_rec_ptr()` を再計算し、`__hip_atomic_fetch_add(r->ctr, 1ull, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT)` を実行。

### どんな意図か
1. **`s_dcache_inv` + `s_wait_kmcnt 0x0` の意図**: RDNA4 (`gfx1201`) では、agent-scope の acquire フェンスがベクターキャッシュ（L0V/L1/L2）のみを対象とし、**スカラーデータキャッシュ（K$）を無効化しません**。前段カーネルが書き換えたポインタ・RoPE 位置・MoE ルーター出力を後段カーネルが `s_load` で読むと古い値を掴む不具合が発生します（Radiance の実測では約 1,800 回に 1 回発生）。これを確実に防ぐため、`UsesScalarDataCache = true` をデフォルトにし、K$ を一切使わない純粋ベクターカーネルのみ `false` でオプトアウトできる設計にしています。
2. **グリッド規模別バックオフの意図**: 小グリッド（RMSNorm や単一ヘッドなど）は待機終了後の立ち上がりレイテンシが支配的なため `s_sleep(1)` で即応させ、大グリッド（GEMV/GEMM など）はスピンによるメモリファブリック競合と消費電力を抑えるため `s_sleep(4〜16)` で間引きます。
3. **単一出口不変条件**: `kMcuNodeChainCapable` を付与するカーネルでは、全ワークグループが早期 `return` せず必ず 1 回 `mcu_chain_done()` を通る構造にする必要があります。早期 `return` するブロックが存在すると `*ctr` が `target` に到達せず後続が永久待機するため、範囲外ブロックであっても末尾の `mcu_chain_done()` へ合流させてから終了してください。

## 7. パッチ適用手順と検証計画

### パッチ適用
リポジトリルート（`project-pick/`）で以下を実行します。

```bash
git apply --check gpu_mcu_chained_launch_and_doorbell.patch
git apply gpu_mcu_chained_launch_and_doorbell.patch
```

### 検証ステップ
1. **レジスタスピル回帰テスト**: `micro_fsm.hip` を `--save-temps` 付きでビルドし、`gpu_mcu_fsm_kernel` の `scratch_segment_size == 0`（`spill=0`）が維持されていることを確認。
2. **`coalesce` デッドロック耐性テスト**: `queue_ahead_depth = 4, doorbell_batch = 8, doorbell_mode = coalesce` の意図的に詰まりやすい設定で 1,000 反復実行し、ハングせず完了することを確認。
3. **スカラーキャッシュ整合テスト（`gfx1201` 実機）**: 前段カーネルが VRAM 上の定数テーブルを書き換え、後段カーネルが `s_load` で参照するチェーン構成を 5,000 回以上連続実行し、全反復でビット一致することを確認。
4. **エンドツーエンド性能比較**: 32 層 static region に対し、(A) `barrier=1 / per_packet / depth=4` と (B) `chain_enabled=1 / coalesce(batch=4〜8) / depth=16〜32` で `region_end_ts - region_start_ts` および `mid_region_queue_empty_count` を比較。
