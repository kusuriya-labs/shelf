# Stage 3 詳細設計・実装手順書：GPU-MCU ロスレス統合・サブミリ秒 REWIND 時分割採択・ABI 契約

- **上位計画**: [README.md](README.md)
- **実験 ID**: `exp-eng-s3`
- **目的**: Stage 1（L2 フランケン Engram）および Stage 2（L1 学習 Engram）のうち Gate を通過した成果を、`shelf` の **GPU-MCU 常駐 FSM（WGP 0）** へネイティブ統合する。平常時はホスト往復ゼロ・$\alpha = 0$（`MAX_DELTA_LOGIT == 0.0f`）で最速自律バーストを維持し、`abstain` 発火時のみ **GPU 内サブミリ秒 REWIND ＋ 固定 2 スロット時分割比較（Slot 0 Anchor / Slot 1 Winner）＋ オンデマンド `SCOPE_SYS` L2 応答** により、速度・品質の双方で完全ロスレスな知識増強ランタイムを完成させる。
- **前提**:
  - Gate 1（L2）または Gate 2（L1）の少なくとも一方が `ACCEPT` であること（両方通過時は L1→L2 の 2 段調停、片方のみ通過時は通過層のみ有効化）。
  - `project_sugar` の `meta_guard_abi.h` / `micro_fsm_in_wgp_meta_guard.h` / `inkling2/mcu_decode.hip` が作業ブランチに統合済みであること。

---

## 1. GPU-MCU 統合における物理制約と設計原則

R9700（`gfx1201`）上の GPU-MCU で厳守すべき物理法則（[docs/mcu/architecture.md](../../../mcu/architecture.md)、[project_sugar_gpu_mcu_cheats_roadmap.md](../../../mcu/project_sugar_gpu_mcu_cheats_roadmap.md)）：

1. **空間並列ではなく時間分割（REWIND）**:
   - MoE モデル（`Inkling-2-Mini` 128 experts top-8 / `Qwen4-35B-A3B` 256 experts top-8）では、`B=2` で「素の軌道 vs 記憶注入軌道」を空間並列実行すると Coupon Collector 効果でユニーク Expert 数が膨張し GDDR6 640 GB/s 帯域が詰まる。
   - 代わりに **常にバッチ 1 のまま「素の軌道 → REWIND → 記憶注入軌道」を時分割実行し、固定 2 スロット（Anchor + Winner）で潜在スコア比較する**。
2. **ホットパスでのホスト同期ゼロ**:
   - 通常ステップ（95%+）は WGP 0 FSM が単独で自律バーストを回し、L1・L2 のどちらも呼ばない。
   - ホスト側の `mmap`（L2 ドナー Engram）や L1 記憶ストアへ問い合わせるのは、**Sidecar が `abstain` を発火した数%のレア経路のみ**とする。
3. **HSACO ゼロスピルと LDS 予算**:
   - `shelf_gpu_mcu_fsm_kernel`（1 CTA / 256 threads / 2 KiB dynamic LDS）の VGPR・LDS を圧迫しないよう、新規制御状態は最小限の整数・FP32 スカラーに抑え、`vgpr_spill == 0`, `sgpr_spill == 0`, `private_segment_fixed_size == 0`, `Waterfall == 0` を必須ゲートとする。
4. **同一バースト REWIND 不変条件**:
   - すべての GPU 内 REWIND は `(cur_pos - sn.pos) == (cur_burst_step_idx - sn.output_step_idx)` を満たす場合にのみ実行する。SSE ストリーミング等でバーストを跨ぐ場合は安全にホスト折り返し経路へフォールバックする。

---

## 2. ABI 拡張設計（`meta_guard_abi.h` / `mcu_decode_abi.h`）

既存の `McuMetaGuardPolicy`・`McuSidecarPolicy`・`McuSidecarV5Weights` の後方互換性を保ちつつ、既定 `enabled == 0` で完全に無影響となるよう構造体を拡張する。

### 2.1 Sidecar v5 出力ヘッド拡張（任意・Gate 2 で Foil 識別強化が必要な場合）

現行の `McuSidecarV5Weights::w_out` は `5 × 64 float = 1,280 B`（`[alpha, stop, rewind, abstain, prm_fail]`）。
ここに 2 ヘッド追加しても **`+512 B`（合計 1,792 B、総重みサイズ 696.5 KB）** に収まり、WGP 0 の実行時間はほぼ変わらない。

- **第 6 ヘッド `knowledge_miss`（記憶想起トリガー）**: 「推論ミスではなく純粋な知識欠如であり、外部知識（L1/L2）を足せば解ける可能性が高いか」を専用予測する。
- **第 7 ヘッド `engram_gain`（注入有効性検算）**: 記憶注入後の 2nd Pass で「注入された記憶が今の問いに本当に噛み合っているか（Foil ではないか）」を直接スコア化する。

> [!NOTE]
> Phase 3a（初期統合）では既存 5 ヘッドの `abstain` と `prm_fail` のみで動作させ、新重み学習なしでも全経路が動く設計にする。第 6・7 ヘッドはバージョンフィールド `v5_out_dim ∈ {5u, 7u}` で切替可能とし、Stage 2 の Paraphrase/Foil トレースで再学習後に有効化する。

### 2.2 Dual-Engram 制御 ABI 構造体（`include/shelf/components/gpu_mcu/execution/dual_engram_abi.h`）

```cpp
#pragma once

#include <cstdint>

namespace shelf::runtime::gpu_mcu {

inline constexpr uint32_t kMcuDualEngramModeOff = 0u;
inline constexpr uint32_t kMcuDualEngramModeL1Only = 1u;
inline constexpr uint32_t kMcuDualEngramModeL2Only = 2u;
inline constexpr uint32_t kMcuDualEngramModeL1ThenL2 = 3u;

inline constexpr uint32_t kMcuDualEngramPhaseIdle = 0u;
inline constexpr uint32_t kMcuDualEngramPhaseWaitHost = 1u;
inline constexpr uint32_t kMcuDualEngramPhaseEvalL1 = 2u;
inline constexpr uint32_t kMcuDualEngramPhaseEvalL2 = 3u;
inline constexpr uint32_t kMcuDualEngramPhaseCommitted = 4u;
inline constexpr uint32_t kMcuDualEngramPhaseFallbackAbstain = 5u;

inline constexpr uint32_t kMcuHostReqNone = 0u;
inline constexpr uint32_t kMcuHostReqFetchL1 = 1u;
inline constexpr uint32_t kMcuHostReqFetchL2 = 2u;

inline constexpr uint32_t kMcuHostRespPending = 0u;
inline constexpr uint32_t kMcuHostRespReady = 1u;
inline constexpr uint32_t kMcuHostRespMiss = 2u;
inline constexpr uint32_t kMcuHostRespError = 3u;

struct alignas(64) McuDualEngramPolicy {
    uint32_t mode;
    uint32_t eval_window_steps;
    uint32_t max_l2_tokens;
    uint32_t l2_inject_mode;
    uint32_t l2_hash_mode;
    uint32_t enable_tournament;
    float l2_alpha;
    float th_abs_accept;
    float th_abs_delta_min;
    float th_prm_regress_max;
    uint32_t host_wait_spin_limit;
    uint32_t pad[5];
};

struct alignas(64) McuDualEngramState {
    uint32_t phase;
    uint32_t active_source;
    uint32_t trigger_step;
    uint32_t anchor_slot;
    uint32_t winner_slot;
    uint32_t l2_active_flag;
    uint32_t host_req_epoch;
    uint32_t host_resp_epoch;
    float base_p_abstain;
    float base_p_prm;
    float cand_p_abstain;
    float cand_p_prm;
    float active_alpha;
    uint32_t rescue_l1_count;
    uint32_t rescue_l2_count;
    uint32_t rollback_count;
};

struct alignas(64) McuDualEngramHostMailbox {
    uint32_t req_epoch;
    uint32_t req_kind;
    uint32_t trigger_pos;
    uint32_t tail_len;
    uint32_t resp_epoch;
    uint32_t resp_status;
    uint32_t l2_valid_rows;
    uint32_t l1_attached_pages;
    uint32_t tail_tokens[32];
    uint32_t pad[8];
};

}
```

### 2.3 `Inkling2McuDecodeArgs` への最小フック追加

- `const float* l2_engram_delta_buf`（`[hidden]` または `[max_l2_tokens, hidden]`、`nullptr` 時は完全スキップ）
- `const uint32_t* l2_active_flag_ptr`（デバイス常駐 1 ワード、`0` のときは L2 加算分岐を全ウェーブ均一スカラー分岐 `mcu_control_predicate` で即スキップ）
- `const float* l2_alpha_ptr`（デバイス常駐 FP32、`0.0f` 時はスキップ）
- **重要（均一分岐によるオーバーヘッド 0 化）**:
  - RDNA4（`gfx1201`）では、`__builtin_amdgcn_readfirstlane(*l2_active_flag_ptr) == 0u` によるスカラー分岐で L2 注入ブロックを飛び越えることで、平常時は命令発行・メモリアクセス・数値結果のすべてが完全ゼロオーバーヘッド・ビット一致となる。

---

## 3. 時分割トーナメントとオンデマンド `SCOPE_SYS` 協調プロトコル

### 3.1 状態遷移マシン（WGP 0 FSM `micro_fsm_in_wgp_meta_guard.h`）

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> IDLE : "dec == 0 (通常走行・l2_active=0・I/O ゼロ)"
    IDLE --> WAIT_L1 : "dec == 1 (abstain) かつ mode に L1 含む<br/>Anchor (Slot 0) は 16 step で確保済み"
    IDLE --> WAIT_L2 : "dec == 1 (abstain) かつ mode == L2Only"

    WAIT_L1 --> EVAL_L1 : "ホスト応答 READY (L1 KV ページまたは再構築済)"
    WAIT_L1 --> WAIT_L2 : "ホスト応答 MISS かつ mode == L1ThenL2"
    WAIT_L1 --> FALLBACK_ABSTAIN : "ホスト応答 MISS かつ L2 無効"

    EVAL_L1 --> COMMITTED : "自己検算 PASS (p_abs 改善 & prm 非劣化)"
    EVAL_L1 --> WAIT_L2 : "自己検算 FAIL → Anchor へ REWIND & L2 試行"
    EVAL_L1 --> FALLBACK_ABSTAIN : "自己検算 FAIL かつ L2 無効 → ロールバック"

    WAIT_L2 --> EVAL_L2 : "ホストがドナー行を H2D 転送 & READY<br/>Anchor へ REWIND・l2_active=1"
    WAIT_L2 --> FALLBACK_ABSTAIN : "MISS / タイムアウト"

    EVAL_L2 --> COMMITTED : "時分割比較 & 自己検算 PASS → l2_active=1 で継続"
    EVAL_L2 --> FALLBACK_ABSTAIN : "改善なし → l2_active=0・Anchor/元状態へロールバック"

    COMMITTED --> [*] : "回答完了"
    FALLBACK_ABSTAIN --> [*] : "従来通りユーザー確認を返却"
```

### 3.2 固定 2 スロット退避・復元（時分割 Best-of-2 の厳密契約）

[project_sugar_gpu_mcu_cheats_roadmap.md](../../../mcu/project_sugar_gpu_mcu_cheats_roadmap.md) の Priority 2（④）と完全に同じ 2 スロット構成を共用する。

| スロット | 保持内容 | 容量見積り（`Inkling-2-Mini` / `Qwen4-35B-A3B`） |
| :--- | :--- | :--- |
| **`Slot 0 (Anchor)`** | 思考開始 16 step 時点の KV 末尾ポインタ、Short-Conv 48 層（または Qwen4 GDN 30 層 FP32 State）、`McuSidecarState`、`sidecar_u_sum`、`sidecar_v5_hist`、`h3_ring`、`tok_hist` | `Inkling-2`: 約 2 MB（64 MB MALL 収容可）<br>`Qwen4`: 約 60 MiB（保存+復元 0.19 ms @ 640 GB/s） |
| **`Slot 1 (Winner / BaseBackup)`** | `abstain` 発火時点（32〜48 step）の素の軌道状態（必要時のみ退避。`abstain` 棄権フォールバック時はそのまま終了できるため、比較継続モードでのみ使用） | `Inkling-2`: 約 2 MB<br>`Qwen4`: 約 60 MiB |

### 3.3 L2 フランケン Engram のオンデマンド `SCOPE_SYS` 供給プロトコル

NemoSand の課題だった「毎トークン CPU/NVMe 同期」を回避するため、L2 が有効化された **まれな救済区間（1 回答あたり 1 回のみ、全リクエストの数%）** に限定して、軽量なホストヘルパースレッドと GPU-MCU がロックフリー・メールボックスで協調する。

1. **起動トリガー（GPU-MCU → Host）**:
   - WGP 0 FSM が `abstain` を検知し L2 試行へ遷移する瞬間だけ、直近 32 トークンと `u_bar`（`sidecar_u_sum / u_count`）を Pinned Host メモリ上の `McuDualEngramHostMailbox` へ書き込み、`req_epoch` を `__MEMORY_SCOPE_SYSTEM` の `__ATOMIC_RELEASE` で更新する。
   - **通常走行中は `req_epoch` が一度も更新されない**ため、ホストヘルパースレッドは休止（futex / 適応ポーリング）しており CPU 負荷はほぼゼロ。
2. **ドナー行解決と H2D（Host → GPU）**:
   - ホストヘルパーは `CausalUtf8SuffixBridge` で直近トークン列からドナー末尾 3 トークンを解決し、ドナー `mmap` テーブルから必要行（4 層 × 1,568 B = **6.27 KB/tok**）を収集して専用 Pinned ステージング領域へコピーし、補助ストリーム経由または GPU ゼロコピー Pinned 読み取り可能なバッファへ配置する。
   - 完了後、`resp_epoch` を `SCOPE_SYS` release ストアで通知する。
3. **L2 稼働中のステップ供給（救済バースト内）**:
   - 救済モード（`l2_active_flag == 1`）に入った後は、**トークン生成完了のたびに 1 トークン分（6.27 KB）だけホストヘルパーが次トークンのドナー行を先行準備**し、GPU 側の `decode_heads + W_graft` カーネルが受給空間ベクトル $\boldsymbol{\delta}$ を生成する。
   - あるいは、Stage 1 の評価結果で **「Anchor〜回答開始の最初の $N$ トークン（例: 64〜128 tok、知識の骨格が決まる区間）だけ注入すれば十分」** と判明した場合は、その区間完了時点で `l2_active_flag = 0` へ戻して再び 0-Host 最速バーストへ復帰する。
4. **安全タイムアウトと異常終了契約**:
   - FSM 側の `WaitHost` ループは `s_sleep(16)`〜`s_sleep(127)` バックオフを行いつつ `stop_requested` と `host_wait_spin_limit` を必ず監視する。
   - ホスト側異常またはタイムアウト時はハングせず即 `FALLBACK_ABSTAIN`（`l2_active = 0`）へ安全退避する。

---

## 4. 詳細実装手順（ステップ・バイ・ステップ）

### Step 3.1: ABI 追加と CPU オラクル・サイズ検査テスト
1. `include/shelf/components/gpu_mcu/execution/dual_engram_abi.h` を新規作成し、`static_assert(sizeof(...) % 64 == 0)` と `alignof(...) == 64` を検証する。
2. `include/shelf/runtime/gpu_mcu/execution/meta_guard_abi.h` の `McuMetaGuardArgs` 末尾へ `dual_engram_policy`, `dual_engram_state`, `dual_engram_mailbox` ポインタを追加する（既定 `nullptr` で完全無影響）。
3. CPU 単体テスト `test_gpu_mcu_dual_engram_cpu` で状態遷移（`IDLE → WAIT_L1 → EVAL_L1 → COMMITTED / ROLLBACK`、タイムアウト退避、同一バースト不変条件違反時の安全スキップ）を全分岐網羅テストする。

### Step 3.2: WGP 0 FSM（`micro_fsm_in_wgp_meta_guard.h`）への調停ロジック実装
1. `mcu_meta_guard_step` 内の Sidecar v5 評価直後に、`a->dual_engram_policy != nullptr && a->dual_engram_policy->mode != kMcuDualEngramModeOff` の均一スカラー分岐を追加する。
2. `dec == kMcuMetaDecisionAbstainCap || dec == kMcuMetaDecisionAbstainDrift` の瞬間：
   - 同一バースト不変条件 `mcu_meta_can_rewind_now(...)` を確認する。
   - 満たす場合: `base_p_abstain` / `base_p_prm` を保存し、ホストへ `req_epoch` 通知（`SCOPE_SYS`）→ 応答待ち → 応答 `READY` なら Anchor（Slot 0）へ REWIND し、評価ウィンドウ（`eval_window_steps = 48`）後に自己検算を行う。
   - 満たさない場合（SSE 小バースト境界など）: GPU 内 REWIND は試みず、`host_mirror` へ `pending_l1_l2_fallback` フラグを立ててバーストを正常終了し、Stage 2 のサービング層折り返し経路へ委譲する。
3. **ゼロスピル・VGPR 監査**:
   - 変更直後に Release ビルドし、`scripts/check_mcu_hsaco_static_safety.py` を必ず実行する。もし VGPR 増加や spill が出た場合は、メールボックス書込ヘルパーを `__attribute__((noinline))` または cold パス分離し、`spill == 0` へ戻してから次へ進む。

### Step 3.3: `Inkling-2` デコードメガカーネルへの均一分岐 L2 注入フック実装
1. `src/shelf/models/inkling2/mcu_decode_megakernel.hip` の指定位置（Stage 1 で採択された Mode A: `final_norm` 後、または Mode B: 中間層）に、`mcu_control_predicate(*a.l2_active_flag_ptr != 0u)` でガードされた `RMSMatch + alpha` 加算を挿入する。
2. L2 復号・`W_graft` GEMV カーネルを AQL プランの条件付きノード（`McuRuntimeNodeBinding` の無効化スキップ機能を活用）として登録する。
   - **平常時（`l2_active_flag == 0`）**: AQL ノード自体が FSM によりスキップされ、Worker 起動すら発生しない（AQL バリア増加 0）。
   - **L2 救済時（`l2_active_flag == 1`）**: FSM が該当ノードの binding を有効化し、連鎖起動（`McuChainRec`）でシームレスに挿入する。

### Step 3.4: Lean 4 形式検証（`shelf-mcu-cert`）の同期更新
[docs/developer/gpu_mcu_formal_verification.md](../../../developer/gpu_mcu_formal_verification.md) の契約に従い、以下を Lean 4 モデルへ追加・検証する。
1. **メールボックス世代周回安全性**: `req_epoch` / `resp_epoch` の 32-bit 周回（`0` スキップ等値比較）がハング・誤一致を起こさないこと。
2. **2 スロット REWIND ＋ 状態復元安全性**: `Slot 0 (Anchor)` からの復元時に `l2_active_flag`・`sidecar_state`・`output_ring` の整合と同一バースト不変条件が破られないこと。
3. **タイムアウト・停止要求到達性**: `WaitHost` 状態で `stop_requested != 0` またはスピン上限到達時に必ず `stopping` / `FALLBACK_ABSTAIN` へ有限ステップで脱出すること。

---

## 5. Stage 3 Go/No-Go ゲート（Gate 3 判定基準）

| 検査項目 | 合格（ACCEPT）基準 | 不合格時の処置 |
| :--- | :--- | :--- |
| **G3-1: 平常時完全ロスレス** | 無介入ケース（`dec=0`）で `MAX_DELTA_LOGIT == 0.0f`、出力トークン 100% ビット一致 | スカラー分岐条件・AQL binding 初期化漏れを修正 |
| **G3-2: 平常時スループット保全** | ABBA 計測で既定 OFF 時と L1/L2 有効（無介入区間）の `tok/s` 差が `< 1.0%` | 補助コードの cold 分離・AQL スキップ最適化 |
| **G3-3: HSACO 静的安全性** | `scripts/check_mcu_hsaco_static_safety.py` で全カーネル `vgpr_spill == 0`, `sgpr_spill == 0`, `private_segment_fixed_size == 0`, `Waterfall == 0` | LDS/レジスタ再配分（spill が 1 でも出たらマージ不可） |
| **G3-4: ストリーミング安全性** | SSE ストリーミング（`capped=16`）での連続 200 リクエスト（途中キャンセル・タイムアウト注入含む）でクラッシュ 0・`done > capped` 0・メモリリーク 0 | 同一バースト不変条件チェックと `shutdown()` 経路を修正 |
| **G3-5: 形式検証 PASS** | Lean 4 `shelf-mcu-cert` 全定理 PASS | 遷移仕様の不変条件漏れを修正 |

---

## 6. 記録テンプレート（実験完了時に本節へ追記）

- **実施日 / コミット SHA**: （未実施）
- **HSACO 静的検査結果（VGPR / SGPR / LDS / Spill / Waterfall）**: （未実施）
- **平常時 ABBA スループット・`MAX_DELTA_LOGIT` 結果**: （未実施）
- **REWIND 救済成功率・ロールバック率実測**: （未実施）
- **Gate 3 判定**: `PENDING`（`ACCEPT` / `REJECT` と根拠を追記）
