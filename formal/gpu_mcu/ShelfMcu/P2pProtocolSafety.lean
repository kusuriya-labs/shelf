import ShelfMcu.SyncIr
import ShelfMcu.P2pBarrierSafety
import ShelfMcu.SlotReuseSafety
import ShelfMcu.VerifiedControlPlane

/-!
# ShelfMcu.P2pProtocolSafety

GPU-MCU DSL v2 Phase 2: P2P バリア・AllReduce・Abort 伝播プロトコルの機械証明。
32/64-bit 周回耐性世代到達判定（`p2pGenReached32` / `p2pGenReached64`）、
ペイロード送信 `Release(System)` ＋ `ctaBarrier` → フラグ公開 `Release(System)` →
アボート監視必須のピア待機 `Acquire(System)` → `ctaBarrier` → ペイロード読取 →
還元バリア再利用、およびタイムアウト／アボート時の `propagateAbort .system` と
`P2pBarrierSafety` 有限収束保証の橋渡しを Mathlib 非依存で機械証明する。
-/

namespace ShelfMcu.P2pProtocolSafety

open ShelfMcu.SyncIr
open ShelfMcu.P2pBarrierSafety
open ShelfMcu.SlotReuseSafety
open ShelfMcu.VerifiedControlPlane

/-- RDNA4 P2P 同期プロトコル仕様。Lean 証明・HIP コード生成・ISA 契約は同一仕様を参照する。 -/
structure P2pSyncSpec where
  scope : MemScope
  sendOrder : MemOrder
  flagOrder : MemOrder
  pollOrder : MemOrder
  recvOrder : MemOrder
  abortOrder : MemOrder
  withAbortCheck : Bool
  waitStoresAfterSysPayload : Bool
  deriving DecidableEq, Repr

/-- 承認済み RDNA4 P2P システムスコープ同期仕様。 -/
def rdna4P2p : P2pSyncSpec :=
  ⟨.system, .release, .release, .acquire, .acquire, .release, true, true⟩

/-- ペイロード送信＋システム可視化＋CTA バリア＋ピアフラグ公開の命令列。 -/
def P2pSyncSpec.sendAndPublish (c : P2pSyncSpec) (nontemporal : Bool) : Prog :=
  [.p2pStorePayload c.scope nontemporal] ++
    (if c.waitStoresAfterSysPayload then [.waitStoreCnt] else []) ++
    [.fence .worker .peerGpu c.scope c.sendOrder,
     .ctaBarrier,
     .atomicStore .worker .peerGpu c.scope c.flagOrder .p2pPeerFlag]

/-- ピア世代待機（アボート監視必須）＋CTA バリア＋Acquire フェンス＋ペイロード読取＋還元バリア。 -/
def P2pSyncSpec.pollAndRecv (c : P2pSyncSpec) : Prog := [
  .atomicPollUntil .peerGpu .worker c.scope c.pollOrder .p2pMyFlag c.withAbortCheck,
  .ctaBarrier,
  .fence .peerGpu .worker c.scope c.recvOrder,
  .p2pLoadPayload c.scope,
  .ctaBarrier
]

/-- 1 ラウンドの完全 P2P AllReduce 同期プロトコル。 -/
def P2pSyncSpec.fullRound (c : P2pSyncSpec) (nontemporal : Bool) : Prog :=
  c.sendAndPublish nontemporal ++ c.pollAndRecv

/-- 2 ラウンド連続実行（還元バリアによるバッファ再利用安全性の検証対象）。 -/
def P2pSyncSpec.twoRoundReuse (c : P2pSyncSpec) (nontemporal : Bool) : Prog :=
  c.fullRound nontemporal ++ c.fullRound nontemporal

/-- タイムアウト／アボート発生時のシステムスコープ伝播・排出列。 -/
def P2pSyncSpec.abortProg (c : P2pSyncSpec) : Prog :=
  [.propagateAbort c.scope] ++ (if c.waitStoresAfterSysPayload then [.waitStoreCnt] else [])

/-- 先行カーネルがペイロードを書込済みの単体 P2P バリア（`tp_graph_barrier_kernel` 等）。 -/
def P2pSyncSpec.barrierOnlyProg (c : P2pSyncSpec) : Prog := [
  .fence .worker .peerGpu c.scope c.sendOrder,
  .atomicStore .worker .peerGpu c.scope c.flagOrder .p2pPeerFlag,
  .atomicPollUntil .peerGpu .worker c.scope c.pollOrder .p2pMyFlag c.withAbortCheck,
  .fence .peerGpu .worker c.scope c.recvOrder
]

/-- 単体バリア開始時の抽象状態（先行カーネルのペイロード書込・CTA 完了済み）。 -/
def p2pBarrierOnlyInit : ProtoState :=
  { p2pBuf := .payloadVisible, p2pSendCtaSynced := true }

/-- プログラム中の全 `atomicPollUntil` が `withAbortCheck = true` を満たす述語。 -/
def allPollsAbortGuarded (p : Prog) : Prop :=
  ∀ stmt ∈ p, ∀ src dst sc ord pl guard,
    stmt = .atomicPollUntil src dst sc ord pl guard → guard = true

/-- 生成される 32-bit 世代到達判定式は `P2pBarrierSafety.p2pGenReached32` と一致し、
    周回境界で旧世代を誤認せず到達世代を正しく認識する。 -/
theorem p2p_gen_reached32_bridge (base : UInt32) (stale seen target : Nat)
    (hStaleLt : stale < target) (hStaleGap : target - stale < 2 ^ 31)
    (hSeenGe : target ≤ seen) (hSeenGap : seen - target < 2 ^ 31) :
    VerifiedControlPlane.p2pGenReached32.eval 0 0
      (base + UInt32.ofNat stale) (base + UInt32.ofNat target) = false ∧
    VerifiedControlPlane.p2pGenReached32.eval 0 0
      (base + UInt32.ofNat seen) (base + UInt32.ofNat target) = true := by
  rw [VerifiedControlPlane.p2pGenReached32_matches,
      VerifiedControlPlane.p2pGenReached32_matches]
  exact ⟨p2pGen32_stale_not_reached base stale target hStaleLt hStaleGap,
         p2pGen32_current_reached base seen target hSeenGe hSeenGap⟩

/-- 生成される 64-bit 世代到達判定式は `P2pBarrierSafety.p2pGenReached64` と一致し、
    半周未満の範囲で旧世代誤認不在・到達認識を保つ。 -/
theorem p2p_gen_reached64_bridge (base : UInt64) (stale seen target : Nat)
    (hStaleLt : stale < target) (hStaleGap : target - stale < 2 ^ 63)
    (hSeenGe : target ≤ seen) (hSeenGap : seen - target < 2 ^ 63) :
    VerifiedControlPlane.p2pGenReached64.eval
      (base + UInt64.ofNat stale) (base + UInt64.ofNat target) 0 0 = false ∧
    VerifiedControlPlane.p2pGenReached64.eval
      (base + UInt64.ofNat seen) (base + UInt64.ofNat target) 0 0 = true := by
  have hMatch : ∀ s t : UInt64,
      VerifiedControlPlane.p2pGenReached64.eval s t 0 0 = P2pBarrierSafety.p2pGenReached64 s t := by
    intro s t
    rw [VerifiedControlPlane.p2pGenReached64_complement]
    unfold P2pBarrierSafety.p2pGenReached64
    rw [ShelfMcu.WraparoundArith.mcuChainPending_eq_not_reached, Bool.not_not]
  rw [hMatch, hMatch]
  exact p2pGen64_no_stale_misdetection base stale seen target hStaleLt hStaleGap hSeenGe hSeenGap

/-- 不変条件: `p2pLoadPayload` が成功するには `scope = .system`、ピア世代の `Acquire(System)` 観測済み
    （`p2pBuf = .peersObserved`）、および受信前 CTA バリア完了（`p2pRecvCtaSynced = true`）が必須。 -/
theorem no_p2p_read_before_peer_acquire (s s' : ProtoState) (scope : MemScope)
    (hOk : execStmt s (.p2pLoadPayload scope) = .ok s') :
    scope = .system ∧
    s.p2pBuf = .peersObserved ∧
    s.p2pRecvCtaSynced = true ∧
    s.p2pRecvAcquired = true ∧
    s'.p2pBuf = .peersObserved ∧
    s'.p2pPayloadLoaded = true := by
  unfold execStmt at hOk
  cases scope with
  | workgroup => simp at hOk
  | device => simp at hOk
  | system =>
    cases hBuf : s.p2pBuf with
    | peersObserved =>
      cases hSync : s.p2pRecvCtaSynced with
      | false => simp [hBuf, hSync] at hOk
      | true =>
        cases hAcq : s.p2pRecvAcquired with
        | false => simp [hBuf, hSync, hAcq] at hOk
        | true =>
          simp [hBuf, hSync, hAcq] at hOk
          subst hOk
          exact ⟨rfl, rfl, rfl, rfl, rfl, rfl⟩
    | idle | payloadSent | payloadVisible | signalPublished | aborted =>
      simp [hBuf] at hOk

/-- 不変条件: 次ラウンドの `p2pStorePayload` が成功するには `scope = .system` かつ
    還元バリアで `.idle` へ復帰済みであることが必須。 -/
theorem no_p2p_reuse_before_reduce_barrier (s s' : ProtoState) (scope : MemScope) (nt : Bool)
    (hOk : execStmt s (.p2pStorePayload scope nt) = .ok s') :
    scope = .system ∧
    s.p2pBuf = .idle ∧
    s'.p2pBuf = .payloadSent ∧
    s'.p2pSendCtaSynced = false ∧
    s'.p2pPayloadLoaded = false := by
  unfold execStmt at hOk
  cases scope with
  | workgroup => simp at hOk
  | device => simp at hOk
  | system =>
    cases hBuf : s.p2pBuf with
    | idle =>
      simp only [hBuf, bne_self_eq_false, Bool.false_eq_true, ↓reduceIte, Except.ok.injEq] at hOk
      subst hOk
      exact ⟨rfl, rfl, rfl, rfl, rfl⟩
    | payloadSent | payloadVisible | signalPublished | peersObserved | aborted =>
      simp [hBuf] at hOk

/-- 不変条件: ピアフラグ公開（`.p2pPeerFlag`）は `scope = .system`、`Release`/`AcqRel`、
    ペイロードの `Release(System)` 済み（`.payloadVisible`）、および `ctaBarrier` 通過が必須。 -/
theorem p2p_flag_publish_requires_visible_and_cta_barrier (s s' : ProtoState)
    (src dst : Actor) (scope : MemScope) (ord : MemOrder)
    (hOk : execStmt s (.atomicStore src dst scope ord .p2pPeerFlag) = .ok s') :
    scope = .system ∧
    ord.isReleaseLike = true ∧
    s.p2pBuf = .payloadVisible ∧
    s.p2pSendCtaSynced = true ∧
    s'.p2pBuf = .signalPublished := by
  unfold execStmt at hOk
  cases hChk : checkScope src dst scope with
  | error e => simp [hChk] at hOk
  | ok u =>
    simp only [hChk] at hOk
    cases hOrd : ord.isReleaseLike with
    | false => simp [hOrd] at hOk
    | true =>
      cases scope with
      | workgroup => simp [hOrd] at hOk
      | device => simp [hOrd] at hOk
      | system =>
        simp only [hOrd, Bool.not_true, Bool.false_eq_true, bne_self_eq_false, ↓reduceIte] at hOk
        split at hOk
        · contradiction
        cases hBuf : s.p2pBuf with
        | payloadVisible =>
          cases hSync : s.p2pSendCtaSynced with
          | false => simp [hBuf, hSync] at hOk
          | true =>
            simp only [hBuf, hSync, Bool.not_true, bne_self_eq_false,
                       Bool.false_eq_true, ↓reduceIte, Except.ok.injEq] at hOk
            subst hOk
            exact ⟨rfl, rfl, rfl, rfl, rfl⟩
        | idle | payloadSent | signalPublished | peersObserved | aborted =>
          simp [hBuf] at hOk

/-- 不変条件: ピアフラグ待機 `atomicPollUntil ... .p2pMyFlag` が成功するには
    `withAbortCheck = true`・`scope = .system`・`Acquire`/`AcqRel` が必須。 -/
theorem p2p_poll_always_abort_guarded (s s' : ProtoState)
    (src dst : Actor) (scope : MemScope) (ord : MemOrder) (withAbort : Bool)
    (hOk : execStmt s (.atomicPollUntil src dst scope ord .p2pMyFlag withAbort) = .ok s') :
    withAbort = true ∧
    scope = .system ∧
    ord.isAcquireLike = true ∧
    s.p2pBuf = .signalPublished ∧
    s'.p2pBuf = .peersObserved := by
  unfold execStmt at hOk
  cases hChk : checkScope src dst scope with
  | error e => simp [hChk] at hOk
  | ok u =>
    simp only [hChk] at hOk
    cases hOrd : ord.isAcquireLike with
    | false => simp [hOrd] at hOk
    | true =>
      cases withAbort with
      | false => simp [hOrd] at hOk
      | true =>
        cases scope with
        | workgroup => simp [hOrd] at hOk
        | device => simp [hOrd] at hOk
        | system =>
          simp only [hOrd, Bool.not_true, Bool.false_eq_true, bne_self_eq_false, ↓reduceIte] at hOk
          split at hOk
          · contradiction
          cases hBuf : s.p2pBuf <;> simp [hBuf] at hOk
          subst hOk
          exact ⟨rfl, rfl, rfl, rfl, rfl⟩

/-- 承認済み RDNA4 P2P 全プログラムにおいて全ポーリング命令がアボート監視付きであること。 -/
theorem rdna4_p2p_programs_abort_guarded :
    allPollsAbortGuarded (rdna4P2p.fullRound false) ∧
    allPollsAbortGuarded (rdna4P2p.fullRound true) ∧
    allPollsAbortGuarded rdna4P2p.barrierOnlyProg := by
  refine ⟨?_, ?_, ?_⟩ <;>
  · intro stmt hMem src dst sc ord pl guard hEq
    subst hEq
    simp [rdna4P2p, P2pSyncSpec.fullRound, P2pSyncSpec.sendAndPublish,
          P2pSyncSpec.pollAndRecv, P2pSyncSpec.barrierOnlyProg] at hMem
    rcases hMem with ⟨_, _, _, _, _, rfl⟩
    rfl

/-- 承認済み RDNA4 P2P 1 ラウンド同期（通常ストア経路）の健全性定理。 -/
theorem rdna4_p2p_full_round_sound :
    ∃ s', execProg {} (rdna4P2p.fullRound false) = .ok s' ∧
      s'.p2pBuf = .idle ∧
      s'.p2pPayloadLoaded = false := by
  refine ⟨{ p2pBuf := .idle
            p2pSendCtaSynced := false
            p2pRecvCtaSynced := false
            p2pPayloadLoaded := false
            storeCntDrained := false
            scalarCacheStale := true }, rfl, rfl, rfl⟩

/-- 承認済み RDNA4 P2P 1 ラウンド同期（Non-Temporal `TH_STORE_NT` 経路）の健全性定理。 -/
theorem rdna4_p2p_full_round_nt_sound :
    ∃ s', execProg {} (rdna4P2p.fullRound true) = .ok s' ∧
      s'.p2pBuf = .idle ∧
      s'.p2pPayloadLoaded = false := by
  refine ⟨{ p2pBuf := .idle
            p2pSendCtaSynced := false
            p2pRecvCtaSynced := false
            p2pPayloadLoaded := false
            storeCntDrained := false
            scalarCacheStale := true }, rfl, rfl, rfl⟩

/-- 承認済み RDNA4 P2P 2 ラウンド連続再利用（還元バリア経由）の健全性定理。 -/
theorem rdna4_p2p_two_round_reuse_sound :
    ∃ s', execProg {} (rdna4P2p.twoRoundReuse false) = .ok s' ∧
      s'.p2pBuf = .idle := by
  refine ⟨{ p2pBuf := .idle
            p2pSendCtaSynced := false
            p2pRecvCtaSynced := false
            p2pPayloadLoaded := false
            storeCntDrained := false
            scalarCacheStale := true }, rfl, rfl⟩

/-- 単体 P2P バリア（`tp_graph_barrier_kernel` 相当）の健全性定理。 -/
theorem rdna4_p2p_barrier_only_sound :
    ∃ s', execProg p2pBarrierOnlyInit rdna4P2p.barrierOnlyProg = .ok s' ∧
      s'.p2pBuf = .peersObserved := by
  refine ⟨{ p2pBuf := .peersObserved
            p2pSendCtaSynced := false
            p2pRecvCtaSynced := false
            p2pPayloadLoaded := false
            storeCntDrained := false
            scalarCacheStale := true }, rfl, rfl⟩

/-- アボート伝播プロトコルの吸収性と `P2pBarrierSafety` 有限収束保証との接続定理。
    1) 層 1 IR で `abortProg` を実行すると `p2pBuf = .aborted` となり、後続の P2P 読取・書込・
       フラグ公開・ポーリングはすべて拒否される。
    2) Stage B の複数ランク系（TP=2/4）で 1 ランクでもアボートが立つと、全経路は
       高々 `R` 歩で全ランク停止へ収束し、終端では一切の前進遷移が禁止される。 -/
theorem p2p_abort_absorbing_and_bounded (s : ProtoState) :
    (∃ sa, execProg s rdna4P2p.abortProg = .ok sa ∧
      sa.p2pBuf = .aborted ∧
      sa.storeCntDrained = true ∧
      execStmt sa (.p2pLoadPayload .system) = .error (.invalidP2pPhase .peersObserved .aborted) ∧
      execStmt sa (.p2pStorePayload .system false) = .error (.invalidP2pPhase .idle .aborted) ∧
      execStmt sa (.atomicStore .worker .peerGpu .system .release .p2pPeerFlag) =
        .error (.invalidP2pPhase .payloadVisible .aborted) ∧
      execStmt sa (.atomicPollUntil .peerGpu .worker .system .acquire .p2pMyFlag true) =
        .error (.invalidP2pPhase .signalPublished .aborted)) ∧
    (∀ {R : Nat} (sys : P2pSystem R), sys.WellFormed → sys.anyAborted →
      (∀ {n : Nat} {t : P2pSystem R}, P2pSteps n sys t →
        n + t.liveRanks.length ≤ sys.liveRanks.length ∧ sys.liveRanks.length < R) ∧
      (∃ n ≤ R, ∃ sys' : P2pSystem R,
        P2pSteps n sys sys' ∧ sys'.WellFormed ∧ sys'.allAborted)) := by
  refine ⟨?_, ?_⟩
  · refine ⟨{ s with
      p2pBuf := .aborted
      p2pRecvAcquired := false
      p2pSendCtaSynced := false
      p2pRecvCtaSynced := false
      p2pPayloadLoaded := false
      storeCntDrained := true }, ?_, rfl, rfl, rfl, rfl, rfl, rfl⟩
    rfl
  · intro R sys hwf ha
    exact ⟨fun steps => p2p_abort_all_paths_bounded hwf ha steps,
           p2p_abort_converges_in_finite_steps sys hwf ha⟩

/-- 反例拒否: アボート監視なし（`withAbortCheck = false`）のピア待機は必ず拒否される。 -/
theorem p2p_poll_without_abort_guard_rejected (s : ProtoState) :
    execStmt s (.atomicPollUntil .peerGpu .worker .system .acquire .p2pMyFlag false) =
      .error .pollMissingAbortGuard := rfl

/-- 反例拒否: ペイロード送信後の `Release(System)` フェンスを省略したフラグ公開は拒否される。 -/
theorem p2p_flag_without_send_fence_rejected :
    execProg {} [
      .p2pStorePayload .system false,
      .ctaBarrier,
      .atomicStore .worker .peerGpu .system .release .p2pPeerFlag
    ] = .error (.invalidP2pPhase .payloadVisible .payloadSent) := rfl

/-- 反例拒否: ペイロード送信とフラグ公開の間の `ctaBarrier` 欠落は拒否される。 -/
theorem p2p_flag_without_cta_barrier_rejected :
    execProg {} [
      .p2pStorePayload .system false,
      .fence .worker .peerGpu .system .release,
      .atomicStore .worker .peerGpu .system .release .p2pPeerFlag
    ] = .error .p2pMissingSendBarrier := rfl

/-- 反例拒否: ピア観測後の `ctaBarrier` なしで全スレッドがペイロード読取を試みると拒否される。 -/
theorem p2p_load_without_recv_cta_barrier_rejected :
    execProg {} (rdna4P2p.sendAndPublish false ++ [
      .atomicPollUntil .peerGpu .worker .system .acquire .p2pMyFlag true,
      .p2pLoadPayload .system
    ]) = .error .p2pMissingRecvBarrier := rfl

/-- 反例拒否: `device` スコープでのアボート伝播は必ず拒否される。 -/
theorem p2p_abort_device_scope_rejected (s : ProtoState) :
    execStmt s (.propagateAbort .device) = .error (.scopeTooWeak .system .device) := rfl

/-- 反例拒否: アボート伝播後のペイロード読取および再利用書込は拒否される。 -/
theorem p2p_load_and_store_after_abort_rejected :
    execProg {} (rdna4P2p.sendAndPublish false ++ rdna4P2p.abortProg ++ [.p2pLoadPayload .system]) =
      .error (.invalidP2pPhase .peersObserved .aborted) ∧
    execProg {} (rdna4P2p.sendAndPublish false ++ rdna4P2p.abortProg ++ [.p2pStorePayload .system false]) =
      .error (.invalidP2pPhase .idle .aborted) := ⟨rfl, rfl⟩

theorem p2p_acquire_before_recv_barrier_rejected :
    execProg {} (rdna4P2p.sendAndPublish true ++ [
      .atomicPollUntil .peerGpu .worker .system .acquire .p2pMyFlag true,
      .fence .peerGpu .worker .system .acquire, .ctaBarrier, .p2pLoadPayload .system
    ]) = .error .p2pMissingRecvAcquire := rfl

theorem p2p_poll_before_publish_rejected :
    execProg {} rdna4P2p.pollAndRecv = .error (.invalidP2pPhase .signalPublished .idle) := rfl

theorem p2p_epoch_boundaries :
    VerifiedControlPlane.p2pGenReached32.eval 0 0 0 0 = true ∧
    VerifiedControlPlane.p2pGenReached32.eval 0 0 0x7fffffff 0 = true ∧
    VerifiedControlPlane.p2pGenReached32.eval 0 0 0x80000000 0 = false ∧
    VerifiedControlPlane.p2pGenReached64.eval 0 0 0 0 = true ∧
    VerifiedControlPlane.p2pGenReached64.eval 0x7fffffffffffffff 0 0 0 = true ∧
    VerifiedControlPlane.p2pGenReached64.eval 0x8000000000000000 0 0 0 = false := by decide

end ShelfMcu.P2pProtocolSafety
