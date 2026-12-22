import ShelfMcu.VerifiedControlPlane

/-!
# ShelfMcu.SyncIr

GPU-MCU DSL v2 層 1（効果付き命令列 IR）の最小核。
実行主体（`Actor`）、ハードウェア可視性スコープ（`MemScope`）、メモリオーダー（`MemOrder`）、
AQL/P2P 資源スロットの幽霊状態（`ProtoState`）、および決定可能な小ステップ評価器
`execStmt` / `execProg` を Mathlib 非依存（Lean 4.36.0 `Init` / `Std` のみ）で定義する。

幽霊状態は Lean 側の型検査および機械証明でのみ存在し、C++/HIP 生成コード（`verified_sync_ops.h`）では
完全に消去されるため、実行時オーバーヘッド・VGPR 増加は厳密に 0 となる。
-/

namespace ShelfMcu.SyncIr

open ShelfMcu.PersistentFsmLifecycle
open ShelfMcu.VerifiedControlPlane

/-- 同期プロトコルに参加する実行主体（Actor）。 -/
inductive Actor where
  | host
  | mcuCtrl
  | cp
  | worker
  | peerGpu
  deriving DecidableEq, Repr

/-- ハードウェア可視性スコープ（半順序: `workgroup < device < system`）。 -/
inductive MemScope where
  | workgroup
  | device
  | system
  deriving DecidableEq, Repr

def MemScope.rank : MemScope → Nat
  | .workgroup => 0
  | .device    => 1
  | .system    => 2

def MemScope.le (a b : MemScope) : Prop := a.rank ≤ b.rank

def MemScope.geBool (a b : MemScope) : Bool := decide (b.rank ≤ a.rank)

/-- Clang `__scoped_atomic_*` 組み込み向けスコープ定数名。 -/
def MemScope.toScopedMacro : MemScope → String
  | .workgroup => "__MEMORY_SCOPE_WRKGRP"
  | .device    => "__MEMORY_SCOPE_DEVICE"
  | .system    => "__MEMORY_SCOPE_SYSTEM"

/-- HIP `__hip_atomic_*` 組み込み向けスコープ定数名。 -/
def MemScope.toHipMacro : MemScope → String
  | .workgroup => "__HIP_MEMORY_SCOPE_WORKGROUP"
  | .device    => "__HIP_MEMORY_SCOPE_AGENT"
  | .system    => "__HIP_MEMORY_SCOPE_SYSTEM"

/-- RDNA4 ISA スコープ修飾子名。 -/
def MemScope.toIsaScope : MemScope → String
  | .workgroup => "SCOPE_SE"
  | .device    => "SCOPE_DEV"
  | .system    => "SCOPE_SYS"

/-- C11 / AMDGPU メモリオーダー。 -/
inductive MemOrder where
  | relaxed
  | acquire
  | release
  | acqRel
  deriving DecidableEq, Repr

def MemOrder.isAcquireLike : MemOrder → Bool
  | .acquire => true
  | .acqRel  => true
  | _        => false

def MemOrder.isReleaseLike : MemOrder → Bool
  | .release => true
  | .acqRel  => true
  | _        => false

def MemOrder.toAtomicMacro : MemOrder → String
  | .relaxed => "__ATOMIC_RELAXED"
  | .acquire => "__ATOMIC_ACQUIRE"
  | .release => "__ATOMIC_RELEASE"
  | .acqRel  => "__ATOMIC_ACQ_REL"

/-- Actor ペア間の最小必要可視性スコープ規約（単一ソース）。 -/
def minRequiredScope : Actor → Actor → MemScope
  | .worker,  .worker  => .device
  | .mcuCtrl, .worker  => .device
  | .worker,  .mcuCtrl => .device
  | .mcuCtrl, .mcuCtrl => .workgroup
  | .mcuCtrl, .cp      => .system
  | .cp,      .mcuCtrl => .system
  | .host,    .cp      => .system
  | .cp,      .host    => .system
  | .host,    .mcuCtrl => .system
  | .mcuCtrl, .host    => .system
  | .mcuCtrl, .peerGpu => .system
  | .peerGpu, .mcuCtrl => .system
  | .worker,  .peerGpu => .system
  | .peerGpu, .worker  => .system
  | .host,    .worker  => .system
  | .worker,  .host    => .system
  | .host,    .peerGpu => .system
  | .peerGpu, .host    => .system
  | .host,    .host    => .system
  | .cp,      .cp      => .system
  | .cp,      .worker  => .system
  | .worker,  .cp      => .system
  | .cp,      .peerGpu => .system
  | .peerGpu, .cp      => .system
  | .peerGpu, .peerGpu => .system

/-- AQL パケットスロットの抽象寿命状態（幽霊状態）。 -/
inductive AqlSlotPhase where
  | free
  | invalidated
  | payloadReady
  | headerPublished
  | writeIdxPublished
  | doorbellRung
  deriving DecidableEq, Repr

/-- P2P 共有バッファの抽象寿命状態（幽霊状態）。 -/
inductive P2pBufPhase where
  | idle
  | payloadSent
  | payloadVisible
  | signalPublished
  | peersObserved
  | aborted
  deriving DecidableEq, Repr

/-- 資源識別子。 -/
inductive Place where
  | aqlPktDw0
  | aqlPktBody
  | aqlKernargSlot
  | aqlWriteIdx
  | aqlReadIdx
  | aqlHwDoorbell
  | completionSig
  | externalDone
  | p2pPeerPayload
  | p2pMyPayload
  | p2pPeerFlag
  | p2pMyFlag
  | p2pAbortFlag
  | fsmHostState
  deriving DecidableEq, Repr

/-- プロトコル実行時の抽象状態（検証・証明専用、実行時コスト 0）。 -/
structure ProtoState where
  aqlSlot          : AqlSlotPhase := .free
  kernargBound     : Bool := true
  kernargWritten   : Bool := false
  storeCntDrained  : Bool := true
  pendingDoorbell  : Nat := 0
  donePublished    : Bool := false
  p2pBuf           : P2pBufPhase := .idle
  p2pSendCtaSynced : Bool := false
  p2pRecvCtaSynced : Bool := false
  p2pRecvAcquired  : Bool := false
  p2pPayloadLoaded : Bool := false
  scalarCacheStale : Bool := false
  fsmPhase         : FsmPhase := .running
  deriving DecidableEq, Repr

/-- 効果付き命令 IR（単一ステップ）。 -/
inductive Stmt where
  | observeSlotFree   (src dst : Actor) (scope : MemScope) (ord : MemOrder) (place : Place)
  | writeKernarg      (place : Place)
  | writeAqlInvalid   (place : Place)
  | writeAqlBody      (place : Place) (requiresKernarg : Bool)
  | publishAqlDw0     (src dst : Actor) (scope : MemScope) (ord : MemOrder) (widthBits : Nat)
  | storeWriteIdx     (src dst : Actor) (scope : MemScope) (ord : MemOrder)
  | waitStoreCnt
  | ringDoorbell64    (src dst : Actor) (scope : MemScope) (ord : MemOrder)
  | publishDone       (src dst : Actor) (scope : MemScope) (ord : MemOrder)
  | p2pStorePayload   (scope : MemScope) (nontemporal : Bool)
  | fence             (src dst : Actor) (scope : MemScope) (ord : MemOrder)
  | ctaBarrier
  | atomicStore       (src dst : Actor) (scope : MemScope) (ord : MemOrder) (place : Place)
  | atomicPollUntil   (src dst : Actor) (scope : MemScope) (ord : MemOrder) (place : Place)
                      (withAbortCheck : Bool)
  | p2pLoadPayload    (scope : MemScope)
  | invScalarCache
  | scalarLoad        (place : Place)
  | propagateAbort    (scope : MemScope)
  | fsmTransition     (act : FsmAction)
  deriving DecidableEq, Repr

abbrev Prog := List Stmt

/-- 小ステップ検査器が返す構造化エラー。 -/
inductive ProtoError where
  | scopeTooWeak            (required actual : MemScope)
  | orderMismatch           (expected : String) (actual : MemOrder)
  | invalidAqlPhase         (expected actual : AqlSlotPhase)
  | kernargNotBound
  | kernargNotWritten
  | invalidDw0Width         (widthBits : Nat)
  | doorbellNotDrained
  | unnotifiedDoorbellOnDone (pending : Nat)
  | invalidP2pPhase         (expected actual : P2pBufPhase)
  | p2pMissingSendBarrier
  | p2pMissingRecvBarrier
  | p2pMissingRecvAcquire
  | pollMissingAbortGuard
  | scalarCacheNotInvalidated
  | invalidFsmTransition    (phase : FsmPhase) (act : FsmAction)
  | invalidActors (src dst : Actor)
  | placeMismatch           (place : Place)
  deriving DecidableEq, Repr

/-- Actor ペアに対する最小スコープ検査。 -/
def checkScope (src dst : Actor) (scope : MemScope) : Except ProtoError Unit :=
  let req := minRequiredScope src dst
  if scope.geBool req then .ok () else .error (.scopeTooWeak req scope)

/-- 決定可能な小ステップ評価器。 -/
def execStmt (s : ProtoState) : Stmt → Except ProtoError ProtoState
  | .observeSlotFree src dst scope ord place =>
      match checkScope src dst scope with
      | .error e => .error e
      | .ok () =>
        if !ord.isAcquireLike then
          .error (.orderMismatch "acquire_or_acqRel" ord)
        else
          match place with
          | .aqlReadIdx | .completionSig =>
            if dst != .mcuCtrl ||
                (place == .aqlReadIdx && src != .cp) ||
                (place == .completionSig && src != .worker) then
              .error (.invalidActors src dst)
            else
              .ok { s with
              aqlSlot := .free
              kernargBound := true
              kernargWritten := false
              scalarCacheStale := true }
          | other => .error (.placeMismatch other)
  | .writeKernarg place =>
      if place != .aqlKernargSlot then
        .error (.placeMismatch place)
      else if !s.kernargBound then
        .error .kernargNotBound
      else
        .ok { s with kernargWritten := true }
  | .writeAqlInvalid place =>
      if place != .aqlPktDw0 then
        .error (.placeMismatch place)
      else if s.aqlSlot != .free then
        .error (.invalidAqlPhase .free s.aqlSlot)
      else
        .ok { s with aqlSlot := .invalidated, storeCntDrained := false }
  | .writeAqlBody place requiresKernarg =>
      if place != .aqlPktBody then
        .error (.placeMismatch place)
      else if s.aqlSlot != .invalidated then
        .error (.invalidAqlPhase .invalidated s.aqlSlot)
      else if requiresKernarg && !s.kernargWritten then
        .error .kernargNotWritten
      else
        .ok { s with aqlSlot := .payloadReady, storeCntDrained := false }
  | .publishAqlDw0 src dst scope ord widthBits =>
      match checkScope src dst scope with
      | .error e => .error e
      | .ok () =>
        if src != .mcuCtrl && src != .host then
          .error (.scopeTooWeak .system scope)
        else if dst != .cp then
          .error (.scopeTooWeak .system scope)
        else if ord != .release then
          .error (.orderMismatch "release" ord)
        else if widthBits != 16 && widthBits != 32 then
          .error (.invalidDw0Width widthBits)
        else if s.aqlSlot != .payloadReady then
          .error (.invalidAqlPhase .payloadReady s.aqlSlot)
        else
          .ok { s with
            aqlSlot := .headerPublished
            kernargBound := false
            kernargWritten := false
            storeCntDrained := false
            pendingDoorbell := s.pendingDoorbell + 1 }
  | .storeWriteIdx src dst scope ord =>
      match checkScope src dst scope with
      | .error e => .error e
      | .ok () =>
        if (src != .mcuCtrl && src != .host) || dst != .cp then
          .error (.invalidActors src dst)
        else if ord != .release then
          .error (.orderMismatch "release" ord)
        else if s.aqlSlot != .headerPublished then
          .error (.invalidAqlPhase .headerPublished s.aqlSlot)
        else
          .ok { s with
            aqlSlot := .writeIdxPublished
            storeCntDrained := false }
  | .waitStoreCnt =>
      .ok { s with storeCntDrained := true }
  | .ringDoorbell64 src dst scope ord =>
      match checkScope src dst scope with
      | .error e => .error e
      | .ok () =>
        if (src != .mcuCtrl && src != .host) || dst != .cp then
          .error (.invalidActors src dst)
        else if s.aqlSlot != .writeIdxPublished then
          .error (.invalidAqlPhase .writeIdxPublished s.aqlSlot)
        else
          match ord with
          | .release =>
            .ok { s with
              aqlSlot := .doorbellRung
              storeCntDrained := false
              pendingDoorbell := 0 }
          | .relaxed =>
            if !s.storeCntDrained then
              .error .doorbellNotDrained
            else
              .ok { s with
                aqlSlot := .doorbellRung
                storeCntDrained := false
                pendingDoorbell := 0 }
          | other => .error (.orderMismatch "release_or_drained_relaxed" other)
  | .publishDone src dst scope ord =>
      match checkScope src dst scope with
      | .error e => .error e
      | .ok () =>
        if !ord.isReleaseLike then
          .error (.orderMismatch "release_or_acqRel" ord)
        else if s.pendingDoorbell != 0 then
          .error (.unnotifiedDoorbellOnDone s.pendingDoorbell)
        else
          .ok { s with donePublished := true, storeCntDrained := false }
  | .p2pStorePayload scope _ =>
      if scope != .system then
        .error (.scopeTooWeak .system scope)
      else if s.p2pBuf != .idle then
        .error (.invalidP2pPhase .idle s.p2pBuf)
      else
        .ok { s with
          p2pBuf := .payloadSent
          p2pSendCtaSynced := false
          p2pRecvCtaSynced := false
          p2pPayloadLoaded := false
          storeCntDrained := false }
  | .fence src dst scope ord =>
      match checkScope src dst scope with
      | .error e => .error e
      | .ok () =>
        if ord == .relaxed then
          .error (.orderMismatch "acquire_release_or_acqRel" ord)
        else
          -- 一般のフェンスでは HW Doorbell 専用の明示待機を代替できない。
          let promoteVisible :=
            s.p2pBuf == .payloadSent && src == .worker && dst == .peerGpu &&
              scope == .system && ord.isReleaseLike
          let nextP2p :=
            if promoteVisible then
              .payloadVisible
            else
              s.p2pBuf
          let nextSendSynced :=
            if promoteVisible then false else s.p2pSendCtaSynced
          let nextStale := if ord.isAcquireLike then true else s.scalarCacheStale
          .ok { s with
            p2pBuf := nextP2p
            p2pSendCtaSynced := nextSendSynced
            p2pRecvAcquired := s.p2pRecvAcquired ||
              (s.p2pBuf == .peersObserved && s.p2pRecvCtaSynced &&
               src == .peerGpu && dst == .worker && scope == .system && ord.isAcquireLike)
            scalarCacheStale := nextStale }
  | .ctaBarrier =>
      if s.p2pBuf == .payloadVisible then
        .ok { s with p2pSendCtaSynced := true }
      else if s.p2pBuf == .peersObserved && !s.p2pPayloadLoaded then
        .ok { s with p2pRecvCtaSynced := true }
      else if s.p2pBuf == .peersObserved && s.p2pPayloadLoaded then
        .ok { s with
          p2pBuf := .idle
          p2pRecvAcquired := false
          p2pSendCtaSynced := false
          p2pRecvCtaSynced := false
          p2pPayloadLoaded := false }
      else
        .ok s
  | .atomicStore src dst scope ord place =>
      match checkScope src dst scope with
      | .error e => .error e
      | .ok () =>
        if !ord.isReleaseLike then
          .error (.orderMismatch "release_or_acqRel" ord)
        else
          match place with
          | .p2pPeerFlag =>
            if scope != .system then
              .error (.scopeTooWeak .system scope)
            else if src != .worker || dst != .peerGpu then
              .error (.invalidActors src dst)
            else if s.p2pBuf != .payloadVisible then
              .error (.invalidP2pPhase .payloadVisible s.p2pBuf)
            else if !s.p2pSendCtaSynced then
              .error .p2pMissingSendBarrier
            else
              .ok { s with
                p2pBuf := .signalPublished
                p2pSendCtaSynced := false
                storeCntDrained := false }
          | _ =>
            .ok { s with storeCntDrained := false }
  | .atomicPollUntil src dst scope ord place withAbortCheck =>
      match checkScope src dst scope with
      | .error e => .error e
      | .ok () =>
        if !ord.isAcquireLike then
          .error (.orderMismatch "acquire_or_acqRel" ord)
        else if !withAbortCheck then
          .error .pollMissingAbortGuard
        else
          match place with
          | .p2pMyFlag =>
            if scope != .system then
              .error (.scopeTooWeak .system scope)
            else if src != .peerGpu || dst != .worker then
              .error (.invalidActors src dst)
            else if s.p2pBuf != .signalPublished then
              .error (.invalidP2pPhase .signalPublished s.p2pBuf)
            else
              .ok { s with
                p2pBuf := .peersObserved
                p2pRecvAcquired := false
                p2pRecvCtaSynced := false
                p2pPayloadLoaded := false
                scalarCacheStale := true }
          | _ =>
            .ok { s with scalarCacheStale := true }
  | .p2pLoadPayload scope =>
      if scope != .system then
        .error (.scopeTooWeak .system scope)
      else if s.p2pBuf != .peersObserved then
        .error (.invalidP2pPhase .peersObserved s.p2pBuf)
      else if !s.p2pRecvCtaSynced then
        .error .p2pMissingRecvBarrier
      else if !s.p2pRecvAcquired then
        .error .p2pMissingRecvAcquire
      else
        .ok { s with p2pPayloadLoaded := true }
  | .invScalarCache =>
      .ok { s with scalarCacheStale := false }
  | .scalarLoad _ =>
      if s.scalarCacheStale then
        .error .scalarCacheNotInvalidated
      else
        .ok s
  | .propagateAbort scope =>
      if scope != .system then
        .error (.scopeTooWeak .system scope)
      else
        .ok { s with
          p2pBuf := .aborted
          p2pRecvAcquired := false
          p2pSendCtaSynced := false
          p2pRecvCtaSynced := false
          p2pPayloadLoaded := false
          storeCntDrained := false }
  | .fsmTransition act =>
      match fsmPhaseStepCode s.fsmPhase act with
      | some nextPhase => .ok { s with fsmPhase := nextPhase }
      | none => .error (.invalidFsmTransition s.fsmPhase act)

/-- 命令列の順次評価。 -/
def execProg (s : ProtoState) : Prog → Except ProtoError ProtoState
  | [] => .ok s
  | stmt :: rest =>
      match execStmt s stmt with
      | .error e => .error e
      | .ok s' => execProg s' rest

theorem memScope_geBool_iff_le (a b : MemScope) :
    a.geBool b = true ↔ MemScope.le b a := by
  unfold MemScope.geBool MemScope.le
  simp

theorem minRequiredScope_symm (a b : Actor) :
    minRequiredScope a b = minRequiredScope b a := by
  cases a <;> cases b <;> rfl

theorem execProg_nil (s : ProtoState) :
    execProg s [] = .ok s := rfl

theorem execProg_cons (s : ProtoState) (stmt : Stmt) (rest : Prog) :
    execProg s (stmt :: rest) =
      match execStmt s stmt with
      | .error e => .error e
      | .ok s' => execProg s' rest := rfl

theorem execProg_append (s : ProtoState) (p1 p2 : Prog) :
    execProg s (p1 ++ p2) =
      match execProg s p1 with
      | .error e => .error e
      | .ok s' => execProg s' p2 := by
  induction p1 generalizing s with
  | nil => rfl
  | cons stmt rest ih =>
    simp only [List.cons_append, execProg_cons]
    cases execStmt s stmt with
    | error e => rfl
    | ok s' => exact ih s'

end ShelfMcu.SyncIr
