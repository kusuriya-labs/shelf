import ShelfMcu.Constants
import ShelfMcu.AqlRingSafety
import ShelfMcu.WraparoundArith
import ShelfMcu.P2pBarrierSafety
import ShelfMcu.PersistentFsmLifecycle

namespace ShelfMcu.VerifiedControlPlane

open ShelfMcu.Constants
open ShelfMcu.AqlRingSafety
open ShelfMcu.WraparoundArith
open ShelfMcu.P2pBarrierSafety
open ShelfMcu.PersistentFsmLifecycle

inductive Expr : Type → Type 1 where
  | x : Expr UInt64
  | y : Expr UInt64
  | a : Expr UInt32
  | b : Expr UInt32
  | u32 : UInt32 → Expr UInt32
  | u64 : UInt64 → Expr UInt64
  | widen : Expr UInt32 → Expr UInt64
  | narrow : Expr UInt64 → Expr UInt32
  | sub : Expr UInt64 → Expr UInt64 → Expr UInt64
  | add : Expr UInt64 → Expr UInt64 → Expr UInt64
  | sub32 : Expr UInt32 → Expr UInt32 → Expr UInt32
  | inc32 : Expr UInt32 → Expr UInt32
  | mask : Expr UInt64 → Expr UInt64 → Expr UInt64
  | floor16 : Expr UInt64 → Expr UInt64
  | rem : Expr UInt64 → Expr UInt64 → Expr UInt64
  | lt : Expr UInt64 → Expr UInt64 → Expr Bool
  | eq : Expr UInt32 → Expr UInt32 → Expr Bool
  | both : Expr Bool → Expr Bool → Expr Bool
  | neg : Expr Bool → Expr Bool
  | choose : Expr Bool → Expr UInt32 → Expr UInt32 → Expr UInt32

def Expr.eval (x y : UInt64) (a b : UInt32) : {α : Type} → Expr α → α
  | _, .x => x
  | _, .y => y
  | _, .a => a
  | _, .b => b
  | _, .u32 n => n
  | _, .u64 n => n
  | _, .widen v => (v.eval x y a b).toUInt64
  | _, .narrow v => (v.eval x y a b).toUInt32
  | _, .sub l r => l.eval x y a b - r.eval x y a b
  | _, .add l r => l.eval x y a b + r.eval x y a b
  | _, .sub32 l r => l.eval x y a b - r.eval x y a b
  | _, .inc32 v => v.eval x y a b + 1
  | _, .mask l r => l.eval x y a b &&& r.eval x y a b
  | _, .floor16 v => v.eval x y a b / 16 * 16
  | _, .rem l r => if r.eval x y a b == 0 then 0 else l.eval x y a b % r.eval x y a b
  | _, .lt l r => decide (l.eval x y a b < r.eval x y a b)
  | _, .eq l r => l.eval x y a b == r.eval x y a b
  | _, .both l r => l.eval x y a b && r.eval x y a b
  | _, .neg v => !(v.eval x y a b)
  | _, .choose c l r => if c.eval x y a b then l.eval x y a b else r.eval x y a b

def aqlFlushLimit : Expr UInt32 :=
  .choose (.eq .b (.u32 0))
    (.choose (.lt (.u64 1) (.widen .a)) (.sub32 .a (.u32 1)) (.u32 1)) .b

def aqlEffectiveLimit : Expr UInt32 :=
  .choose (.lt (.widen .a) (.widen aqlFlushLimit)) .a aqlFlushLimit

def aqlInFlight : Expr UInt64 := .sub .x .y

def aqlHasQueueSpace : Expr Bool := .lt aqlInFlight (.widen aqlEffectiveLimit)

def aqlDoorbellIdx : Expr UInt64 := .sub .x .y

def aqlNextWriteIndex : Expr UInt64 := .add .x (.u64 1)

def aqlRingSlotIndex : Expr UInt32 :=
  let mask := Expr.widen (.sub32 .a (.u32 1))
  .choose (.eq .a (.u32 0)) (.u32 0)
    (.choose (.eq (.narrow (.mask (.widen .a) mask)) (.u32 0))
      (.narrow (.mask .x mask)) (.narrow (.rem .x (.widen .a))))

def aqlHasPacketSpace : Expr Bool :=
  .both (.neg (.eq .a (.u32 0))) (.both (.neg (.lt (.widen .b) (.widen .a)))
    (.neg (.lt (.widen (.sub32 .b .a)) aqlInFlight)))

def aqlIndexReached : Expr Bool := .lt aqlInFlight (.u64 (UInt64.ofNat kChainHalfModulus))

def mcuChainPending : Expr Bool := .neg aqlIndexReached

def aqlLaunchMetadataOffset : Expr UInt64 := .floor16 (.add .x (.u64 15))

def aqlKernargSlotStride : Expr UInt64 := .add aqlLaunchMetadataOffset (.u64 16)

def p2pGenReached32 : Expr Bool :=
  .lt (.widen (.sub32 .a .b)) (.u64 (UInt64.ofNat kP2pGenerationWrapHalf))

def p2pGenReached64 : Expr Bool := aqlIndexReached

def p2pSlotForEpoch : Expr UInt32 :=
  .choose (.eq .a (.u32 0)) (.u32 0)
    (.choose (.eq .a (.u32 2)) (.narrow (.mask .x (.u64 1)))
      (.narrow (.rem .x (.widen .a))))

def nextNonzeroGeneration : Expr UInt32 :=
  .choose (.eq (.inc32 .a) (.u32 0)) (.u32 1) (.inc32 .a)

def fsmPhaseTransitions : List (FsmPhase × FsmAction × FsmPhase) := [
  (.uninitialized, .init, .initializedIdle),
  (.initializedIdle, .beginStart, .starting),
  (.starting, .startAck, .running),
  (.starting, .startSubmitFail, .initializedIdle),
  (.starting, .startTimeout, .poisoned),
  (.running, .requestStop, .stopRequested),
  (.stopRequested, .ctaStoppedAck, .ctaStopped),
  (.stopRequested, .stopTimeout, .poisoned),
  (.ctaStopped, .ctrlBarrierComplete, .ctrlBarrierDone),
  (.ctaStopped, .ctrlBarrierTimeout, .poisoned),
  (.ctrlBarrierDone, .workerBarrierComplete, .workerBarrierDone),
  (.ctrlBarrierDone, .workerBarrierTimeout, .poisoned),
  (.workerBarrierDone, .finishStopReuse, .initializedIdle),
  (.initializedIdle, .freeGpuResources, .destroyed)
]

def lookupFsmPhaseTransition (phase : FsmPhase) (action : FsmAction) :
    List (FsmPhase × FsmAction × FsmPhase) → Option FsmPhase
  | [] => none
  | (p, a, next) :: rest =>
      if phase == p && action == a then some next
      else lookupFsmPhaseTransition phase action rest

def fsmPhaseStepCode (phase : FsmPhase) (action : FsmAction) : Option FsmPhase :=
  lookupFsmPhaseTransition phase action fsmPhaseTransitions

def allFsmPhases : List FsmPhase := [
  .uninitialized, .initializedIdle, .starting, .running, .stopRequested,
  .ctaStopped, .ctrlBarrierDone, .workerBarrierDone, .poisoned, .destroyed]

def allFsmActions : List FsmAction := [
  .init, .beginStart, .startAck, .startSubmitFail, .startTimeout, .requestStop,
  .ctaStoppedAck, .stopTimeout, .ctrlBarrierComplete, .ctrlBarrierTimeout,
  .workerBarrierComplete, .workerBarrierTimeout, .finishStopReuse, .freeGpuResources]

def allRankPhases : List RankPhase := [
  .localCompute, .localDone, .signalWritten, .reduceDone, .aborted]

def fsmPhaseCode : FsmPhase → Nat
  | .uninitialized => 0
  | .initializedIdle => 1
  | .starting => 2
  | .running => 3
  | .stopRequested => 4
  | .ctaStopped => 5
  | .ctrlBarrierDone => 6
  | .workerBarrierDone => 7
  | .poisoned => 8
  | .destroyed => 9

def fsmActionCode : FsmAction → Nat
  | .init => 0
  | .beginStart => 1
  | .startAck => 2
  | .startSubmitFail => 3
  | .startTimeout => 4
  | .requestStop => 5
  | .ctaStoppedAck => 6
  | .stopTimeout => 7
  | .ctrlBarrierComplete => 8
  | .ctrlBarrierTimeout => 9
  | .workerBarrierComplete => 10
  | .workerBarrierTimeout => 11
  | .finishStopReuse => 12
  | .freeGpuResources => 13

def rankPhaseCode : RankPhase → Nat
  | .localCompute => 0
  | .localDone => 1
  | .signalWritten => 2
  | .reduceDone => 3
  | .aborted => 4

def verifiedConstants : List (String × Nat) := [
  ("kVerifiedMcuChainRecOffset", kMcuChainRecOffset),
  ("kVerifiedMcuChainRecBytes", kMcuChainRecBytes),
  ("kVerifiedMcuChainRecAlign", kMcuChainRecAlign),
  ("kVerifiedMcuChainSlotMinStride", kMcuChainSlotMinStride),
  ("kVerifiedMcuMaxNodes", kMcuMaxNodes),
  ("kVerifiedMcuMaxVariants", kMcuMaxVariants),
  ("kVerifiedMcuMaxCompletionSlots", kMcuMaxCompletionSlots),
  ("kVerifiedMcuNoNext", kMcuNoNext),
  ("kVerifiedGpuMcuCusPerWgp", kGpuMcuCusPerWgp),
  ("kVerifiedR9700TotalWgps", kR9700TotalWgps),
  ("kVerifiedR9700DefaultMcuWgps", kR9700DefaultMcuWgps),
  ("kVerifiedR9700DefaultMaxCoopPerWgp", kR9700DefaultMaxCoopPerWgp),
  ("kVerifiedChainHalfModulus", kChainHalfModulus),
  ("kVerifiedP2pGenerationWrapHalf", kP2pGenerationWrapHalf),
  ("kVerifiedP2pMaxRanks", kP2pMaxRanks),
  ("kVerifiedMultiReqMaxSlots", kMultiReqMaxSlots),
  ("kVerifiedMaxBatchRows", kMaxBatchRows),
  ("kVerifiedR9700LdsBudgetBytes", kR9700LdsBudgetBytes),
  ("kVerifiedMaxPresencePenaltyMilli", kMaxPresencePenaltyMilli)
]

theorem aqlFlushLimit_matches (a b : UInt32) :
    (aqlFlushLimit.eval 0 0 a b).toNat = flushLimit a.toNat b.toNat := by
  simp [aqlFlushLimit, Expr.eval, flushLimit, UInt64.lt_iff_toNat_lt]
  by_cases hb : b = 0
  · simp [hb]
    have ha : a.toNat < 2 ^ 32 := a.toBitVec.isLt
    split <;> simp [UInt32.toNat_sub] <;> omega
  · have hn : b.toNat ≠ 0 := fun h => hb (UInt32.toNat_inj.mp h)
    simp [hb, hn]

theorem aqlEffectiveLimit_matches (a b : UInt32) :
    (aqlEffectiveLimit.eval 0 0 a b).toNat = effectiveLimit a.toNat b.toNat := by
  simp only [aqlEffectiveLimit, Expr.eval, decide_eq_true_eq, UInt64.lt_iff_toNat_lt,
    UInt32.toNat_toUInt64, aqlFlushLimit_matches, effectiveLimit]
  split <;> first | omega | (rw [aqlFlushLimit_matches]; omega)

theorem aqlHasQueueSpace_matches (w r : UInt64) (cap depth : UInt32) :
    aqlHasQueueSpace.eval w r cap depth = true ↔
      (w - r).toNat < effectiveLimit cap.toNat depth.toNat := by
  change decide (w - r < (aqlEffectiveLimit.eval 0 0 cap depth).toUInt64) = true ↔ _
  simp [UInt64.lt_iff_toNat_lt, aqlEffectiveLimit_matches]

theorem aqlHasPacketSpace_safe (w r : UInt64) (count cap : UInt32) :
    aqlHasPacketSpace.eval w r count cap = true ↔
      count ≠ 0 ∧ (w - r).toNat + count.toNat ≤ cap.toNat := by
  have hc : count.toNat < 2 ^ 32 := count.toBitVec.isLt
  have hs : cap.toNat < 2 ^ 32 := cap.toBitVec.isLt
  simp only [aqlHasPacketSpace, aqlInFlight, Expr.eval, UInt64.lt_iff_toNat_lt,
    UInt32.toNat_toUInt64, UInt32.toNat_sub]
  simp
  omega

theorem kernarg_layout (size : UInt32) :
    (aqlLaunchMetadataOffset.eval size.toUInt64 0 0 0).toNat =
      Constants.aqlLaunchMetadataOffset size.toNat ∧
    (aqlKernargSlotStride.eval size.toUInt64 0 0 0).toNat =
      Constants.aqlKernargSlotStride size.toNat := by
  have hs : size.toNat < 2 ^ 32 := size.toBitVec.isLt
  simp [aqlLaunchMetadataOffset, aqlKernargSlotStride, Expr.eval,
    Constants.aqlKernargSlotStride, Constants.aqlLaunchMetadataOffset,
    UInt64.toNat_add, UInt64.toNat_mul, UInt64.toNat_div]
  omega

theorem aql_wrap :
    aqlNextWriteIndex.eval 0xffffffffffffffff 0 0 0 = 0 ∧
    aqlDoorbellIdx.eval 0 1 0 0 = 0xffffffffffffffff ∧
    aqlHasQueueSpace.eval 0 0xfffffffffffffffc 4 0 = false ∧
    aqlHasPacketSpace.eval 0 0xfffffffffffffffe 2 4 = true ∧
    aqlRingSlotIndex.eval 0xffffffffffffffff 0 1024 0 = 1023 ∧
    aqlRingSlotIndex.eval 17 0 10 0 = 7 := by decide

theorem mcuChainPending_matches (c t : UInt64) :
    mcuChainPending.eval c t 0 0 = mcuChainPendingU64 c t := by
  rw [mcuChainPending_eq_not_reached]
  rfl

theorem p2pGenReached32_matches (s t : UInt32) :
    p2pGenReached32.eval 0 0 s t = P2pBarrierSafety.p2pGenReached32 s t := by
  simp only [p2pGenReached32, Expr.eval, P2pBarrierSafety.p2pGenReached32, UInt32.toNat_toUInt64,
    UInt64.lt_iff_toNat_lt, UInt32.lt_iff_toNat_lt, kP2pGenerationWrapHalf]
  rfl

theorem p2pGenReached64_complement (s t : UInt64) :
    p2pGenReached64.eval s t 0 0 = !mcuChainPendingU64 s t := by
  rw [mcuChainPending_eq_not_reached, Bool.not_not]
  rfl

theorem nextNonzeroGeneration_ne_zero (g : UInt32) :
    nextNonzeroGeneration.eval 0 0 g 0 ≠ 0 := nextGenU32_ne_zero g

set_option maxHeartbeats 4000000 in
theorem fsmPhaseStepCode_sound (idx seed : Nat) (state : FsmRuntimeState) (action : FsmAction)
    (next : FsmRuntimeState) (h : fsmStepAt idx seed state action = .ok next) :
    fsmPhaseStepCode state.phase action = some next.phase := by
  cases hPhase : state.phase <;> cases action <;>
    simp [fsmStepAt, fsmPhaseStepCode, fsmPhaseTransitions,
      lookupFsmPhaseTransition, hPhase] at h ⊢
  all_goals
    try split at h
    all_goals cases h <;> rfl

def phaseWitness (p : FsmPhase) : FsmRuntimeState :=
  { initialFsmState 1 with
    phase := p
    gpuResourcesHeld := true
    fsmCounted := p != .initializedIdle
    ctrlBarrierPassed := true
    workerBarrierPassed := true }

theorem fsmPhaseStepCode_complete (p : FsmPhase) (a : FsmAction) :
    fsmPhaseStepCode p a = ((fsmStepAt 0 0 (phaseWitness p) a).toOption.map (·.phase)) := by
  cases p <;> cases a <;> decide

theorem fsmPhaseCode_values :
    fsmPhaseCode .uninitialized = 0 ∧ fsmPhaseCode .initializedIdle = 1 ∧
    fsmPhaseCode .starting = 2 ∧ fsmPhaseCode .running = 3 ∧
    fsmPhaseCode .stopRequested = 4 ∧ fsmPhaseCode .ctaStopped = 5 ∧
    fsmPhaseCode .ctrlBarrierDone = 6 ∧ fsmPhaseCode .workerBarrierDone = 7 ∧
    fsmPhaseCode .poisoned = 8 ∧ fsmPhaseCode .destroyed = 9 := by
  decide

theorem fsmActionCode_values :
    fsmActionCode .init = 0 ∧ fsmActionCode .beginStart = 1 ∧
    fsmActionCode .startAck = 2 ∧ fsmActionCode .startSubmitFail = 3 ∧
    fsmActionCode .startTimeout = 4 ∧ fsmActionCode .requestStop = 5 ∧
    fsmActionCode .ctaStoppedAck = 6 ∧ fsmActionCode .stopTimeout = 7 ∧
    fsmActionCode .ctrlBarrierComplete = 8 ∧ fsmActionCode .ctrlBarrierTimeout = 9 ∧
    fsmActionCode .workerBarrierComplete = 10 ∧ fsmActionCode .workerBarrierTimeout = 11 ∧
    fsmActionCode .finishStopReuse = 12 ∧ fsmActionCode .freeGpuResources = 13 := by
  decide

theorem rankPhaseCode_values :
    rankPhaseCode .localCompute = 0 ∧ rankPhaseCode .localDone = 1 ∧
    rankPhaseCode .signalWritten = 2 ∧ rankPhaseCode .reduceDone = 3 ∧
    rankPhaseCode .aborted = 4 := by
  decide

end ShelfMcu.VerifiedControlPlane
