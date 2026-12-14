import Lean
import ShelfMcu.Constants
import ShelfMcu.AqlRingSafety
import ShelfMcu.WraparoundArith
import ShelfMcu.CuPartitionCoop
import ShelfMcu.PlanAndAbiChecker

/-!
# ShelfMcu.AxiomAudit

`lake build` 実行時に `Lean.collectAxioms` で全主要定理の推移的依存公理を機械監査する。
`sorryAx`・`Lean.ofReduceBool`・`native_decide`・`_native.*`・未知のカスタム公理が
1 件でも混入した場合、ビルド自体を即座に失敗させる。

許可する公理は標準 3 公理 `{propext, Classical.choice, Quot.sound}` のみ。
-/

namespace ShelfMcu.AxiomAudit

open Lean Elab Command

/-- 許可される標準公理のみ（Mathlib 非依存・compiler-trust 不使用）。 -/
def allowedAxioms : List Name := [``propext, ``Classical.choice, ``Quot.sound]

structure Verdict where
  decl : Name
  axioms : Array Name
  offending : Array Name
  deriving Inhabited

def auditName (n : Name) : CoreM Verdict := do
  unless (← getEnv).contains n do
    throwError "axiom audit target does not exist: {n}"
  let axs ← Lean.collectAxioms n
  return { decl := n, axioms := axs, offending := axs.filter (fun a => !allowedAxioms.contains a) }

def describeOffending (n : Name) : String :=
  let s := n.toString
  if n == ``sorryAx then "SORRY (incomplete proof)"
  else if s.contains "native_decide" || s.contains "_native" then "NATIVE_DECISION (expands TCB to compiler/runtime)"
  else if s.contains "ofReduceBool" || s.contains "trustCompiler" then "COMPILER_TRUST (ofReduceBool/trustCompiler)"
  else "FOREIGN_AXIOM (outside {propext, Classical.choice, Quot.sound})"

/-- 監査対象の主要定理一覧。 -/
def auditedDecls : List (Name × String) :=
  [ -- Constants
    (``ShelfMcu.Constants.mcuChainRecOffset_aligned, "ABI: kMcuChainRecOffset is 16B-aligned")
  , (``ShelfMcu.Constants.mcuChainSlotMinStride_eq, "ABI: kMcuChainSlotMinStride = 416")
  , (``ShelfMcu.Constants.aqlKernargSlotStride_ge_input, "ABI: AQL kernarg slot stride >= input size")
  , (``ShelfMcu.Constants.aqlKernargSlotStride_strictly_gt_input, "ABI: AQL kernarg slot stride > input size")
  , (``ShelfMcu.Constants.aqlKernargSlotStride_le_chainRecOffset_implies_input_lt, "ABI: stride <= 384 implies input < 384")
    -- AqlRingSafety
  , (``ShelfMcu.AqlRingSafety.init_wellFormed, "AQL ring: initial state well-formed")
  , (``ShelfMcu.AqlRingSafety.ringStep_preserves_wellFormed, "AQL ring: single step preserves invariant & no-overwrite")
  , (``ShelfMcu.AqlRingSafety.ringReach_preserves_wellFormed, "AQL ring: multi-step preserves invariant")
  , (``ShelfMcu.AqlRingSafety.ring_no_deadlock_if_depth_le_cap, "AQL ring: deadlock-freedom under depth <= cap + preWaitFlush")
  , (``ShelfMcu.AqlRingSafety.queue_space_implies_physical_space, "AQL ring: depth <= cap implies physical ring space")
  , (``ShelfMcu.AqlRingSafety.ring_global_progress, "AQL ring: global progress (publish or preWaitFlush+consume)")
  , (``ShelfMcu.AqlRingSafety.ring_depth_gt_cap_counterexample, "AQL ring: counterexample for A-376 High #6 (depth > cap)")
  , (``ShelfMcu.AqlRingSafety.ring_unflushed_doorbell_deadlock_counterexample, "AQL ring: counterexample when pre-wait doorbell flush omitted")
  , (``ShelfMcu.AqlRingSafety.no_normal_write_after_stop, "AQL ring: no normal packet write after stopped=true")
  , (``ShelfMcu.AqlRingSafety.no_ahead_write_after_stop, "AQL ring: no lookahead packet write after stopped=true")
  , (``ShelfMcu.AqlRingSafety.stopped_forbids_all_writes_reachable, "AQL ring: multi-step stop monotonicity & writeIdx freeze")
  , (``ShelfMcu.AqlRingSafety.done_requires_zero_pending_doorbell, "AQL ring: publishDone requires pendingDoorbell = 0")
  , (``ShelfMcu.AqlRingSafety.done_state_has_zero_pending_doorbell, "AQL ring: donePublished implies pendingDoorbell = 0")
    -- WraparoundArith
  , (``ShelfMcu.WraparoundArith.epoch32_lt_fails_at_wraparound, "Wraparound: A-376 Med #7 counterexample (< fails at 0xFFFFFFFF -> 0)")
  , (``ShelfMcu.WraparoundArith.epoch32_eq_wrap_safe, "Wraparound: 32-bit equality check safe across wraparound")
  , (``ShelfMcu.WraparoundArith.epoch32_ne_for_nonzero_delta, "Wraparound: 32-bit inequality safe for 0 < k < 2^32")
  , (``ShelfMcu.WraparoundArith.mcuChainPending_eq_not_reached, "Wraparound: mcu_chain_pending <-> !((done - target) < 2^63)")
  , (``ShelfMcu.WraparoundArith.chain64_pending_before_target, "Wraparound: 64-bit chain counter pending before target across UINT64_MAX")
  , (``ShelfMcu.WraparoundArith.chain64_reached_at_or_after_target, "Wraparound: 64-bit chain counter reached at/after target across UINT64_MAX")
  , (``ShelfMcu.WraparoundArith.chain64_wrap_boundary_concrete, "Wraparound: concrete UINT64_MAX <-> 0 boundary checks")
  , (``ShelfMcu.WraparoundArith.mcuChainPendingBV_iff_ge_half, "Wraparound: BitVec 64 pending iff (c - t).toNat >= 2^63")
    -- CuPartitionCoop
  , (``ShelfMcu.CuPartitionCoop.checkCoopLaunch_iff_safe, "CU partition: coop launch deadlock-freedom iff req <= workerWgps * maxCoop")
  , (``ShelfMcu.CuPartitionCoop.coop_launch_unsafe_of_gt_cap, "CU partition: req > workerCoopCap violates safety")
  , (``ShelfMcu.CuPartitionCoop.partition_cu_conservation, "CU partition: mcuCus + workerCus = totalWgps * 2")
  , (``ShelfMcu.CuPartitionCoop.r9700_worker_cap_eq_124, "CU partition: R9700 (32-1 WGP, 4/WGP) worker cap = 124")
  , (``ShelfMcu.CuPartitionCoop.r9700_coop_128_violates_safety, "CU partition: A-376 High #1 (128 coop blocks violates R9700 cap 124)")
  , (``ShelfMcu.CuPartitionCoop.r9700_coop_124_is_safe, "CU partition: R9700 124 coop blocks is safe")
  , (``ShelfMcu.CuPartitionCoop.r9700_masks_valid, "CU partition: R9700 64-CU masks disjoint, complete, and WGP-paired")
    -- PlanAndAbiChecker
  , (``ShelfMcu.PlanAndAbiChecker.checkPlan_sound, "Checker: soundness theorem (checkPlan = ok -> PlanSafe)")
  , (``ShelfMcu.PlanAndAbiChecker.checkPlan_chain_wraparound_sound, "Checker: accepted plan chain counter safe across 64-bit wraparound")
  , (``ShelfMcu.PlanAndAbiChecker.checkPlan_kernarg_intervals_disjoint, "Checker: accepted plan kernarg [0, bytes) disjoint from McuChainRec [384, 416)")
  , (``ShelfMcu.PlanAndAbiChecker.checkPlan_rejects_a376_queue_ahead_overflow, "Checker: rejects A-376 queue_ahead > ring_cap")
  , (``ShelfMcu.PlanAndAbiChecker.checkPlan_rejects_a376_kernarg_392_collision, "Checker: rejects A-376 kernarg_bytes = 392 > 384")
  , (``ShelfMcu.PlanAndAbiChecker.checkPlan_rejects_a376_r9700_coop_128, "Checker: rejects A-376 R9700 coop_blocks = 128 > 124")
  , (``ShelfMcu.PlanAndAbiChecker.checkPlan_rejects_a376_barrier0_without_chain, "Checker: rejects barrier=0 without chain_capable")
  ]

def auditAll : CommandElabM Unit := do
  let mut bad : Nat := 0
  for (n, obligation) in auditedDecls do
    let v ← liftCoreM <| auditName n
    if v.offending.isEmpty then
      logInfo m!"AUDIT PASS  {n}  [{obligation}]  axioms={v.axioms.toList}"
    else
      bad := bad + 1
      for a in v.offending do
        logError m!"AUDIT FAIL  {n}  [{obligation}]  axiom {a}: {describeOffending a}"
  if bad > 0 then
    throwError "ShelfMcu axiom audit failed for {bad} declaration(s)"
  else
    logInfo m!"ShelfMcu axiom audit: {auditedDecls.length} declarations verified within {allowedAxioms}"

end ShelfMcu.AxiomAudit

run_cmd ShelfMcu.AxiomAudit.auditAll
