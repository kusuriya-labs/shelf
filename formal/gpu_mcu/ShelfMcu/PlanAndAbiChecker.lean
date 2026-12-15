import ShelfMcu.Constants
import ShelfMcu.CuPartitionCoop
import ShelfMcu.WraparoundArith
import ShelfMcu.P2pBarrierSafety
import ShelfMcu.MultiReqSlotSafety
import ShelfMcu.InWgpSamplingSafety
import ShelfMcu.PersistentFsmLifecycle

namespace ShelfMcu.PlanAndAbiChecker

open ShelfMcu.Constants
open ShelfMcu.CuPartitionCoop
open ShelfMcu.WraparoundArith
open ShelfMcu.P2pBarrierSafety
open ShelfMcu.MultiReqSlotSafety
open ShelfMcu.InWgpSamplingSafety
open ShelfMcu.PersistentFsmLifecycle

/-- プランノードの種別（`fsm_contract.h` の `kMcuNode*` に対応）。 -/
inductive NodeKind where
  | dispatch
  | wait
  | endNode
  | syncChain
  | waitChain
  | inWgp
  deriving DecidableEq, Repr

/-- プラン中の単一ノード仕様。 -/
structure PlanNode where
  kind : NodeKind
  barrier : Bool
  chainCapable : Bool
  gridBlocks : Nat
  kernargBytes : Nat
  coopLaunch : Bool
  name : String := ""
  deriving DecidableEq, Repr

/-- GPU-MCU プラン全体の仕様。 -/
structure PlanSpec where
  ringCap : Nat
  queueAheadDepth : Nat
  totalWgps : Nat
  mcuWgps : Nat
  maxCoopPerWgp : Nat
  kernargSlotStride : Nat := kMcuChainSlotMinStride
  nodes : List PlanNode
  deriving DecidableEq, Repr

/-- プラン検証器が返す構造化エラー。 -/
inductive CheckError where
  | zeroRingCap
  | invalidQueueAheadDepth (depth ringCap : Nat)
  | emptyNodes
  | tooManyNodes (count maxNodes : Nat)
  | missingEndNode
  | invalidOrder
  | invalidBounds
  | invalidNodeShape (index : Nat)
  | invalidPartition (mcuWgps totalWgps maxCoopPerWgp : Nat)
  | slotStrideTooSmallForChainRec (stride minStride : Nat)
  | nodeZeroGridBlocks (index : Nat)
  | nodeKernargExceedsChainOffset (index kernargBytes limit : Nat)
  | nodeKernargMetaOverlapsChainRec (index kernargBytes strideWithMeta limit : Nat)
  | nodeKernargExceedsSlotStride (index strideWithMeta slotStride : Nat)
  | nodeCoopExceedsWorkerCap (index reqBlocks workerCap : Nat)
  | nodeBarrierZeroWithoutChain (index : Nat)
  | nodeChainOnNonDispatch (index : Nat)
  | chainBudgetExceedsHalfModulus (totalBlocks limit : Nat)
  deriving DecidableEq, Repr

def CheckError.toMessage : CheckError → String
  | .zeroRingCap =>
      "ring_cap must be positive"
  | .invalidQueueAheadDepth d c =>
      s!"queue_ahead_depth ({d}) must satisfy 1 <= queue_ahead_depth <= ring_cap ({c})"
  | .emptyNodes =>
      "nodes must not be empty"
  | .tooManyNodes n m =>
      s!"node count ({n}) exceeds kMcuMaxNodes ({m})"
  | .invalidOrder => "require a single final end, a preceding chain for barrier=false and a matching dispatch for waits"
  | .invalidBounds => "invalid integer range, slot alignment or slot address overflow"
  | .invalidNodeShape i => s!"node[{i}]: invalid grid range or non-dispatch payload"
  | .missingEndNode =>
      "plan must contain at least one end node"
  | .invalidPartition m t c =>
      s!"invalid WGP partition: require 0 < mcu_wgps ({m}) < total_wgps ({t}) and max_coop_per_wgp ({c}) > 0"
  | .slotStrideTooSmallForChainRec s m =>
      s!"kernarg_slot_stride ({s}) is smaller than kMcuChainRecOffset + sizeof(McuChainRec) ({m})"
  | .nodeZeroGridBlocks i =>
      s!"node[{i}]: dispatch/chain/coop node must have grid_blocks > 0"
  | .nodeKernargExceedsChainOffset i b lim =>
      s!"node[{i}]: kernarg_bytes ({b}) exceeds kMcuChainRecOffset ({lim}), colliding with McuChainRec [384, 416)"
  | .nodeKernargMetaOverlapsChainRec i b s lim =>
      s!"node[{i}]: chain-enabled plan: kernarg_bytes ({b}) + AQL metadata stride ({s}) overlaps kMcuChainRecOffset ({lim})"
  | .nodeKernargExceedsSlotStride i s slot =>
      s!"node[{i}]: aql_kernarg_slot_stride ({s}) exceeds kernarg_slot_stride ({slot})"
  | .nodeCoopExceedsWorkerCap i req cap =>
      s!"node[{i}]: coop_launch grid_blocks ({req}) exceeds worker WGP capacity ({cap})"
  | .nodeBarrierZeroWithoutChain i =>
      s!"node[{i}]: barrier=false dispatch requires chain_capable=true for chain counter conservation"
  | .nodeChainOnNonDispatch i =>
      s!"node[{i}]: chain_capable=true is only valid on dispatch or sync_chain nodes"
  | .chainBudgetExceedsHalfModulus tot lim =>
      s!"total chained grid_blocks ({tot}) must be < 2^63 ({lim}) for 64-bit wraparound safety"

/-- `PlanSpec` から `PartitionConfig` を抽出する。 -/
def PlanSpec.partition (spec : PlanSpec) : PartitionConfig where
  totalWgps := spec.totalWgps
  mcuWgps := spec.mcuWgps
  maxCoopBlocksPerWgp := spec.maxCoopPerWgp

/-- プラン中の `chain_capable` ノードが発行する総ブロック数（`chain_counter` への総加算量）。 -/
def chainExpectedBlocks : List PlanNode → Nat
  | [] => 0
  | n :: rest => (if n.chainCapable then n.gridBlocks else 0) + chainExpectedBlocks rest

/-- プラン中に `chain_capable` ノードが 1 つでも含まれるか。 -/
def hasChainNode (nodes : List PlanNode) : Bool :=
  nodes.any (·.chainCapable)

/-- プラン中に `endNode` が 1 つでも含まれるか。 -/
def hasEndNodeBool (nodes : List PlanNode) : Bool :=
  nodes.any (fun n => n.kind == .endNode)

def PlanNode.isDispatch (n : PlanNode) : Bool :=
  n.kind == .dispatch || n.kind == .syncChain

def PlanNode.nextChain (n : PlanNode) (prev : Bool) : Bool :=
  if n.isDispatch then n.chainCapable else if n.kind == .wait then false else prev

def PlanNode.nextActive (n : PlanNode) (active : Bool) : Bool :=
  if n.isDispatch then true else if n.kind == .wait || n.kind == .inWgp then false else active

def PlanNode.blocks (n : PlanNode) : Nat :=
  if n.isDispatch && n.chainCapable then n.gridBlocks else 0

def issuedAfter (base : UInt64) : List PlanNode → UInt64
  | [] => base
  | n :: ns => issuedAfter (base + UInt64.ofNat n.blocks) ns

inductive OrderSafe : Bool → Bool → Nat → List PlanNode → Prop where
  | finish {prev active issued n} (h : n.kind = NodeKind.endNode) : OrderSafe prev active issued [n]
  | step {prev active issued n ns}
      (hLive : n.kind ≠ NodeKind.endNode)
      (hPrev : n.barrier = false → prev = true)
      (hActive : n.kind = NodeKind.wait → active = true)
      (hWait : n.kind = NodeKind.waitChain → 0 < issued)
      (hRest : OrderSafe (n.nextChain prev) (n.nextActive active) (issued + n.blocks) ns) :
      OrderSafe prev active issued (n :: ns)

def checkOrder (prev active : Bool) (issued : Nat) : List PlanNode → Bool
  | [] => false
  | n :: ns =>
    if n.kind == .endNode then ns.isEmpty
    else if (!n.barrier && !prev) || (n.kind == .wait && !active) || (n.kind == .waitChain && issued == 0) then false
    else checkOrder (n.nextChain prev) (n.nextActive active) (issued + n.blocks) ns

private theorem checkOrder_sound (prev active : Bool) (issued : Nat) (ns : List PlanNode)
    (h : checkOrder prev active issued ns = true) : OrderSafe prev active issued ns := by
  induction ns generalizing prev active issued with
  | nil => contradiction
  | cons n ns ih =>
    rw [checkOrder] at h
    split at h
    · rename_i he
      cases ns
      · exact .finish (eq_of_beq he)
      · contradiction
    · rename_i he
      split at h
      · contradiction
      rename_i hv
      refine .step (by simpa using he) (fun hb => ?_) (fun ha => ?_) (fun hw => ?_) (ih _ _ _ h)
      · cases hp : prev
        · exact False.elim (hv (by simp [hb, hp]))
        · rfl
      · cases hp : active
        · exact False.elim (hv (by simp [ha, hp]))
        · rfl
      · cases issued
        · exact False.elim (hv (by simp [hw]))
        · omega

def PlanSpec.bounds (s : PlanSpec) : Prop :=
  s.ringCap < 2^32 ∧ s.totalWgps * kGpuMcuCusPerWgp < 2^32 ∧
  s.maxCoopPerWgp < 2^32 ∧ s.partition.workerCoopCap < 2^32 ∧
  0 < s.kernargSlotStride ∧ s.kernargSlotStride % kMcuChainRecAlign = 0 ∧
  s.kernargSlotStride * kMcuMaxNodes < 2^64

instance (s : PlanSpec) : Decidable s.bounds := by unfold PlanSpec.bounds; infer_instance

def PlanNode.shape (n : PlanNode) : Prop :=
  n.gridBlocks < 2^32 ∧ (n.isDispatch = false →
    n.barrier = true ∧ n.coopLaunch = false ∧ n.gridBlocks = 0 ∧ n.kernargBytes = 0)

instance (n : PlanNode) : Decidable n.shape := by unfold PlanNode.shape; infer_instance

structure NodeSafe (spec : PlanSpec) (n : PlanNode) : Prop where
  shape : n.shape
  dispatchGridPos : n.isDispatch = true → 0 < n.gridBlocks
  kernargDisjointFromChainRec : n.kernargBytes ≤ kMcuChainRecOffset
  chainedMetaDisjointFromChainRec :
    hasChainNode spec.nodes = true → aqlKernargSlotStride n.kernargBytes ≤ kMcuChainRecOffset
  kernargFitsSlot :
    n.isDispatch = true → aqlKernargSlotStride n.kernargBytes ≤ spec.kernargSlotStride
  coopWithinWorkerCap :
    n.coopLaunch = true → CoopLaunchSafe spec.partition n.gridBlocks
  barrierZeroChainConservation :
    n.barrier = false → n.chainCapable = true ∧ 0 < n.gridBlocks ∧ n.blocks = n.gridBlocks
  chainCapableValid :
    n.chainCapable = true → n.isDispatch = true ∧ 0 < n.gridBlocks

/-- プラン全体の安全性述語（`checkPlan_sound` の結論）。 -/
structure PlanSafe (spec : PlanSpec) : Prop where
  bounds : spec.bounds
  order : OrderSafe false false 0 spec.nodes
  counter : ∀ base, issuedAfter base spec.nodes = base + UInt64.ofNat (chainExpectedBlocks spec.nodes)
  ringCapPos : 0 < spec.ringCap
  /-- キュー先読み深さ安全 (`1 ≤ queueAheadDepth ≤ ringCap`)。 -/
  queueAheadSafe : 1 ≤ spec.queueAheadDepth ∧ spec.queueAheadDepth ≤ spec.ringCap
  /-- ノード数安全 (`1 ≤ nodes.length ≤ kMcuMaxNodes = 16384`)。 -/
  nodeCountSafe : 0 < spec.nodes.length ∧ spec.nodes.length ≤ kMcuMaxNodes
  /-- 終端ノードの存在。 -/
  hasEnd : ∃ n ∈ spec.nodes, n.kind = .endNode
  /-- WGP パーティションの妥当性。 -/
  partitionValid : spec.partition.Valid
  /-- 連鎖使用時はスロットストライドが `McuChainRec` 末尾 (`416`) 以上。 -/
  chainSlotStrideSafe :
    (∃ n ∈ spec.nodes, n.chainCapable = true) → kMcuChainSlotMinStride ≤ spec.kernargSlotStride
  /-- 連鎖カウンタ総加算量が `2^63` 未満（64-bit 周回比較の安全域）。 -/
  chainBudgetSafe : chainExpectedBlocks spec.nodes < kChainHalfModulus
  /-- 全ノードが `NodeSafe` を満たす。 -/
  allNodesSafe : ∀ n ∈ spec.nodes, NodeSafe spec n

/-! ## 実行可能チェッカー `checkPlan` -/

/-- 単一ノードの決定可能チェック。 -/
def checkNode (spec : PlanSpec) (chain : Bool) (idx : Nat) (n : PlanNode) : Except CheckError Unit :=
  if ¬ n.shape then .error (.invalidNodeShape idx)
  else if n.kernargBytes > kMcuChainRecOffset then
    .error (.nodeKernargExceedsChainOffset idx n.kernargBytes kMcuChainRecOffset)
  else if n.chainCapable && !n.isDispatch then
    .error (.nodeChainOnNonDispatch idx)
  else if n.chainCapable && n.gridBlocks == 0 then
    .error (.nodeZeroGridBlocks idx)
  else if chain && aqlKernargSlotStride n.kernargBytes > kMcuChainRecOffset then
    .error (.nodeKernargMetaOverlapsChainRec idx n.kernargBytes
              (aqlKernargSlotStride n.kernargBytes) kMcuChainRecOffset)
  else if n.isDispatch && n.gridBlocks == 0 then
    .error (.nodeZeroGridBlocks idx)
  else if n.isDispatch && aqlKernargSlotStride n.kernargBytes > spec.kernargSlotStride then
    .error (.nodeKernargExceedsSlotStride idx (aqlKernargSlotStride n.kernargBytes) spec.kernargSlotStride)
  else if !n.barrier && !n.chainCapable then
    .error (.nodeBarrierZeroWithoutChain idx)
  else if n.coopLaunch && n.gridBlocks == 0 then
    .error (.nodeZeroGridBlocks idx)
  else if n.coopLaunch && n.gridBlocks > spec.partition.workerCoopCap then
    .error (.nodeCoopExceedsWorkerCap idx n.gridBlocks spec.partition.workerCoopCap)
  else
    .ok ()

/-- ノード列全体を再帰的に検査する。 -/
def checkNodes (spec : PlanSpec) (chain : Bool) : Nat → List PlanNode → Except CheckError Unit
  | _, [] => .ok ()
  | idx, n :: rest =>
      match checkNode spec chain idx n with
      | .error e => .error e
      | .ok () => checkNodes spec chain (idx + 1) rest

/-- GPU-MCU プランの Verified Plan/ABI Checker 本体。 -/
def checkPlan (spec : PlanSpec) : Except CheckError Unit :=
  if spec.ringCap == 0 then
    .error .zeroRingCap
  else if spec.queueAheadDepth == 0 || spec.queueAheadDepth > spec.ringCap then
    .error (.invalidQueueAheadDepth spec.queueAheadDepth spec.ringCap)
  else if spec.nodes.isEmpty then
    .error .emptyNodes
  else if spec.nodes.length > kMcuMaxNodes then
    .error (.tooManyNodes spec.nodes.length kMcuMaxNodes)
  else if !hasEndNodeBool spec.nodes then
    .error .missingEndNode
  else if !(0 < spec.mcuWgps && spec.mcuWgps < spec.totalWgps && 0 < spec.maxCoopPerWgp) then
    .error (.invalidPartition spec.mcuWgps spec.totalWgps spec.maxCoopPerWgp)
  else if hasChainNode spec.nodes && spec.kernargSlotStride < kMcuChainSlotMinStride then
    .error (.slotStrideTooSmallForChainRec spec.kernargSlotStride kMcuChainSlotMinStride)
  else if chainExpectedBlocks spec.nodes >= kChainHalfModulus then
    .error (.chainBudgetExceedsHalfModulus (chainExpectedBlocks spec.nodes) kChainHalfModulus)
  else
    if ¬ spec.bounds then .error .invalidBounds
    else
      match checkNodes spec (hasChainNode spec.nodes) 0 spec.nodes with
      | .error e => .error e
      | .ok () => if checkOrder false false 0 spec.nodes then .ok () else .error .invalidOrder

/-! ## 健全性定理（Soundness Proof） -/

private theorem checkNode_sound (spec : PlanSpec) (chain : Bool) (hcEq : chain = hasChainNode spec.nodes) (idx : Nat) (n : PlanNode)
    (hPart : spec.partition.Valid)
    (hOk : checkNode spec chain idx n = .ok ()) :
    NodeSafe spec n := by
  unfold checkNode at hOk
  split at hOk; · contradiction
  split at hOk; · contradiction
  split at hOk; · contradiction
  split at hOk; · contradiction
  split at hOk; · contradiction
  split at hOk; · contradiction
  split at hOk; · contradiction
  split at hOk; · contradiction
  split at hOk; · contradiction
  split at hOk; · contradiction
  rename_i hsane h1 h2 h3 h4 h5 h6 h7 h8 h9
  refine
    { shape := Classical.byContradiction hsane
      dispatchGridPos := fun hk => ?_
      kernargDisjointFromChainRec := by omega
      chainedMetaDisjointFromChainRec := fun hc => ?_
      kernargFitsSlot := fun hk => ?_
      coopWithinWorkerCap := fun hcp => ?_
      barrierZeroChainConservation := fun hb => ?_
      chainCapableValid := fun hc => ?_ }
  · by_cases hg : n.gridBlocks = 0
    · exfalso; apply h5; simp [hk, hg]
    · omega
  · by_cases hm : aqlKernargSlotStride n.kernargBytes > kMcuChainRecOffset
    · exfalso; apply h4; simp [hcEq, hc, hm]
    · omega
  · by_cases hs : aqlKernargSlotStride n.kernargBytes > spec.kernargSlotStride
    · exfalso; apply h6; simp [hk, hs]
    · omega
  · refine ⟨hPart, ?_, ?_⟩
    · by_cases hg : n.gridBlocks = 0
      · exfalso; apply h8; simp [hcp, hg]
      · omega
    · by_cases hc : n.gridBlocks > spec.partition.workerCoopCap
      · exfalso; apply h9; simp [hcp, hc]
      · omega
  · have hc : n.chainCapable = true := by
      cases hp : n.chainCapable
      · exfalso; apply h7; simp [hb, hp]
      · rfl
    have hd : n.isDispatch = true := by
      cases hp : n.isDispatch
      · exfalso; apply h2; simp [hc, hp]
      · rfl
    refine ⟨hc, ?_, by simp [PlanNode.blocks, hd, hc]⟩
    by_cases hg : n.gridBlocks = 0
    · exfalso; apply h3; simp [hc, hg]
    · omega
  · constructor
    · cases hk : n.isDispatch
      · exfalso; apply h2; simp [hc, hk]
      · rfl
    · by_cases hg : n.gridBlocks = 0
      · exfalso; apply h3; simp [hc, hg]
      · omega

private theorem checkNodes_sound (spec : PlanSpec) (chain : Bool) (hcEq : chain = hasChainNode spec.nodes) (idx : Nat) (nodes : List PlanNode)
    (hPart : spec.partition.Valid)
    (hOk : checkNodes spec chain idx nodes = .ok ()) :
    ∀ n ∈ nodes, NodeSafe spec n := by
  induction nodes generalizing idx with
  | nil =>
    intro n hMem
    cases hMem
  | cons hd tl ih =>
    unfold checkNodes at hOk
    cases hHd : checkNode spec chain idx hd with
    | error e => rw [hHd] at hOk; contradiction
    | ok u =>
      rw [hHd] at hOk
      intro n hMem
      cases hMem with
      | head => exact checkNode_sound spec chain hcEq idx hd hPart hHd
      | tail _ hIn => exact ih (idx + 1) hOk n hIn

private theorem issuedAfter_eq (spec : PlanSpec) (nodes : List PlanNode)
    (h : ∀ n ∈ nodes, NodeSafe spec n) (base : UInt64) :
    issuedAfter base nodes = base + UInt64.ofNat (chainExpectedBlocks nodes) := by
  induction nodes generalizing base with
  | nil => simp [issuedAfter, chainExpectedBlocks]
  | cons n ns ih =>
    have hn := h n (.head _)
    have hb : n.blocks = (if n.chainCapable then n.gridBlocks else 0) := by
      cases hc : n.chainCapable
      · simp [PlanNode.blocks, hc]
      · simp [PlanNode.blocks, hc, (hn.chainCapableValid hc).1]
    rw [issuedAfter, ih (fun m hm => h m (.tail _ hm)), hb, chainExpectedBlocks,
        UInt64.ofNat_add, UInt64.add_assoc]

/-- 定理 4.1（メイン健全性定理 / Soundness Theorem）:
Verified Plan/ABI Checker `checkPlan` が `.ok ()` を返した任意のプラン仕様 `spec` は、
必ず `PlanSafe spec` を満たす。 -/
theorem checkPlan_sound (spec : PlanSpec) (hOk : checkPlan spec = .ok ()) :
    PlanSafe spec := by
  unfold checkPlan at hOk
  split at hOk; · contradiction
  split at hOk; · contradiction
  split at hOk; · contradiction
  split at hOk; · contradiction
  split at hOk; · contradiction
  split at hOk; · contradiction
  split at hOk; · contradiction
  split at hOk; · contradiction
  rename_i h1 h2 h3 h4 h5 h6 h7 h8
  have hRingPos : 0 < spec.ringCap := by
    simp only [beq_iff_eq] at h1; omega
  have hDepth : 1 ≤ spec.queueAheadDepth ∧ spec.queueAheadDepth ≤ spec.ringCap := by
    simp only [Bool.or_eq_true, beq_iff_eq, decide_eq_true_eq] at h2; omega
  have hNonEmpty : 0 < spec.nodes.length := by
    cases hn : spec.nodes with
    | nil => exfalso; apply h3; simp [hn]
    | cons _ _ => simp
  have hMaxNodes : spec.nodes.length ≤ kMcuMaxNodes := by omega
  have hEnd : ∃ n ∈ spec.nodes, n.kind = .endNode := by
    have hEndBool : hasEndNodeBool spec.nodes = true := by
      cases hb : hasEndNodeBool spec.nodes
      · exfalso; apply h5; simp [hb]
      · rfl
    unfold hasEndNodeBool at hEndBool
    obtain ⟨n, hMem, hEq⟩ := List.any_eq_true.mp hEndBool
    exact ⟨n, hMem, eq_of_beq hEq⟩
  have hPart : spec.partition.Valid := by
    simp only [Bool.not_eq_true', Bool.and_eq_false_iff, decide_eq_false_iff_not] at h6
    unfold PartitionConfig.Valid PlanSpec.partition
    dsimp only
    omega
  have hStride :
      (∃ n ∈ spec.nodes, n.chainCapable = true) → kMcuChainSlotMinStride ≤ spec.kernargSlotStride := by
    intro ⟨n, hMem, hc⟩
    have hAny : hasChainNode spec.nodes = true := List.any_eq_true.mpr ⟨n, hMem, hc⟩
    by_cases hs : spec.kernargSlotStride < kMcuChainSlotMinStride
    · exfalso; apply h7; simp [hAny, hs]
    · omega
  have hBudget : chainExpectedBlocks spec.nodes < kChainHalfModulus := by omega
  split at hOk; · contradiction
  rename_i hb
  cases hcheck : checkNodes spec (hasChainNode spec.nodes) 0 spec.nodes with
  | error e => rw [hcheck] at hOk; contradiction
  | ok u =>
    rw [hcheck] at hOk
    have hAll := checkNodes_sound spec _ rfl 0 spec.nodes hPart hcheck
    have ho : checkOrder false false 0 spec.nodes = true := by
      cases he : checkOrder false false 0 spec.nodes
      · simp [he] at hOk
      · rfl
    exact
      { bounds := Classical.byContradiction hb
        order := checkOrder_sound _ _ _ _ ho
        counter := issuedAfter_eq spec _ hAll
        ringCapPos := hRingPos
        queueAheadSafe := hDepth
        nodeCountSafe := ⟨hNonEmpty, hMaxNodes⟩
        hasEnd := hEnd
        partitionValid := hPart
        chainSlotStrideSafe := hStride
        chainBudgetSafe := hBudget
        allNodesSafe := hAll }

/-! ## 個別安全性の系（Corollaries）と A-376 反例拒否定理 -/

/-- 定理 4.2（`barrier=0` 連鎖カウンタの 64-bit 周回安全性連携）:
`checkPlan` を通過したプランでは、連鎖カウンタ基準値 `base : UInt64` から
任意の途中段階 `step < chainExpectedBlocks spec.nodes` で未完了 (`mcuChainPendingU64 = true`)、
全ブロック完了時 `step = chainExpectedBlocks spec.nodes` で正確に完了 (`mcuChainPendingU64 = false`) となる。 -/
theorem checkPlan_chain_wraparound_sound (spec : PlanSpec) (hOk : checkPlan spec = .ok ())
    (base : UInt64) :
    (∀ step, step < chainExpectedBlocks spec.nodes →
      mcuChainPendingU64 (base + UInt64.ofNat step)
        (base + UInt64.ofNat (chainExpectedBlocks spec.nodes)) = true) ∧
    mcuChainPendingU64 (base + UInt64.ofNat (chainExpectedBlocks spec.nodes))
      (base + UInt64.ofNat (chainExpectedBlocks spec.nodes)) = false := by
  have hSafe := checkPlan_sound spec hOk
  have hBud : chainExpectedBlocks spec.nodes < 2 ^ 63 := hSafe.chainBudgetSafe
  constructor
  · intro step hLt
    exact (chain64_pending_before_target base step (chainExpectedBlocks spec.nodes) hLt (by omega)).1
  · exact (chain64_reached_at_or_after_target base
      (chainExpectedBlocks spec.nodes) (chainExpectedBlocks spec.nodes)
      (Nat.le_refl _) (by omega)).2

/-- 定理 4.3（連鎖ノードの kernarg `[0, kernargBytes)` と `McuChainRec [384, 416)` の区間非衝突） -/
theorem checkPlan_kernarg_intervals_disjoint (spec : PlanSpec) (hOk : checkPlan spec = .ok ())
    (n : PlanNode) (hMem : n ∈ spec.nodes) (off : Nat) (hInKernarg : off < n.kernargBytes) :
    off < kMcuChainRecOffset := by
  have hSafe := checkPlan_sound spec hOk
  have hNode := hSafe.allNodesSafe n hMem
  have hLe := hNode.kernargDisjointFromChainRec
  omega

/-- 定理 4.4（A-376 の 4 種バグクラスが必ず `checkPlan` で拒否されることの反例証明） -/
theorem checkPlan_rejects_a376_queue_ahead_overflow :
    ∃ e, checkPlan
      { ringCap := 64
        queueAheadDepth := 128
        totalWgps := 32
        mcuWgps := 1
        maxCoopPerWgp := 4
        nodes := [{ kind := .endNode, barrier := true, chainCapable := false,
                    gridBlocks := 0, kernargBytes := 0, coopLaunch := false }] } = .error e :=
  ⟨.invalidQueueAheadDepth 128 64, rfl⟩

theorem checkPlan_rejects_a376_kernarg_392_collision :
    ∃ e, checkPlan
      { ringCap := 64
        queueAheadDepth := 32
        totalWgps := 32
        mcuWgps := 1
        maxCoopPerWgp := 4
        nodes :=
          [ { kind := .dispatch, barrier := false, chainCapable := true,
              gridBlocks := 64, kernargBytes := 392, coopLaunch := false }
          , { kind := .endNode, barrier := true, chainCapable := false,
              gridBlocks := 0, kernargBytes := 0, coopLaunch := false } ] } = .error e :=
  ⟨.nodeKernargExceedsChainOffset 0 392 384, rfl⟩

theorem checkPlan_rejects_a376_r9700_coop_128 :
    ∃ e, checkPlan
      { ringCap := 64
        queueAheadDepth := 32
        totalWgps := 32
        mcuWgps := 1
        maxCoopPerWgp := 4
        nodes :=
          [ { kind := .dispatch, barrier := true, chainCapable := false,
              gridBlocks := 128, kernargBytes := 256, coopLaunch := true }
          , { kind := .endNode, barrier := true, chainCapable := false,
              gridBlocks := 0, kernargBytes := 0, coopLaunch := false } ] } = .error e :=
  ⟨.nodeCoopExceedsWorkerCap 0 128 124, rfl⟩

theorem checkPlan_rejects_a376_barrier0_without_chain :
    ∃ e, checkPlan
      { ringCap := 64
        queueAheadDepth := 32
        totalWgps := 32
        mcuWgps := 1
        maxCoopPerWgp := 4
        nodes :=
          [ { kind := .dispatch, barrier := false, chainCapable := false,
              gridBlocks := 64, kernargBytes := 128, coopLaunch := false }
          , { kind := .endNode, barrier := true, chainCapable := false,
              gridBlocks := 0, kernargBytes := 0, coopLaunch := false } ] } = .error e :=
  ⟨.nodeBarrierZeroWithoutChain 0, rfl⟩

theorem checkPlan_prefix_counter (spec : PlanSpec) (hOk : checkPlan spec = .ok ())
    (before after : List PlanNode) (hSplit : spec.nodes = before ++ after) (base : UInt64) :
    issuedAfter base before = base + UInt64.ofNat (chainExpectedBlocks before) ∧
    chainExpectedBlocks before ≤ chainExpectedBlocks spec.nodes := by
  constructor
  · apply issuedAfter_eq spec
    intro n hn
    apply (checkPlan_sound spec hOk).allNodesSafe
    rw [hSplit]
    exact List.mem_append_left _ hn
  · rw [hSplit]
    clear hSplit
    induction before with
    | nil => exact Nat.zero_le _
    | cons hd tl ih => exact Nat.add_le_add_left ih _

theorem checkPlan_accepts_chain :
    checkPlan {
      ringCap := 64, queueAheadDepth := 64, totalWgps := 32,
      mcuWgps := 1, maxCoopPerWgp := 4, nodes :=
        [⟨.dispatch, true, true, 124, 368, true, ""⟩,
         ⟨.dispatch, false, true, 1, 0, false, ""⟩,
         ⟨.endNode, true, false, 0, 0, false, ""⟩] } = .ok () := by rfl

/-! ## Stage B 統合検証ファサード（P2P / MultiReq / In-WGP Sampling） -/

/-- Stage B 拡張 3 契約の統合入力型。 -/
inductive StageBSpec where
  | p2p (spec : P2pPlanSpec)
  | multireq (spec : MultiReqPlanSpec)
  | sampling (spec : InWgpSamplingSpec)
  deriving DecidableEq, Repr

/-- Stage B 拡張 3 契約の統合エラー型。 -/
inductive StageBError where
  | p2p (err : P2pCheckError)
  | multireq (err : MultiReqCheckError)
  | sampling (err : SamplingCheckError)
  deriving DecidableEq, Repr

def StageBError.toMessage : StageBError → String
  | .p2p e => e.toMessage
  | .multireq e => e.toMessage
  | .sampling e => e.toMessage

/-- Stage B 拡張 3 契約の統合安全性述語。 -/
def StageBSafe : StageBSpec → Prop
  | .p2p spec => P2pPlanSafe spec
  | .multireq spec => MultiReqPlanSafe spec
  | .sampling spec => InWgpSamplingSafe spec

/-- Stage B 拡張 3 契約の統合実行可能チェッカー。 -/
def checkStageB : StageBSpec → Except StageBError Unit
  | .p2p spec => (checkP2pPlan spec).mapError .p2p
  | .multireq spec => (checkMultiReqPlan spec).mapError .multireq
  | .sampling spec => (checkSamplingPlan spec).mapError .sampling

/-- 定理 4.5（Stage B 統合チェッカー健全性定理）:
`checkStageB spec = .ok ()` が成立すれば、対応する Stage B 安全性契約（`P2pPlanSafe` /
`MultiReqPlanSafe` / `InWgpSamplingSafe`）が必ず成り立つ。 -/
theorem checkStageB_sound (spec : StageBSpec) (hOk : checkStageB spec = .ok ()) :
    StageBSafe spec := by
  cases spec with
  | p2p s =>
    unfold checkStageB at hOk
    cases h : checkP2pPlan s with
    | error e => simp [h, Except.mapError] at hOk
    | ok u => exact checkP2pPlan_sound s h
  | multireq s =>
    unfold checkStageB at hOk
    cases h : checkMultiReqPlan s with
    | error e => simp [h, Except.mapError] at hOk
    | ok u => exact checkMultiReqPlan_sound s h
  | sampling s =>
    unfold checkStageB at hOk
    cases h : checkSamplingPlan s with
    | error e => simp [h, Except.mapError] at hOk
    | ok u => exact checkSamplingPlan_sound s h

/-! ## Stage C 統合検証ファサード（永続 FSM ライフサイクル & AQL バリア順序） -/

/-- Stage C 契約の統合入力型。 -/
inductive StageCSpec where
  | fsmLifecycle (spec : FsmLifecycleTraceSpec)
  deriving DecidableEq, Repr

/-- Stage C 契約の統合エラー型。 -/
inductive StageCError where
  | fsmLifecycle (err : FsmLifecycleError)
  deriving DecidableEq, Repr

def StageCError.toMessage : StageCError → String
  | .fsmLifecycle e => e.toMessage

/-- Stage C 契約の統合安全性述語。 -/
def StageCSafe : StageCSpec → FsmRuntimeState → Prop
  | .fsmLifecycle spec, finalState => FsmLifecycleTraceSafe spec finalState

/-- Stage C 契約の統合実行可能チェッカー。 -/
def checkStageC : StageCSpec → Except StageCError FsmRuntimeState
  | .fsmLifecycle spec => (checkFsmLifecycleTrace spec).mapError .fsmLifecycle

/-- 定理 4.6（Stage C 統合チェッカー健全性定理）:
`checkStageC spec = .ok finalState` が成立すれば、永続 FSM ライフサイクル安全性契約
`StageCSafe spec finalState` が必ず成り立つ。 -/
theorem checkStageC_sound (spec : StageCSpec) (finalState : FsmRuntimeState)
    (hOk : checkStageC spec = .ok finalState) :
    StageCSafe spec finalState := by
  cases spec with
  | fsmLifecycle s =>
    unfold checkStageC at hOk
    cases h : checkFsmLifecycleTrace s with
    | error e => simp [h, Except.mapError] at hOk
    | ok st =>
      simp [h, Except.mapError] at hOk
      subst hOk
      exact checkFsmLifecycleTrace_sound s st h

end ShelfMcu.PlanAndAbiChecker
