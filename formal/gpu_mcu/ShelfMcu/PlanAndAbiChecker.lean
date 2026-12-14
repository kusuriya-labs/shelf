import ShelfMcu.Constants
import ShelfMcu.CuPartitionCoop
import ShelfMcu.WraparoundArith

/-!
# ShelfMcu.PlanAndAbiChecker

GPU-MCU プランおよび ABI 契約の実行可能検証器 (`checkPlan : PlanSpec → Except CheckError Unit`) と、
その **健全性定理（Soundness Theorem）** `checkPlan_sound` を機械証明する。

チェッカーが `.ok ()` で受理した任意のプランは、以下 5 つの不変条件を数学的に必ず満たす：
1. キュー先読み深さ安全 (`1 ≤ queue_ahead_depth ≤ ring_cap`)
2. ノード数上限 (`1 ≤ nodes.length ≤ kMcuMaxNodes = 16384`) および終端ノード存在
3. `kernarg [0, kernarg_bytes)` と `McuChainRec [384, 416)` の完全非衝突
   （`chain_capable` ノードは AQL 16B メタデータ込みで `[0, 384)` 収容かつスロット長 `≥ 416`）
4. 協調起動（`coop_launch = true`）の WGP 容量内 (`grid_blocks ≤ (total_wgps - mcu_wgps) * max_coop_per_wgp`)
5. `barrier = 0` 連鎖カウンタ保存（非バリアディスパッチは必ず `chain_capable`・`grid_blocks > 0`、
   かつ総加算ブロック数 `< 2^63` で 64-bit 周回比較安全）
-/

namespace ShelfMcu.PlanAndAbiChecker

open ShelfMcu.Constants
open ShelfMcu.CuPartitionCoop
open ShelfMcu.WraparoundArith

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
  | .missingEndNode =>
      "plan must contain at least one end node"
  | .invalidPartition m t c =>
      s!"invalid WGP partition: require mcu_wgps ({m}) < total_wgps ({t}) and max_coop_per_wgp ({c}) > 0"
  | .slotStrideTooSmallForChainRec s m =>
      s!"kernarg_slot_stride ({s}) is smaller than kMcuChainRecOffset + sizeof(McuChainRec) ({m})"
  | .nodeZeroGridBlocks i =>
      s!"node[{i}]: dispatch/chain/coop node must have grid_blocks > 0"
  | .nodeKernargExceedsChainOffset i b lim =>
      s!"node[{i}]: kernarg_bytes ({b}) exceeds kMcuChainRecOffset ({lim}), colliding with McuChainRec [384, 416)"
  | .nodeKernargMetaOverlapsChainRec i b s lim =>
      s!"node[{i}]: chained node kernarg_bytes ({b}) + AQL metadata stride ({s}) overlaps kMcuChainRecOffset ({lim})"
  | .nodeKernargExceedsSlotStride i s slot =>
      s!"node[{i}]: aql_kernarg_slot_stride ({s}) exceeds kernarg_slot_stride ({slot})"
  | .nodeCoopExceedsWorkerCap i req cap =>
      s!"node[{i}]: coop_launch grid_blocks ({req}) exceeds worker WGP capacity ({cap})"
  | .nodeBarrierZeroWithoutChain i =>
      s!"node[{i}]: barrier=false dispatch requires chain_capable=true for chain counter conservation"
  | .nodeChainOnNonDispatch i =>
      s!"node[{i}]: chain_capable=true is only valid on dispatch nodes"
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

/-- 単一ノードに対する安全性述語。 -/
structure NodeSafe (spec : PlanSpec) (n : PlanNode) : Prop where
  /-- ディスパッチノードは正のグリッドブロック数を持つ。 -/
  dispatchGridPos : n.kind = .dispatch → 0 < n.gridBlocks
  /-- 明示 kernarg 領域 `[0, kernargBytes)` が `McuChainRec [384, 416)` と非衝突。 -/
  kernargDisjointFromChainRec : n.kernargBytes ≤ kMcuChainRecOffset
  /-- `chain_capable` ノードは AQL 16B メタデータ込みで `[0, 384)` に収まり `McuChainRec` と非衝突。 -/
  chainedMetaDisjointFromChainRec :
    n.chainCapable = true → aqlKernargSlotStride n.kernargBytes ≤ kMcuChainRecOffset
  /-- 任意ディスパッチノードの AQL kernarg+メタデータが `kernargSlotStride` に収まる。 -/
  kernargFitsSlot :
    n.kind = .dispatch → aqlKernargSlotStride n.kernargBytes ≤ spec.kernargSlotStride
  /-- 協調起動ノードはワーカー WGP の同時常駐容量内に収まる。 -/
  coopWithinWorkerCap :
    n.coopLaunch = true → CoopLaunchSafe spec.partition n.gridBlocks
  /-- `barrier = 0`（`barrier = false`）のディスパッチは必ず `chain_capable = true` かつ正ブロック数。 -/
  barrierZeroChainConservation :
    n.kind = .dispatch → n.barrier = false → n.chainCapable = true ∧ 0 < n.gridBlocks
  /-- `chain_capable` ノードは必ずディスパッチノードかつ正のブロック数を持つ（カウンタ保存）。 -/
  chainCapableValid :
    n.chainCapable = true → n.kind = .dispatch ∧ 0 < n.gridBlocks

/-- プラン全体の安全性述語（`checkPlan_sound` の結論）。 -/
structure PlanSafe (spec : PlanSpec) : Prop where
  /-- リング容量が正。 -/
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
def checkNode (spec : PlanSpec) (idx : Nat) (n : PlanNode) : Except CheckError Unit :=
  if n.kernargBytes > kMcuChainRecOffset then
    .error (.nodeKernargExceedsChainOffset idx n.kernargBytes kMcuChainRecOffset)
  else if n.chainCapable && n.kind != .dispatch then
    .error (.nodeChainOnNonDispatch idx)
  else if n.chainCapable && n.gridBlocks == 0 then
    .error (.nodeZeroGridBlocks idx)
  else if n.chainCapable && aqlKernargSlotStride n.kernargBytes > kMcuChainRecOffset then
    .error (.nodeKernargMetaOverlapsChainRec idx n.kernargBytes
              (aqlKernargSlotStride n.kernargBytes) kMcuChainRecOffset)
  else if n.kind == .dispatch && n.gridBlocks == 0 then
    .error (.nodeZeroGridBlocks idx)
  else if n.kind == .dispatch && aqlKernargSlotStride n.kernargBytes > spec.kernargSlotStride then
    .error (.nodeKernargExceedsSlotStride idx (aqlKernargSlotStride n.kernargBytes) spec.kernargSlotStride)
  else if n.kind == .dispatch && !n.barrier && !n.chainCapable then
    .error (.nodeBarrierZeroWithoutChain idx)
  else if n.coopLaunch && n.gridBlocks == 0 then
    .error (.nodeZeroGridBlocks idx)
  else if n.coopLaunch && n.gridBlocks > spec.partition.workerCoopCap then
    .error (.nodeCoopExceedsWorkerCap idx n.gridBlocks spec.partition.workerCoopCap)
  else
    .ok ()

/-- ノード列全体を再帰的に検査する。 -/
def checkNodes (spec : PlanSpec) : Nat → List PlanNode → Except CheckError Unit
  | _, [] => .ok ()
  | idx, n :: rest =>
      match checkNode spec idx n with
      | .error e => .error e
      | .ok () => checkNodes spec (idx + 1) rest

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
  else if !(spec.mcuWgps < spec.totalWgps && 0 < spec.maxCoopPerWgp) then
    .error (.invalidPartition spec.mcuWgps spec.totalWgps spec.maxCoopPerWgp)
  else if hasChainNode spec.nodes && spec.kernargSlotStride < kMcuChainSlotMinStride then
    .error (.slotStrideTooSmallForChainRec spec.kernargSlotStride kMcuChainSlotMinStride)
  else if chainExpectedBlocks spec.nodes >= kChainHalfModulus then
    .error (.chainBudgetExceedsHalfModulus (chainExpectedBlocks spec.nodes) kChainHalfModulus)
  else
    checkNodes spec 0 spec.nodes

/-! ## 健全性定理（Soundness Proof） -/

private theorem checkNode_sound (spec : PlanSpec) (idx : Nat) (n : PlanNode)
    (hPart : spec.partition.Valid)
    (hOk : checkNode spec idx n = .ok ()) :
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
  rename_i h1 h2 h3 h4 h5 h6 h7 h8 h9
  refine
    { dispatchGridPos := fun hk => ?_
      kernargDisjointFromChainRec := by omega
      chainedMetaDisjointFromChainRec := fun hc => ?_
      kernargFitsSlot := fun hk => ?_
      coopWithinWorkerCap := fun hcp => ?_
      barrierZeroChainConservation := fun hk hb => ?_
      chainCapableValid := fun hc => ?_ }
  · by_cases hg : n.gridBlocks = 0
    · exfalso; apply h5; simp [hk, hg]
    · omega
  · by_cases hm : aqlKernargSlotStride n.kernargBytes > kMcuChainRecOffset
    · exfalso; apply h4; simp [hc, hm]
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
  · constructor
    · cases hc : n.chainCapable
      · exfalso; apply h7; simp [hk, hb, hc]
      · rfl
    · by_cases hg : n.gridBlocks = 0
      · exfalso; apply h5; simp [hk, hg]
      · omega
  · constructor
    · cases hk : n.kind
      · rfl
      all_goals
        exfalso; apply h2; simp [hc, hk]
    · by_cases hg : n.gridBlocks = 0
      · exfalso; apply h3; simp [hc, hg]
      · omega

private theorem checkNodes_sound (spec : PlanSpec) (idx : Nat) (nodes : List PlanNode)
    (hPart : spec.partition.Valid)
    (hOk : checkNodes spec idx nodes = .ok ()) :
    ∀ n ∈ nodes, NodeSafe spec n := by
  induction nodes generalizing idx with
  | nil =>
    intro n hMem
    cases hMem
  | cons hd tl ih =>
    unfold checkNodes at hOk
    cases hHd : checkNode spec idx hd with
    | error e => rw [hHd] at hOk; contradiction
    | ok u =>
      rw [hHd] at hOk
      intro n hMem
      cases hMem with
      | head => exact checkNode_sound spec idx hd hPart hHd
      | tail _ hIn => exact ih (idx + 1) hOk n hIn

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
  have hAll := checkNodes_sound spec 0 spec.nodes hPart hOk
  exact
    { ringCapPos := hRingPos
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
    exact (chain64_pending_before_target base step (chainExpectedBlocks spec.nodes) hLt hBud).1
  · exact (chain64_reached_at_or_after_target base
      (chainExpectedBlocks spec.nodes) (chainExpectedBlocks spec.nodes)
      (Nat.le_refl _) (by omega) (by omega)).2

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

end ShelfMcu.PlanAndAbiChecker
