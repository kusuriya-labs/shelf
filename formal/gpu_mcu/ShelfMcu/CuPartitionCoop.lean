import ShelfMcu.Constants

/-!
# ShelfMcu.CuPartitionCoop

RDNA4 (`gfx1201`) の CU/WGP パーティショニングと協調起動（cooperative launch）の
同時常駐に必要な容量条件を形式化し、A-376 High #1（R9700 の 1 WGP 隔離時に
128 ブロック協調起動 Verify メガカーネルが 124 ブロック上限を超過してハングする問題）
を CPU-only CI 時点で機械検出可能にする。

対応する実コード:
- `include/shelf/runtime/gpu_mcu/infrastructure/cu_partition.h` (`kGpuMcuCusPerWgp = 2`)
- `src/shelf/runtime/gpu_mcu/infrastructure/cu_partition.hip`
-/

namespace ShelfMcu.CuPartitionCoop

open ShelfMcu.Constants

/-- RDNA4 WGP パーティショニング構成。 -/
structure PartitionConfig where
  totalWgps : Nat
  mcuWgps : Nat
  maxCoopBlocksPerWgp : Nat
  deriving DecidableEq, Repr

/-- ワーカーキューへ割り当てられる残余 WGP 数 (`total_wgps - mcu_wgps`)。 -/
def PartitionConfig.workerWgps (cfg : PartitionConfig) : Nat :=
  cfg.totalWgps - cfg.mcuWgps

/-- ワーカーキューの CU 数（RDNA4 は 1 WGP = 2 CU）。 -/
def PartitionConfig.workerCus (cfg : PartitionConfig) : Nat :=
  cfg.workerWgps * kGpuMcuCusPerWgp

/-- MCU 制御キューの CU 数。 -/
def PartitionConfig.mcuCus (cfg : PartitionConfig) : Nat :=
  cfg.mcuWgps * kGpuMcuCusPerWgp

/-- ワーカーキュー上で同時常駐可能な協調起動ブロックの理論上限。 -/
def PartitionConfig.workerCoopCap (cfg : PartitionConfig) : Nat :=
  cfg.workerWgps * cfg.maxCoopBlocksPerWgp

/-- パーティション構成自体の妥当性（ワーカー側にも最低 1 WGP 残り、協調常駐数も正）。 -/
def PartitionConfig.Valid (cfg : PartitionConfig) : Prop :=
  0 < cfg.mcuWgps ∧ cfg.mcuWgps < cfg.totalWgps ∧ 0 < cfg.maxCoopBlocksPerWgp

/-- 協調起動（全 `reqBlocks` ブロックの同時常駐とグローバルバリア同期を要求）の同時常駐に必要な容量条件。 -/
def CoopLaunchSafe (cfg : PartitionConfig) (reqBlocks : Nat) : Prop :=
  cfg.Valid ∧ 0 < reqBlocks ∧ reqBlocks ≤ cfg.workerCoopCap

/-- 決定可能な協調起動安全判定。 -/
def checkCoopLaunch (cfg : PartitionConfig) (reqBlocks : Nat) : Bool :=
  decide (0 < cfg.mcuWgps) && decide (cfg.mcuWgps < cfg.totalWgps) &&
  decide (0 < cfg.maxCoopBlocksPerWgp) &&
  decide (0 < reqBlocks) &&
  decide (reqBlocks ≤ cfg.workerCoopCap)

/-- 定理 3.1（協調起動の容量条件と判定の同値性）:
`checkCoopLaunch` の受理と `CoopLaunchSafe`（すなわち `reqBlocks ≤ (totalWgps - mcuWgps) * maxCoopBlocksPerWgp`）は完全に同値。 -/
theorem checkCoopLaunch_iff_safe (cfg : PartitionConfig) (reqBlocks : Nat) :
    checkCoopLaunch cfg reqBlocks = true ↔ CoopLaunchSafe cfg reqBlocks := by
  unfold checkCoopLaunch CoopLaunchSafe PartitionConfig.Valid
  simp [Bool.and_eq_true, and_assoc]

/-- 定理 3.2（同時常駐容量超過による協調起動デッドロック条件）:
`reqBlocks > workerWgps * maxCoopBlocksPerWgp` ならば必ず協調起動の安全条件に違反する。 -/
theorem coop_launch_unsafe_of_gt_cap (cfg : PartitionConfig) (reqBlocks : Nat)
    (hGt : cfg.workerCoopCap < reqBlocks) :
    ¬ CoopLaunchSafe cfg reqBlocks := by
  intro hSafe
  have hLe := hSafe.2.2
  omega

/-- 定理 3.3（CU 総数保存）:
`mcuWgps ≤ totalWgps` のとき、MCU 制御側 CU 数とワーカー側 CU 数の和は全物理 CU 数に一致する。 -/
theorem partition_cu_conservation (cfg : PartitionConfig) (hLe : cfg.mcuWgps ≤ cfg.totalWgps) :
    cfg.mcuCus + cfg.workerCus = cfg.totalWgps * kGpuMcuCusPerWgp := by
  unfold PartitionConfig.mcuCus PartitionConfig.workerCus PartitionConfig.workerWgps kGpuMcuCusPerWgp
  omega

/-! ## R9700 (`gfx1201`) 具体インスタンス（A-376 High #1 の機械証明） -/

/-- AMD Radeon AI PRO R9700 (`gfx1201`): 32 WGP (64 CU), MCU 1 WGP 隔離, 協調起動 4 blocks/WGP。 -/
def r9700Partition : PartitionConfig where
  totalWgps := kR9700TotalWgps
  mcuWgps := kR9700DefaultMcuWgps
  maxCoopBlocksPerWgp := kR9700DefaultMaxCoopPerWgp

/-- 定理 3.4（R9700 ワーカー側協調起動上限 = 124 ブロック） -/
theorem r9700_worker_cap_eq_124 :
    r9700Partition.workerWgps = 31 ∧
    r9700Partition.workerCus = 62 ∧
    r9700Partition.workerCoopCap = 124 := by
  decide

/-- 定理 3.5（A-376 High #1 の CPU CI 時点での機械証明）:
R9700 で 1 WGP を MCU 制御に隔離するとワーカー上限は `31 × 4 = 124 < 128` となり、
128 ブロック協調起動 Verify メガカーネルは必ず安全条件に違反する。 -/
theorem r9700_coop_128_violates_safety :
    r9700Partition.workerCoopCap < 128 ∧
    ¬ CoopLaunchSafe r9700Partition 128 ∧
    checkCoopLaunch r9700Partition 128 = false := by
  refine ⟨by decide, ?_, by decide⟩
  exact coop_launch_unsafe_of_gt_cap r9700Partition 128 (by decide)

/-- 定理 3.6（R9700 の 124 ブロック協調起動は安全）:
`verify_g124`（124 ブロック）は 31 WGP × 4 blocks/WGP = 124 にちょうど収まり安全条件を満たす。 -/
theorem r9700_coop_124_is_safe :
    CoopLaunchSafe r9700Partition 124 ∧
    checkCoopLaunch r9700Partition 124 = true := by
  constructor
  · exact (checkCoopLaunch_iff_safe r9700Partition 124).mp (by decide)
  · decide

/-! ## 64-CU WGP ペア CU マスク排他性（`cu_partition.hip` 対応） -/

/-- 64-bit CU マスクが RDNA4 の WGP ペア規則（偶数 CU と直後の奇数 CU が常に組で有効/無効）を満たすか。 -/
def isWgpPairedMask64 (mask : BitVec 64) : Bool :=
  let evenBits := mask &&& 0x5555555555555555#64
  let oddBits  := (mask &&& 0xAAAAAAAAAAAAAAAA#64) >>> 1
  evenBits == oddBits

/-- 制御マスクとワーカーマスクが互いに素であり、全 64 CU を過不足なく分割する。 -/
def masksPartitionAll64 (ctrl worker : BitVec 64) : Bool :=
  ((ctrl &&& worker) == 0#64) && ((ctrl ||| worker) == 0xFFFFFFFFFFFFFFFF#64)

/-- R9700 の既定 1-WGP 制御マスク（CU 0, 1）と 31-WGP ワーカーマスク（CU 2..63）。 -/
def r9700ControlMask : BitVec 64 := 0x0000000000000003#64
def r9700WorkerMask  : BitVec 64 := 0xFFFFFFFFFFFFFFFC#64

/-- 定理 3.7（R9700 既定 CU マスクの排他性・完全分割・WGP ペア整合性） -/
theorem r9700_masks_valid :
    masksPartitionAll64 r9700ControlMask r9700WorkerMask = true ∧
    isWgpPairedMask64 r9700ControlMask = true ∧
    isWgpPairedMask64 r9700WorkerMask = true := by
  decide

end ShelfMcu.CuPartitionCoop
