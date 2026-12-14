/-!
# ShelfMcu.Constants

ABI・ランタイム定数の Lean 4 正本定義。
`include/shelf/runtime/gpu_mcu/` 配下の C++ ヘッダ定数と 1 対 1 で一致させ、
`tests/unit/test_gpu_mcu_lean_verify.py` の自動照合テストで定数ドリフトを防止する。
-/

namespace ShelfMcu.Constants

/-- `include/shelf/runtime/gpu_mcu/infrastructure/mcu_chain.h`: `kMcuChainRecOffset` -/
def kMcuChainRecOffset : Nat := 384

/-- `include/shelf/runtime/gpu_mcu/infrastructure/mcu_chain.h`: `sizeof(McuChainRec)` -/
def kMcuChainRecBytes : Nat := 32

/-- `include/shelf/runtime/gpu_mcu/infrastructure/mcu_chain.h`: `alignof(McuChainRec)` -/
def kMcuChainRecAlign : Nat := 16

/-- `McuChainRec` 末尾（`[384, 416)`）を包含するための最小 kernarg スロットストライド。 -/
def kMcuChainSlotMinStride : Nat := kMcuChainRecOffset + kMcuChainRecBytes

/-- `include/shelf/runtime/gpu_mcu/execution/micro_fsm.h`: `kMcuMaxNodes` -/
def kMcuMaxNodes : Nat := 16384

/-- `include/shelf/runtime/gpu_mcu/execution/micro_fsm.h`: `kMcuMaxVariants` -/
def kMcuMaxVariants : Nat := 64

/-- `include/shelf/runtime/gpu_mcu/execution/micro_fsm.h`: `kMcuMaxCompletionSlots` -/
def kMcuMaxCompletionSlots : Nat := 32

/-- `include/shelf/runtime/gpu_mcu/execution/fsm_contract.h`: `kMcuNoNext` -/
def kMcuNoNext : Nat := 65535

/-- `include/shelf/runtime/gpu_mcu/infrastructure/cu_partition.h`: `kGpuMcuCusPerWgp` -/
def kGpuMcuCusPerWgp : Nat := 2

/-- R9700 (`gfx1201`) の物理 WGP 数（64 CU = 32 WGP）。 -/
def kR9700TotalWgps : Nat := 32

/-- R9700 における MCU 常駐制御用の既定隔離 WGP 数。 -/
def kR9700DefaultMcuWgps : Nat := 1

/-- R9700 の Verify メガカーネル（256 threads, waves_per_eu=12）での WGP あたり最大同時常駐協調ブロック数。 -/
def kR9700DefaultMaxCoopPerWgp : Nat := 4

/-- 64-bit 連鎖カウンタの半周境界 (`2^63`)。 -/
def kChainHalfModulus : Nat := 2 ^ 63

/-- `include/shelf/runtime/gpu_mcu/infrastructure/aql.h`: `aql_launch_metadata_offset` -/
def aqlLaunchMetadataOffset (kernargSegmentSize : Nat) : Nat :=
  ((kernargSegmentSize + 15) / 16) * 16

/-- `include/shelf/runtime/gpu_mcu/infrastructure/aql.h`: `aql_kernarg_slot_stride` -/
def aqlKernargSlotStride (kernargSegmentSize : Nat) : Nat :=
  aqlLaunchMetadataOffset kernargSegmentSize + 16

theorem mcuChainRecOffset_aligned : kMcuChainRecOffset % kMcuChainRecAlign = 0 := by
  decide

theorem mcuChainSlotMinStride_eq : kMcuChainSlotMinStride = 416 := by
  decide

theorem aqlKernargSlotStride_ge_input (n : Nat) : n ≤ aqlKernargSlotStride n := by
  unfold aqlKernargSlotStride aqlLaunchMetadataOffset
  omega

theorem aqlKernargSlotStride_strictly_gt_input (n : Nat) : n < aqlKernargSlotStride n := by
  unfold aqlKernargSlotStride aqlLaunchMetadataOffset
  omega

theorem aqlKernargSlotStride_le_chainRecOffset_implies_input_lt (n : Nat)
    (h : aqlKernargSlotStride n ≤ kMcuChainRecOffset) : n < kMcuChainRecOffset := by
  have hlt := aqlKernargSlotStride_strictly_gt_input n
  omega

end ShelfMcu.Constants
