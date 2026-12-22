import Lean.Data.Json
import ShelfMcu.VerifiedControlPlane
import ShelfMcu.SyncIr
import ShelfMcu.MemScopeContract
import ShelfMcu.AqlProtocolSafety
import ShelfMcu.SlotReuseSafety
import ShelfMcu.Sha256

namespace ShelfMcu.Codegen

open System
open Lean
open ShelfMcu.VerifiedControlPlane
open ShelfMcu.PersistentFsmLifecycle
open ShelfMcu.P2pBarrierSafety
open ShelfMcu.SyncIr
open ShelfMcu.MemScopeContract
open ShelfMcu.AqlProtocolSafety

structure Options where
  root : Option FilePath := none
  output : Option FilePath := none
  syncOutput : Option FilePath := none
  contractsOutput : Option FilePath := none
  check : Bool := false

def sourceFiles : List String := [
  "formal/gpu_mcu/ShelfMcu/Constants.lean",
  "formal/gpu_mcu/ShelfMcu/AqlRingSafety.lean",
  "formal/gpu_mcu/ShelfMcu/WraparoundArith.lean",
  "formal/gpu_mcu/ShelfMcu/P2pBarrierSafety.lean",
  "formal/gpu_mcu/ShelfMcu/PersistentFsmLifecycle.lean",
  "formal/gpu_mcu/ShelfMcu/VerifiedControlPlane.lean",
  "formal/gpu_mcu/ShelfMcu/CuPartitionCoop.lean",
  "formal/gpu_mcu/ShelfMcu/InWgpSamplingSafety.lean",
  "formal/gpu_mcu/ShelfMcu/MultiReqSlotSafety.lean",
  "formal/gpu_mcu/ShelfMcu/PlanAndAbiChecker.lean",
  "formal/gpu_mcu/ShelfMcu/SyncIr.lean",
  "formal/gpu_mcu/ShelfMcu/MemScopeContract.lean",
  "formal/gpu_mcu/ShelfMcu/AqlProtocolSafety.lean",
  "formal/gpu_mcu/ShelfMcu/SlotReuseSafety.lean",
  "formal/gpu_mcu/ShelfMcu/Sha256.lean",
  "formal/gpu_mcu/ShelfMcu/Codegen.lean",
  "formal/gpu_mcu/ShelfMcu/AxiomAudit.lean",
  "formal/gpu_mcu/ShelfMcu.lean",
  "formal/gpu_mcu/Main.lean"
]

def defaultHeaderRelative : String :=
  "include/shelf/components/gpu_mcu/generated/verified_control_plane.h"

def defaultSyncHeaderRelative : String :=
  "include/shelf/components/gpu_mcu/generated/verified_sync_ops.h"

def defaultIsaContractsRelative : String :=
  "formal/gpu_mcu/generated/verified_isa_contracts.json"

def parseArgs : List String → Options → Except String Options
  | [], options => .ok options
  | "--check" :: rest, options => parseArgs rest { options with check := true }
  | "--repo-root" :: path :: rest, options =>
      parseArgs rest { options with root := some ⟨path⟩ }
  | "--output" :: path :: rest, options =>
      parseArgs rest { options with output := some ⟨path⟩ }
  | "--sync-output" :: path :: rest, options =>
      parseArgs rest { options with syncOutput := some ⟨path⟩ }
  | "--contracts-output" :: path :: rest, options =>
      parseArgs rest { options with contractsOutput := some ⟨path⟩ }
  | _ :: _, _ =>
      .error "usage: shelf-mcu-cert codegen [--repo-root PATH] [--output PATH] [--sync-output PATH] [--contracts-output PATH] [--check]"

def discoverRoot : IO FilePath := do
  let cwd ← IO.currentDir
  if ← System.FilePath.pathExists (cwd / "include/shelf") then return cwd
  if ← System.FilePath.pathExists (cwd / "lakefile.toml") then
    let formal := cwd.parent.getD cwd
    return formal.parent.getD formal
  return cwd

def computeSourceDigests (root : FilePath) : IO (List (String × String)) := do
  let mut out : Array (String × String) := Array.mkEmpty sourceFiles.length
  for rel in sourceFiles do
    let data ← IO.FS.readBinFile (root / rel)
    let digest := ShelfMcu.Sha256.sha256Hex data
    out := out.push (rel, digest)
  return out.toList

def rankPhaseName : RankPhase → String
  | .localCompute => "localCompute"
  | .localDone => "localDone"
  | .signalWritten => "signalWritten"
  | .reduceDone => "reduceDone"
  | .aborted => "aborted"

def cpp : {α : Type} → Expr α → String
  | _, .x => "x"
  | _, .y => "y"
  | _, .a => "a"
  | _, .b => "b"
  | _, .u32 n => toString n ++ "u"
  | _, .u64 n => toString n ++ "ull"
  | _, .widen v => "static_cast<uint64_t>(" ++ cpp v ++ ")"
  | _, .narrow v => "static_cast<uint32_t>(" ++ cpp v ++ ")"
  | _, .sub l r | _, .sub32 l r => "(" ++ cpp l ++ " - " ++ cpp r ++ ")"
  | _, .add l r => "(" ++ cpp l ++ " + " ++ cpp r ++ ")"
  | _, .inc32 v => "(" ++ cpp v ++ " + 1u)"
  | _, .mask l r => "(" ++ cpp l ++ " & " ++ cpp r ++ ")"
  | _, .floor16 v => "(" ++ cpp v ++ " / 16ull * 16ull)"
  | _, .rem l r => "(" ++ cpp r ++ " == 0ull ? 0ull : " ++ cpp l ++ " % " ++ cpp r ++ ")"
  | _, .lt l r => "(" ++ cpp l ++ " < " ++ cpp r ++ ")"
  | _, .eq l r => "(" ++ cpp l ++ " == " ++ cpp r ++ ")"
  | _, .both l r => "(" ++ cpp l ++ " && " ++ cpp r ++ ")"
  | _, .neg v => "(!" ++ cpp v ++ ")"
  | _, .choose c l r => "(" ++ cpp c ++ " ? " ++ cpp l ++ " : " ++ cpp r ++ ")"

def function (signature : String) (body : Expr α) : String :=
  "SHELF_VERIFIED_HD constexpr " ++ signature ++ " noexcept {\n  return " ++ cpp body ++ ";\n}"

def arithmetic : List String := [
  function "uint32_t aqlFlushLimit(uint32_t a, uint32_t b)" aqlFlushLimit,
  function "uint32_t aqlEffectiveLimit(uint32_t a, uint32_t b)" aqlEffectiveLimit,
  function "uint64_t aqlInFlight(uint64_t x, uint64_t y)" aqlInFlight,
  function "bool aqlHasQueueSpace(uint64_t x, uint64_t y, uint32_t a, uint32_t b)" aqlHasQueueSpace,
  function "uint64_t aqlDoorbellIdx(uint64_t x, uint64_t y)" aqlDoorbellIdx,
  function "uint64_t aqlNextWriteIndex(uint64_t x)" aqlNextWriteIndex,
  function "uint32_t aqlRingSlotIndex(uint64_t x, uint32_t a)" aqlRingSlotIndex,
  function "bool aqlHasPacketSpace(uint64_t x, uint64_t y, uint32_t a, uint32_t b)" aqlHasPacketSpace,
  function "bool aqlIndexReached(uint64_t x, uint64_t y)" aqlIndexReached,
  function "bool mcuChainPending(uint64_t x, uint64_t y)" mcuChainPending,
  function "uint64_t aqlLaunchMetadataOffset(uint64_t x)" aqlLaunchMetadataOffset,
  function "uint64_t aqlKernargSlotStride(uint64_t x)" aqlKernargSlotStride,
  function "bool p2pGenReached32(uint32_t a, uint32_t b)" p2pGenReached32,
  function "bool p2pGenReached64(uint64_t x, uint64_t y)" p2pGenReached64,
  function "uint32_t p2pSlotForEpoch(uint64_t x, uint32_t a)" p2pSlotForEpoch,
  function "uint32_t nextNonzeroGeneration(uint32_t a)" nextNonzeroGeneration
]

def renderDigestPreamble (digests : List (String × String)) : Array String :=
  let head : Array String := #[
    "#pragma once",
    "// AUTO-GENERATED by shelf-mcu-cert codegen. DO NOT EDIT.",
    "// Source files and SHA-256:"
  ]
  digests.foldl (fun acc (rel, digest) => acc.push ("//   " ++ rel ++ "  " ++ digest)) head

def renderHeaderWithDigests (digests : List (String × String)) : String := Id.run do
  let mut lines : Array String := renderDigestPreamble digests
  lines := lines.push ""
  lines := lines.push "#include <cstdint>"
  lines := lines.push ""
  lines := lines.push "#if defined(__HIPCC__)"
  lines := lines.push "#define SHELF_VERIFIED_HD __host__ __device__ inline"
  lines := lines.push "#else"
  lines := lines.push "#define SHELF_VERIFIED_HD inline"
  lines := lines.push "#endif"
  lines := lines.push ""
  lines := lines.push "namespace shelf::runtime::gpu_mcu::verified {"
  for (name, value) in verifiedConstants do
    let typ := if name == "kVerifiedChainHalfModulus" then "uint64_t" else "uint32_t"
    let suffix := if typ == "uint64_t" then "ull" else "u"
    lines := lines.push ("inline constexpr " ++ typ ++ " " ++ name ++ " = " ++
      toString value ++ suffix ++ ";")
  lines := lines.push ""
  lines := lines.push "enum class FsmPhase : uint32_t {"
  for phase in allFsmPhases do
    lines := lines.push ("  " ++ phase.toName ++ " = " ++ toString (fsmPhaseCode phase) ++ ",")
  lines := lines.push "};"
  lines := lines.push ""
  lines := lines.push "enum class FsmAction : uint32_t {"
  for action in allFsmActions do
    lines := lines.push ("  " ++ action.toName ++ " = " ++ toString (fsmActionCode action) ++ ",")
  lines := lines.push "};"
  lines := lines.push ""
  lines := lines.push "enum class RankPhase : uint32_t {"
  for phase in allRankPhases do
    lines := lines.push ("  " ++ rankPhaseName phase ++ " = " ++ toString (rankPhaseCode phase) ++ ",")
  lines := lines.push "};"
  lines := lines.push ""
  lines := lines ++ arithmetic.toArray
  lines := lines.push "SHELF_VERIFIED_HD constexpr bool fsmPhaseStep(FsmPhase phase, FsmAction action, FsmPhase& next) noexcept {"
  for (phase, action, nextPhase) in fsmPhaseTransitions do
    lines := lines.push ("  if (phase == FsmPhase::" ++ phase.toName ++ " && action == FsmAction::" ++
      action.toName ++ ") { next = FsmPhase::" ++ nextPhase.toName ++ "; return true; }")
  lines := lines.push "  return false;"
  lines := lines.push "}"
  lines := lines.push ""
  lines := lines.push "}  // namespace shelf::runtime::gpu_mcu::verified"
  lines := lines.push ""
  lines := lines.push "#undef SHELF_VERIFIED_HD"
  return String.intercalate "\n" lines.toList ++ "\n"

def renderHeader (root : FilePath) : IO String := do
  let digests ← computeSourceDigests root
  return renderHeaderWithDigests digests

/-- 検証済みの発行列から呼び出し順を生成する。未対応の命令は生成時に拒否する。 -/
def lowerCommit : Stmt → List String
  | .publishAqlDw0 .mcuCtrl .cp .system .release 32 =>
    ["  aql_publish_dw0_sys(pkt, publish_dw0);"]
  | .storeWriteIdx .mcuCtrl .cp .system .release =>
    ["  if (publish_write_index || signal_doorbell) {",
     "    aql_store_write_index_sys(write_index, new_write_index);", "  }"]
  | .waitStoreCnt => [] -- HW 経路の先頭で発行し、単独の通知でも待機する。
  | .ringDoorbell64 .mcuCtrl .cp .system .relaxed =>
    ["  if (signal_doorbell) {",
     "    if (hw_doorbell_addr != 0ull) {",
     "      aql_ring_hw_doorbell64_sys(hw_doorbell_addr, new_write_index - 1ull);",
     "    } else {",
     "      fallback_ring(new_write_index - 1ull);",
     "    }", "  }"]
  | _ => ["#error unsupported AQL instruction"]

-- 命令の追加、並べ替えや待機の省略にはローワリングの見直しを要求する。
theorem rdna4_lowering_shape :
    rdna4.publish ++ rdna4.notify = [
      .publishAqlDw0 .mcuCtrl .cp .system .release 32,
      .storeWriteIdx .mcuCtrl .cp .system .release,
      .waitStoreCnt, .ringDoorbell64 .mcuCtrl .cp .system .relaxed] := rfl

def doorbellBits : Nat := 64

def renderSyncOpsHeaderWithDigests (digests : List (String × String)) (contracts : String) : String := Id.run do
  let mut lines : Array String := renderDigestPreamble digests
  lines := lines ++ #[
    "",
    "// ISA contracts SHA-256: " ++ ShelfMcu.Sha256.sha256Hex contracts.toUTF8,
    "#include <shelf/components/gpu_mcu/generated/verified_control_plane.h>",
    "#include <cstdint>",
    "",
    "namespace shelf::runtime::gpu_mcu::verified::sync {",
    "",
    "inline constexpr uint32_t kVerifiedAqlInvalidDw0 = 1u;",
    "inline constexpr uint32_t kVerifiedAqlDw0WidthBits = " ++ toString rdna4.dw0Width ++ "u;",
    "inline constexpr uint32_t kVerifiedAqlDoorbellWidthBits = " ++ toString doorbellBits ++ "u;",
    "inline constexpr uint32_t kVerifiedAqlOffCompletionSignal = 56u;",
    "",
    "#if defined(__HIPCC__)",
    "#define SHELF_VERIFIED_DEV_INLINE __device__ __attribute__((always_inline)) inline",
    "",
    "#if defined(__GFX12__)",
    "template <typename T>",
    "SHELF_VERIFIED_DEV_INLINE T __attribute__((address_space(1)))* as_global_ptr(T* p) noexcept {",
    "  return (T __attribute__((address_space(1)))*)(p);",
    "}",
    "#endif",
    "",
    "SHELF_VERIFIED_DEV_INLINE void fence_release_system() noexcept {",
    "  " ++ emitScopedFenceCpp .release .system ++ ";",
    "}",
    "",
    "SHELF_VERIFIED_DEV_INLINE void fence_acquire_system() noexcept {",
    "  " ++ emitScopedFenceCpp .acquire .system ++ ";",
    "}",
    "",
    "SHELF_VERIFIED_DEV_INLINE void fence_release_device() noexcept {",
    "  " ++ emitScopedFenceCpp .release .device ++ ";",
    "}",
    "",
    "SHELF_VERIFIED_DEV_INLINE void fence_acquire_device() noexcept {",
    "  " ++ emitScopedFenceCpp .acquire .device ++ ";",
    "}",
    "",
    "SHELF_VERIFIED_DEV_INLINE void wait_storecnt_zero() noexcept {",
    "#if defined(__GFX12__)",
    "  asm volatile(\"s_wait_storecnt 0\" ::: \"memory\");",
    "#else",
    "  " ++ emitScopedFenceCpp .release .system ++ ";",
    "#endif",
    "}",
    "",
    "SHELF_VERIFIED_DEV_INLINE void inv_scalar_cache_gfx12() noexcept {",
    "#if defined(__GFX12__)",
    "  asm volatile(\"s_dcache_inv\\n\\ts_wait_kmcnt 0x0\" ::: \"memory\");",
    "#endif",
    "}",
    "",
    "SHELF_VERIFIED_DEV_INLINE void aql_set_packet_invalid_sys(unsigned char* pkt) noexcept {",
    "#if defined(__GFX12__)",
    "  " ++ emitScopedAtomicCall "store_n" "as_global_ptr(reinterpret_cast<uint32_t*>(pkt)), kVerifiedAqlInvalidDw0" .relaxed .system ++ ";",
    "#else",
    "  " ++ emitScopedAtomicCall "store_n" "reinterpret_cast<uint32_t*>(pkt), kVerifiedAqlInvalidDw0" .relaxed .system ++ ";",
    "#endif",
    "}",
    "",
    "SHELF_VERIFIED_DEV_INLINE void aql_publish_dw0_sys(unsigned char* pkt, uint32_t dw0) noexcept {",
    "#if defined(__GFX12__)",
    "  " ++ emitScopedAtomicCall "store_n" "as_global_ptr(reinterpret_cast<uint32_t*>(pkt)), dw0" rdna4.dw0Order rdna4.scope ++ ";",
    "#else",
    "  " ++ emitScopedAtomicCall "store_n" "reinterpret_cast<uint32_t*>(pkt), dw0" rdna4.dw0Order rdna4.scope ++ ";",
    "#endif",
    "}",
    "",
    "SHELF_VERIFIED_DEV_INLINE void aql_store_write_index_sys(volatile uint64_t* write_index, uint64_t new_write_index) noexcept {",
    "#if defined(__GFX12__)",
    "  " ++ emitScopedAtomicCall "store_n" "as_global_ptr(const_cast<uint64_t*>(write_index)), new_write_index" rdna4.indexOrder rdna4.scope ++ ";",
    "#else",
    "  " ++ emitScopedAtomicCall "store_n" "write_index, new_write_index" rdna4.indexOrder rdna4.scope ++ ";",
    "#endif",
    "}",
    "",
    "SHELF_VERIFIED_DEV_INLINE uint64_t aql_load_read_index_sys(const volatile uint64_t* read_index) noexcept {",
    "  return " ++ emitScopedAtomicCall "load_n" "read_index" .acquire .system ++ ";",
    "}",
    "",
    "SHELF_VERIFIED_DEV_INLINE uint64_t aql_load_write_index_sys(const volatile uint64_t* write_index) noexcept {",
    "  return " ++ emitScopedAtomicCall "load_n" "write_index" .acquire .system ++ ";",
    "}",
    "",
    "SHELF_VERIFIED_DEV_INLINE void aql_ring_hw_doorbell64_sys(uint64_t hw_doorbell_addr, uint64_t last_valid_packet) noexcept {",
    "#if defined(__GFX12__)",
    (if rdna4.waitBeforeBell then "  wait_storecnt_zero();" else "#error missing HW Doorbell wait"),
    "  " ++ emitScopedAtomicCall "store_n" "as_global_ptr(reinterpret_cast<unsigned long long*>(static_cast<uintptr_t>(hw_doorbell_addr))), static_cast<unsigned long long>(last_valid_packet)" rdna4.bellOrder rdna4.scope ++ ";",
    "#else",
    "  " ++ emitScopedAtomicCall "store_n" "reinterpret_cast<volatile unsigned long long*>(hw_doorbell_addr), static_cast<unsigned long long>(last_valid_packet)" .release .system ++ ";",
    "#endif",
    "}",
    "",
    "SHELF_VERIFIED_DEV_INLINE void aql_ring_hw_doorbell64_ptr_sys(volatile unsigned long long* hw_doorbell_ptr, uint64_t last_valid_packet) noexcept {",
    "#if defined(__GFX12__)",
    (if rdna4.waitBeforeBell then "  wait_storecnt_zero();" else "#error missing HW Doorbell wait"),
    "  " ++ emitScopedAtomicCall "store_n" "as_global_ptr(const_cast<unsigned long long*>(hw_doorbell_ptr)), static_cast<unsigned long long>(last_valid_packet)" rdna4.bellOrder rdna4.scope ++ ";",
    "#else",
    "  " ++ emitScopedAtomicCall "store_n" "hw_doorbell_ptr, static_cast<unsigned long long>(last_valid_packet)" .release .system ++ ";",
    "#endif",
    "}",
    "",
    "SHELF_VERIFIED_DEV_INLINE void aql_ring_sw_doorbell64_sys(volatile long long* sw_doorbell_ptr, uint64_t last_valid_packet) noexcept {",
    "  " ++ emitScopedAtomicCall "store_n" "sw_doorbell_ptr, static_cast<long long>(last_valid_packet)" .release .system ++ ";",
    "}",
    "",
    "template <typename FallbackRingFn>",
    "SHELF_VERIFIED_DEV_INLINE void aql_commit_dw0_widx_doorbell_ex(",
    "    unsigned char* pkt,",
    "    uint32_t publish_dw0,",
    "    volatile uint64_t* write_index,",
    "    uint64_t new_write_index,",
    "    uint64_t hw_doorbell_addr,",
    "    bool publish_write_index,",
    "    bool signal_doorbell,",
    "    FallbackRingFn&& fallback_ring) noexcept {",
  ] ++ ((rdna4.publish ++ rdna4.notify).flatMap lowerCommit).toArray ++ #[
    "}",
    "",
    "SHELF_VERIFIED_DEV_INLINE void aql_stage_stop_barrier_body(",
    "    unsigned char* pkt,",
    "    uint64_t stop_signal_handle) noexcept {",
    "  aql_set_packet_invalid_sys(pkt);",
    "  auto* w32 = reinterpret_cast<uint32_t*>(pkt);",
    "  for (uint32_t i = 1u; i < 14u; ++i) {",
    "    w32[i] = 0u;",
    "  }",
    "  *reinterpret_cast<uint64_t*>(pkt + kVerifiedAqlOffCompletionSignal) = stop_signal_handle;",
    "}",
    "",
    "SHELF_VERIFIED_DEV_INLINE void publish_u32_release_system(uint32_t* ptr, uint32_t value) noexcept {",
    "  " ++ emitScopedAtomicCall "store_n" "ptr, value" .release .system ++ ";",
    "}",
    "",
    "SHELF_VERIFIED_DEV_INLINE void publish_u64_release_system(uint64_t* ptr, uint64_t value) noexcept {",
    "  " ++ emitScopedAtomicCall "store_n" "ptr, value" .release .system ++ ";",
    "}",
    "",
    "SHELF_VERIFIED_DEV_INLINE void publish_u32_release_device(uint32_t* ptr, uint32_t value) noexcept {",
    "  " ++ emitScopedAtomicCall "store_n" "ptr, value" .release .device ++ ";",
    "}",
    "",
    "SHELF_VERIFIED_DEV_INLINE uint32_t load_u32_acquire_system(const uint32_t* ptr) noexcept {",
    "  return " ++ emitScopedAtomicCall "load_n" "ptr" .acquire .system ++ ";",
    "}",
    "",
    "SHELF_VERIFIED_DEV_INLINE uint64_t load_u64_acquire_system(const uint64_t* ptr) noexcept {",
    "  return " ++ emitScopedAtomicCall "load_n" "ptr" .acquire .system ++ ";",
    "}",
    "",
    "SHELF_VERIFIED_DEV_INLINE void p2p_publish_epoch32_sys(uint32_t* peer_flag, uint32_t epoch) noexcept {",
    "#if defined(__GFX12__)",
    "  " ++ emitScopedAtomicCall "store_n" "as_global_ptr(peer_flag), epoch" .release .system ++ ";",
    "#else",
    "  " ++ emitScopedAtomicCall "store_n" "peer_flag, epoch" .release .system ++ ";",
    "#endif",
    "}",
    "",
    "SHELF_VERIFIED_DEV_INLINE uint32_t p2p_observe_epoch32_sys(const uint32_t* my_flag) noexcept {",
    "#if defined(__GFX12__)",
    "  return " ++ emitScopedAtomicCall "load_n" "as_global_ptr(const_cast<uint32_t*>(my_flag))" .acquire .system ++ ";",
    "#else",
    "  return " ++ emitScopedAtomicCall "load_n" "my_flag" .acquire .system ++ ";",
    "#endif",
    "}",
    "",
    "SHELF_VERIFIED_DEV_INLINE void p2p_publish_epoch64_sys(uint64_t* peer_flag, uint64_t epoch) noexcept {",
    "#if defined(__GFX12__)",
    "  " ++ emitScopedAtomicCall "store_n" "as_global_ptr(peer_flag), epoch" .release .system ++ ";",
    "#else",
    "  " ++ emitScopedAtomicCall "store_n" "peer_flag, epoch" .release .system ++ ";",
    "#endif",
    "}",
    "",
    "SHELF_VERIFIED_DEV_INLINE uint64_t p2p_observe_epoch64_sys(const uint64_t* my_flag) noexcept {",
    "#if defined(__GFX12__)",
    "  return " ++ emitScopedAtomicCall "load_n" "as_global_ptr(const_cast<uint64_t*>(my_flag))" .acquire .system ++ ";",
    "#else",
    "  return " ++ emitScopedAtomicCall "load_n" "my_flag" .acquire .system ++ ";",
    "#endif",
    "}",
    "",
    "#undef SHELF_VERIFIED_DEV_INLINE",
    "#endif",
    "",
    "}  // namespace shelf::runtime::gpu_mcu::verified::sync"
  ]
  return String.intercalate "\n" lines.toList ++ "\n"

def renderIsaContractsJsonWithDigests (digests : List (String × String)) : String :=
  let sourceObj := Json.mkObj (digests.map fun (rel, d) => (rel, Json.str d))
  let s1Rule := Json.mkObj [
    ("id", Json.str "S1"),
    ("role", Json.str "p2p_barrier_sys"),
    ("min_scope", Json.str MemScope.system.toIsaScope),
    ("symbol_patterns", toJson [
      "shelf_gpu_mcu_p2p_allreduce_burst",
      "shelf_gpu_mcu_p2p_persistent_daemon",
      "shelf_gpu_mcu_p2p_tp2_fused_*",
      "*mistral5_p2p_*",
      "*tp_graph_barrier_kernel*",
      "*tp_hier_wait_done_kernel*",
      "*tp2_intra_rs_bf16_kernel*",
      "*tp2_sp_allgather_bf16_kernel*",
      "*qwen4_flashnext*megakernel*"
    ]),
    ("forbid_scope_dev_inv_after_sys_poll", Json.bool true),
    ("require_sys_wb_or_sys_store_before_flag", Json.bool true),
    ("require_sys_inv_or_sys_load_after_barrier", Json.bool true),
    ("forbid_unbounded_sys_poll_scc", Json.bool true)
  ]
  let s2Rule := Json.mkObj [
    ("id", Json.str "S2"),
    ("role", Json.str "aql_producer"),
    ("min_scope", Json.str rdna4.scope.toIsaScope),
    ("dw0_width_bits", toJson rdna4.dw0Width),
    ("doorbell_width_bits", toJson doorbellBits),
    ("symbol_patterns", toJson ["shelf_gpu_mcu_fsm_kernel"]),
    ("require_sys_wb_before_dw0_store", Json.bool rdna4.dw0Order.isReleaseLike),
    ("require_wait_storecnt_before_64b_sys_store", Json.bool rdna4.waitBeforeBell),
    ("min_global_wb_sys", toJson (1 : Nat)),
    ("min_global_inv_sys", toJson (1 : Nat)),
    ("require_s_dcache_inv_with_kmcnt", Json.bool true)
  ]
  let s3Rule := Json.mkObj [
    ("id", Json.str "S3"),
    ("role", Json.str "scalar_cache_inv"),
    ("min_scope", Json.str MemScope.device.toIsaScope),
    ("symbol_patterns", toJson ["*"]),
    ("require_kmcnt_zero_after_s_dcache_inv_before_s_load", Json.bool true)
  ]
  let s4Rule := Json.mkObj [
    ("id", Json.str "S4"),
    ("role", Json.str "source_scope_hygiene"),
    ("forbid_scoped_hip_scope_mixup", Json.bool true),
    ("require_direct_scope_constant", Json.bool true),
    ("require_contracts_freshness", Json.bool true)
  ]
  let rootObj := Json.mkObj [
    ("schema_version", toJson (1 : Nat)),
    ("generated_by", Json.str "shelf-mcu-cert codegen"),
    ("source_sha256", sourceObj),
    ("rules", Json.arr #[s1Rule, s2Rule, s3Rule, s4Rule])
  ]
  rootObj.pretty ++ "\n"

private def checkOrWriteOne (path : FilePath) (generated : String) (checkMode : Bool) (root : FilePath) : IO UInt32 := do
  if checkMode then
    if ← System.FilePath.pathExists path then
      let current ← IO.FS.readBinFile path
      if current == generated.toUTF8 then
        IO.println s!"VERIFIED {path}"
        return 0
      IO.eprintln s!"DRIFT {path}: generated artifact differs"
      return 1
    IO.eprintln s!"DRIFT {path}: artifact is missing"
    return 1
  IO.FS.createDirAll (path.parent.getD root)
  IO.FS.writeFile path generated
  IO.println s!"GENERATED {path}"
  return 0

def mainImpl (args : List String) : IO UInt32 := do
  let options ← match parseArgs args {} with
    | .ok options => pure options
    | .error message =>
      IO.eprintln message
      return 2
  let root ← match options.root with
    | some path => pure path
    | none => discoverRoot
  let digests ← computeSourceDigests root
  let contracts := renderIsaContractsJsonWithDigests digests
  let anyExplicit := options.output.isSome || options.syncOutput.isSome || options.contractsOutput.isSome
  let mut rc : UInt32 := 0
  if !anyExplicit || options.output.isSome then
    let out := match options.output with
      | some p => root / p
      | none => root / defaultHeaderRelative
    rc := max rc (← checkOrWriteOne out (renderHeaderWithDigests digests) options.check root)
  if !anyExplicit || options.syncOutput.isSome then
    let out := match options.syncOutput with
      | some p => root / p
      | none => root / defaultSyncHeaderRelative
    rc := max rc (← checkOrWriteOne out (renderSyncOpsHeaderWithDigests digests contracts) options.check root)
  if !anyExplicit || options.contractsOutput.isSome then
    let out := match options.contractsOutput with
      | some p => root / p
      | none => root / defaultIsaContractsRelative
    rc := max rc (← checkOrWriteOne out contracts options.check root)
  return rc

end ShelfMcu.Codegen
