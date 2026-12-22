import Lean.Data.Json
import ShelfMcu.Constants
import ShelfMcu.P2pBarrierSafety
import ShelfMcu.MultiReqSlotSafety
import ShelfMcu.InWgpSamplingSafety
import ShelfMcu.PersistentFsmLifecycle
import ShelfMcu.PlanAndAbiChecker
import ShelfMcu.Codegen

/-!
# Main (`shelf-mcu-cert`)

Lean 4 で健全性が機械証明された Stage A (`checkPlan`)、Stage B
(`checkP2pPlan` / `checkMultiReqPlan` / `checkSamplingPlan`)、および Stage C
(`checkFsmLifecycleTrace`) をネイティブ CPU 実行ファイルとして公開する CLI。

使い方:
- `shelf-mcu-cert verify <plan.json | ->`
- `shelf-mcu-cert verify-batch <plan1.json> <plan2.json> ...`
- `shelf-mcu-cert check-p2p <p2p.json | ->`
- `shelf-mcu-cert check-multireq <multireq.json | ->`
- `shelf-mcu-cert check-sampling <sampling.json | ->`
- `shelf-mcu-cert check-fsm-lifecycle <trace.json | ->`
- `shelf-mcu-cert constants` (Lean 側 ABI / Stage B 定数を JSON 出力)
- `shelf-mcu-cert codegen [--repo-root PATH] [--output PATH] [--check]` (証明済み制御プレーンの生成・ drift 検査)
-/

open Lean
open ShelfMcu.Constants
open ShelfMcu.P2pBarrierSafety
open ShelfMcu.MultiReqSlotSafety
open ShelfMcu.InWgpSamplingSafety
open ShelfMcu.PersistentFsmLifecycle
open ShelfMcu.PlanAndAbiChecker

private def parseNodeKind (s : String) : Except String NodeKind :=
  match s with
  | "dispatch"   => .ok .dispatch
  | "wait"       => .ok .wait
  | "end"        => .ok .endNode
  | "sync_chain" => .ok .syncChain
  | "wait_chain" => .ok .waitChain
  | "in_wgp"     => .ok .inWgp
  | other        => .error s!"unknown node kind: '{other}'"

private def getNatField (j : Json) (key : String) : Except String Nat := do
  let v ← j.getObjVal? key
  v.getNat?

private def checkKeys (j : Json) (allowed : List String) : Except String Unit := do
  for (key, _) in ← j.getObj? do
    unless allowed.contains key do throw s!"unknown field: {key.quote}"

private def checkTokens (raw : String) (maxDepth : Nat := 3) : Except String Unit := do
  let mut quoted := false
  let mut escaped := false
  let mut digits : Nat := 0
  let mut depth : Nat := 0
  for c in raw do
    if quoted then
      if escaped then escaped := false
      else if c == '\\' then escaped := true
      else if c == '"' then quoted := false
    else if c.isDigit then
      digits := digits + 1
      if digits > 20 then throw "integer exceeds 20 digits"
    else
      if c == '-' || c == '.' || (digits > 0 && (c == 'e' || c == 'E')) then
        throw "expected unsigned decimal integer"
      digits := 0
      if c == '"' then quoted := true
      else if c == '{' || c == '[' then
        depth := depth + 1
        if depth > maxDepth then throw "unexpected nested value"
      else if c == '}' || c == ']' then depth := depth - 1

private def getBoolField (j : Json) (key : String) : Except String Bool := do
  let v ← j.getObjVal? key
  v.getBool?

private def getStrField (j : Json) (key : String) : Except String String := do
  let v ← j.getObjVal? key
  v.getStr?

private def getStrFieldOpt (j : Json) (key : String) (default : String) : Except String String :=
  match j.getObjVal? key with
  | .error _ => .ok default
  | .ok v    => v.getStr?

private def getNatArrayField (j : Json) (key : String) : Except String (List Nat) := do
  let v ← j.getObjVal? key
  let arr ← v.getArr?
  let mut out : Array Nat := Array.mkEmpty arr.size
  for i in [:arr.size] do
    let n ← arr[i]!.getNat?
      |>.mapError (fun e => s!"{key}[{i}]: {e}")
    if n ≥ 2 ^ 32 then throw s!"{key}[{i}]: expected uint32"
    out := out.push n
  pure out.toList

private def getOptNatArrayField (j : Json) (key : String) : Except String (List (Option Nat)) := do
  let v ← j.getObjVal? key
  let arr ← v.getArr?
  let mut out : Array (Option Nat) := Array.mkEmpty arr.size
  for i in [:arr.size] do
    let item := arr[i]!
    if item.isNull then
      out := out.push none
    else
      let n ← item.getNat?
        |>.mapError (fun e => s!"{key}[{i}]: {e}")
      if n ≥ 2 ^ 32 then throw s!"{key}[{i}]: expected uint32"
      out := out.push (some n)
  pure out.toList

/-! ## Stage A パーサ (`verify` / `verify-batch`) -/

private def parseNode (idx : Nat) (j : Json) : Except String PlanNode := do
  checkKeys j ["kind", "barrier", "chain_capable", "grid_blocks", "kernarg_bytes", "coop_launch", "name"]
    |>.mapError (fun e => s!"nodes[{idx}]: {e}")
  let kindStr ← getStrField j "kind"
    |>.mapError (fun e => s!"nodes[{idx}].kind: {e}")
  let kind ← parseNodeKind kindStr
    |>.mapError (fun e => s!"nodes[{idx}].kind: {e}")
  let barrier ← getBoolField j "barrier"
    |>.mapError (fun e => s!"nodes[{idx}].barrier: {e}")
  let chainCapable ← getBoolField j "chain_capable"
    |>.mapError (fun e => s!"nodes[{idx}].chain_capable: {e}")
  let gridBlocks ← getNatField j "grid_blocks"
    |>.mapError (fun e => s!"nodes[{idx}].grid_blocks: {e}")
  let kernargBytes ← getNatField j "kernarg_bytes"
    |>.mapError (fun e => s!"nodes[{idx}].kernarg_bytes: {e}")
  let coopLaunch ← getBoolField j "coop_launch"
    |>.mapError (fun e => s!"nodes[{idx}].coop_launch: {e}")
  let name ← getStrFieldOpt j "name" ""
    |>.mapError (fun e => s!"nodes[{idx}].name: {e}")
  pure {
    kind := kind
    barrier := barrier
    chainCapable := chainCapable
    gridBlocks := gridBlocks
    kernargBytes := kernargBytes
    coopLaunch := coopLaunch
    name := name
  }

private def parsePlanJson (raw : String) : Except String PlanSpec := do
  checkTokens raw 3
  let j ← Json.parse raw
  checkKeys j ["ring_cap", "queue_ahead_depth", "total_wgps", "mcu_wgps", "max_coop_per_wgp",
    "kernarg_slot_stride", "nodes"]
  let ringCap ← getNatField j "ring_cap"
  let queueAheadDepth ← getNatField j "queue_ahead_depth"
  let totalWgps ← getNatField j "total_wgps"
  let mcuWgps ← getNatField j "mcu_wgps"
  let maxCoopPerWgp ← getNatField j "max_coop_per_wgp"
  let kernargSlotStride ← getNatField j "kernarg_slot_stride"
  let nodesVal ← j.getObjVal? "nodes"
  let nodesArr ← nodesVal.getArr?
  let mut parsed : Array PlanNode := Array.mkEmpty nodesArr.size
  for i in [:nodesArr.size] do
    let node ← parseNode i nodesArr[i]!
    parsed := parsed.push node
  pure {
    ringCap := ringCap
    queueAheadDepth := queueAheadDepth
    totalWgps := totalWgps
    mcuWgps := mcuWgps
    maxCoopPerWgp := maxCoopPerWgp
    kernargSlotStride := kernargSlotStride
    nodes := parsed.toList
  }

/-! ## Stage B パーサ (`check-p2p` / `check-multireq` / `check-sampling`) -/

private def getUIntField (j : Json) (key : String) (bits : Nat := 32) : Except String Nat := do
  let n ← getNatField j key
  if n ≥ 2 ^ bits then throw s!"{key}: expected uint{bits}"
  pure n

private def parseP2pJson (raw : String) : Except String P2pPlanSpec := do
  checkTokens raw 3
  let j ← Json.parse raw
  checkKeys j [
    "tp_ranks", "epoch_bits", "barrier_epochs", "p2p_buffer_slots", "overlap_enabled",
    "local_branch_buf_base", "local_branch_buf_bytes",
    "p2p_comm_buf_base", "p2p_comm_buf_bytes",
    "timeout_poll_limit", "rank_ids"
  ]
  let tpRanks ← getUIntField j "tp_ranks"
  let epochBits ← getUIntField j "epoch_bits"
  let barrierEpochs ← getUIntField j "barrier_epochs" 64
  let p2pBufferSlots ← getUIntField j "p2p_buffer_slots"
  let overlapEnabled ← getBoolField j "overlap_enabled"
  let localBranchBufBase ← getUIntField j "local_branch_buf_base" 64
  let localBranchBufBytes ← getUIntField j "local_branch_buf_bytes" 64
  let p2pCommBufBase ← getUIntField j "p2p_comm_buf_base" 64
  let p2pCommBufBytes ← getUIntField j "p2p_comm_buf_bytes" 64
  let timeoutPollLimit ← getUIntField j "timeout_poll_limit"
  let rankIds ← getNatArrayField j "rank_ids"
  pure {
    tpRanks := tpRanks
    epochBits := epochBits
    barrierEpochs := barrierEpochs
    p2pBufferSlots := p2pBufferSlots
    overlapEnabled := overlapEnabled
    localBranchBufBase := localBranchBufBase
    localBranchBufBytes := localBranchBufBytes
    p2pCommBufBase := p2pCommBufBase
    p2pCommBufBytes := p2pCommBufBytes
    timeoutPollLimit := timeoutPollLimit
    rankIds := rankIds
  }

private def parseSlotEntry (idx : Nat) (j : Json) : Except String SlotEntry := do
  checkKeys j [
    "active", "seq_id", "gdn_state_slot", "kv_write_page",
    "kv_pages", "output_ring_slot", "output_ring_pos", "active_rows"
  ] |>.mapError (fun e => s!"slots[{idx}]: {e}")
  let active ← getBoolField j "active"
    |>.mapError (fun e => s!"slots[{idx}].active: {e}")
  let seqId ← getUIntField j "seq_id" 64
    |>.mapError (fun e => s!"slots[{idx}].seq_id: {e}")
  let gdnStateSlot ← getUIntField j "gdn_state_slot"
    |>.mapError (fun e => s!"slots[{idx}].gdn_state_slot: {e}")
  let kvWritePage ← getUIntField j "kv_write_page"
    |>.mapError (fun e => s!"slots[{idx}].kv_write_page: {e}")
  let kvPages ← getNatArrayField j "kv_pages"
    |>.mapError (fun e => s!"slots[{idx}].kv_pages: {e}")
  let outputRingSlot ← getUIntField j "output_ring_slot"
    |>.mapError (fun e => s!"slots[{idx}].output_ring_slot: {e}")
  let outputRingPos ← getUIntField j "output_ring_pos"
    |>.mapError (fun e => s!"slots[{idx}].output_ring_pos: {e}")
  let activeRows ← getUIntField j "active_rows"
    |>.mapError (fun e => s!"slots[{idx}].active_rows: {e}")
  pure {
    active := active
    seqId := seqId
    gdnStateSlot := gdnStateSlot
    kvWritePage := kvWritePage
    kvPages := kvPages
    outputRingSlot := outputRingSlot
    outputRingPos := outputRingPos
    activeRows := activeRows
  }

private def parseMultiReqJson (raw : String) : Except String MultiReqPlanSpec := do
  checkTokens raw 4
  let j ← Json.parse raw
  checkKeys j [
    "capacity", "output_ring_cap", "max_gdn_slots", "max_kv_pages", "max_output_slots",
    "active_mask", "max_batch_rows", "total_wgps", "mcu_wgps", "max_coop_per_wgp",
    "worker_wgps_used", "worker_cus_used", "worker_grid_blocks", "coop_launch", "slots"
  ]
  let capacity ← getUIntField j "capacity"
  let outputRingCap ← getUIntField j "output_ring_cap"
  let maxGdnSlots ← getUIntField j "max_gdn_slots"
  let maxKvPages ← getUIntField j "max_kv_pages"
  let maxOutputSlots ← getUIntField j "max_output_slots"
  let activeMask ← getUIntField j "active_mask"
  let maxBatchRows ← getUIntField j "max_batch_rows"
  let totalWgps ← getUIntField j "total_wgps"
  let mcuWgps ← getUIntField j "mcu_wgps"
  let maxCoopPerWgp ← getUIntField j "max_coop_per_wgp"
  let workerWgpsUsed ← getUIntField j "worker_wgps_used"
  let workerCusUsed ← getUIntField j "worker_cus_used"
  let workerGridBlocks ← getUIntField j "worker_grid_blocks"
  let coopLaunch ← getBoolField j "coop_launch"
  let slotsVal ← j.getObjVal? "slots"
  let slotsArr ← slotsVal.getArr?
  let mut parsed : Array SlotEntry := Array.mkEmpty slotsArr.size
  for i in [:slotsArr.size] do
    let slot ← parseSlotEntry i slotsArr[i]!
    parsed := parsed.push slot
  pure {
    table := {
      capacity := capacity
      outputRingCap := outputRingCap
      maxGdnSlots := maxGdnSlots
      maxKvPages := maxKvPages
      maxOutputSlots := maxOutputSlots
      activeMask := activeMask
      slots := parsed.toList
    }
    maxBatchRows := maxBatchRows
    totalWgps := totalWgps
    mcuWgps := mcuWgps
    maxCoopPerWgp := maxCoopPerWgp
    workerWgpsUsed := workerWgpsUsed
    workerCusUsed := workerCusUsed
    workerGridBlocks := workerGridBlocks
    coopLaunch := coopLaunch
  }

private def parseSamplingJson (raw : String) : Except String InWgpSamplingSpec := do
  checkTokens raw 3
  let j ← Json.parse raw
  checkKeys j [
    "lds_budget_bytes", "history_ring_len", "penalty_table_entries", "scratch_bytes",
    "presence_penalty_finite", "presence_penalty_abs_milli",
    "dry_enabled", "dry_penalty_finite", "dry_max_match_len", "dry_penalty_cap_milli",
    "dfa_enabled", "dfa_num_states", "dfa_num_token_classes", "dfa_start_state",
    "dfa_max_table_bytes", "dfa_table_bytes", "dfa_transitions",
    "unsupported_constraints", "host_fallback_enabled", "in_wgp_execution_allowed"
  ]
  let ldsBudgetBytes ← getUIntField j "lds_budget_bytes"
  let historyRingLen ← getUIntField j "history_ring_len"
  let penaltyTableEntries ← getUIntField j "penalty_table_entries"
  let scratchBytes ← getUIntField j "scratch_bytes"
  let presencePenaltyFinite ← getBoolField j "presence_penalty_finite"
  let presencePenaltyAbsMilli ← getUIntField j "presence_penalty_abs_milli"
  let dryEnabled ← getBoolField j "dry_enabled"
  let dryPenaltyFinite ← getBoolField j "dry_penalty_finite"
  let dryMaxMatchLen ← getUIntField j "dry_max_match_len"
  let dryPenaltyCapMilli ← getUIntField j "dry_penalty_cap_milli"
  let dfaEnabled ← getBoolField j "dfa_enabled"
  let dfaNumStates ← getUIntField j "dfa_num_states"
  let dfaNumTokenClasses ← getUIntField j "dfa_num_token_classes"
  let dfaStartState ← getUIntField j "dfa_start_state"
  let dfaMaxTableBytes ← getUIntField j "dfa_max_table_bytes"
  let dfaTableBytes ← getUIntField j "dfa_table_bytes"
  let dfaTransitions ← getOptNatArrayField j "dfa_transitions"
  let unsupportedConstraints ← getBoolField j "unsupported_constraints"
  let hostFallbackEnabled ← getBoolField j "host_fallback_enabled"
  let inWgpExecutionAllowed ← getBoolField j "in_wgp_execution_allowed"
  pure {
    ldsBudgetBytes := ldsBudgetBytes
    historyRingLen := historyRingLen
    penaltyTableEntries := penaltyTableEntries
    scratchBytes := scratchBytes
    presencePenaltyFinite := presencePenaltyFinite
    presencePenaltyAbsMilli := presencePenaltyAbsMilli
    dryEnabled := dryEnabled
    dryPenaltyFinite := dryPenaltyFinite
    dryMaxMatchLen := dryMaxMatchLen
    dryPenaltyCapMilli := dryPenaltyCapMilli
    dfaEnabled := dfaEnabled
    dfaNumStates := dfaNumStates
    dfaNumTokenClasses := dfaNumTokenClasses
    dfaStartState := dfaStartState
    dfaMaxTableBytes := dfaMaxTableBytes
    dfaTableBytes := dfaTableBytes
    dfaTransitions := dfaTransitions
    unsupportedConstraints := unsupportedConstraints
    hostFallbackEnabled := hostFallbackEnabled
    inWgpExecutionAllowed := inWgpExecutionAllowed
  }

/-! ## Stage C パーサ (`check-fsm-lifecycle`) -/

private def parseFsmAction (s : String) : Except String FsmAction :=
  match s with
  | "init"                    => .ok .init
  | "begin_start"             => .ok .beginStart
  | "start_ack"               => .ok .startAck
  | "start_submit_fail"       => .ok .startSubmitFail
  | "start_timeout"           => .ok .startTimeout
  | "request_stop"            => .ok .requestStop
  | "cta_stopped_ack"         => .ok .ctaStoppedAck
  | "stop_timeout"            => .ok .stopTimeout
  | "ctrl_barrier_complete"   => .ok .ctrlBarrierComplete
  | "ctrl_barrier_timeout"    => .ok .ctrlBarrierTimeout
  | "worker_barrier_complete" => .ok .workerBarrierComplete
  | "worker_barrier_timeout"  => .ok .workerBarrierTimeout
  | "finish_stop_reuse"       => .ok .finishStopReuse
  | "free_gpu_resources"      => .ok .freeGpuResources
  | other                     => .error s!"unknown fsm action: '{other}'"

private def parseFsmTraceEvent (idx : Nat) (j : Json) : Except String FsmTraceEvent := do
  checkKeys j [
    "action", "observed_active_fsms", "observed_aql_create_count",
    "observed_generation", "observed_gpu_resources_held"
  ] |>.mapError (fun e => s!"events[{idx}]: {e}")
  let actStr ← getStrField j "action"
    |>.mapError (fun e => s!"events[{idx}].action: {e}")
  let action ← parseFsmAction actStr
    |>.mapError (fun e => s!"events[{idx}].action: {e}")
  let observedActiveFsms ← getUIntField j "observed_active_fsms"
    |>.mapError (fun e => s!"events[{idx}].observed_active_fsms: {e}")
  let observedAqlCreateCount ← getUIntField j "observed_aql_create_count" 64
    |>.mapError (fun e => s!"events[{idx}].observed_aql_create_count: {e}")
  let observedGeneration ← getUIntField j "observed_generation"
    |>.mapError (fun e => s!"events[{idx}].observed_generation: {e}")
  let observedGpuResourcesHeld ← getBoolField j "observed_gpu_resources_held"
    |>.mapError (fun e => s!"events[{idx}].observed_gpu_resources_held: {e}")
  pure {
    action := action
    observedActiveFsms := observedActiveFsms
    observedAqlCreateCount := observedAqlCreateCount
    observedGeneration := observedGeneration
    observedGpuResourcesHeld := observedGpuResourcesHeld
  }

private def parseFsmLifecycleJson (raw : String) : Except String FsmLifecycleTraceSpec := do
  checkTokens raw 3
  let j ← Json.parse raw
  checkKeys j ["base_active_fsms", "initial_generation", "events"]
  let baseActiveFsms ← getUIntField j "base_active_fsms"
  let initialGeneration ← getUIntField j "initial_generation"
  let evVal ← j.getObjVal? "events"
  let evArr ← evVal.getArr?
  let mut parsed : Array FsmTraceEvent := Array.mkEmpty evArr.size
  for i in [:evArr.size] do
    let ev ← parseFsmTraceEvent i evArr[i]!
    parsed := parsed.push ev
  pure {
    baseActiveFsms := baseActiveFsms
    initialGeneration := initialGeneration
    events := parsed.toList
  }

/-! ## 入出力と CLI コマンド実行 -/

private def readPlan (stream : IO.FS.Stream) : IO String := do
  let mut bytes := ByteArray.empty
  repeat
    let chunk ← stream.read 65536
    if chunk.isEmpty then break
    if bytes.size + chunk.size > 16 * 1024 * 1024 then
      throw (IO.userError "input exceeds 16 MiB")
    bytes := bytes ++ chunk
  let some raw := String.fromUTF8? bytes | throw (IO.userError "invalid UTF-8")
  return raw

private def readInput (path : String) : IO String := do
  if path == "-" then readPlan (← IO.getStdin)
  else IO.FS.withFile path .read fun h => readPlan (.ofHandle h)

private def verifyOne (path : String) : IO UInt32 := do
  let raw ← try
    readInput path
  catch e =>
    IO.eprintln s!"PARSE_ERROR {path}: failed to read file: {e}"
    return 2
  match parsePlanJson raw with
  | .error msg =>
    IO.eprintln s!"PARSE_ERROR {path}: {msg}"
    return 2
  | .ok spec =>
    match checkPlan spec with
    | .ok () =>
      let workerCap := spec.partition.workerCoopCap
      let chainBlocks := chainExpectedBlocks spec.nodes
      IO.println s!"VERIFIED {path}: nodes={spec.nodes.length} ring_cap={spec.ringCap} queue_ahead={spec.queueAheadDepth} worker_coop_cap={workerCap} chain_blocks={chainBlocks}"
      return 0
    | .error err =>
      IO.eprintln s!"REJECTED {path}: {err.toMessage}"
      return 1

private def checkP2pOne (path : String) : IO UInt32 := do
  let raw ← try
    readInput path
  catch e =>
    IO.eprintln s!"PARSE_ERROR {path}: failed to read file: {e}"
    return 2
  match parseP2pJson raw with
  | .error msg =>
    IO.eprintln s!"PARSE_ERROR {path}: {msg}"
    return 2
  | .ok spec =>
    match checkStageB (.p2p spec) with
    | .ok () =>
      IO.println s!"VERIFIED_P2P {path}: tp_ranks={spec.tpRanks} epoch_bits={spec.epochBits} barrier_epochs={spec.barrierEpochs} p2p_buffer_slots={spec.p2pBufferSlots} overlap={spec.overlapEnabled}"
      return 0
    | .error err =>
      IO.eprintln s!"REJECTED {path}: {err.toMessage}"
      return 1

private def checkMultiReqOne (path : String) : IO UInt32 := do
  let raw ← try
    readInput path
  catch e =>
    IO.eprintln s!"PARSE_ERROR {path}: failed to read file: {e}"
    return 2
  match parseMultiReqJson raw with
  | .error msg =>
    IO.eprintln s!"PARSE_ERROR {path}: {msg}"
    return 2
  | .ok spec =>
    match checkStageB (.multireq spec) with
    | .ok () =>
      let active := activeCount spec.table.slots
      let rows := totalActiveRows spec.table.slots
      IO.println s!"VERIFIED_MULTIREQ {path}: capacity={spec.table.capacity} active_slots={active} total_rows={rows} worker_cus={spec.workerCusUsed}/{spec.partition.workerCus} coop_blocks={spec.workerGridBlocks}/{spec.partition.workerCoopCap}"
      return 0
    | .error err =>
      IO.eprintln s!"REJECTED {path}: {err.toMessage}"
      return 1

private def checkSamplingOne (path : String) : IO UInt32 := do
  let raw ← try
    readInput path
  catch e =>
    IO.eprintln s!"PARSE_ERROR {path}: failed to read file: {e}"
    return 2
  match parseSamplingJson raw with
  | .error msg =>
    IO.eprintln s!"PARSE_ERROR {path}: {msg}"
    return 2
  | .ok spec =>
    match checkStageB (.sampling spec) with
    | .ok () =>
      IO.println s!"VERIFIED_SAMPLING {path}: lds_bytes={spec.ldsLayout.totalBytes}/{spec.ldsBudgetBytes} dry={spec.dryEnabled} dfa={spec.dfaEnabled} in_wgp={spec.inWgpExecutionAllowed} host_fallback={spec.hostFallbackEnabled}"
      return 0
    | .error err =>
      IO.eprintln s!"REJECTED {path}: {err.toMessage}"
      return 1

private def checkFsmLifecycleOne (path : String) : IO UInt32 := do
  let raw ← try
    readInput path
  catch e =>
    IO.eprintln s!"PARSE_ERROR {path}: failed to read file: {e}"
    return 2
  match parseFsmLifecycleJson raw with
  | .error msg =>
    IO.eprintln s!"PARSE_ERROR {path}: {msg}"
    return 2
  | .ok spec =>
    match checkStageC (.fsmLifecycle spec) with
    | .ok finalState =>
      IO.println s!"VERIFIED_FSM_LIFECYCLE {path}: events={spec.events.length} final_phase={finalState.phase.toName} active_fsms={finalState.activeFsms} aql_create_count={finalState.aqlCreateCount} gen={finalState.generation} gpu_resources_held={finalState.gpuResourcesHeld} cycles={finalState.completedCycles}"
      return 0
    | .error err =>
      IO.eprintln s!"REJECTED {path}: {err.toMessage}"
      return 1

private def printConstants : IO UInt32 := do
  let obj := Json.mkObj
    [ ("kMcuChainRecOffset", toJson kMcuChainRecOffset)
    , ("kMcuChainRecBytes", toJson kMcuChainRecBytes)
    , ("kMcuChainRecAlign", toJson kMcuChainRecAlign)
    , ("kMcuChainSlotMinStride", toJson kMcuChainSlotMinStride)
    , ("kMcuMaxNodes", toJson kMcuMaxNodes)
    , ("kMcuMaxVariants", toJson kMcuMaxVariants)
    , ("kMcuMaxCompletionSlots", toJson kMcuMaxCompletionSlots)
    , ("kMcuNoNext", toJson kMcuNoNext)
    , ("kGpuMcuCusPerWgp", toJson kGpuMcuCusPerWgp)
    , ("kR9700TotalWgps", toJson kR9700TotalWgps)
    , ("kR9700DefaultMcuWgps", toJson kR9700DefaultMcuWgps)
    , ("kR9700DefaultMaxCoopPerWgp", toJson kR9700DefaultMaxCoopPerWgp)
    , ("kP2pGenerationWrapHalf", toJson kP2pGenerationWrapHalf)
    , ("kP2pMaxRanks", toJson kP2pMaxRanks)
    , ("kMultiReqMaxSlots", toJson kMultiReqMaxSlots)
    , ("kMaxBatchRows", toJson kMaxBatchRows)
    , ("kR9700LdsBudgetBytes", toJson kR9700LdsBudgetBytes)
    , ("kMaxPresencePenaltyMilli", toJson kMaxPresencePenaltyMilli)
    ]
  IO.println obj.pretty
  return 0

private def printUsage : IO Unit := do
  IO.eprintln "Usage:"
  IO.eprintln "  shelf-mcu-cert verify <plan.json | ->"
  IO.eprintln "  shelf-mcu-cert verify-batch <plan1.json> [plan2.json ...]"
  IO.eprintln "  shelf-mcu-cert check-p2p <p2p.json | ->"
  IO.eprintln "  shelf-mcu-cert check-multireq <multireq.json | ->"
  IO.eprintln "  shelf-mcu-cert check-sampling <sampling.json | ->"
  IO.eprintln "  shelf-mcu-cert check-fsm-lifecycle <trace.json | ->"
  IO.eprintln "  shelf-mcu-cert constants"
  IO.eprintln "  shelf-mcu-cert codegen [--repo-root PATH] [--output PATH] [--sync-output PATH] [--contracts-output PATH] [--check]"

def main (args : List String) : IO UInt32 := do
  match args with
  | ["verify", path] =>
    verifyOne path
  | ["verify", "--plan", path] =>
    verifyOne path
  | "verify-batch" :: paths =>
    if paths.isEmpty then
      printUsage
      return 2
    let mut exitCode : UInt32 := 0
    for p in paths do
      let rc ← verifyOne p
      exitCode := max exitCode rc
    return exitCode
  | ["check-p2p", path] =>
    checkP2pOne path
  | ["check-multireq", path] =>
    checkMultiReqOne path
  | ["check-sampling", path] =>
    checkSamplingOne path
  | ["check-fsm-lifecycle", path] =>
    checkFsmLifecycleOne path
  | ["constants"] =>
    printConstants
  | "codegen" :: rest =>
    ShelfMcu.Codegen.mainImpl rest
  | _ =>
    printUsage
    return 2
