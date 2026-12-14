import Lean.Data.Json
import ShelfMcu.Constants
import ShelfMcu.PlanAndAbiChecker

/-!
# Main (`shelf-mcu-cert`)

Lean 4 で健全性が機械証明された `ShelfMcu.PlanAndAbiChecker.checkPlan` を
ネイティブ CPU 実行ファイルとして公開する CLI。

使い方:
- `shelf-mcu-cert verify <plan.json>` (または `-` で標準入力)
- `shelf-mcu-cert verify-batch <plan1.json> <plan2.json> ...`
- `shelf-mcu-cert constants` (Lean 側 ABI 定数を JSON 出力)
-/

open Lean
open ShelfMcu.Constants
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

private def getNatFieldOpt (j : Json) (key : String) (default : Nat) : Except String Nat :=
  match j.getObjVal? key with
  | .error _ => .ok default
  | .ok v    => v.getNat?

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

private def parseNode (idx : Nat) (j : Json) : Except String PlanNode := do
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
  let j ← Json.parse raw
  let ringCap ← getNatField j "ring_cap"
  let queueAheadDepth ← getNatField j "queue_ahead_depth"
  let totalWgps ← getNatField j "total_wgps"
  let mcuWgps ← getNatField j "mcu_wgps"
  let maxCoopPerWgp ← getNatField j "max_coop_per_wgp"
  let kernargSlotStride ← getNatFieldOpt j "kernarg_slot_stride" kMcuChainSlotMinStride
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

private def readInput (path : String) : IO String := do
  if path == "-" then
    let stdin ← IO.getStdin
    stdin.readToEnd
  else
    IO.FS.readFile path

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
    ]
  IO.println obj.pretty
  return 0

private def printUsage : IO Unit := do
  IO.eprintln "Usage:"
  IO.eprintln "  shelf-mcu-cert verify <plan.json | ->"
  IO.eprintln "  shelf-mcu-cert verify-batch <plan1.json> [plan2.json ...]"
  IO.eprintln "  shelf-mcu-cert constants"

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
      if rc != 0 then
        exitCode := rc
    return exitCode
  | ["constants"] =>
    printConstants
  | _ =>
    printUsage
    return 2
