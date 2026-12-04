# Shelf Gate 8 — 投機推論の共通ライフサイクル整理

対象: `feature/qwen4-35b-fp8` を起点とする Gate 1〜7 完了後の Shelf。
資料の根拠: 元の `shelf-feature-qwen4-35b-fp8.zip` の実装、AGENTS.md、開発者文書、および Gate 1〜7 の設計手順書。Gate 7 完了後のソースは未取得のため、以下のパス・型名は元 ZIP の調査上の起点とする。移行済みの正本がある場合はそちらを使う。

## 0. OpenCode への実行指示

- `AGENTS.md`、`docs/developer/architecture.md`、`docs/developer/runtime.md`、`mtp.md`、`dflash2.md`、`online_ngram.md`、`prefix_cache.md`、`sampling.md`、`stop_conditions.md`（後者の相対パスは `docs/developer/`）を読む。`docs/perf/methodology.md` の測定規則を適用する。
- `Shelf_Runtime_Architecture_Principles.md` と Gate 1〜7 の実施結果を確認する。Gate 7 の終了コミットから `<repo>/.worktrees/` に専用 worktree を作り、ユーザーの未コミット変更を混ぜない。
- Gate 8 の目的は、投機推論方式ごとに重複する Target Verify、採用判定、状態確定、後処理の責務を整理することである。投機推論アルゴリズムの改善や高速化は別作業とする。
- 既存の `ScheduledBatch`、`Executor`、`LocalRuntime`、`ExecutorPlan`、`MemoryPlan`、State Pool の正本を使う。Gate 1〜7 の成果を再実装しない。
- 各小工程で差分、テスト結果、残存リスクを記録し、独立したコミットを作る。未実行・skip・測定不能を PASS としない。

### 0.1 範囲と禁止事項

| 本 Gate で行う | 本 Gate で行わない |
|---|---|
| Proposal/Verify/Decision/State Commit/Publish の共通契約 | MTP と DFlash2 の Drafter を同一アルゴリズムへ変更 |
| 同じ意味の状態操作、行数/位置計算、採用処理の重複削減 | Tree を linear verify へ退化させる、全 Verify を serial 化する |
| N-gram 単独および既存 hybrid の接続整理 | 新しい方式、未対応の family/topology/sampling への先行対応 |
| Prefix・キャンセル・失敗時の整合性と所有権 | Gate 9 の repository 全体の名前変更や一括削除 |

共通化のための仮想ディスパッチ、巨大な `SpeculativeDecoder` 基底クラス、毎 round の GPU allocation、同期、D2H/H2D/D2D コピーの追加は禁止する。現行の分岐を無理に同一化するより、性能が異なる実装を小さな共通関数で支える方を優先する。

## 1. 目標設計

```text
engine / scheduler (ScheduledBatch, Request, token budget)
    ├── MTP proposal + draft state
    ├── DFlash2 proposal + context / tree / adaptive state
    └── Online N-gram proposal + matcher / shared index
           ↓
    共通 Target Verify contract (既存 Executor / topology)
           ↓
    Decision (accepted path / next pending token / token limit)
           ↓
    State commit (KV / GDN / QSA / PLE / Looped state)
           ↓
    各方式固有の draft/context 更新 → request publish / metrics
```

共通化するのは責務、入力契約、正本となる状態操作であり、GPU の実行単位ではない。各方式固有の device-resident fast path、mixed batch、tree verify、wavefront、hidden tap、compact replay は維持する。`LocalRuntime` が Target Executor と Pool を所有し、投機推論は寿命の保証された view を借りる。Drafter の private/shared resources は既存 owner の責務とする。

### 1.1 既存正本を優先する

| 役割 | 元 ZIP で確認した正本 / 候補 |
|---|---|
| 採用判定 | `runtime/spec_decode.{h,cpp}` の `SpecVerifyResult`, `spec_greedy_accept`, `spec_bound_result`, `SpecPhase` |
| Verify の device contract | `inference/execution/spec_decode_context.h` の `SpecDecodeContext`、各 history/device view |
| GDN | `runtime/gdn_spec_history.{h,hip}`、`spec_gdn_snapshot/restore` および conv-only 版 |
| QSA/PLE | `inference/state/spec_state_history.{h,cpp}`、`SpecStatePools`, `SpecStateHistory`, `create_spec_state_history`, `restore_spec_state` |
| KV | 既存 `PagedSequenceState`、`rollback_sequence_append`、`gather_spec_kv_path` |
| DFlash2 mixed verify | `DFlash2SpecBatchPrepared`、`dflash2_spec_preview_batch/prepare_batch/commit_batch` |
| MTP | `MtpDrafter`、`MtpSpecBatchContext`、`MtpSpecBatchSlot`、`MtpDraftSnapshot` |
| request / publish | `RuntimeRequest`、`ContinuousBatcher`、既存 token commit / finish 処理 |

同じ意味の API が Gate 1〜7 で既に整理されていれば、型を増やさず、その API の呼び出し元を統一する。上記を全部まとめた巨大構造体は作らない。

## 2. G8-A — 現行経路の棚卸しと baseline

### 2.1 実装を確認する

| 元 ZIP の対象 | 追跡するもの |
|---|---|
| `src/shelf/runtime/mtp/mtp_drafter.cpp` | `mtp_spec_prefill`, `mtp_draft`, `mtp_spec_step`, `accept_verified`, `mtp_verify_serial`, `mtp_verify_wavefront`, `mtp_spec_step_batch` |
| `src/shelf/runtime/dflash2_spec_decoder.cpp` | `dflash2_spec_step_impl`, `run_single_target`, `run_target_batch`, `build_batch_plans`, `dflash2_spec_prepare_batch`, `dflash2_spec_commit_batch`, `gather_spec_kv_path` |
| `src/shelf/runtime/dflash2/dflash2_spec_batch.cpp` | shared batch history/workspace の生成・破棄 |
| `src/shelf/runtime/continuous_batcher.cpp` | `collect_dflash2_round`, `commit_dflash2_round_output`, `ensure_ngram_verify_initialized`, `plan_ngram_round`, `commit_ngram_verify`、mixed dispatch |
| `src/shelf/engine/speculation.hip` | `SpeculationRunner::run_mtp/run_dflash2` の CLI/セッション側ループと統計 |
| `src/shelf/runtime/online_ngram.cpp` | `OnlineNgramMatcher`, `SharedNgramCache`、hybrid proposal の結果記録 |
| `src/shelf/runtime/executor.hip`、`runtime/tp/` | Verify 用実行 options、HIP Graph、rank 別 row/stream、submit/complete と状態更新 |
| `src/shelf/runtime/prefix_cache.cpp`、`runtime/dflash2/dflash2_session_pool.cpp` | checkpoint save/restore、slot/context の lifetime、boundary callback |
| `include/shelf/runtime/runtime_request.h` | `pending_decode_token`、DFlash2/N-gram request 状態、終了処理 |

調査例（現在のディレクトリに合わせて修正する）:

```bash
rg -n 'spec_greedy_accept|spec_bound_result|SpecVerifyResult|SpecPhase' src include tests
rg -n 'commit_gdn_compact_log|restore_gdn_spec|restore_spec_state|restore_rank_qsa|restore_rank_ple' src include tests
rg -n 'gather_spec_kv_path|rollback_sequence_append|commit_loop_think_row' src include tests
rg -n 'mtp_spec_step|dflash2_spec_(prepare|commit|step)|commit_ngram_verify' src include tests
rg -n 'pending_token|pending_decode_token|sample_index|capture_boundary|boundary_capture' src/shelf/runtime src/shelf/engine include/shelf/runtime
rg -n 'SHELF_GDN_VERIFY|SHELF_HIP_GRAPH|SHELF_DFLASH|SHELF_MTP' src include docs cmake
ctest --test-dir <baseline-build> -N
```

### 2.2 台帳を作る

方式 × linear/tree × serial/fused/wavefront × single/multi-request × topology × sampling ごとに、proposal producer、verify caller、GPU/CPU token source、行の意味、commit owner、snapshot/log の形式、停止判定、prefix hook、統計、失敗時の破棄責務を記録する。`supported` / `unsupported` / `未検証` を区別する。元 ZIP に存在する経路だけで対応表を決めず、現行 docs と実装・既存テストを照合する。

元 ZIP では `spec_greedy_accept` は MTP/DFlash2/N-gram で既に共有される。一方、MTP は `accept_verified` 内に rank 別 GDN/QSA/PLE 復元、DFlash2 は single と batch commit の双方、N-gram は `ContinuousBatcher::commit_ngram_verify` に GDN replay と KV gather がある。N-gram tree は DFlash2 の `walk_dflash2_tree` 等を既に利用する。この事実を出発点に、同じ意味の処理だけを抽出する。

### 2.3 比較基準

- Gate 7 終了コミットで通常 Decode と各 speculative mode の token 列、各 round の proposal/accept/reject、pending、sequence position、verify rows、KV page count、state checksum（有効 state 部分のみ）を記録する。
- 同じ checkpoint、prompt/tokenizer、seed、sampling、draft 数/tree budget、prefix 条件、TP/EP/PP、batch 構成、KV 形式、環境変数を固定する。CLI/protocol と metrics の正本も保存する。
- R9700/gfx1201 の同一環境で TTFT、Prefill、Decode tok/s、draft/verify/commit 時間、acceptance、GPU/host memory、launch/copy/sync 回数を記録する。`tools/bench_qwen36_spec.py` 等の既存 harness は現行引数を確認して利用する。

完了条件: lifecycle 台帳、owner 台帳、対応構成・性能基準が存在する。不明な構成は未検証として残す。

## 3. G8-B — Decision / token contract を正本化する

### 3.1 pending と確定状態を分ける

投機推論では「外部へ生成済みの token」と「Target が入力として消費し state に反映した token」は同義ではない。通常の linear round を例に、P を Target の確定済み token 数、A をまだ Target が消費していない pending/anchor、d を提案数、a を連続採用数とする。

```text
verify inputs: A, draft[0], ..., draft[d-1]   (d+1 rows)
accepted prefix: a drafts
通常の correction/bonus ありの場合:
    newly committed target inputs: A + a accepted drafts
    emitted: a accepted drafts + correction/bonus
    next pending: correction/bonus (まだ target state に未反映)
    committed position: P + a + 1
```

これは linear 通常系の説明であり、EOS、残り token 0、bonus 無効、thinking boundary、grammar、serial fallback、tree の全経路に一律適用しない。`num_committed_target_tokens`、`num_emitted_tokens`、`num_accepted_drafts` と row/path を独立して扱う。

### 3.2 実施手順

1. `SpecVerifyResult` と `spec_greedy_accept/spec_bound_result` の呼出し前提を明文化する。target token 配列の長さ、draft 0、全採用、途中拒否、bonus 無効、残り budget、stop token の位置を単体テストで固定する。
2. tree の場合は既存 `walk_dflash2_tree` の accepted row path と correction を decision に接続する。単なる採用数から連続 row を仮定しない。tree metadata と path selection は既存実装の正本を維持する。
3. 共通判定結果が state commit の入力となるよう、同じ意味の制限計算を集約する。既存 mode-specific output は ABI/容量/metrics 上必要なら残す。`SpecVerifyResult` の無条件コピー・vector 再確保を新しく要求しない。
4. `remaining_tokens == 0` の場合に、元実装が上位で short-circuit するか、結果の count と vector が異なるかを確認する。元 ZIP の `spec_bound_result` は `count > 0` のときだけ truncate する。呼出し契約を調査し、潜在不具合は再現テスト・別コミットで修正する。正しさのための変更を構造変更に隠さない。
5. `ignore_eos`、grammar mask、thinking allowance/close token、`max_accept_drafts`、`stop_after_token` などを既存の適用箇所で解決する。stop 判定を state commit の後へ移動しない。sampling の RNG/sample index と correction/bonus の扱いを変更しない。
6. accept 判定を GPU で実行する既存経路があれば、CPU helper を必ず通す構造にはしない。同一の意味契約をテストし、既存 bridge/staging を利用する。

完了条件: 各方式で同じ意味の採用/制限計算に重複した正本がなく、linear/tree/stop の結果と state に渡る入力が比較できる。

## 4. G8-C — Target Verify と round 境界を整理する

### 4.1 既存契約を活かす

`ScheduledBatch` と `ExecuteBatchOptions`、`SpecDecodeContext`、共通 Executor を使い、Verify の role、row offset、request index、positions、token source、tree ancestry/visibility、history capture を明示する。通常 Decode / Prefill / Verify の所有者を分割しない。

- MTP: `run_target`、`verify_options_for`、`build_verify_options` と batch/wavefront を調べ、同一の target invocation / options 構築だけを共通化する。
- DFlash2: `dflash2_spec_preview_batch/prepare_batch/commit_batch` の分割は mixed execution のために必要。`DFlash2SpecBatchPrepared` の row_offset、leader、device token bridge、prepared plan の寿命を維持する。standalone の `step_batch` が同じ契約を使うことを確認する。
- N-gram: `plan_ngram_round` が既存 scheduler に Verify を組み込むことを維持する。DFlash2 がある場合の hybrid proposal と単独 N-gram 経路を二重に走らせない。
- tree の root、parent、ancestor offsets、RoPE positions、committed end、row map の意味を明確にする。flat row 数と採用 path 長を区別する。

### 4.2 実装の段階

1. 既存 Verify options を比較し、同一の device view / rank descriptor 設定を抽出する。必要な特殊化は mode-specific helper に残す。
2. submit/complete による output の可視化時点を記録する。host read が必要な場合のみ既存の同期点を使用する。GPU pointer を host pointer として扱わない。
3. 計画の成功と実行の成功を区別する。preview は commit や request history 更新をしてはならない（現行 side effect を調べ、仕様変更が必要なら別修正）。prepared の二重消費と別 request/slot への誤適用を防ぐ。
4. speculative batch と通常 decode/prefill の混在、非ゼロ row offset、可変 draft 数、inactive slot の除外を比較する。
5. HIP Graph のキー、固定アドレス、capture rows、warm-up、graph recapture 条件を維持する。Verify の graph eligibility を family 名で復活させない。

完了条件: Target Verify の共通責務は既存 Executor と共通 helper にあり、方式固有の高速実装が維持される。追加の forward、barrier、copy、graph capture がないことを確認する。

## 5. G8-D — KV / GDN / QSA / PLE / Looped State Commit

### 5.1 State commit の意味を固定する（最重要）

| State | 既存の操作 | 注意点 |
|---|---|---|
| KV | page append / gather / rollback | tree は非連続 row の gather が必要。採用 path を gather してから不要 page を返却する。rank/stage の page 所有者を確認する |
| GDN conv | snapshot / history restore | conv-only と full snapshot は互換ではない。row offset を考慮する |
| GDN recurrent | history / compact log replay | verify 時の live write/defer の差を保存。exact/lossy、tree mask、key heads、row map を維持 |
| QSA | partial/count/journal、replay、restore | 圧縮ブロック境界、受理された key のみ、post-state row の意味を確認 |
| PLE conv | state history / restore | accepted position と conv history の対応。host table と token history は別の所有物 |
| Looped / think state | `commit_loop_think_row` 等 | loop state index と accepted row、thinking boundary を維持 |
| draft/context | MTP hidden/ring、DFlash2 taps/ring | Target state とは別の lifetime。accepted history だけ append する |

### 5.2 GDN の正本

- `GdnSpecHistory`、`GdnCompactLogDeviceView`、`create_gdn_spec_history`、`create_gdn_compact_log`、`restore_gdn_spec_conv/history`、`commit_gdn_compact_log` を再利用する。
- MTP の `MtpGdnRankState`、DFlash2 の `DFlash2GdnRankState`、N-gram verify rank state から、共通の device/stream/pool/row range/history view を抽出可能か調べる。owner を一つに保ち、mode-specific binding は必要な分だけ残す。異なる capacity、defer policy、history capture のタイミングを同一型の名目で消さない。
- full accept で live state が正しく更新済みのときの no-restore 経路を維持する。deferred recurrence は full accept でも replay が必要な場合がある。採用数だけで restore 要否を決めない。
- exact replay の条件（元 ZIP の `SHELF_GDN_VERIFY_FP32`、chunked exact、tree replay 等）を維持する。同一数式・同一 backend 条件を比較してから共通化する。

### 5.3 QSA / PLE の正本

元 ZIP の MTP は `allocate_qsa_history/restore_rank_qsa`、`allocate_ple_conv_history/restore_rank_ple` を独自に持つ。DFlash2 は `state::create_spec_state_history/restore_spec_state` を使う。MTP 側の QSA history には DFlash2 側の `key_journal` と同じ意味の領域が必ずあるとは限らない。

1. 既存 history view の field、stride、行数、初期 state 保存の有無を比較する。MTP の GDN conv は `row_base + accepted_drafts`、QSA/PLE は `row_base + accepted_drafts + 1` を使う元 ZIP の例がある。機械的に同じ index にしない。
2. state owner、capture mode と restore row を明示し、同じ layout について既存 allocator/restore helper を再利用する。未使用 journal のためだけの余分な VRAM を確保しない。
3. QSA key replay、PLE conv history、prefix/external token history の整合性をテストする。GDN が存在しないモデルでも不要な GDN restore を強制しない。既存非対応構成を勝手に有効化しない。
4. `SpecStateHistory` と `SpecDecodeContext` の責務を区別する（host-side allocation/lifetime と device-side view）。GPU kernel の ABI を変更する必要がないなら維持する。

### 5.4 KV と multi-rank commit

1. `gather_spec_kv_path`、`rollback_sequence_append` を共通 state 操作の正本として確認する。N-gram tree が DFlash2 header に依存する共通操作なら、中立な state/runtime header へ移す。方式名を変えただけの wrapper は不要。
2. committed position、logical page count と予約 page count を区別し、page 境界、0/1/全採用、tree 非連続 path、共有 prefix page、KV tier を検証する。
3. 各 rank の state view、descriptor、row offset、device scope、stream を明示する。TP leader の history を peer GPU へ誤適用しない。既存の sequence/page ownership と transport の整合性を維持する。
4. GPU work が完了する前に page/slot/history を再利用しない。既存 event/stream ordering を使用し、新しい全 GPU barrier を追加しない。
5. 成功の publish は全必要 rank の commit が成功した後とする。途中の HIP error で状態の原子的復元が保証されない場合は、壊れた request を続行せず、既存の失敗処理で drain/abort/retire する。GPU 上の完全な transaction rollback を新規に保証するという意味ではない。

完了条件: 共通の state 操作が正本化され、mode-specific replay は明示的に残る。未採用 state が次 round に影響せず、同一の input prefix を逐次 Decode した場合の有効 state と比較できる。

## 6. G8-E — 各方式を段階的に接続する

### 6.1 MTP

- `accept_verified` を最初の移行対象とし、`mtp_spec_step` と fused batch で同じ意味の decision/commit helper を利用させる。serial/wavefront の内部 execution は維持する。
- `MtpDraftShared` と peer shared draft、per-request `MtpDrafter`、target hidden cache、ring KV の owner を保つ。draft の private position と target position を別管理する。
- `mtp_save_draft_snapshot/mtp_restore_draft_snapshot` の snapshot key、prefix_position、mtp_position、last_position、sample_index、hidden、ring_k/v の保存・復元条件を維持する。
- `mtp_decode_only`、draft 0、serial fallback、`mtp_prefill_needed` の window/position、full/partial accept の timing と counters を比較する。
- `mtp_spec_rows` と reserve の正本を Gate 3 の MemoryPlan に接続する。shared draft の重みや pool を request 数だけ二重計上しない。

### 6.2 DFlash2

- single の `dflash2_spec_step_impl` と batch の `dflash2_spec_commit_batch` で、linear/tree decision と state commit の同じ部分を抽出する。single/batch が同じ Kernel/graph になる必要はない。
- `DFlash2SpecWorkspace`、`DFlash2SpecBatchContext`、`DFlash2SpecDecoder` の shared/borrowed/owned buffer、bind/shutdown、context ring、session pool の関係を保持する。
- target taps、candidate selector、proposal shard、TP proposal、adaptive draft、tree budget、precomputed drafts、device token bridge、既存 graph を維持する。
- `DFlash2SpecBatchSlot` の `thinking_allowance`、`thinking_close_token`、`token_bitmask`、`max_accept_drafts`、`stop_after_token`、`disable_tree`、`batch_anchor_only` を調査し、decision を共通化しても各条件を無視しない。
- DFlash2 context append は commit-only とする既存契約を保持する。提案されたが拒否された token の taps/KV を ring に残さない。prefix boundary capture と `token_history` 更新は既存の正しい順序をテストする。

### 6.3 Online N-gram

- `OnlineNgramMatcher` と `SharedNgramCache` は proposal の正本。`src/shelf/quantization/ngram/` の量子化用 N-gram は別機能であり混同しない。
- `ContinuousBatcher::commit_ngram_verify` の tree walk、GDN compact replay、KV gather、Looped state commit を共通 helper へ接続する。単独 Verify と hybrid proposal の経路の違いを維持する。
- `record_outcome`、`ingest_timed`、`ngram_stats_committed`、N-gram rescue、DFlash/MTP draft skip の統計を一度だけ更新する。N-gram hit を採用済み token とみなさない。
- no-hit、partial/full hit、同一 prefix、shared cache、tree、複数 request の既存挙動を保存する。

### 6.4 接続順序と比較

MTP → DFlash2 single → DFlash2 batch/mixed → N-gram standalone/hybrid のように差分を分割する。各段階で baseline と比較し、共通 helper が mode-specific 例外の集合になったら抽出粒度を下げる。単に全方式のコードを一つの巨大ファイルに集めることは重複削減ではない。

## 7. G8-F — Request lifecycle / Prefix / sampling / failure を整える

- `RuntimeRequest` の生成済み token と方式別 decoder の pending の正本を明確にする。外部への publish、`note_generated_token`、`commit_sampled_token`、finish reason、streaming、matcher ingest の二重実行を禁止する。既存の DFlash2 round output と通常 Decode の境界を確認する。
- `SpeculationRunner::run_mtp/run_dflash2` は CLI/benchmark の統計とセッション接続を残し、同じ意味の request lifecycle を再実装している部分のみ共通化する。serve と CLI の既存差分（batch policy、出力 protocol 等）を保存する。
- Prefix Cache: save/restore の boundary が Target の committed prefix に対応することを確認する。pending を target 済みと扱わない。MTP snapshot、DFlash context/ring、GDN/QSA/PLE/Looped state、外部入力復元 hook、prefix pin/eviction を既存契約で扱う。cache hit で通常 Prefill と同じ出力を得られること。
- grammar/structured、thinking allowance、stop/eos/ignore_eos、max tokens、sampling index を保つ。既存の非対応組合せとエラーコード/CLI exit を変更しない（例: 元 ZIP には MTP と DFlash2 同時指定、MTP+PP2 の拒否テストがある）。
- cancel/finish/error の時点ごとに resource owner と drain を調べる。proposal 後、verify submit 後、partial commit 後に失敗した場合の page/slot/history/peer resource、prefix pin を追跡する。途中状態の request を次 request に再利用しない。
- draft/context/state reserve は Gate 3 の計画を利用し、Gate 4 の LocalRuntime と shutdown 契約を維持する。追加 allocation が必要になった場合は理由と MemoryPlan の計上先を記録する。

完了条件: 通常 Decode と投機推論の request publish / finish / resource cleanup が矛盾せず、既存 protocol と metrics を維持する。

## 8. G8-G — 依存境界・重複コードの整理

1. 共通 state/decision helper は `runtime` / `inference/state` / `inference/execution` の現在の正本に置く。共通 helper が MTP/DFlash2/具体 family の型へ逆依存しない。必要なら純粋な tree helper の所有先を中立化するが、既存の tree 仕様は変えない。
2. `shelf_mtp` / `shelf_dflash2` / 共通 runtime の CMake 依存を確認する。元 ZIP で MTP が DFlash2 にリンクする理由を調べ、実際に共有する symbol が中立化できる場合だけ依存を除く。リンク循環を作らない。
3. 置換済み helper、不要な adapter、同一計算の重複を削除する。public ABI 上の互換性が確認されたものは Gate 9 に台帳を渡す。旧経路を feature flag で恒久併存させない。
4. `tests/unit/test_architecture_boundaries.cpp` を現行の境界規則に合わせて強化する。runtime から `models/qwen35`、`models/qwen4`、`models/common/qwen_backbone` への逆依存を禁止する。Gate 1〜7 の検査を弱めない。
5. production の削除/追加 LOC、消滅した同責務 helper と呼び出し経路、残した特殊化と理由を記録する。単なる移動を削減と数えない。

## 9. G8-H — ビルド・正しさ・性能の受入

### 9.1 ビルド例

Gate 7 と同じ正式 ROCm SDK・Release・gfx1201・build options を使う。環境に合わせて既存コマンドを優先する。

```bash
cmake -S . -B build-gate8 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSHELF_ROCM_ROOT="$(rocm-sdk path --root)" \
  -DCMAKE_PREFIX_PATH="$(rocm-sdk path --cmake)" \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT="$(rocm-sdk path --root)" \
  -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DSHELF_BUILD_TESTS=ON
cmake --build build-gate8 --parallel
ctest --test-dir build-gate8 -N
ctest --test-dir build-gate8 -L '^cpu$' --output-on-failure
ctest --test-dir build-gate8 -R '^test_architecture_boundaries$' --output-on-failure
```

GPU tests は `cmake/tests.cmake` の wrapper/label/GPU 数/VRAM を尊重する。現行の登録名を確認し、HIP Graph ON/OFF を双方検証する。外部 checkpoint がない場合は BLOCKED と記録する。

### 9.2 重点既存テスト（元 ZIP の名前）

| 分類 | 重点テスト |
|---|---|
| decision/plan | `test_qwen35_spec_verify`, `test_dflash2_tree`, `test_dflash2_adaptive`, `test_online_ngram`, `test_dflash2_footprint`, `test_mtp_reserve` |
| state rollback | `test_gdn_spec_history`, `test_qsa_spec_state_replay`, `test_qwen35moe_spec_verify_rollback`, `test_prefix_cache`, `test_prefix_cache_batcher` |
| MTP | `test_qwen35_mtp_lowering`, `test_qwen35_mtp_weight_load`, `test_mtp_parity`, `test_mtp_parity_tp2`, `test_qwen4exp_mtp`（現行名確認） |
| DFlash2 | `test_dflash2_batch_e2e`, `test_dflash2_mixed_batch`, `test_dflash2_context_batch`, `test_dflash2_target_taps`, `test_dflash2_tp_e2e`, `test_dflash2_proposal_shard`, `test_dflash2_executor_alloc` |
| CLI / serve | `test_compute_mtp_rejects_dflash2`, `test_compute_mtp_rejects_pp2`, `test_compute_mtp_drafts_reject_over_ceiling`, `test_compute_mtp_accepts_rotg4`, `test_compute_dflash2_accepts_rotg4`, `test_online_ngram_batch` |
| protocol | `tests/server/test_compute_mtp_batch.py`, `test_compute_mtp_prefix.py`, `test_compute_dflash2_tree.py`, `test_compute_dflash2_prefix_long.py`, `test_compute_dflash2_unaligned.py`, `test_compute_dflash2_grammar_protocol.py`, `test_server_dflash2_switch.py`, `test_speculative_grammar.py`（実行入口は現行 CMake/文書に従う） |

### 9.3 必須追加検証（既存 test の拡張を優先）

- CPU: linear full/partial/reject-at-zero、draft 0、bonus 無効、budget 0/1、EOS/stop at each index、tree の非連続 path、mode 固有制限、無効 row offset/capacity。
- GPU: 各 state の commit 後に、受理した prefix を逐次実行した reference と比較。GDN full/deferred/compact/exact、QSA 圧縮境界、PLE conv 履歴、Looped state、KV page 境界と tree gather。既存の精度契約を使い、整数/token/page は厳密比較、float は規定の tolerance を維持する。
- Multi-request: 可変 K、inactive slot、非ゼロ row offset、同じ batch の Decode/Prefill、request ごとの remaining/EOS、prefix hit/miss、mode switching。
- Multi-GPU: 各 rank の committed position と有効 state、peer draft、device affinity、rank 別 capacity。対応済み構成のみ。片 rank エラー/キャンセル時の drain と再生成。
- lifecycle: create → prefill → verify → commit → finish → shutdown の繰返し、部分失敗、cancel、slot 再使用、二重 commit/publish 防止。実 GPU error を注入できない箇所は代替検証と限界を報告する。

### 9.4 性能受入

通常 Decode と各 supported speculative path を baseline と同一条件で比較する。warm-up 後に複数回測定し、中央値とばらつきを記録する。特に DFlash2 device-resident/mixed/tree、MTP fused/wavefront、TP proposal、N-gram hit/miss を個別に測定する。

精度、acceptance、forward/launch 数、同期/コピー、graph cache、VRAM/host memory、TTFT/Prefill/Decode/Verify/Commit を比較する。構造変更で有意な劣化がないこと。既存 Gate の 2% は要調査の暫定閾値であり、自動許容ではない。違いが測定ノイズか、実装変更かを切り分ける。性能主張には生データを添付し、未測定なら更新しない。

## 10. コミット計画と終了報告

| 工程 | コミットの例 |
|---|---|
| G8-A | `docs: inventory speculative lifecycle and baseline` |
| G8-B | `refactor: unify speculative decision contracts` |
| G8-C | `refactor: share target verify setup without changing dispatch` |
| G8-D | `refactor: reuse speculative state commit primitives` |
| G8-E | `refactor: migrate mtp/dflash2/ngram commit callers`（方式ごとに分割） |
| G8-F | `refactor: unify request commit and cleanup boundaries` |
| G8-G | `refactor: remove duplicate speculation helpers` |
| G8-H | `test: validate speculation parity and lifecycle` |

各小工程の検証は当該コミットに含める。既存不具合の修正は再現テストを伴う独立コミットにする。性能が劣化した変更は原因を特定して戻すか修正する。

```markdown
# Gate 8 実施結果
- 基準 commit / 最終 commit:
- 対応構成 matrix と変更有無:
- 共通化した decision/verify/state 操作（旧→新、caller）:
- 残存する方式固有実装と理由:
- pending/committed/row path の契約:
- State/owner/stream/MemoryPlan の変更:
- 削除した重複 API・production LOC 増減（移動と分離）:
- CPU/GPU/protocol/E2E: PASS / FAIL / BLOCKED / NOT RUN と根拠:
- 性能 baseline / after / 差 / ばらつき:
- 既存不具合の別修正:
- Gate 9 に渡す旧 alias/wrapper/target の台帳:
- 総合判定:
```

### 最終チェックリスト

- [ ] 方式固有の proposal が共通 Target Executor を利用し、重複する責務が削減された。
- [ ] Linear/Tree/Serial/Fused/Mixed の既存高速経路が維持される。
- [ ] Pending と committed position、accepted rows、emitted tokens の意味が混同されない。
- [ ] KV/GDN/QSA/PLE/Looped の有効 state が受理 prefix と整合する。
- [ ] Draft/context/prefix/cache、request publication、sampling/grammar/stop、metrics が二重更新されない。
- [ ] 既存の unsupported 条件と public protocol を保つ。
- [ ] Gate 1〜7 の境界・所有権・MemoryPlan を再実装していない。
- [ ] 同一条件で精度と性能を比較し、未検証項目を PASS としていない。
- [ ] 旧 helper を削除したか、残す正当な理由を台帳に記録した。

## 11. Gate 9 への引継ぎ

現行 commit、canonical API/owner/target、残存 alias/wrapper、互換性の根拠、未対応構成、方式固有の高速化例外、テスト/性能証跡を引き渡す。Gate 9 はこの正本を整理する工程であり、投機推論アルゴリズムの変更は行わない。Gate 8 が BLOCKED/FAIL の場合は完了扱いにせず、Gate 9 への移行条件を満たしてから進む。
