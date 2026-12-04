# Gate 8-E / 8-F 追補 受入記録 — MTP 実 checkpoint・mixed batch・cancel

- 実施日: 2025-12-05
- 基点 commit: `5a97a235`（G9-G/H）
- build: `build-gate9`

## 1. MTP 実 checkpoint の BLOCKED 解消

G8-E では Qwen3.8-27B-EXL3-INT8-4bpw（16 GiB）で `--mtp` が
`arena capacity exceeded: capacity 30.98 GiB used 30.91 GiB requested 0.14 GiB`
で失敗していた。MTP block の追加確保 0.14 GiB に対して、27B の重みが 30.91 GiB を
占めるため空きが無い。

同じ MTP block を持ち、EP で VRAM に収まる checkpoint に切り替えて検証した。

**構成**: `Qwen3.8-Flash-Next-EXL3-INT8-3.05bpw`、`--device 0,1 --expert-parallel 2`、
R9700 × 2。

### 1.1 単発生成（16 token）

| モード | DECODE_TOKENS_PER_SEC | GENERATED_IDS |
|---|---:|---|
| 通常 Decode | 28.15 | 16 token |
| `--mtp` | 31.97 | **16/16 一致** |

MTP の統計が取れた。

```text
MTP_DRAFTS=7
MTP_ROUNDS=9
MTP_FULL_ACCEPTS=0
MTP_PARTIAL_ACCEPTS=8
MTP_ACCEPTED_DRAFTS=6
MTP_MEAN_ACCEPTED=0.667
MTP_VERIFY_ROWS=57
MTP_GDN_RESTORES=8
MTP_DRAFT_MS=58.31
MTP_VERIFY_MS=384.87
MTP_GDN_RESTORE_MS=0.79
MTP_COMPACT_REPLAY_MS=0.06
```

`MTP_GDN_RESTORES=8` は partial accept のたびに GDN compact log の replay が
走ったことを示す。G8-D で共通化した `make_gdn_compact_view` / `spec_trim_kv_to_position`
の経路が実 checkpoint で動作している。

### 1.2 48 token

| モード | DECODE_TOKENS_PER_SEC | GENERATED_IDS |
|---|---:|---|
| 通常 Decode | 35.25 | 48 token |
| `--mtp` | 39.25 | **48/48 一致** |

`MTP_MEAN_ACCEPTED=1.136`、`MTP_VERIFY_ROWS=161`。

## 2. multi-request / mixed batch（`test_compute_mtp_batch`）

```bash
SHELF_BUILD_DIR=build-gate9 \
SHELF_MODEL_DIR_MTP=.../Qwen3.8-Flash-Next-EXL3-INT8-3.05bpw \
SHELF_MTP_DEVICES=0,1 SHELF_MTP_EP=2 SHELF_MTP_REQUESTS=2 \
SHELF_MTP_DRAFTS=4 SHELF_MTP_MAX_SEQ=48 SHELF_MTP_MAX_BATCH=64 \
python3 tests/server/test_compute_mtp_batch.py
```

```text
[PASS] compute-mtp-batch:slot-reuse-completed
[PASS] compute-mtp-batch:completed
[PASS] compute-mtp-batch:matches-target
[PASS] compute-mtp-batch:deterministic
[PASS] compute-mtp-batch:mtp-batch-enabled
[PASS] compute-mtp-batch:mtp-batch-stats
[PASS] compute-mtp-batch:multi-request-round
[PASS] compute-mtp-batch:multi-batch-verify
[PASS] compute-mtp-batch:draft-forwards-bounded
[PASS] compute-mtp-batch:draft-forwards-per-round
[PASS] compute-mtp-batch:ignore-eos-length
[PASS] compute-mtp-batch:ignore-eos-prefix
compute-mtp-batch: passed=12 failed=0

MTP_BATCH_STATS: rounds=6 accepted=3 emitted=14 chunks=6
  draft_forwards=18 max_draft_per_round=4 max_verify_per_round=1
  max_active=2 round_ms=68.590 shared_draft=1
```

release 構成（`SHELF_MTP_REQUESTS=8`、`EP=4`）は arena に 0.22 GiB しか残らず
`serve controller create failed` になる。これは EP=2 / 2 request に縮めた構成で
検証した。`max_seq_len` と `max_num_batched_tokens` を小さくすれば通る。

## 3. cancel / 再利用（`test_compute_cancel`）

```bash
SHELF_BUILD_DIR=build-gate9 \
SHELF_SERVER_MODEL_DIR=.../Qwen3.8-27B-EXL3-INT8-4bpw \
python3 tests/server/test_compute_cancel.py
```

```text
[PASS] compute-cancel:stream-abandoned-after-tokens
[PASS] compute-cancel:reuse-after-abandon
[PASS] compute-cancel:compute-pid-stable
[PASS] compute-cancel:abandon-round-0
[PASS] compute-cancel:abandon-round-1
[PASS] compute-cancel:abandon-round-2
[PASS] compute-cancel:reuse-after-repeated-abandon
[PASS] compute-cancel:compute-pid-stable-2
compute-cancel: passed=8 failed=0
```

abandon（stream 切断）後の request 再利用、round 0/1/2 での中止、compute プロセスの
安定性を確認した。drain と resource 解放の実挙動を実 checkpoint で検証できた。

## 4. state と逐次 Decode reference の一致

`test_qwen35moe_spec_verify_rollback`（GPU1、required）が合成 MoE fixture で次を固定する。

- prefill anchor token の一致
- `SPEC_VERIFY` B=8 実行後の logits と、同じ入力列を `DECODE` B=1 で逐次実行した
  logits の相対誤差 < 5e-3
- GDN snapshot / compact log の rollback 後の次ステップ一致

このテストは G8-H（`build-gate8h`）と G9-H（`build-gate9`）の両方で PASS した。

## 5. DFlash2 tree の serve protocol

`tests/server/test_compute_dflash2_tree.py` は単一 `--device` 固定の harness で、
Flash-Next の PLE 24.44 GiB を 1 枚に載せるため `EXL3 expert plane` の OOM になる。
EP=2 を渡すインターフェースがこの script に無い。

- コンポーネントレベルでは `test_dflash2_*` 21 test（chain/tree/adaptive/footprint/
  proposal shard 等）が G8-H で PASS。
- 実 checkpoint の DFlash2 は chain / tree とも `shelf-compute` 単発で
  token 一致を確認済み（G8-H / G8-E）。
- **serve protocol 経由の tree は BLOCKED**（harness が EP 非対応、単一 GPU では
  PLE が載らない）。

## 6. 検証まとめ

| 項目 | 結果 |
|---|---|
| MTP 実 checkpoint 単発（16 / 48 token） | PASS（token 一致、速度向上） |
| MTP multi-request / mixed batch | PASS（12/12） |
| cancel / 再利用 / drain | PASS（8/8） |
| GDN / QSA state vs 逐次 Decode | PASS（`test_qwen35moe_spec_verify_rollback`、G8-H / G9-H） |
| DFlash2 単発 chain / tree | PASS（G8-H / G8-E） |
| DFlash2 serve tree protocol | BLOCKED（harness が EP 非対応、単一 GPU で PLE が載らない） |

## 7. 残る未検証

- release 構成（8 request / EP=4）の MTP serve。VRAM が足りない。
- DFlash2 serve tree protocol（harness の EP 対応が必要）。
- `shelf-server`（HTTP）経由の protocol。本記録は `--serve-stdio` と CLI のみ。
- Gate 5 failure injection（GPU error 注入）。
- Gate 6-H の未検証項目（Qwen4 TP=4 / PP、MTP / DFlash2 実 checkpoint 性能の内訳）。
- 命名統合 2 件。

## 8. 判定

G8-E / G8-F で BLOCKED としていた MTP 実 checkpoint を、EP=2 構成で解消した。
単発生成は通常 Decode と 16/16・48/48 token 一致し、速度は 28.15→31.97、
35.25→39.25 tok/s に向上した。multi-request / mixed batch（12/12）と
cancel / 再利用（8/8）も実 checkpoint で PASS した。
DFlash2 の serve tree protocol のみ harness の制約で BLOCKED。
Gate 8 の未検証項目は残るが、MTP 実 checkpoint の BLOCKED は解消した。
