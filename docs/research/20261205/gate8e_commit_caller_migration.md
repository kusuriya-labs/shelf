# Gate 8-E 受入記録 — 方式別 commit caller の共通 primitive 接続

- 実施日: 2025-12-05
- 基点 commit: `30845e75`（G8-D state commit primitives）
- build: `build-gate1`

## 1. 目的

G8-D で導入した共通 state-commit primitive に、MTP / DFlash2 single / DFlash2 batch /
N-gram の各 commit caller を接続する。ガイド §6 の順序（MTP → DFlash2 single →
DFlash2 batch → N-gram）に従う。

## 2. 接続状況（棚卸しの結果）

G8-D で `spec_trim_kv_to_position` / `make_gdn_compact_view` を導入した時点で、
MTP / DFlash2 / N-gram の主要 caller は既にこれらを経由していた。G8-E で残っていた
のは Looped / think state の row 計算が 3 箇所に同型で重複していた点である。

```text
dflash2_spec_decoder.cpp  single   decoder.config.tree ? walk.rows[accepted] : accepted
dflash2_spec_decoder.cpp  batch    plan.row_begin + (tree ? walk.rows[accepted] : accepted)
continuous_batcher.cpp    ngram    token_begin + (tree ? walk.rows[accepted] : accepted)
```

## 3. 実装

`include/shelf/runtime/spec_verify_options.h` に `spec_loop_think_row` を追加した。

```cpp
inline std::uint32_t spec_loop_think_row(const DFlash2TreeWalk& walk,
                                         std::uint32_t accepted, bool tree,
                                         std::uint32_t row_begin = 0u) noexcept {
    return row_begin + (tree ? walk.rows[accepted] : accepted);
}
```

3 箇所をこの helper に置き換えた。N-gram の非 tree 経路（`walk.rows` が空）は
`token_begin + accepted` を直接使い、tree 経路だけ helper を通す。

```
mtp/mtp_drafter.cpp              spec_trim_kv_to_position / make_gdn_compact_view / make_verify_options 7 箇所
dflash2_spec_decoder.cpp         同上 + spec_loop_think_row 17 箇所
continuous_batcher.cpp           同上 3 箇所
```

## 4. 方式別に残したもの

| 項目 | 残した理由 |
|---|---|
| GDN conv / QSA / PLE の restore row | 方式ごとに `accepted` / `accepted + 1` / `walk.rows[accepted]` / `row_begin + …` と意味が異なる（G8-D 記録 §3） |
| N-gram の `exact_replay` 判定 | `SHELF_GDN_VERIFY_FP32` / chunked 条件は N-gram の verify 形状に依存 |
| DFlash2 chunk 境界の 2 段 restore | `history_row(prefix - 1u)` と `history_row(accepted)` の特殊経路 |
| MTP の `defer_state_store` 有無 | MTP は verify 時に live を書き、DFlash2 batch だけ defer する |

## 5. 実 checkpoint 実行

R9700、Qwen3.8-27B-EXL3-INT8-4bpw、prompt は既存の `/tmp/opencode/shelf-prompt.txt`。

### 通常 Decode（base）

```text
ARENA_USED_GB=30.983
KV_POOL_RESERVED_BYTES=18541969408
DECODE_TOKENS_PER_SEC=33.28
GENERATED_IDS=16362,32392,48,32392,50,759,52,21556,53,55,9763,15050,59,87197,62,63,
365,8635,442,529,70,840,71,57761,61354,587,616,49188,5391,11715,85,1207,23295,3994,
4654,10090,44576,92,93,221,221,221,221,221,221,221,221,221
```

### DFlash2 chain（`--dflash2-model-dir`）

```text
ARENA_USED_GB=30.685
KV_POOL_RESERVED_BYTES=15999172608
DECODE_TOKENS_PER_SEC=32.82
DFLASH2_FULL_ACCEPTS=0
DFLASH2_PARTIAL_ACCEPTS=5
DFLASH2_ACCEPTED_DRAFTS=1
GENERATED_IDS=（base と 48/48 一致）
```

### DFlash2 tree（`--dflash2-tree-extra 2`）

```text
DFLASH2_FULL_ACCEPTS=1
DFLASH2_PARTIAL_ACCEPTS=4
DFLASH2_ACCEPTED_DRAFTS=2
DFLASH2_FULL_ACCEPT_RATE=0.200
DECODE_TOKENS_PER_SEC=29.42
GENERATED_IDS=（base と 8/8 一致）
```

tree verify は `spec_loop_think_row` の `walk.rows[accepted]` 経路を通る。

### Online N-gram（`--ngram`）

```text
DECODE_TOKENS_PER_SEC=32.69
NGRAM_ROUNDS=14
NGRAM_HITS=0
NGRAM_ACCEPTED_DRAFTS=0
GENERATED_IDS=（base と完全一致）
```

この短い入力では suffix 一致が無く hit 0 になる。これは既存挙動であり、本変更は
commit 経路を変えていない。token 列は通常 Decode と一致した。

### MTP

`--mtp`（`--mtp-drafts 2` でも）は 27B の重みで arena が飽和し、起動時に
`arena capacity exceeded: capacity 30.98 GiB used 30.91 GiB requested 0.14 GiB` で
失敗した。VRAM 31.86 GiB の単一 GPU に MTP block を追加できないため、この構成は
**BLOCKED（VRAM 不足）** とする。MTP の commit 経路は `test_mtp_reserve` と
CPU 側 `test_qwen35_spec_verify` で検証した。

## 6. 検証

| 項目 | 結果 |
|---|---|
| incremental build | PASS（新規 warning なし） |
| `test_qwen35_spec_verify` | passed=236, failed=0 |
| spec / DFlash2 / MTP / N-gram（25 test） | 24 PASS / 1 skip（`test_dflash2_tp_e2e`、外部 checkpoint 不在） |
| `test_qwen35moe_spec_verify_rollback` | PASS |
| `test_prefix_cache`（432 checks）/ `test_prefix_cache_batcher` | PASS |
| `test_gdn_spec_history` / `test_qsa_spec_state_replay` | PASS |
| `test_mtp_reserve` / `test_online_ngram` | PASS |
| `test_architecture_boundaries` | passed=3254, failed=0 |
| CPU suite | 174 件中 1 skip、`test_fp8_kernel_spill_contract` は base でも失敗 |
| 実 checkpoint DFlash2 chain / tree | PASS（token 一致） |
| 実 checkpoint N-gram | PASS（token 一致、hit 0） |
| 実 checkpoint MTP | BLOCKED（VRAM 不足） |

## 7. 未検証

- MTP の実 checkpoint speculative 実行（VRAM 追加が必要な構成）。
- multi-request / mixed batch の実 checkpoint 実行。
- state commit 後の有効 state を逐次 Decode reference と比較する検証。
- cancel・部分失敗時の drain と resource 解放。
- G8-F（request lifecycle / prefix）、G8-G（境界・重複整理）、G8-H（受入）。
- Gate 5 failure injection、Gate 6-H 未検証項目、Gate 9。

## 8. 判定

方式別 commit caller は共通 primitive（KV trim、compact log view、verify options、
loop-think row）を経由するようになり、Looped state の row 計算の重複 3 箇所を削除した。
行 index が異なる restore 系は方式別に残した。
build、CPU / GPU spec 回帰、DFlash2 / N-gram の実 checkpoint 実行は PASS。
MTP 実 checkpoint は VRAM 不足で BLOCKED。G8-F 以降が残るため Gate 8 全体は
**未検証**。
