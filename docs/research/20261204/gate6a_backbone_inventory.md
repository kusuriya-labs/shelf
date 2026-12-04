# Gate 6-A 棚卸し — Qwen backbone 部品の現状

- 実施日: 2026-12-04
- 基点 commit: `17e2ead8`（Gate 5 受入記録）
- 状態: 調査のみ。コード移動は未実施。

## 1. 現在の共通部品

### 1.1 `shelf::qwen_hybrid`

| ファイル | 現在の責務 | Gate 6 の候補 |
|---|---|---|
| `gdn_geometry.h` / `gdn_lowering.h` / `gdn_state_layout.h` | GDN の geometry、演算構築、state layout | `qwen_backbone/gdn` |
| `attention_geometry.h` / `attention_lowering.h` | full attention の Q/K/V/O、RoPE 配線、geometry | `qwen_backbone/gated_attention` |
| `rope_profile.h` / `rope_profile.cpp` | RoPE 設定の解釈 | `qwen_backbone/rope` |
| `qsa_indexer_lowering.h` | QSA indexer の QK、pool、Top-K | `qwen_backbone/qsa` |
| `block_lowering.h` / `head_lowering.h` / `emitter.h` | Qwen block / head の primitive emit | 共有 block / head |
| `layer_weights.h` / `model_weights.h` / `weight_slot.h` / `weight_validation.h` | weight 型と binding | 共有 weight view |
| `weight_loader.h` / `tensor_partition.h` | checkpoint 読み取り、partition | 共有 checkpoint helper |
| `config.h` / `text_config.h` / `geometry_check.h` | 共通 config と geometry 検証 | 共有 config（Gate 7 で family config と分離） |
| `looped_adapter_io.h` | loop adapter の I/O | 共有 loop adapter |
| `mtp_draft_geometry.h` | MTP draft geometry | Gate 8 まで現状維持 |
| `tensor_parallel_context.h` | rank local context | 共有 TP context |

### 1.2 `shelf::qwen4_hybrid`

| ファイル | 現在の責務 | Gate 6 の候補 |
|---|---|---|
| `hyper_connection_lowering.h` / `.cpp` | Mix / Apply / Final mix の primitive 構築 | `qwen_backbone/hyper_connection` |
| `qsa_lowering.h` / `.cpp` | Qwen4 の QSA layer 構築 | `qwen_backbone/qsa` |
| `ple_input.h` / `.cpp` | PLE external input / restore | `qwen_backbone/ple`（移動済み） |
| `ple_lowering.h` / `.cpp` | PLE site / gather | `qwen_backbone/ple`（移動済み） |
| `ple_table.h` / `.cpp` | PLE table の形式と読み取り | `qwen_backbone/ple`（移動済み、`PleGeometry` 入力へ変更） |
| `layer_lowering.h` / `.cpp` / `lower_to_primitives.h` / `.cpp` | Qwen4 layer / model 全体の lowering | Gate 7 まで Qwen4 family 側に残す |
| `moe_lowering.h` / `.cpp` | grouped expert FFN | Gate 7 まで family 側 |
| `config.h` / `weights.h` / `expert_residency.h` / `looped_adapter_types.h` | Qwen4 固有 config / rank weights / expert 配置 | Gate 7 まで family 側 |
| `executor_footprint.h` / `.cpp` | MTP / expert の予約見積もり | Gate 3 / 8 の正本と照合して整理 |

## 2. 依存の現状

`qwen4_hybrid` は次の `qwen_hybrid` 部品を直接参照している。

```text
emitter.h
attention_lowering.h
gdn_lowering.h
head_lowering.h
qsa_indexer_lowering.h
weight_slot.h
looped_adapter_io.h
config.h
```

Gate 6 では、このうち GDN / attention / RoPE / QSA を `qwen_backbone` の
部品へ移し、`qwen4_hybrid` が `qwen_hybrid` 全体ではなく部品だけを参照する形にする。
`qwen4exp` / `qwen4moe` は `qwen4_hybrid` の config / weights / lowering /
PLE table / expert residency を参照しており、これは Gate 7 の統合対象として残す。

## 3. Gate 6 で必要な判断

1. `qwen_backbone` の namespace を `shelf::qwen_backbone` にするか、
   既存 `shelf::qwen_hybrid` を維持してディレクトリだけ整理するか。
   現在 `qwen_hybrid` を参照するファイルは 130 件、`qwen4_hybrid` は 54 件あり、
   namespace rename は include と型名の広範な変更になる。
2. GDN / attention / RoPE の API を `QwenHybridConfig` 依存から外せるか。
   現状は `config.h` の共通 config を直接参照している。
3. QSA を `qwen_hybrid/qsa_indexer_lowering` と `qwen4_hybrid/qsa_lowering` の
   2 実装から 1 つの部品へまとめられるか。Qwen35 QSA と Qwen4 QSA の
   layer geometry / indexer 差分を先に台帳化する必要がある。
4. PLE の table 形式（FP8 shard / n-gram codebook）を backbone に置くか、
   checkpoint format として `weights` / `quantization` 側に残すか。
5. `block_lowering` / `head_lowering` が family の FFN 形をどこまで知るか。
   現在は FFN を family が emit する契約なので、その境界を維持する。

## 4. 未実施

- `common/qwen_backbone` の新設とファイル移動。
- namespace の変更。
- `qwen4_hybrid` から `qwen_backbone` への依存張り替え。
- CMake target の再編。
- Gate 6 の境界テスト追加と実 checkpoint 比較。

Gate 6 はコード移動を伴うため、Gate 5 の未検証項目（EP / TP=4 / Qwen4 実 checkpoint /
性能）を閉じた後に着手するのが安全である。
