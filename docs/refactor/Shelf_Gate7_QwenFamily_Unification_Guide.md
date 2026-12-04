# Shelf Gate 7 — Qwen35 / Qwen4 / MoE の Family・Loader 統合

OpenCode 向け実施手順書 | Runtime Architecture Refactoring | Gate 7 / 10

## 0. 目的と前提

本書は `Shelf_Runtime_Architecture_Principles.md` に基づく Gate 7 の実施手順である。Gate 1〜5 で共通 Runtime を確立し、Gate 6 で `common/qwen_backbone` の演算構築部品を整備したことを前提に、Qwen35 Dense/MoE と Qwen4Exp/MoE をアーキテクチャ世代単位に再編する。

**最重要目標は、同じモデル構造について Config、tensor 名、weight mapping、Loader、validation、Lowering を二重実装しないこと。** 単なるファイル移動や namespace 改名では完了しない。Dense/MoE、checkpoint identity、weight encoding、parallel topology を独立した分類軸として扱う。

本書は元の `shelf-feature-qwen4-35b-fp8.zip`、AGENTS.md、CMake、既存テスト、上位設計文書と Gate 1〜6 の手順書に基づく。Gate 6 完了後のソースは未取得であるため、旧パス・型名は調査の起点とする。既に変更された API を復活させず、現在の正本に合わせる。

### 0.1 作業開始条件

- AGENTS.md と `docs/developer/architecture.md`、現行 capabilities、Gate 1〜6 の実施記録を読む。
- Gate 6 の component 正本、残存 hybrid 台帳、Graph/Program/State/Weight baseline を受領する。
- Gate 5 の family Runtime 廃止、Gate 3 の MemoryPlan、Gate 4 の LocalRuntime を再確認する。失われた機能や未解消の逆依存を無視しない。
- `<repo>/.worktrees/` 内の専用 worktree で、Gate 6 完了 commit を起点にする。既存変更を破棄しない。

### 0.2 禁止事項

- `qwen35` 自体の namespace/directory を改名する（AGENTS.md の明示制約）。
- Qwen4 Dense の未公開仕様を想像して config/loader/演算を追加する。新しい identity を allowlist へ推測登録する。
- FP8 / EXL3 / MXFP4 を family の区別として残す、または新設する。
- Qwen4Exp から Qwen4MoE を呼ぶなど、片方の具体 checkpoint 実装を他方の基底とする。
- 既存 unsupported 条件の緩和、量子化形式変換、TP/EP 通信順序・kernel・memory plan の変更。
- Runtime 内への family 判定の再導入、巨大な BaseModel/Config、毎トークンの仮想関数や `std::visit`。
- Gate 8 の投機推論方式間の統合を先行して行う。

## 1. 目標設計

### 1.1 ディレクトリ構造

```text
src/shelf/
├── models/
│   ├── common/
│   │   └── qwen_backbone/         # Gate 6の共有構築部品
│   ├── qwen35/
│   │   ├── model/                # config、layer、Dense FFN、Lowering
│   │   ├── weights/              # 共通checkpointとDense固有のmapping
│   │   └── moe/
│   │       ├── model/            # MoE config、router、FFN、組み合わせ差分
│   │       └── weights/          # expert mapping、分割規則、validation
│   ├── qwen4/
│   │   ├── model/                # Qwen4の構造、HC、QSA、PLEの接続
│   │   ├── weights/              # tensor names、loader、partition、validation
│   │   │   └── checkpoint/       # 必要な場合のみ、Exp/MoE契約差分
│   │   └── moe/
│   │       ├── model/            # Qwen4固有のMoE FFN
│   │       └── weights/          # expert schemaとloader接続
│   ├── loaded_model.cpp
│   ├── model_weights_factory.cpp
│   └── ...                       # 非Qwen family、既存接続層
├── runtime/
├── inference/
├── weights/                      # 物理encoding・grouped expert load機構
├── quantization/
└── kernels/
```

`include/shelf/` も同じ責務に従う。階層は例であり、数ファイルのために細分化を強制しない。family 内の `runtime/` は復活させない。`qwen35moe`、`qwen4exp`、`qwen4moe` は独立した production family としては廃止する。checkpoint の identity 文字列、外部設定名、既存テストの対象名は互換性維持のため残り得る。

### 1.2 Family と分類軸

| 軸 | 例 | 正本 / 解決時期 |
|---|---|---|
| アーキテクチャ | Qwen35, Qwen4 | config probe / model factory |
| FFN topology | Dense, Moe | `num_experts` と構造検証 / config load |
| checkpoint 契約 | qwen4_exp, qwen4_moe 等 | identity allowlist と checkpoint adapter |
| weight encoding | BF16, FP8, EXL3, MXFP4 | reader metadata / MatrixWeight / load planning |
| 分散実行 | Single, TP, EP, PP | 既存 topology / local definition / runtime |
| 機能・制約 | MTP, Looped, PLE, Offload 等 | 意味的な実行要件、既存対応条件 |

実装例（名前は候補であり、新型の追加を強制しない）:

```cpp
enum class ModelFamily { Qwen35, Qwen4, Plamo3, HunyuanDense, Inkling2 /* existing */ };
enum class FfnKind { Dense, Moe };
// Checkpoint契約の識別が必要な場合は上記とは別に保持する。
// Encodingは個々のMatrixWeight/reader metadataが正本。
```

FFN 構造と checkpoint の識別を enum 一つに押し込まない。`ModelFamily::Qwen4` は FP8 を意味しない。FFN の分岐は load/Lowering 時に解決し、GPU 実行時は既に確定した Program のみを使用する。

### 1.3 依存関係

```mermaid
flowchart TD
    F[Model factory / checkpoint probe] --> Q35[qwen35]
    F --> Q4[qwen4]
    Q35 --> B[common/qwen_backbone]
    Q4 --> B
    Q35 --> M35[qwen35/moe: FFN差分]
    Q4 --> M4[qwen4/moe: FFN差分]
    B --> G[中立 Graph / Weight / State 契約]
    M35 --> G
    M4 --> G
```

family 内の MoE module は家族内の基礎型・backbone を利用してよい。ただし family の全 loader/Factory を逆に参照して循環させない。CMake で分割する場合は `base/component -> ...` の低層契約と上位の構築 orchestration を区別する。qwen35 と qwen4 の直接 include/link は禁止。MoE の汎用 Expert Cache / EP 通信 / Grouped GEMM / codec は共通層。

## 2. G7-A — 棚卸しと互換性基準の固定

```bash
git status --short
git rev-parse HEAD
find src/shelf/models include/shelf/models -type f | sort
rg -n 'ModelFamily::|ModelClass::|probe_model_dir|read_declared_num_experts' src include tests tools
rg -n 'qwen35moe|qwen4exp|qwen4moe|qwen4_hybrid|qwen_hybrid' src include cmake tests tools docs
rg -n 'load_qwen4exp_rank|qwen4exp_rank_logical_names|validate_qwen4exp_rank|validate_qwen4exp_stage|rank_logical_names|validate_rank' src include tests
```

### 2.1 元 ZIP で確認した実装上の問題

| 対象 | 問題 |
|---|---|
| `model_weights_factory.h/.cpp` | `ModelFamily::Dense/Moe/Qwen4Exp/Qwen4Moe` がアーキテクチャ、FFN、checkpoint 選択を混在させる |
| `LoadedModelWeights` | 元 ZIP では Qwen4 rank 型を持たず、Qwen4 は別 rank load path に分岐 |
| `loaded_model.cpp`, `tp_rank_model.cpp`, `pipeline_stage_model.cpp`, `model_policy.cpp` | family の旧分類値で load/capability を解決。Gate 1〜5 の移行結果と照合する必要がある |
| `qwen35moe` | Dense と同じ `HybridLayerWeights` 等を共有するが別 family として配置 |
| `common/qwen4_hybrid/config.h` | `Qwen4TextConfig` が `MoeConfig ffn` を必須 member に持つ |
| `common/qwen4_hybrid/layer_lowering.cpp` | `emit_qwen4_layer()` が無条件に `emit_qwen4_moe()` を呼ぶ |
| `common/qwen4_hybrid/weights.h` | `Qwen4LayerWeights::mlp`、`Qwen4RankWeights` が MoE 固有の rank/host expert 情報を保持 |
| `qwen4exp_config.h` / `qwen4exp_weights.h` / `qwen4moe_weights.h` | 既に同じ Qwen4 Config/RankWeights に対する alias が多数ある |
| `qwen4exp_load.cpp` と `qwen4moe_load.cpp` | 共通 tensor 名・load/validate/partition の重複と encoding 固有の実装が混在 |

Gate 6 後に残る実ファイル・型へ読み替えて台帳にする。ファイルの source/header、namespace、CMake target、caller、owner、意味的な差分を一覧にする。

### 2.2 既存の入出力と互換性マトリクス

各 checkpoint について以下を記録する。Gate 0〜6 の結果を再利用する。

- root/text `model_type`、`architectures`、config topology、`num_experts`、各種 tensor 名、shape、encoding metadata、source の形式。
- Single / TP / EP / PP / PP×TP の実対応と拒否条件（実行経路・loader・capability ごと）。MTP split/only、private weights、Looped、QSA、PLE、CPU MoE、host expert offload、lm_head sharding/int8、CRC、tied embedding。
- 論理 tensor 名リスト（順序も保存）、partition range/stride/replication、expert global/local ID、重みの layout、pinned host bytes、reader の ownership、error status。
- Graph/WeightSlot/State/Program、Token/Logits/Layer trace、性能、KV 容量、VRAM、host allocation、startup の baseline。

未知または未検証を「対応」と扱わない。既存の不整合（loader が許可するが session は拒否する等）は区別し、本 Gate 中に黙って拡張しない。

**完了条件 G7-A:** 変更前の対象実装、重複箇所、差分、対応・拒否条件の一覧と再現可能な比較基準が揃う。

## 3. G7-B — Identity・Family・FFN の解決を分離

### 3.1 現行の identity 契約を保持する

元 ZIP の `common/qwen_hybrid/config.cpp` は root `model_type` を authority とする identity allowlist を持つ。内側の `text_config.model_type` だけで未知の wrapper を許可してはならない。allowlist は以下を含む。

```text
qwen3_5, qwen3_5_text, qwen3_5_qsa,
qwen3_5_moe, qwen3_5_moe_text,
qwen4_exp, qwen4_exp_text, qwen4_moe, qwen4_moe_text
```

これは元 ZIP の Qwen allowlist であり、Gate 1〜6 後の正本を確認する。未知 identity は tensor を開く前に `Status::unsupported` とする。非 Qwen の既存 probe も維持する。

`model_type` は互換性チェックと checkpoint 契約識別に使用してよいが、Dense/MoE の選択、GPU 実行、物理 encoding の代用には使わない。AGENTS.md の「identity で code path を選ばせない」は特に FFN topology と推論実行の禁止規則として守る。現行 probe の Qwen4Exp/MoE loader 選択は checkpoint 対応差分として必要な限り保存し、family や encoding 推定と混同しない。

### 3.2 Factory の解決フロー

1. 既存非 Qwen probe を実行し、対応 architecture を識別する（現行の順序・error を維持）。
2. Qwen の root identity gate を行う。unknown root + supported text_config も拒否。
3. 既存構造 probe を使用し、Qwen35 と Qwen4 のアーキテクチャを解決。元 ZIP の factory は `ple_layer_ids` と `hc_count` を見て Qwen4 reader を呼び、`declares_qwen4_structure()` は `ngram_size` も条件とする。現在の各呼び出しの条件を記録し、差を無言で統一しない。
4. `num_experts` で FFN topology を決め、各 family の config validator を通す。MoE を宣言する identity だが routed expert 構造が不正な場合、dense に fallback しない。
5. checkpoint schema と実 tensor metadata で loader strategy を選ぶ。明示の対応条件に反する形式は拒否。
6. model-specific Definition producer を呼ぶ。以後は Gate 2〜5 のモデル非依存契約を利用する。

Qwen4 の既存 `model_type == "qwen4_moe"` 分岐（元 `probe_model_dir()`）を機械的に `qwen4_moe_text` も同じ扱いに変えることはしない。両方の実際の対応条件を fixture と現行コードから確かめ、identity alias に不具合があれば独立修正として扱う。

### 3.3 分類型と caller の更新

- `ModelFamily` と残存 `ModelClass` を調査。意味が同じ型を複数残さず、アーキテクチャ識別の正本を一つにする。
- `FfnKind` は明示値または既存 variant の active alternative から導出する。同じ事実を別 field に重複保持し、不一致を許容しない。
- `LoadedModel` / `LoadedModelWeights` / rank/stage loader の Gate 5 の owner 契約は維持。単に variant に全型を追加して owner/loader の生成経路を増やさない。
- `ResolvedModelOptions` 等の capability は Gate 1 の意味的な要件を使用し、旧 family 値の bool 群に戻さない。表示名、model info、API、CLI、env、docs の既存互換性は保持。
- 元 ZIP の `SHELF_MOE_CPU` に対する Qwen4Exp 限定等は現行 capability の範囲を保つ。Family を一つにしたことを理由に FP8 CPU MoE を許可しない。

**完了条件 G7-B:** アーキテクチャ、FFN topology、checkpoint 契約、encoding の分類が独立しており、未知/不整合/未対応 checkpoint の tensor 読込前の拒否を維持。Runtime に新規 family 分岐がない。

## 4. G7-C — Qwen35 Dense / MoE の統合

### 4.1 移行元と配置

| 元 ZIP の配置 | 移行先の責務 |
|---|---|
| `qwen35/model/qwen35_config.h`, `qwen35_model.*` | qwen35/model（維持） |
| `qwen35/model/lower_to_primitives.*`, `looped_adapter.*` | qwen35/model（維持、共通 body を再利用） |
| `qwen35/weights/{model_weights,dense_ffn_weights,tensor_parallel_plan}.*` | qwen35/weights |
| `qwen35moe/model/{qwen35moe_config,qwen35moe_model,lower_to_primitives,tensor_parallel_context}.*` | qwen35/moe/model、共有部分は qwen35/model へ |
| `qwen35moe/weights/{moe_expert_load,moe_ffn_weights,moe_tensor_parallel_plan,moe_weight_plan,qwen35moe_model_load}.*` | qwen35/moe/weights、汎用 expert load 機構は weights へ |
| Gate 6 残存の Qwen 共通 hybrid body/geometry | 本当に共通なら backbone、Qwen35 固有なら qwen35/model または weights |
| 旧 qwen35/moe Runtime 部品 | Gate 5 の共通正本を参照。残存なら責務を再判定 |

`qwen35` の名前は保持し、MoE module は `shelf::qwen35::moe` などを候補とする。既存の `shelf::moe`（汎用 expert 管理）との名前衝突・ADL・qualified lookup を点検し、同名を曖昧にしない。

### 4.2 Config と weight owner

元実装は `QwenHybridTextConfig` と `Qwen35MoeTextConfig` が同じ hybrid geometry を基礎に、異なる `ffn` member を持つ。`Qwen35LayerWeights` と MoE layer weights は共通 hybrid body と専用 FFN を持つ。この明示的な型の違いは有用であり、強制的に全 weight を巨大な struct に統合する必要はない。

- 既存 Qwen35 共通 body の config/weights/partition/validation を一つの正本にする。
- Dense の `intermediate_size` と MoE の `num_experts`, `num_experts_per_tok`, `moe_intermediate_size`, `shared_expert_intermediate_size` を個別の validated structure として維持。variant か typed producer のうち既存実装に自然な方を選ぶ。
- 元 ZIP の MoE reader は `intermediate_size` の存在を不正として拒否する。Dense reader は `num_experts != 0` と routed-expert identity を拒否する。この制約とエラーを維持。将来の mixed layers のために検証を緩めない。
- 共通 part の load/validate は一つにする。Dense と MoE の FFN tensor 名/shape/quantized plane の違いは専用処理とする。MoE owner から空の Dense FFN、Dense owner から空の Expert Cache を生成しない。

### 4.3 Lowering と分割規則

元 ZIP の Dense `lower_qwen35_to_primitives()` と MoE の `lower_blocks()` / `emit_moe_ffn()` は、共通 attention/GDN と異なる FFN を構築している。

- 共通の input norm / attention / residual / head を Gate 6 の部品から組み立てる。slot/parameter binding、tap、trace、state index が一致する処理のみ共有する。
- FFN emit を load/lower 時に typed な関数または局所的な dispatch で選択する。必要なら共通 layer orchestration に FFN emit 関数を渡すが、汎用 `Transformer` / 巨大 callback framework は作らない。
- Dense gate/up/down と MoE router/top-k/shared expert/routed expert/combine の各演算を変更しない。MoE fusion、route freq、grouped layout、CPU/GPU への重み配置、TP/EP 通信の契約を維持する。
- MTP target/draft の各 Lowering と rank/shard、private weights、Looped の existing capability を維持。方式固有 lifecycle は Gate 8 へ。
- 既存の dense/moe TP plan の共有 body は統一し、expert axis の規則は MoE に残す。対応していない PP/TP/EP 組合せを受理しない。

**完了条件 G7-C:** Qwen35 の family が一つになり、MoE は配下の構造差分となる。旧 `qwen35moe` 独立実装/target は削除または必要な内部 target に再編済み。既存 Dense/MoE の Loader/Graph/Program/実行結果が一致する。

## 5. G7-D — Qwen4 family の単一化と Dense への備え

### 5.1 同一アーキテクチャとして統合する

元 ZIP では以下が既に共通型である。

```text
Qwen4TextConfig
Qwen4RankWeights / Qwen4LayerWeights
Qwen4AttentionWeights / Qwen4HyperConnectionWeights / Qwen4PleWeights
Qwen4MoeWeights / Qwen4MtpWeights
lower_qwen4_to_primitives() / lower_qwen4_mtp_to_primitives()
```

`qwen4exp` と `qwen4moe` の型はこれらの alias を持つ。正本を `shelf::qwen4` の model/weights/moe へ集約する。旧 namespace を丸ごと alias して互換実装を温存しない。実際の移行後の型名は必要最小限とする。

| 元 ZIP の配置 | 移行先 |
|---|---|
| `common/qwen4_hybrid/config.*` | qwen4/model/config。Gate 6 で抽出した hash/indexer geometry を使用 |
| `common/qwen4_hybrid/layer_lowering.*`, `lower_to_primitives.*` | qwen4/model |
| `common/qwen4_hybrid/weights.h` | qwen4/weights と qwen4/moe/weights に責務分離 |
| `common/qwen4_hybrid/moe_lowering.*` | qwen4/moe/model |
| `common/qwen4_hybrid/looped_adapter_types.h`, `qwen4exp/model/looped_adapter.*` | qwen4/model または対応する checkpoint mapping |
| `qwen4exp/model/qwen4exp_model.*`, `qwen4moe/model/qwen4moe_model.*` | 単一の qwen4 model producer、checkpoint 差分は限定した adapter |
| `qwen4exp/weights/qwen4exp_load.cpp`, `qwen4moe/weights/qwen4moe_load.cpp` | 共通 qwen4 Loader と encoding/schema 固有の小さな helper（次節） |
| `qwen4exp/weights/ple_table.*`, Gate 6 後に残る PLE loader | qwen4/weights の checkpoint adapter + backbone/ple の正本 |
| 旧 `runtime/`、`executor_footprint`、expert residency | Gate 1〜5 の正本を利用。残る family weight binding/provider のみ family に置く |

### 5.2 将来の Qwen4 Dense を阻害しない設計

実装上の問題は、Qwen4 が現時点で MoE しかサポートしないこと自体ではなく、Qwen4 の基礎構造が MoE を必須としていることにある。

- `Qwen4TextConfig::ffn` の MoE 固有 config validation を `qwen4/moe` に分離する。共通 Config は HC/QSA/PLE/GDN/attention と model geometry の解釈に専念。現在の公開 checkpoint は既存 MoE validation を必ず通す。
- `Qwen4LayerWeights::mlp` のような MoE 固有 member は MoE 構造に所属させる。HC/attention/PLE の body weight view と FFN weight view を分ける。必要なら明示した MoE layer/rank owner を使う。未実装 Dense の空の weight plane や dummy expert を生成しない。
- `emit_qwen4_layer()` の共通 layer 配線から無条件の `emit_qwen4_moe()` 呼び出しを切り出す。現在の MoE producer が FFN emit を選ぶ形にし、将来は別 FFN producer を追加できるようにする。load/Lowering 時の局所的な関数合成で十分。毎 layer の GPU hot path に dispatch を追加しない。
- grouped row shape、expert slot/route freq、Expert Cache、host offload の初期化と必要容量は MoE 構造の場合だけ生成する。Gate 3 の MemoryPlan は与えられた要求を処理するだけ。
- PLE → HC attention mix → GDN/QSA または MTP dense attention → HC apply → HC MLP mix → FFN → HC apply という元の order、独立 MLP hc_norm、final mixer、Looped/state を維持する。
- `dense_attention` は MTP の Attention path の指定であって、Dense FFN を意味しない。既存 MTP は引き続き現在の FFN を用いる。

**未公開 Qwen4 Dense は未対応のまま** とする。未知 identity の追加、Dense config validation、Dense FFN の weight 名や shape の推測、機能の広告は禁止。将来の拡張点が FFN producer に限定されることを、component-only fixture や dependency test で示す。偽の Qwen4 Dense checkpoint を production が受理する必要はない。

**完了条件 G7-D:** Qwen4 architecture の Config、body weights、Layer/Model Lowering の正本が一つ。既存 MoE validation と性能が維持され、基礎演算構築が MoE 専用設定を直接要求しない。

## 6. G7-E — Qwen4 Loader の重複解消（本 Gate の中心）

### 6.1 現状と抽出順序

元 ZIP の `qwen4exp/weights/qwen4exp_load.cpp` は約 2,158 行、`qwen4moe/weights/qwen4moe_load.cpp` は約 1,077 行。両者は同じ `QuantizedModelReader`、`MatrixWeight`、共通 rank weights を利用し、多数の tensor 名・load/validate helper を重複している。一方で routed expert の物理 encoding、host/CPU 処理、lm_head shard、TP/EP/PP の対応範囲に実際の差がある。全体を単純に片方へ吸収してはいけない。

以下の順に、共通処理を一つずつ抽出し、両方の呼び出し元を差し替えてから重複を削除する。旧 loader をコピーした第三の loader を作らない。

| 順序 | 共通化対象（元 ZIP の関数） | 最初に維持・比較するもの |
|---|---|---|
| 1 | `layer_prefix`, `hyper_names`, `attention_names`, `moe_names`, `ple_names`, `mtp_names` | 名称・順序・expert範囲・MTP名 |
| 2 | `load_matrix`, `load_small`, `load_hyper`, `load_mixer`, `load_attention`, `load_ple`, `load_shared_moe` | dtype、partition options、slot、stream、エラー |
| 3 | `build_tp_plan`, `rank_logical_names` / `qwen4exp_rank_logical_names` | TP/EP/PP、lm_head、MTPの差分 |
| 4 | `expect_matrix`, `expect_tensor_1d`, `expect_conv`, `expect_hyper`, `expect_experts` | 物理encoding検査とshape検査の分離 |
| 5 | `load_rank` / `load_qwen4exp_rank`, `load_mtp`, `load_moe` | 1つの共通 orchestration、方式固有hook |
| 6 | resident bytes / EXL3 shape / residency descriptor の重複 | Gate 3 の計画と実割当の一致 |

### 6.2 Tensor names と checkpoint mapping

元コードの両 Loader の `hyper_names` / `attention_names` / `moe_names` / `ple_names` は実際に同じ logical name 群を生成する。例えば `linear_attn.in_proj_qkv.weight`、`self_attn.indexer.index_qk_proj.weight`、`mlp.experts.<id>.gate_proj.weight`、`ple.key_proj.weight` など。

- Qwen4 の logical schema を一つにする。既存の `rank_logical_names` の集約順序、stage first/last、MTP only/split、local expert の start/count を維持する。
- 物理 checkpoint が grouped expert tensor を per-expert logical names に展開する場合は既存 reader の変換を利用。logical name と物理ファイル名を混同しない。
- schema が同一なら Exp/MoE adapter で名前表を二重に定義しない。異なる必須 tensor/manifest/format 制約のみ adapter に残す。
- Tensor 名一覧生成と実 load の名前が食い違わないように同じ helper を呼ぶ。大規模 schema DSL を新設する必要はない。

### 6.3 重みロードの共通 orchestration

```mermaid
flowchart TD
    C[Validated Qwen4 Config + checkpoint contract] --> P[rank/stage/FFN weight plan]
    P --> R[既存 QuantizedModelReader]
    R --> B[共通 body / HC / attention / PLE / head / MTP mapping]
    R --> X[MoE expert logical schema]
    X --> E[Encoding-specific load / packing]
    B --> W[同じQwen4 weight owner]
    E --> W
    W --> V[共通形状検証 + encoding固有検証]
    V --> D[Gate 2 Definition producer]
```

- Config と load options を最初に正規化し、rank/stage/FFN の必要論理 tensor と partition plan を決定。既存 `WeightLoadOptions`、`TensorPartitionPlan`、reader、arena、stream、owner を利用。
- 共通 body の embedding、lm_head、mixer、attention、PLE、shared expert を一度だけ実装する。
- MTP only/split、rank 0 の whole draft、全 rank split draft、first/last stage の条件を既存コードと一致させる。
- `load_rank` / `load_qwen4exp_rank` の orchestration が共通化されたら各旧入口を共通入口へ切り替えて削除。Gate 5 の LocalRuntime は触らない。
- `load_matrix` / `load_small`、alloc/copy helper の汎用部分は既存 `weights`/core 正本に寄せる。async copy の lifetime、pinned staging、stream synchronization、failure status を保つ。

### 6.4 Expert encoding 固有の処理

元 ZIP の Exp loader は `load_mxfp4_expert_matrix()`、`load_expert_matrix_tp()`、`load_expert_matrix()` に EXL3/MXFP4 の grouped plane と host expert 処理を持つ。MoE loader は `load_fp8_expert_matrix()` に FP8 block scale の grouped plane を持つ。

これらは物理 encoding 固有の処理であり、Qwen4 のアーキテクチャとは独立である。

- 既存の grouped `MatrixWeight`、EXL3/MXFP4/FP8 reader/loader API を利用し、同じ物理処理が他 family にある場合は `weights` / `quantization` の正本へ抽出。
- Expert 名、global/local expert range、router/shared FFN、projection shape の決定は `qwen4/moe/weights` に残す。汎用 encoding loader は解決済みの tensor view/partition/range を受け取る。
- EXL3 mul24 marker/bitrate/alignment/trellis/suh/svh、MXFP4 block/preshuffle/row_ref、FP8 E4M3 128×128 block scale（現行実装の layout）、stride、padding、expert packing 順序の既存制約を保持。
- encoding は reader metadata / MatrixWeight を正本とする。checkpoint adapter の対応制約も検証し、未対応 encoding を黙って変換したり、既存の拒否を解除したりしない。
- CPU MoE の AVX2/FMA/F16C、Single GPU、対象 EXL3 bitrate 条件、host offload の pinned host と cold/hot slot mapping、Expert Cache の update 条件を維持。FP8/MXFP4 の新規 offload 対応を追加しない。
- loader は config/weights の生成時に必要な分岐だけを行う。kernel selector や実行時の family 名分岐を追加しない。

### 6.5 LoadOptions / TP plan / Validation の重要な差分

元 ZIP では `Qwen4LoadOptions` と `qwen4moe::LoadOptions` が別に存在する。重複する rank/stage/CRC/MTP/lm_head の値を同じ契約にしつつ、以下の差を保存する。

| 項目 | Exp 側の元実装 | MoE 側の元実装 / 注意 |
|---|---|---|
| EP size | default 0 を 1 に正規化 | default 1（0 も 1 に正規化）。ep_enabled の意味も確認 |
| Routed expert TP / backbone TP | 別の size/rank を持つ | 同様。EP が backbone TP を担う構成の意味を保つ |
| LM head | quantized metadata で shard 可否を調査 | 元 load path は replicated head を指定。統合で勝手に shard しない |
| Host experts | `moe_host_experts` と pinned host 支援 | 元 FP8 options に同じ機能なし。設定された場合の既存拒否・対応を維持 |
| CPU MoE | `SHELF_MOE_CPU` と CPU/encoding 制限 | 元接続層の対応範囲を拡大しない |
| Stage / MTP | stage/TP/MTP の明示的な拒否・範囲検証 | 元 loader と session の条件差を確認。厳しい方へ無言で変更しない |
| Vision | Exp options に `load_vision` が存在 | 未実装 vision を受理しない。現行動作を確認 |
| Validation | `validate_qwen4exp_rank` / `validate_qwen4exp_stage` | `validate_rank`。stage の欠けた重みを full rank として検査しない |

`build_tp_plan()` の共通 body projection と local expert partition は、差分パラメータを現行 topology から明示的に解決して抽出する。`num_experts % ep_size`、TP サイズ 1/2/4、rank range、divisibility、alignment、QSA indexer replication、shared expert、backbone TP、MTP split の検査を残す。Encoding 固有の align を architecture 規則として共通化しない。

Validation は共通の logical shape/semantic checks と encoding-specific physical checks に分離する。`experts` の合計、global/local range、host planes、row/batch stride、scale/marker/row_ref、resident bytes、embedding/final/mtp/stage presence を全て検証。既存 validation の片方を削除する前に、両方の成功・失敗ケースを fixture で比較する。

**完了条件 G7-E:** Qwen4 body logical schema、weight mapping、rank load orchestration、共通 validation、共通 TP 計画の正本が一つになっている。残る checkpoint/encoding 差分は個別の責務として説明可能。load names、partition、weight binding、allocation、error、既存性能が維持され、実装の重複削減が確認できる。

## 7. G7-F — Factory、所有権、残存旧ディレクトリの整理

- Gate 5 の Definition producer / local weight owner を新 family から利用し、`LoadedModel`、rank/stage adapter、model factory、model_info、model_policy、CLI、tools、benchmark の呼び出しを更新。
- `common/qwen_hybrid` / `common/qwen4_hybrid` の Gate 6 台帳の残留ファイルを全て処置する。共有構築部品は `qwen_backbone`、family 固有配線は新 family、汎用機構は既存共通層へ。旧 hybrid の実装・wrapper・target を削除。
- 旧 `qwen35moe/`、`qwen4exp/`、`qwen4moe/` 配下に production の forwarding header や alias-only translation unit を残さない。外部互換が必要な API が実在する場合に限り、理由・scope・削除予定を記録し、最小限の boundary adapter とする。
- PLE table/provider、expert residency descriptor、Looped adapter、MTP/target weight、stage rank ownership、pinned host の寿命、prefix restore、after_batch hook を既存契約のまま保持。
- 外部 checkpoint identity、disk format、CLI flag、環境変数、API の公開 model 名を内部ディレクトリ改名に巻き込まない。旧名を検索して一律置換しない。
- `AGENTS.md` の qwen35 名維持、identity、num_experts、性能優先、未対応仕様の先行実装禁止を保持し、新 family 構成を明記。`docs/developer/{architecture,qwen35,qwen35moe,qwen4exp,multi-gpu,mtp,quantization}.md` 等のリンクと実態を更新する。既存 docs の互換リンクが必要なら残す。

**完了条件 G7-F:** 旧 family と hybrid の不要な production ソースが残らず、新 family から共通 Runtime の正本までの生成経路が一本化されたままである。

## 8. G7-G — CMake とアーキテクチャ境界の強制

元 ZIP の `cmake/targets.cmake` には `shelf_qwen_hybrid`、`shelf_qwen4_hybrid`、`shelf_qwen35`、`shelf_qwen35moe`、`shelf_qwen4exp`、`shelf_qwen4moe`、`shelf_qwen35_runtime` の依存がある。Gate 5/6 後の現行 target を正本にする。

- qwen35、qwen4、qwen_backbone の source list を整理。MoE を内部 target に分割する場合は本当に必要な場合だけとし、独立 family に戻さない。不要 target の PUBLIC link、旧 source 登録、古い test link を削除。
- 同一 source を複数 target に登録しない。`shelf_models` / engine のモデル選択層からのみ具体 family に接続し、下位の runtime/inference/kernels/weights に逆依存がない。
- `tests/unit/test_architecture_boundaries.cpp` を新構造に合わせる。元テストは `qwen35` と `qwen35moe` の相互依存禁止、両者が `shelf_qwen_hybrid` を link すること、特定の directory/文字列を scan する規則を持つ。これを新 family/moe の責務に沿う実際の include graph / CMake target graph の検証へ変更する。
- qwen35 と qwen4 の相互依存禁止、backbone から具体 family への依存禁止、family/runtime 復活禁止、旧独立 family と hybrid への production 依存禁止、モデル非依存層からの逆依存禁止を検査。
- 旧 checkpoint 名や test 名が存在するだけで失敗としない。許容する文字列の意味と場所（identity allowlist/adapter/fixture/display）を限定。旧名の禁止検査を無条件に削除するのではなく新たな実質的制約で置き換える。
- MoE module 内の依存を例外として許可しても family 全体を共通層へリンクしてはならない。全体 target に循環がないことを確認。

**完了条件 G7-G:** clean build、全 test 登録、target/include の直接・間接依存監査が成功し、設計違反が自動検出できる。

## 9. G7-H — テストと性能受入

### 9.1 ビルド手順

Gate 6 と同一条件で正式 build、Release、gfx1201、ROCm、HIP Graph を使用。例:

```bash
cmake -S . -B build-gate7 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSHELF_ROCM_ROOT="$(rocm-sdk path --root)" \
  -DCMAKE_PREFIX_PATH="$(rocm-sdk path --cmake)" \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT="$(rocm-sdk path --root)" \
  -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DSHELF_BUILD_TESTS=ON
cmake --build build-gate7 --parallel
ctest --test-dir build-gate7 -N
ctest --test-dir build-gate7 -L '^cpu$' --output-on-failure
ctest --test-dir build-gate7 -R '^test_architecture_boundaries$' --output-on-failure
```

clean build で旧 object/header がなくても成功することを確認。GPU test は既存の resource 管理に従う。実際の登録名は `cmake/tests.cmake` と `ctest -N` で確認。

### 9.2 重点既存テスト（元 ZIP の登録名）

| 分類 | テスト |
|---|---|
| Config / identity | `test_model_identity`, `test_qwen35_config_tie`, `test_qwen35_rope_profile`, `test_architecture_boundaries` |
| Qwen35 Dense | `test_qwen35_lowering_contract`, `test_qwen35_tensor_parallel_plan`, `test_qwen35_tp_context`, `test_qwen35_pipeline_stage`, `test_qwen35_pipeline_lowering`, `test_qwen35_tp_weight_load`, `test_qwen35_tp_execution`, `test_qwen35_tp_e2e` |
| Qwen35 MoE | `test_qwen35moe_model_load`, `test_qwen35moe_model_load_real`, `test_qwen35moe_tensor_parallel_plan`, `test_qwen35moe_lowering`, `test_qwen35moe_executor`, `test_qwen35moe_exl3`, `test_qwen35moe_tp_execution`, `test_qwen35moe_rows_parity`, `test_qwen35moe_decode_fusion` |
| Qwen4 | `test_qwen4exp_load`, `test_qwen4moe_load`, `test_qwen4moe_fp8_grouped`, `test_qwen4moe_embedding`, `test_qwen4exp_lower`, `test_qwen4exp_layer`, `test_qwen4exp_gdn_gate`, `test_qwen4exp_hyper_site`, `test_qwen4exp_qsa_layer`, `test_qwen4exp_ple_site`, `test_qwen4exp_ple_prefetch`, `test_qwen4exp_ngram` |
| Spec / Loop / Cache | `test_qwen35_mtp_lowering`, `test_qwen35_mtp_weight_load`, `test_qwen4exp_mtp`, `test_mtp_parity`, `test_mtp_parity_tp2`, `test_looped_qwen_contract`, `test_looped_qwen4exp_contract`, `test_qwen35moe_spec_verify_rollback`, `test_dflash2_tp_e2e`, `test_prefix_cache_batcher` |
| 共通 Runtime / 非Qwen | `test_weight_slot_validation`, `test_plamo3_lowering`, `test_hunyuan_dense_config`, `test_hunyuan_dense_lowering`, Gate 1〜6 の memory/lifecycle/ownership/graph parity テスト |

既存 test の削除・緩和を禁止。名称の変更が必要なら対応表を作成。既存 fixture を再利用する。

### 9.3 必須の追加・強化テスト

| 観点 | 合格条件 |
|---|---|
| Identity | root allowlist、未知 wrapper、内側のみ既知、MoE identity で experts 欠落を拒否。tensor open 前に判定 |
| 分類 | Qwen35 Dense/MoE は同 family/別 FFN、Qwen4Exp/MoE は同 family/別 checkpoint 契約。encoding は別軸 |
| 未公開 Dense | 未知 Qwen4 Dense を受理・広告しない。共通 HC/GDN/QSA/PLE 部品は MoE config なしで構築可能 |
| Logical names | 変更前後で rank/stage/MTP/EP ごとの name list が一致。expert begin/end と順序を保持 |
| Partition | tensor range/offset/local shape、replication、LM head、shared expert、MTP split と invalid TP/EP を保持 |
| Encoding | EXL3/MXFP4/FP8 の codes/scale/marker/row_ref/stride/packing、alignment と invalid metadata の拒否を保持 |
| Weight owner | pinned host、cold/hot experts、PLE table、tied embedding、rank/stage lifetime、partial failure 時解放を維持 |
| Lowering | Graph/Program/State/Weight slot/trace/tap、Qwen4 MTP dense attention、MoE fusion、Looped parity |
| Unsupported | 元の各 loader/capability の拒否マトリクスを維持。対応していない Qwen4 Dense/CPU FP8/parallel 等を新たに受理しない |
| 依存境界 | 旧 family/hybrid の production 依存なし。兄弟 family の直接/間接依存なし。共通 Runtime の逆依存なし |

### 9.4 実モデル・性能検証

Gate 0/6 と同一 checkpoint/encoding/topology/clock/seed/入力/context/batch/spec で、既存対応の Qwen35 Dense（QSA 含む）、Qwen35 MoE、Qwen4Exp（EXL3/MXFP4 等）、Qwen4MoE（FP8）を比較する。実際に対応済みの組合せのみを測定し、対応外を未測定と混同しない。非 Qwen も共通 Runtime の回帰を確認する。

測定: Token/Logits/Layer trace、State/Commit/Rollback、loader logical names/bytes/metadata、model load/compile 時間、VRAM resident/peak、host pinned/PLE cache/expert bytes、KV pages/slots、Prefill/Decode/Verify tok/s、TTFT、launch 数、同期、通信、copy。Gate 6 までの baseline と比較し、特に loader 統合で余計な tensor read/copy/format 変換や host cache 複製がないことを確認する。

性能劣化ゼロを目標にし、Gate 0〜6 の測定ばらつきと要調査閾値を維持する。ビルド・GPU・checkpoint 不足による未検証を PASS としない。既存不具合の修正は独立 commit にし、再現テストと差分を記録する。

## 10. コミットと成果物

| 工程 | 推奨コミット |
|---|---|
| G7-A | inventory、互換性・重複台帳、baseline |
| G7-B | family/FFN/checkpoint 分類の独立化、identity fixture |
| G7-C | qwen35/moe への移行、共通 body と FFN の分離 |
| G7-D | qwen4 単一 architecture、MoE 固有の config/weight/lower の分離 |
| G7-E | logical names、body loader、plan/validate、encoding helper、orchestration の順に複数 commit |
| G7-F | Factory/caller/owner/旧ディレクトリ・docs の整理 |
| G7-G | CMake、architecture boundaries、clean build |
| G7-H | 回帰、性能・コード重複削減の結果 |

各小工程は独立してレビュー可能な commit とする。file move とロジック抽出を分け、`git diff --stat -M`、`git diff --numstat -M` 等で production/test/docs を区別する。行数だけで成功としない。旧関数と新正本の対応、呼出し元の削減、共通化前後の重複を示す。削除した LOC と同数の forwarding/adapter を追加するだけでは目的未達。

```text
# Gate 7 実施結果
- base / final commit:
- Family / FFN / Checkpoint / Encoding の正本と解決順序:
- Qwen35 の共通 body / Dense / MoE producer:
- Qwen4 の共通 Config / Layer / Weight owner / Loader:
- Exp/MoE schema・encoding固有差分と維持した拒否条件:
- logical names / partition / weight metadata / validation parity:
- 消した重複関数・alias・source・targetと残存例外:
- production LOC 純増減（移動/test/docsと分離）:
- include / CMake / clean build:
- CPU/GPU correctness、performance、VRAM/host、startup:
- 未検証・unsupported・独立不具合修正:
- Gate 8への引継ぎ:
- 判定: PASS / FAIL / 未検証
```

### 最終チェックリスト

- [ ] アーキテクチャ family は qwen35 と qwen4。MoE は各 family 配下の構造差分。
- [ ] `qwen35` の名前を維持。旧 qwen35moe/qwen4exp/qwen4moe 独立 family の production 実装を廃止。
- [ ] qwen_backbone は両世代共通の部品。旧 hybrid の残留台帳は解消済み。
- [ ] checkpoint identity と FFN topology、encoding、parallel の分類が独立し、既存の拒否条件を維持。
- [ ] Qwen4 Config/Lowering/body mapping/Loader の正本が一つ。Exp/MoE の実際の物理・schema 差分だけが残る。
- [ ] Qwen4 の MoE 固有情報は MoE module に隔離され、将来 Dense FFN の追加を阻害しない。未公開 Dense の実装/受理なし。
- [ ] 既存の TP/EP/PP、MTP、QSA、PLE、HC、Looped、offload、prefix/cache、private weights の動作・capability を維持。
- [ ] Runtime/MemoryPlan/LocalRuntime の正本を再実装していない。新規ホットパス family 分岐なし。
- [ ] 重複する名前表、load/validate/plan の実装を実際に削除した。未使用 alias/forwarding を増やしていない。
- [ ] clean build、依存テスト、既存 correctness、性能・メモリ検証が完了。skip/未検証を PASS にしていない。

## 11. Gate 8 への引継ぎ

Gate 7 の完了によって、Qwen 系のモデル追加は原則として family の config、checkpoint mapping、演算構成、必要な FFN 差分の実装に限定される。

Gate 8 には MTP/DFlash2/N-gram 等の proposal/verify/commit/rollback の現在の正本、補助 Executor、target tap、QSA/GDN/PLE/Looped state、rank/stage owner、対応 matrix、既存高速経路の契約を引き渡す。Gate 7 ではモデル定義と weight mapping の整理だけを行い、投機推論アルゴリズムを変更しない。

**Family は構造を定義する。Checkpoint adapter は保存形式を解釈する。Encoding loader は物理表現を扱う。Runtime はモデルを知らずに実行する。** この境界を今後のモデル追加でも維持する。
