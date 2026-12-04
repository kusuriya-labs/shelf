# Shelf Gate 6 — Qwen 共通 Backbone の確立

OpenCode 向け実施手順書 | Runtime Architecture Refactoring | Gate 6 / 10

## 0. 目的と適用範囲

本書は `Shelf_Runtime_Architecture_Principles.md` の Gate 6 を具体化する。Gate 1〜5 を完了した共通 Runtime 上に、Qwen 系で利用するアーキテクチャ部品の正本を確立する。目的はファイルの移動ではなく、**GDN / GatedAttention / RoPE / QSA / PLE / HyperConnection の演算構築を部品単位で共有し、各 family がその組み合わせだけを所有する状態**にすること。

基準資料は添付された `shelf-feature-qwen4-35b-fp8.zip` のソース、ヘッダ、CMake、AGENTS.md、既存テスト、および上位方針・Gate 1〜5 の手順書。以下のパス・型・行為は元 ZIP で確認したものを示す。Gate 5 完了後の実装は本書作成時点で未取得であるため、最初に現在の正本と照合する。既に解消済みの依存や旧型を復活させない。

### 0.1 作業前に読むもの

- `AGENTS.md` と `docs/developer/architecture.md`、現行 capabilities・性能文書。
- `Shelf_Runtime_Architecture_Principles.md`。
- Gate 1〜5 の手順書と実施記録。特に Gate 1 の中立契約、Gate 2 の Definition、Gate 3 の MemoryPlan、Gate 4 の LocalRuntime、Gate 5 の family runtime 廃止結果。
- 現行の `cmake/targets.cmake`、`cmake/tests.cmake`、`tests/unit/test_architecture_boundaries.cpp`。

専用 worktree (`<repo>/.worktrees/`) で作業する。ユーザーの既存変更を破棄・上書きしない。元 ZIP に戻して作業するのではなく、Gate 5 の完了 commit を基点とする。Gate 5 が未完了なら不足を記録し、Gate 6 の完了とはしない。

### 0.2 本 Gate で行わないこと

- Qwen35 Dense/MoE、Qwen4Exp/MoE の family identity、factory、loader 全体の統合（Gate 7）。
- Qwen4 Dense の推測実装、対応モデルの拡大、既存 unsupported 条件の緩和。
- GDN/QSA/PLE の新アルゴリズム、量子化形式変更、Kernel 再設計、メモリ計画変更。
- Runtime に Qwen 固有設定を戻すこと、第二の Runtime / Graph IR / Executor の導入。
- MTP/DFlash2 の proposal/verify/rollback の統合（Gate 8）。

## 1. 最終設計と責務

### 1.1 目標構成

```text
src/shelf/models/
├── common/
│   └── qwen_backbone/
│       ├── gdn/                    # Qwen方式のGDN構築
│       ├── gated_attention/        # Qwen方式のGatedAttention構築
│       ├── rope/                   # QwenのRoPE設定・適用契約
│       ├── qsa/                    # Indexer、SparseAttention接続
│       ├── ple/                    # Hash/Gather/PLE site構築
│       ├── hyper_connection/       # Mix/Apply/Final mix等の構築
│       └── ...                     # 実在する共有部品に限る
├── qwen35/                         # 現行family名を保持
├── qwen35moe/                      # Gate 7でqwen35/moeに統合
├── qwen4exp/                       # Gate 7でqwen4へ統合
└── qwen4moe/                       # Gate 7でqwen4/moeへ統合
```

`include/shelf/models/` も同じ責務・名前空間に対応させる。小さな実装のために空のディレクトリや形式的な facade を作らない。部品間で既存の正本を直接参照する。

Gate 6 終了時点では `common/qwen4_hybrid` のうち全体 Config、Layer、RankWeights、MTP 構成等の family 固有部分が残っていてよい。これらは Gate 7 の移行元として明示し、backbone に入れない。Gate 6 で安全に移せる共有部品は移行し、同じ実装のコピーを残さない。`common/qwen_hybrid` の残留物も同様に台帳化し、Gate 7 までの期限を付ける。最終状態で旧 hybrid ディレクトリを恒久的に残すことは認めない。

### 1.2 所有者の判定

| 責務 | 正本 |
|---|---|
| Qwen GDN の演算順序、gate、QKV 構築 | qwen_backbone/gdn |
| Qwen GatedAttention の Q/K/V/O、gate、RoPE 配線 | qwen_backbone/gated_attention |
| Qwen 固有 RoPE 設定の解釈と適用規則 | qwen_backbone/rope または family checkpoint |
| Indexer の QK 構築、pool/norm、Top-K bitmap の接続 | qwen_backbone/qsa |
| PLE の hash/head table 契約・site の数学構成 | qwen_backbone/ple |
| HyperConnection の mix/apply 構成 | qwen_backbone/hyper_connection |
| どの部品を、どの層に、どの順序で適用するか | 各 family/model |
| checkpoint の tensor 名、必須項目、layout の対応付け | family/weights または実証済みの Qwen 共通 checkpoint helper |
| MatrixWeight、物理形式の decode、copy、partition の実施 | weights / quantization |
| メモリ計画、Pool、状態の commit/rollback、hook の実行 | runtime / inference |
| HIP/CPU の演算実装、Kernel 選択、fusion | kernels / inference / runtime compiler |

「Qwen だけが利用する」という理由だけでは backbone に入れない。モデル非依存の機構は既存の共通層の正本を参照する。逆に GDN や PLE の数式・演算順序を共有するために汎用 Runtime がその family を知ることも禁止する。

### 1.3 依存規則

```mermaid
flowchart TD
    A[qwen35 Dense / MoE] --> B[qwen_backbone]
    C[qwen4 Exp / MoE] --> B
    B --> D[既存 Graph / Emitter / Weight / State 契約]
    A --> D
    C --> D
    D --> E[共通 Runtime / Inference / Kernels]
```

上図はモデル構築時の概念的な依存。実際の target 分割は Gate 1〜5 で確定した正本に従う。Runtime 自体が family や backbone に依存する方向は許可しない。Backbone から qwen35/qwen35moe/qwen4exp/qwen4moe の具体 Config/RankWeights/Loader/Executor への依存も禁止。各 component を単独利用できること。

## 2. G6-A — 現行実装の調査と比較基準の確立

### 2.1 調査対象とコマンド

```bash
git status --short
git rev-parse HEAD
find src/shelf/models/common include/shelf/models/common -type f | sort
rg -n 'qwen_hybrid|qwen4_hybrid|qwen_backbone' src include cmake tests tools docs
rg -n 'emit_gdn|emit_gated_attention|emit_qsa_indexer|emit_qwen4_qsa|emit_qwen4_ple|emit_hyper_connection_' src include tests
rg -n 'QwenHybridConfig|Qwen4TextConfig|HybridLayerWeights|HybridModelLevelWeights' src include tests
rg -n 'PleTable|PleInputRuntime|external_prefix_restore|expert_residency|mtp_grouped_executor_bytes' src include tests
```

各部品の header/source、定義、参照元、CMake 所有 target、入力型、出力、runtime/state 依存を台帳にする。CLI、benchmark、unit test も調査する。旧名を grep するだけで依存を判断せず、直接・間接 include と CMake link closure を確認する。

### 2.2 元 ZIP の主要な移行対象

| 元の配置（src/include 共通の相対位置） | Gate 6 の処置 |
|---|---|
| `common/qwen_hybrid/gdn_geometry.h`, `gdn_lowering.h` | gdn の正本へ |
| `common/qwen_hybrid/attention_geometry.h`, `attention_lowering.h` | gated_attention の正本へ |
| `common/qwen_hybrid/qsa_indexer_lowering.h` | qsa の indexer 正本へ |
| `common/qwen4_hybrid/qsa_lowering.*` | 純粋な indexer+attention 接続と Qwen4 config 解釈を分離 |
| `common/qwen_hybrid/rope_profile.*` | Qwen 固有設定・適用のみ rope へ。runtime の EffectiveRopeProfile を再利用 |
| `common/qwen4_hybrid/hyper_connection_lowering.*` | hyper_connection へ |
| `common/qwen4_hybrid/ple_lowering.*` | ple へ |
| `common/qwen4_hybrid/config.*` の PLE hash 関数 | config 全体依存を取り除いて ple へ |
| `common/qwen4_hybrid/ple_table.*` | PLE algorithm/view と checkpoint 読み込み・物理形式を分離 |
| `common/qwen4_hybrid/ple_input.*` | Gate 5 の外部入力契約を利用し、PLE 固有の provider のみ共有 |
| `common/qwen_hybrid/block_lowering.h`, `head_lowering.h` | 共通である部分だけ抽出。family の層配線は Gate 7 へ |
| `common/qwen_hybrid/{layer_weights,model_weights,weight_validation,weight_loader,tensor_partition,tensor_parallel_context}.*` | component への view 化、Qwen 共通 checkpoint 規則の分離。全体 loader/plan は Gate 7 |
| `common/qwen_hybrid/{config,text_config}.*` | identity/parse/geometry の責務を切り分け、component が全 Config を要求しない状態に |
| `common/qwen4_hybrid/{layer_lowering,lower_to_primitives,weights,moe_lowering,looped_adapter_types}.*` | Qwen4 の全体構造として Gate 7 に引継ぎ。部品の型だけ抽出 |
| `common/qwen_hybrid/{emitter,executor,lowered_primitives,weight_slot,stage_range,stop_tokens}.*` | Gate 1〜5 で中立化された正本を直接使用。残存すればその不足を修正 |
| `common/moe/expert_cache.*`, `common/drafter/linear.*` | backbone に移さない。既存共通 Runtime / Execution の正本へ（Gate 5 残存の場合のみ） |
| `common/qwen4_hybrid/{executor_footprint,expert_residency}.*` | footprint は Gate 3 の計画、residency は中立な descriptor と family weight mapping に分離 |

拡張子 `.*` は実在するヘッダ・ソースのみを意味する。ヘッダだけの inline 実装に不要な .cpp を強制しない。実際の Gate 5 後の名前を台帳に併記する。

### 2.3 比較基準

Gate 5 完了 commit の正式テスト結果を保存し、代表 fixture の component Graph / Definition / Program の署名を取得する。署名は node order/opcode、型・shape、入出力、weight/parameter role と binding、state index、flags、trace/tap、kernel 選択、collective 順序を含む。アドレスやファイル行番号のような非意味的差異だけを正規化する。node をソートして演算順の差を消さない。

bitwise 比較が既存契約ならそのまま使用。非決定的な GPU 処理は既存 tolerance と参照実装を用いる。既存 fixture の想定値を新結果に合わせて変更するだけのテスト修正は禁止。

**完了条件 G6-A:** 全 component の正本候補、旧 caller、依存 target、Graph/状態/性能 baseline、Gate 5 からの残課題が一覧化されている。

## 3. G6-B — Component API の最小化

既に存在する Geometry / Weights / Indices の契約を優先する。新しい BaseModel、万能 ComponentContext、全モデルの Config を抱えた BackboneConfig、仮想関数ベースの Transformer を作らない。

元 ZIP の例:

```cpp
// 既存の型を移動・改名するイメージ。新しいIRではない。
// namespace shelf::qwen_backbone （実際の命名は既存規約に合わせる）
RT::ValueId emit_gdn(Emitter&, const GdnLoweringGeometry&,
                     const GdnLoweringWeights&, const GdnLoweringIndices&,
                     RT::ValueId input, const char* debug_prefix);
```

各 API には必要な geometry、weight view、slot/state index、input ValueId のみを渡す。component-specific validation は component が所有し、モデル全体の設定の妥当性や tensor 名・所有権は family 側で保証する。

Geometry と WeightView は既存の値型・非所有 view を優先。rank/stage の owner を保持したまま、view の寿命を Gate 2/5 の契約に合わせる。重みや metadata のコピー、新しい Arena、HIP stream、Pool の生成は禁止。debug prefix・slot 番号や名前を意味なく変更しない。

`geometry_check.h` は汎用 shape check と Qwen 規則を区分する。既に `weights` 等に同じ check があるならそちらを使う。`HybridLayerWeights` の巨大な owner を component の引数にせず、必要な view だけを bind する。元 ZIP の GDN と Attention の Geometry/Lowering 型に重複する寸法があっても、一括 redesign はせず、定義が本当に同じ場合だけ一つの正本に寄せる。

**完了条件 G6-B:** Component の公開 header が具体 family header を include しない。Graph 構築時に必要な情報だけで動作し、Runtime の既存契約を使用する。

## 4. G6-C — GDN、GatedAttention、RoPE

### 4.1 GDN

元の `gdn_geometry.h` は `GdnGeometry`、`GdnWeightView`、`gdn_feature_sizes()`、`validate_gdn_geometry()`、`gdn_lowering.h` は `GdnLoweringGeometry/Weights/Indices` と `emit_gdn()` を持つ。この組を一つの部品の正本とする。

1. ファイル・namespace の移動を機械的に行い、Qwen35 Dense、Qwen35 MoE、Qwen4 の caller を直接参照へ更新。
2. TP local Q/K/V heads、head dim、projection split、conv state、recurrent state の番号と shape を変更しない。
3. GDN gate、conv1d、A log/dt bias、normalization、output gate の数式・epsilon・dtype・cast の順序を維持。Qwen4 の gate 仕様差は既存の geometry/flag で表現し、family 名による分岐を入れない。
4. Looped の論理層と追加 state、MTP の layer index、Verify history の経路を確認。
5. GDN state pool の容量計算・確保は Gate 1/3 の中立正本のまま。backbone から Runtime resource を作らない。

### 4.2 GatedAttention

`attention_geometry.h` の feature size/validation と `attention_lowering.h` の `emit_gated_attention()` を一つの正本にする。Qwen 固有 Q/K/V projection、Q/K norm、gate、RoPE、paged attention と O projection の接続を保持する。

- Qwen35 の dense/full attention と Qwen4 の QSA mask 付き attention は同じ構築部品を使用する。
- block mask の有無、block size、mask ValueId、head sharding/replication、KV state index、causal mask、partial rotary、gate type を比較する。
- Qwen4 MTP の dense attention と Dense FFN を混同しない。MTP の attention path を target QSA に変更しない。
- GPU Kernel、selector、HIP Graph の capture、融合経路を変更しない。Qwen 固有の fusion を共通化のために分割しない。

### 4.3 RoPE

元 ZIP の `common/qwen_hybrid/rope_profile.h` は `runtime::EffectiveRopeProfile` を alias し、`QwenRopeParameters`、`RopeFactorSelection` と config reader / resolver を所有する。

Qwen の config.json の解釈・選択規則は Qwen 共有 checkpoint または rope component に残す。数値的な有効 profile は既存の runtime 型を直接参照する。汎用 RoPE の計算・適用 Kernel は既存の共通層に置く。因子選択 Auto/One/Two/Four、theta、YaRN、rotary 次元、最大長 cap、無効値の拒否、CLI override の優先順位を変えない。

**完了条件 G6-C:** 3部品の正本が1つずつあり、元の caller が全て移行済み。GDN/GatedAttention/RoPE の Graph/Program/テストが Gate 5 の契約と一致する。旧 alias は不要なら削除。

## 5. G6-D — QSA の共有化

### 5.1 現行構造

`qsa_indexer_lowering.h` は `QsaIndexerGeometry/Weights/Indices/Outputs` と `emit_qsa_indexer()` を持つ。`qwen4_hybrid/qsa_lowering.*` はこれらの alias と forwarding、`make_qwen4_qsa_indexer_geometry()`、`emit_qwen4_qsa()` を持つ。

`make_qwen4_qsa_indexer_geometry()` は全 `Qwen4TextConfig` に依存するが、実際には hidden、indexer heads/head_dim、compress_ratio、budget、rotary dimension、theta、epsilon、blocks、state index 等を解決している。これは family に残す変換と、component の純粋な API に分ける。

### 5.2 実施

- `QsaIndexer*` と `emit_qsa_indexer()` の正本を qsa に移す。Qwen4 用 alias と単純 forwarding を削除して直接参照。
- Qwen4 の config からの geometry 変換は family/model 側に置く。component 側は全 Config に依存しない。
- 既存の `emit_qwen4_qsa()` の indexer → bitmap → gated_attention の接続を、再利用可能な component として抽出する。必要な geometry/indices のみ受け取る。新しい attention 実行器は作らない。
- `compress_ratio` の非ゼロ・2の冪チェック、budget の割り切り、Top-K、block mask byte 数、state index を保持する。元 ZIP の Qwen4 geometry は `pre_pool_key_norm = false`。他の経路で異なる設定がある場合も、現在のフラグ・既存 norm/pool 順序をそのまま維持する。フラグを単一既定値へ潰さない。
- indexer head が replicated か TP shard かは family の分割規則に従う。単に attention の TP 数を流用しない。
- QSA がない layer、GDN layer、MTP の dense attention に不要な indexer weight/state/node を追加しない。
- State Layout、prefix restore、Verify rollback、Looped の indexer key 状態を Gate 1〜5 の中立契約で維持する。

**完了条件 G6-D:** Indexer と mask 付き attention の共有部品に具体 family Config 依存がなく、Qwen3.5 QSA/Qwen4 の既存 graph、mask、state と性能が変わらない。

## 6. G6-E — PLE と HyperConnection

### 6.1 HyperConnection

元 ZIP の `hyper_connection_lowering.h` は `HyperConnectionSiteGeometry/Weights/Indices` と `emit_hyper_connection_mix/apply/site()` を持ち、Qwen4 全体 Config を要求しない。この契約をそのまま部品の正本にする。

- mix/apply の前後関係、norm、injection、HC stream の shape、lowrank、parameter slot、丸めを保持。
- Qwen4 attention site、MLP site の別々の hc_norm、`mlp_hyper_norm_parameter_index` の sentinel と fallback、final mixer、MTP mixer を維持。
- layer の接続順は family に残す。`emit_qwen4_layer()` やモデル全体の lower を backbone に移さない。
- pipeline boundary の幅、Looped の HC 拡張状態、tap/trace、融合 `hyper_apply` / RMSNorm の選択を維持。

### 6.2 PLE の数学部品

元 ZIP の `ple_lowering.*` は `Qwen4PleLoweringGeometry/Weights/Indices`、`emit_qwen4_ple()` を持つ。全 Config を受け取らない構造を利用する。`PleConfig`、`qwen4_ple_padded_rows()`、`qwen4_ple_head_vocab_sizes()`、`qwen4_ple_head_offsets()`、`qwen4_ple_layer_multipliers()` は `config.*` 内にあるため、純粋な hash/table geometry と family validation を分離する。

- n-gram head 数、prime vocab size、累積 offset、layer index、seed、EOS の扱い、padding alignment、hash multiplier の生成を完全に保存。
- checkpoint が保持する vocab/offset/multiplier と計算値を比較する既存検証を維持。
- one-based `ple_layer_ids` を zero-based decoder layer に変換する規則と適用位置は family が所有する。部品は渡された layer/table の geometry を使う。
- PLE key/value projection、Conv1d、norm、gate、HC hidden への注入順序を維持。layer が PLE を持たない場合の graph は不変。

### 6.3 PLE Table / External Input の境界

`PleTable` は host-resident table として FP8 E4M3 / Ngram 形式、`load_ngram()` / `load_index_shards()`、`decode_row_into()`、`ngram_rows()`、`gather_bf16_stateless()`、`load_shared()`、host cache を持つ。現行の load API は `Qwen4TextConfig` 全体を要求する。

次の順で責務を分ける。

1. PLE table の解決済み row geometry、hash/table metadata を component 内の最小契約にする。実際の必要フィールドを全 caller から調べる。新旧 Config の丸ごとの複製はしない。
2. family checkpoint の tensor/shard/manifest 名・読み取り条件の解決は family/weights 側で行う。両 checkpoint 共通なら Gate 7 で一つにする。
3. PLE 固有の table/gather/hash を qwen_backbone/ple に置く。Ngram codec や FP8 の純粋な decode は既存 quantization の実装を使う。移行時に table 全体の eager copy や FP8→BF16 の常駐変換を追加しない。
4. `load_shared` の共有 key、host allocation、reader の mmap/所有者、cache lock、cache 容量と host bytes を維持。TP rank ごとの table の再読込を禁止。
5. `PleInputRuntime` は Gate 5 の model-specific external-input provider に相当する。PLE 固有 gather/history 更新だけを部品へ移す。slot reset/reuse、prefix restore、batch の呼び出し、commit/rollback は既存共通契約が担当する。新しい batcher・pool・runtime を作らない。
6. 失敗後の history、cache hit と miss、短い prefix、EOS、batch 混在、prefix restore、Verify での採用/不採用を既存の期待動作と比較する。問題を発見したら独立した不具合修正として記録。

`PleTable` の I/O と algorithm の分離を一つの巨大変更で実施しない。既存 class の owner を維持し、全 Config 依存を解消してから I/O helper を抽出する。独立性が証明できない checkpoint 部分は明示的な Gate 7 引継ぎとする。

**完了条件 G6-E:** HyperConnection/PLE の Graph 部品が具体 family に依存しない。PLE hash/row/gather/host memory/共有回数と HC 配線、既存 provider の lifecycle が保持されている。

## 7. G6-F — 共有 weight/view、block/head、残存 hybrid の整理

### 7.1 共通 view と checkpoint helpers

元の `HybridLayerWeights` / `HybridModelLevelWeights` は Qwen35 Dense/MoE の共通 body、`Qwen4AttentionWeights` は類似 GDN/Attention と indexer を保持する。ここで全モデルの owner を強制的に共通化する必要はない。

- GDN/Attention/PLE/HC の既存 weight view を直接 bind し、同じ shape 検証や binding の実装が重複するなら共通 helper へ抽出。
- Qwen4 の余分な indexer、HC/PLE、異なる MTP/Looped 構造は family owner が保持する。Qwen35 に不要な weight member を追加しない。
- `weight_loader.cpp` の `hf_layer_body_names()`、`load_hybrid_layer_body_quantized_at()` などは共通 checkpoint 契約に限定。汎用 reader open/copy/format 処理は `weights` の正本へ。全体 weight load の統合は Gate 7。
- `tensor_partition.*` は Qwen の head/conv/QKV 配置規則と汎用 partition 実行を分ける。QSA indexer/HC/PLE の分割は既存 family で解決し、component は local shape を受け取る。
- `read_qwen_hybrid_config()` と `layer_is_gdn()` の Qwen 共通 backbone 構造は必要に応じて狭い共有 geometry / checkpoint helper に分ける。全モデル identity allowlist や non-Qwen の config helper をここに置かない。Gate 1〜5 の中立正本を直接参照。

### 7.2 Block / Head

`block_lowering.h` の `emit_hybrid_block_input_norm()`、`emit_hybrid_block_attention()`、`emit_hybrid_block()` と `head_lowering.h` の `emit_hybrid_head()` を調査する。

- 両 family で完全に同じ演算構成だけを shared helper とする。Qwen35 固有 residual/FFN、Qwen4 固有 HC/PLE の layer 接続は family に残す。
- embedding、final norm、lm_head、vocab-parallel、first/last stage の契約を維持する。MTP の model-level weights を target と同じものに見せない。
- `looped_adapter_io.*` の汎用 JSON / safetensors / LoRA 読み込みが既に分離済みなら、その正本へ caller を接続。Qwen4 の `looped_adapter_types.h` の metadata/接続規則や Qwen35 adapter の対応付けは family に残し Gate 7 へ。
- `common/qwen4_hybrid/layer_lowering.cpp` は PLE → attention HC mix → GDN/QSA/dense attn → HC apply → MLP HC mix → MoE → HC apply という全体配線である。これを qwen_backbone の汎用 layer として採用しない。

### 7.3 移行台帳の完成

旧 hybrid 配下の各ファイルを `移行済み / Gate 7でfamilyへ移行 / 既存共通層の正本へ移行 / 削除` のいずれかに分類する。Gate 6 後の一時的な残留物に新しい family 非依存の処理を追加しない。

**完了条件 G6-F:** Shared component の正本が決まり、同じ数式・weight binding のコピーが増えていない。Gate 7 の残存台帳が具体的で、不要 wrapper が増えていない。

## 8. G6-G — CMake、依存境界、alias

元 ZIP の `shelf_qwen_hybrid` / `shelf_qwen4_hybrid` の production source list と各 family からの link を確認する。Gate 5 後の target 名が異なる場合は現行を使用。

- 既存 target を再編するか、一つの `shelf_qwen_backbone` 相当の target に必要な共有実装だけを登録する。header-only component のために大量の target を作らない。
- 同一 .cpp/.hip を複数 target で重複コンパイルしない。汎用 runtime の target が backbone を link しない。Family 全体 Config がない独立 component の最小 build/link test を作る。
- namespace を `shelf::qwen_backbone` 等の一つの正本へ揃える。`qwen35` namespace/directory は AGENTS.md に従い維持。`qwen4_hybrid` や `qwen_hybrid` の全 namespace 再公開 alias を作らない。
- public include、private include、CMake の source list、target link、tools、tests、docs を同一コミットで更新する。必要な一時 alias は用途と削除工程を台帳に記録。移動した component の wrapper は原則同 Gate で削除。
- `test_architecture_boundaries.cpp` の検査対象に `models/common/qwen_backbone` を追加し、具体 family の include/link、共通 Runtime から backbone への逆依存、同責務の新しい型、旧 source への参照を検出。Gate 7 までの残留物だけ限定 allowlist を使い、旧 common 全体を例外化しない。

**完了条件 G6-G:** include/target の循環がなく、backbone は各 family から独立して利用でき、旧実装と新実装が二重に存在しない。clean build が成功。

## 9. G6-H — 検証と受入

### 9.1 ビルド

Gate 5 と同一の正式 build 手順、Release、gfx1201、ROCm、HIP Graph 設定を使う。例（現行オプションを確認すること）:

```bash
cmake -S . -B build-gate6 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSHELF_ROCM_ROOT="$(rocm-sdk path --root)" \
  -DCMAKE_PREFIX_PATH="$(rocm-sdk path --cmake)" \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT="$(rocm-sdk path --root)" \
  -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DSHELF_BUILD_TESTS=ON
cmake --build build-gate6 --parallel
ctest --test-dir build-gate6 -N
ctest --test-dir build-gate6 -L '^cpu$' --output-on-failure
ctest --test-dir build-gate6 -R '^test_architecture_boundaries$' --output-on-failure
```

source move 後は clean build を行う。GPU test はリポジトリの GPU fixture / resource 管理に従い必要 GPU・VRAM を確保して実行する。既存の test 登録名を消したり変更して比較を困難にしない。変更後の登録名は `ctest -N` で確認する。

### 9.2 重点既存テスト（元 ZIP の登録名）

| 分類 | テスト |
|---|---|
| 基礎構築・境界 | `test_qwen35_lowering_contract`, `test_qwen35moe_lowering`, `test_qwen35_pipeline_lowering`, `test_weight_slot_validation`, `test_architecture_boundaries` |
| GDN/Attention/RoPE | `test_gdn_recurrence`, `test_gdn_conv1d`, `test_paged_attention`, `test_rope`, `test_rope_yarn`, `test_qwen35_rope_profile`, `test_qwen4exp_gdn_gate` |
| QSA/PLE/HC | `test_qwen4exp_qsa_site`, `test_qwen4exp_qsa_layer`, `test_qwen4exp_ple_site`, `test_qwen4exp_ple_prefetch`, `test_qwen4exp_hyper_site`, `test_qwen4exp_layer`, `test_qwen4exp_lower`, `test_qwen4exp_ngram`, `test_hyper_connection`, `test_hyper_apply_rmsnorm_program` |
| Parallel/weights | `test_qwen35_tensor_parallel_plan`, `test_qwen35_tp_context`, `test_qwen35moe_tensor_parallel_plan`, `test_qwen35_tp_execution`, `test_qwen35moe_tp_execution`, `test_qwen4exp_load`, `test_qwen4moe_load`, `test_qwen4moe_fp8_grouped` |
| Spec/Looped | `test_qwen35_mtp_lowering`, `test_qwen4exp_mtp`, `test_qwen35moe_spec_verify_rollback`, `test_looped_qwen_contract`, `test_looped_qwen4exp_contract`, `test_mtp_parity`, `test_prefix_cache_batcher` |

現行登録名・実行要件は cmake/tests.cmake と ctest -N を正本とする。テスト名の変更が済んでいる場合は対応表を出す。

### 9.3 追加テスト

既存 fixture に追加することを優先し、component ごとに以下を検証する。

- 具体 family header の include なしに component の最小 Geometry/WeightView/Indices で Graph を構築できる。
- 変更前後の op/edge/slot/parameter/trace/state/tap/Program の同等性。QSA の mask あり/なし、pool/norm flag、GDN local geometry、RoPE profile の同等性。
- PLE の layer/head hash metadata、row ID、FP8/Ngram gather、BF16 丸め、shared host table の所有・cache 容量・slot history の一致。
- HC attention/MLP/final mixer、独立 norm parameter、MTP、Looped、PP boundary の一致。
- malformed geometry、invalid mask/ratio、異なる tensor shape、unsupported flags の拒否が維持される。
- 非 Qwen family の Definition/Runtime が Qwen backbone に依存せず以前と同じ動作を行う。Gate 1 の中立化に逆行しない。

### 9.4 実モデルの比較

Gate 0/5 と同一 checkpoint、量子化、GPU、clock、batch、prompt、context、topology、spec 条件で比較する。Qwen35 Dense（既存 QSA 含む）、Qwen35 MoE、Qwen4Exp、Qwen4MoE の利用可能な BF16/FP8/EXL3/MXFP4、Single/TP/EP/PP、PLE/MTP/Looped の既存対応組合せを確認。未対応の組合せを無理に増やさない。

正しさ（Token、Logits、Layer trace、状態）、VRAM/host memory、KV capacity、startup/compile、Prefill/Decode/Verify、TTFT、Kernel launch、HIP Graph、通信、copy、PLE table 共有を比較。性能劣化ゼロを目標とし、Gate 5 の要調査閾値・測定手順を引き継ぐ。測定誤差を理由に有意な劣化を無視しない。

## 10. コミット・成果物

| 工程 | 推奨コミット |
|---|---|
| G6-A | component inventory / baseline |
| G6-B | 最小契約、独立 component fixture |
| G6-C | GDN / GatedAttention / RoPE（必要に応じ3 commit） |
| G6-D | QSA の indexer と接続部品 |
| G6-E | HyperConnection、PLE hash/lowering、table/provider の順に分割 |
| G6-F | 共有 view/helpers、残存 hybrid 台帳 |
| G6-G | CMake/依存境界/旧 alias の削除 |
| G6-H | 全体回帰、測定結果、設計文書更新 |

各小工程を独立したレビュー単位とし、既存不具合修正は別コミット。production code の追加・削除・純増減をテストやファイル移動と区別して記録する。単純な移動でコード重複が減ったと報告しない。

```text
# Gate 6 実施結果
- base / final commit:
- Gate 5 の中立 Definition / runtime 契約:
- 各部品の正本 header / source / namespace / target:
- 各部品の caller と入力契約:
- 削除した duplicate / alias / wrapper:
- 旧 hybrid 残留物と Gate 7 の移行先:
- dependency / clean build / CPU / GPU test:
- Graph / Program / State / Weight parity:
- performance / VRAM / host cache / startup:
- production LOC と重複削減の内訳:
- 未検証、unsupported、既存不具合:
- 判定: PASS / FAIL / 未検証
```

### 最終チェックリスト

- [ ] `common/qwen_backbone` に6種の独立した Qwen component の正本が存在する。
- [ ] Component は具体 family Config/Model/Loader/Executor を要求しない。
- [ ] Qwen35/Qwen4 は共通部品を利用し、共有のための兄弟依存を新設していない。
- [ ] Runtime/Inference/Kernels/Weights から backbone/family への逆依存がない。
- [ ] PLE hash/table/gather/history、QSA mask/indexer/state、GDN/HC/RoPE の既存契約を維持。
- [ ] Graph、state、weight binding、Program/Kernel、性能を維持。
- [ ] PLE table や重みの二重ロード・所有の追加がない。
- [ ] 旧実装のコピー・不要 alias がなく、残留 hybrid は Gate 7 の台帳に限定。
- [ ] 未検証/skip/未対応を PASS として扱っていない。

## 11. Gate 7 への引継ぎ

Qwen35 Dense/MoE の Config・FFN・weight owner・layer 配線と、Qwen4Exp/MoE の Config・rank weights・tensor names・load/validate/partition・MTP/Looped・PLE table loader の残存重複を列挙する。特に Qwen4 Loader の EXL3/MXFP4/FP8、TP/EP/PP、CPU/host offload の実際の対応範囲と制約を保存する。

Gate 6 の成功条件は全体モデルが一つの superclass になったことではない。**部品の共有と family の組み合わせ責務が分離できたこと**である。Gate 7 の family 統合には、本 Gate の完了確認後に着手する。
