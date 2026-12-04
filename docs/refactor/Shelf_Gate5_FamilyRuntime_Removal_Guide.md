# Shelf Gate 5 実施手順書 — Family 別 Runtime の廃止とモデル接続の正本化

対象: Shelf `feature/qwen4-35b-fp8` 系列。上位文書は `Shelf_Runtime_Architecture_Principles.md`。

本書は元の添付 ZIP と Gate 1〜4 の設計・手順書に基づく。Gate 1〜4 実施後のコードは未取得である。以下のパス、型、関数は元 ZIP における探索起点であり、移行済みの型や実装を復活させないこと。

## 0. OpenCode への実行指示

- `AGENTS.md`、`docs/developer/architecture.md`、`docs/developer/multi-gpu.md`、Runtime 設計大方針、Gate 1〜4 の実施結果を読む。`<repo>/.worktrees/` 内の専用 worktree で作業し、開始 commit と実施環境を記録する。
- Gate 4 の共通ローカル実行単位（以下、概念名 `LocalRuntime`）、共通 compile/MemoryPlan、model owner/borrow 契約が確立していることを確認する。未達なら第二の実行基盤を作らず該当 Gate に戻す。
- G5-A〜G5-H を順次実施し、小工程ごとに build/test、変更前後の比較、commit を行う。自然な日本語で記録する。
- 目的は family の `runtime/` を別名のディレクトリへ移すことではない。**family が Executor の計画・生成・確保・管理を担当しなくても動作すること**が目的である。
- モデル定義・checkpoint 解釈・モデル固有の分割規則を共通 Runtime に押し込まない。逆依存、巨大な base class、常時実行される virtual dispatch、二重 owner、新旧 API の恒久的な併存を禁止する。
- 新しいモデル、未実装の並列構成、未公開の Qwen4 Dense、投機推論の新機能は実装しない。既存性能・精度を維持し、未測定を PASS にしない。

### 0.1 範囲

| Gate 5 で実施 | 後続 Gate に残す |
|---|---|
| family 別 `plan_*executor` / `create_*executor` / reserve の残存重複を廃止 | `common/qwen_backbone` の抽出と部品化（Gate 6） |
| モデルロード、分割、Definition producer、model owner の接続を統一 | Qwen35 MoE/Qwen4Exp/Qwen4MoE の統合、checkpoint loader の本格的な重複排除（Gate 7） |
| `TpRankModel` / `PipelineStageModel` / `LoadedModel` の重複する adapter 責務を削減 | MTP/DFlash2/N-gram の実行 lifecycle の追加共通化（Gate 8） |
| PLE、Expert Cache、loop adapter、MTP 固有の契約を正しい owner へ接続 | リポジトリ全体の残存 alias、wrapper、CMake の最終整理（Gate 9） |
| family `runtime/` 内のモデル固有処理を model/weights 等へ再配置、不要 target の除去 | Gate 10 の全体受入（本 Gate の局所受入は必須） |

現行 `qwen35` の namespace / directory は維持する。Gate 6/7 の family/backbone 統合を前倒ししない。`qwen35moe`、`qwen4exp`、`qwen4moe` はこの段階で既存 identity を維持してよい。

## 1. 到達アーキテクチャ

```text
engine / model factory
    |  checkpoint identity / capability / load policy の解決（startup）
    +--> family の model/weights/adapter
    |       ├─ checkpoint / tensor name / partition rules
    |       ├─ stable loaded model owner
    |       └─ Definition producer（Graph / binding / resolved geometry / hooks）
    |
    +--> 共通 Runtime
            ├─ plan_executor / ExecutorPlan（Gate 2）
            ├─ MemoryPlan（Gate 3）
            ├─ LocalRuntime（Gate 4）
            └─ Coordinator / Batcher / Executor
```

同一の model instance について Single、TP rank、PP stage が同じ Definition 生成本体を利用する。分割済み重みや stage の入出力が違う場合は、局所 Geometry / stage range / ParallelContext の入力が異なるだけとする。モデルごとの compile・Pool 生成・Executor 作成処理を残さない。

### 1.1 所有する責務の区別

| 責務 | 正本 |
|---|---|
| `model_type` の許容/拒否、checkpoint reader 選択 | models の factory / identity gate |
| model config の検証・tensor 名・形状・分割規則 | family |
| global / local / stage の重みロード、モデル固有変換 | family + 共通 weights |
| Graph / slot / resolved state layout / semantic execution policy / 初期化契約 | family の Definition producer |
| 実行する Program、kernel 選択、必要 workspace | 共通 compiler |
| 空き VRAM、reserve、KV/slot 容量 | 共通 MemoryPlan |
| Pool/Executor/Graph の確保・破棄、実行準備 | 共通 LocalRuntime |
| transport、barrier、rank/stage 実行順、mirror | 共通 Coordinator |
| リクエスト、サンプリング設定、モデルと Runtime の接続 | engine / 共通 scheduler |

family 側が GPU 重みやモデル固有の host table/cache 用データをロードすることは当然許容する。Runtime の lifecycle を所有することとは区別する。特殊な PLE input の生成など、モデル固有の実行補助は実際の責務に従って残すが、family 別 Executor を作る理由にしない。

## 2. G5-A: 実装・adapter・呼出し元の棚卸し

### 2.1 元 ZIP の主要対象

| 探索起点 | 調査する責務 |
|---|---|
| `src/shelf/models/qwen35/runtime/executor_model.cpp` | `plan_model_executor`、`create_model_executor`、Dense の Definition 生成、loop adapter / geometry |
| `src/shelf/models/qwen35/runtime/tp_rank_model.cpp` | `Qwen35TpRankModel`、`build_dense_tp_rank_model`、rank context、重みの所有 |
| `src/shelf/models/qwen35/runtime/pipeline_stage_model.cpp` | `Qwen35PipelineStageModel`、`build_dense_pipeline_stage_model`、stage loader |
| `src/shelf/models/qwen35moe/runtime/tp_rank_model.cpp` | `MoeTpRankModel`、`plan_executor_impl`、`plan_moe_model_executor`、`create_moe_model_executor`、`build_tp_rank_model` |
| `src/shelf/models/qwen35moe/runtime/{pipeline_stage_model,executor_footprint}.cpp` | PP adapter、MoE workspace/reserve の残存概算 |
| `src/shelf/models/qwen4exp/runtime/tp_rank_model.cpp` | `Qwen4ExpTpRankModel`、`plan_qwen4exp_model_executor`、`create_qwen4exp_model_executor`、QSA/PLE layouts、MTP、Expert Cache、prefetch/release |
| `src/shelf/models/qwen4exp/runtime/{pipeline_stage_model,ple_input}.cpp` | PP adapter と PLE 固有処理（forwarding の可能性を含め調査） |
| `src/shelf/models/qwen4moe/runtime/{executor,tp_rank_model}.cpp` | Qwen4MoE Definition、FP8 rank loader、PLE、`plan_model_executor` / `create_model_executor` |
| `include/shelf/models/{loaded_model,tp_rank_model,pipeline_stage_model}.h` | 具体型の accessor、owner/borrow、virtual plan/create、weight/reserve/info |
| `src/shelf/models/{loaded_model,tp_rank_model,pipeline_stage_model}.cpp` | `LoadedModel::load`、`borrow*`、`plan_executor`、`create_executor*`、`TpGroup`、`select_*_model` |
| `src/shelf/models/{model_weights_factory,model_policy,model_info,private_target_weights}.cpp` | identity / capability / diagnostic / load の接続 |
| `src/shelf/engine/{compute_session,speculation,serve}.hip` | model/rank/stage adapter の consumer、draft/aux、公開 API |
| `include/shelf/models/*/runtime/` | 旧 alias、forwarding、共通ヘッダの再公開、モデル固有の宣言 |
| `cmake/targets.cmake`、`cmake/tests.cmake`、`cmake/apps.cmake` | `shelf_qwen35_runtime` 等の target と全 consumer |

Gate 1〜4 で削除済みの対象は再実装しない。`LoadedModel` の `family()` や具体モデル accessor は checkpoint 接続層内部の dispatch に必要なら許容するが、Runtime、Executor、Coordinator の依存にはしない。

### 2.2 調査コマンド例

```bash
rg --files src/shelf/models include/shelf/models | rg '/runtime/'
rg -n 'plan_.*executor|create_.*executor|executor_reserve_bytes|ffn_workspace_reserve_bytes|prefix_capture_state_bytes' src include apps tests
rg -n 'TpRankModel|PipelineStageModel|TpGroup|select_tp_rank_model|select_pipeline_stage_model|borrow_rank_model|borrow_stage_model' src include apps tests
rg -n 'dense_model\(|grouped_model\(|qwen4exp_model\(|qwen4moe_model\(|hybrid_config\(' src include apps tests
rg -n 'post_create|after_batch|external_input_preparer|external_prefix_restore|external_input_stateless|prefetch_ple_table|release_prefetched_ple_table' src include
rg -n 'mtp_drafter_input|mtp_.*reserve|private_lm_head|private_embed_tokens|load_looped_adapter' src include apps tests
rg -n 'shelf_qwen35_runtime|shelf_qwen4exp|shelf_qwen4moe|shelf_models|shelf_runtime' cmake
```

各ヒットを「Definition」「Load/Partition」「Metadata」「Model-specific input/hook」「Compile/Memory」「Resource lifecycle」「Forwarding」「Test/bench」「独自 Executor」に分類する。全ファイルを一括で model/ へ移さない。

### 2.3 台帳と baseline

現行 Gate 4 完了時点で、共通 target executor の family ごとの生成経路、producer 数、loader/compile/Pool/Executor/post_create の実行回数、参照元の owner、全 consumer、CMake link graph を記録する。既存の正しさ・性能・startup・memory baseline を再利用し、Git の production LOC を test/docs と分離して集計する。

**完了条件:** 各残存 family runtime 実装の「削除」「family に残す」「共通層へ移す」の判定と、実際の利用者が台帳に記録されている。

## 3. G5-B: モデル接続の正本と最小契約を確定する

### 3.1 `LoadedModel` / rank / stage の整理方針

元 ZIP の `LoadedModel` は全体モデルを所有または借用し、各 family を dispatch する。`TpRankModel` は rank local model と分割 context を保持し、`PipelineStageModel` は stage model を保持する。各 adapter に似た geometry、weight、reserve、plan/create accessor がある。

Gate 4 後の共通 model owner/view が既に十分なら、それを利用して不要な adapter を削除する。必要なら `LoadedModel` の共通機能、既存中立 interface、既存 rank/stage owner のいずれかを正本として整理する。全 family 型を含む新たな `RuntimeModel`、`ModelHandle`、`IModel`、`ModelDefinition` を重ねて追加しない。

最終的に共通構築が利用する契約は、以下の役割を満たせばよい。

| 要素 | 必要な内容 |
|---|---|
| Owner | GPU weight、host table、static parameter、local context を生存させる一つの安定 owner |
| Load request | family に渡す checkpoint/load option と解決済み rank/stage partition input |
| Definition producer | 既存 `ExecutorModelInput`（Gate 2 の正本）と必要な解決済み設定/一度限りの hook |
| Read-only view | 実行要件、local geometry、重み binding、必要な metadata/diagnostics。具体 family の downcast は接続層内部のみ |
| Optional capabilities | MTP Definition、loop adapter、モデル固有入力の有無等。既存サポートを反映 |

上記は新設すべき型の一覧ではない。既存フィールド/関数で足りる場合は追加しない。model adapter に `create_executor`、`plan_executor`、`allocate_kv_pool`、`choose_memory_budget` を戻さない。

### 3.2 rank/stage loader の違いは保持する

- Single、TP rank、PP stage で同一の重みロード本体を共有できる場合は、既存の partition plan を入力として共有する。rank/stage で必要な重みが異なる点を無視しない。
- `TpRankModel` と `PipelineStageModel` が startup-only interface として異なる責務を持つ場合は、無理に一つの継承階層にまとめない。重複する read-only view / Definition / owner 機能だけ正本化する。
- PP 内 TP では local rank model を所有する。stage の代表 view が別の model owner を作らない。
- family の partition 解釈（GDN/Attention head、expert range、first/last stage rule 等）は family に置く。汎用 tensor slice 処理は weights 層を使用する。
- rank/stage loader の全面書き換え、EXL3/FP8 loader の統合、checkpoint layout の変更は Gate 7 に残す。

### 3.3 lifetime と error

Definition の graph/weight binding はモデル owner を借用する。モデルが move したときに raw pointer や span が invalid にならないことを確認し、既存の安定配置を使う。借用 view は owner より短寿命とする。`LoadedModel::borrow_*` が owner ではないことを維持する。`shared_ptr` を一律に導入して循環参照を作らない。

モデルロード失敗、unsupported、tensor validation failure を既存 Status と意味で伝播する。unsupported の判定を weight allocation 後へ遅らせない。startup callback の呼出し回数を増やさず、毎 token に family 選択・間接呼出しを増やさない。

**完了条件:** family の接続契約に compile/allocate/run/shutdown がなく、Single/rank/stage が同じ Definition の正本を利用可能。重複する owner を作らない。

## 4. G5-C: Qwen35 Dense / MoE の family 別生成経路を除去する

### 4.1 Qwen35 Dense

1. `qwen35/runtime/executor_model.cpp` の現行（Gate 2 後）の残存関数を調査する。Config→Geometry、Graph 構築、WeightSlot、loop adapter、RoPE、state/I/O 要件は family の producer として `qwen35/model/` 等に残す。既存 producer を再利用し、同じ Lowering 本体を新ファイルに複製しない。
2. `plan_model_executor` が共通 `plan_executor` の委譲のみなら consumer を共通 compiler に移して削除する。`create_model_executor` が plan→create の wrapper なら LocalRuntime/共通 construct API に接続して削除する。
3. `Qwen35TpRankModel` の rank model load、local context、sharded weights の保持はモデル接続の責務。必要な部分を `model/` または `weights/` に移す。plan/create virtual override、共通 reserve、重複 accessor は除去する。
4. `Qwen35PipelineStageModel` について同様に first/last layer・embedding/head、state/geometry の producer として残す。PP の Pool 作成/Executor 作成は Gate 4 正本のみ。
5. Looped adapter を含む既存 Single/TP/PP の対応範囲を確認し、非対応構成が新規に許可されないことを検証する。QSA 等の既存構成も名称変更で失わない。

### 4.2 Qwen35 MoE

1. `qwen35moe/runtime/tp_rank_model.cpp` の `plan_executor_impl` / `plan_moe_model_executor` / `create_moe_model_executor` の残存部分を分類する。MoE graph、expert range、grouped rows の定義は family の producer。共通の plan/生成・budget は削除する。
2. `MoeTpRankModel` / `Qwen35MoePipelineStageModel` は loader と分割済み owner の必要部分のみ残す。Dense と同じ意味の `lm_head`、`embed_tokens`、host memory、state、metadata accessor は既存共通契約へ接続する。
3. `executor_footprint.cpp` の残存計算は Gate 3 の台帳で照合する。正確な必要量を共通 ExecutorPlan から取得できる consumer に重複概算を残さない。ロード前の必要な保守的 estimate が残る場合は、用途と caller を記録し、中立な演算 geometry を入力とする正本を使用する。
4. grouped expert dispatch、Router/Top-K、shared experts、EXL3、FP8、expert partition / EP、CPU offload の既存挙動を維持する。MoE の数学的構造を Runtime 側に移さない。

### 4.3 検証

Dense/MoE の Model Definition parity、local geometry、各 rank/stage の weight slot と binding、Program/Kernel 選択、精度/性能を Gate 4 baseline と照合する。Single/TP/PP で同じ family の Lowering 本体が呼ばれることを確認する。未使用 wrapper と旧 header は caller 移行後に削除する。

**完了条件:** Qwen35 / Qwen35MoE が独自の target Executor 生成・メモリ計画経路を持たず、残存する source はモデルロード/定義/入力補助として説明できる。

## 5. G5-D: Qwen4Exp / Qwen4MoE の family 別生成経路を除去する

この工程では Qwen4Exp と Qwen4MoE の family 統合は行わない。既存の `common/qwen4_hybrid` を活用できる部分だけ活用し、最終 `common/qwen_backbone` への移動は Gate 6 に残す。

### 5.1 Qwen4Exp

- `Qwen4ExpTpRankModel`、`Qwen4ExpPipelineStageModel`、`plan_qwen4exp_model_executor`、`create_qwen4exp_model_executor` の残存責務を分離する。
- `Qwen4ExpStatePoolLayouts` 等のモデル固有 state 要求は Definition producer に残し、Pool の容量決定と生成は Gate 3/4 を利用する。QSA/PleConv/HyperConnection、pipeline_hidden_width、Looped による追加 state、EXL3 shape、EP local experts の情報を欠落させない。
- 元 ZIP の `Qwen4ExpTpRankModel` は `host_experts` がある場合に `ExpertCache::create` し、plan/create で hook を接続する。Gate 2 の hook 移送を調査し、cache owner、rank ごとの residency、step/after_batch の登録先、終了時の lifetime を維持する。
- `LoadedModel` の Single Exp にある `moe_cache_` と rank の cache owner を二重に作らない。既存と同じ物理 cache 数を維持する。共通の cache 管理は既存共通 MoE 機構を使い、family は expert residency と必要な接続情報を定義する。
- MTP block の Lowering / `MtpDrafterInput` は model-specific producer として保持する。MTP split、EXL3 staging、hidden width、draft input の既存契約を維持する。drafter の方式統合は行わない。

### 5.2 Qwen4MoE

- `qwen4moe/runtime/executor.cpp` の `plan_model_executor` / `create_model_executor` を分解し、モデル定義だけを producer に残す。共通 plan/create の wrapper は削除する。
- `Qwen4MoeTpRankModel` の FP8 weight load、分割 context、MTP、QSA/PLE の現行サポートを調査し、loader/Definition/metadata へ整理する。
- Qwen4Exp への依存が weight contract の共有なのか、共通 Runtime の借用なのかを区別する。後者は今回解消する。Qwen4 の数学的構造・loader の共有を理由にした残存依存は Gate 6/7 へ台帳として渡す。先行統合で checkpoint 対応を壊さない。
- `select_pipeline_stage_model` の元 ZIP では Qwen4MoE 専用 stage builder の分岐が確認できない。現行の capability/unsupported 判定を確認し、未実装の PP を Dense に落とす変更を行わない。既存問題を発見したら別の修正として扱う。

### 5.3 PLE の初期化・外部入力（特に重要）

元 ZIP では Exp/MoE の plan 作成後に `post_create` が設定され、`PleInputRuntime::create` を通じて `external_input_preparer`、`external_prefix_restore`、`external_input_stateless` 等が接続される。Gate 2 で定義側へ移行済みの契約を利用する。

1. model-specific PLE テーブルのロード・解釈と入力準備を保持する。共通 Runtime には必要な中立 hook と state layout だけを渡す。
2. `qwen4exp/runtime/ple_input.cpp` / header を調査し、単なる forwarding なら正本を直接参照する。モデル固有の実装が残るなら model/ 下の適切な場所へ移す。本格的な共通 backbone 化は Gate 6。
3. hook は対象 Executor の作成時一度だけ登録する。前段 hook が失敗したら後段を実行しない。重複する `post_create` 合成、cache step の二重登録を禁止する。
4. shared PLE table の prefetch/release は Gate 4 の loader lifecycle に従う。checkpoint path/owner の共有範囲を確認し、別モデルの table を誤用しない。prefetch 後の table が生存していることを検証する。
5. `PrefixCacheRankContext` の QSA/PLE state、restore/rollback、stateless input、MTP/target hidden の既存契約を保持する。Runtime に Qwen4 の config を捕捉した汎用 callback を隠し込まない。必要なモデル固有データは明示的な component owner で保持する。

### 5.4 検証

Exp/MoE の Single/TP/EP/既存 PP を区別し、EXL3/MXFP4/FP8 の実際の checkpoint 対応範囲、cache/offload、QSA/PLE、HyperConnection、prefix restore、loop/MTP の既存テストを維持する。

**完了条件:** Qwen4Exp/MoE が共通 Runtime の plan/create を使い、family の残存コードはモデル定義・重み・入力補助に限定される。hook/cache/table の所有・数・呼出し順序が従来と一致する。

## 6. G5-E: Factory / LoadedModel / rank / stage の接続重複を整理する

### 6.1 選択と実行を分離する

`LoadedModel::load`、`select_tp_rank_model`、`select_pipeline_stage_model`、`TpGroup::create`、`borrow_rank_model` / `borrow_stage_model` の既存 dispatch を棚卸しする。

1. checkpoint identity の allowlist と `num_experts` による Dense/MoE 判定を維持する。family 別の loader/producer を選択する処理は startup の model 接続層に限定する。
2. 一度選択した builder/capability/load policy を Gate 4 の LocalRuntime/Coordinator に渡す。runtime で checkpoint を再 probe したり、family enum を switch して builder を選び直したりしない。
3. 元 ZIP の `select_tp_rank_model` は Dense/Exp の StreamSignal とその他の Event を選択している。Gate 1 の中立的な実行条件・policy を正本として使用し、既存 backend と fallback の挙動を維持する。単にモデル名を別 enum に変えて同じ判定を Runtime 内に残さない。
4. PP 内 TP の rank builder も接続層で解決する。`PipelineStageRuntime` から `select_tp_rank_model` へ逆依存させない。

### 6.2 `LoadedModel` の整理

- `LoadedModel` は model owner/借用 view と Definition、モデル情報の提供に集中させる。`plan_executor` / `create_executor_from_plan` / `create_executor` の単純委譲は共通 API の caller 移行後に削除する。
- Gate 4 の共通 LocalRuntime owner と `LoadedModel` が同一モデルを二重所有しない。既存の borrow を使う場合は owner の lifetime と一つの正本を明示する。
- 元 ZIP の `TpGroup::create` は rank 0 の `qwen4moe_model`、`qwen4exp_model`、`grouped_model`、`dense_model` を順に検査して `LoadedModel::borrow` する。`LoadedModel::borrow_rank_model` / `borrow_stage_model` と共通化できる場合は正本を一つにする。別 family accessor の列挙を同じ目的で複数箇所に残さない。
- `TpGroup` が topology の所有と model view を接続するために必要なら維持する。中立 LocalRuntime と同じリソースを再所有する wrapper なら除去する。engine からの診断/metadata の view を確保するためだけに owner を増やさない。
- `weight_bytes`、`host_pinned_bytes`、`HostMemoryBytes`、EXL3 shape、stop tokens、MTP capability 等の実データを必要な caller に供給する。diagnostic を削除して LOC 削減としない。memory budget は Gate 3 の正本。

### 6.3 PLaMo3 / Hunyuan / Hy4 / Inkling2 等

- `LoadedModel::plan_executor` に残っていた PLaMo3/Hunyuan のモデル固有 Graph/geometry/RoPE producer は各 family の model 定義へ置く。既存 compiler/LocalRuntime で動く範囲は同じ契約へ接続する。Megakernel/融合経路を壊さない。
- 元 ZIP で TP/PP の接続が unsupported のモデルについては、その制約を維持する。Hy4 等についても現行 capability が確認できた範囲だけ扱う。
- Inkling2 の独自 `Executor` と `engine/inkling2_generation.cpp` / `LoadedModel::create_inkling2_executor` は例外。共通 Graph/Program へ適合する根拠と性能検証がない限り強制統合しない。独立した用途、依存境界、所有権、将来の検証項目を記録する。独自 Executor を理由に Qwen 用の別 Runtime を残さない。

### 6.4 呼出し側の移行

engine、apps、bench、tests の旧 family `plan_*` / `create_*` API 呼出しを検索する。production は共通 compile/LocalRuntime 正本へ移行する。単体テストが意図的に共通 `create_executor_from_plan` を直接使うことは許容する。test fixture のモデル固有条件を失わない。公開互換性が実際に必要な API は根拠を示し最小委譲に限定し、Gate 9 で削除可否を再判定する。

**完了条件:** loader/producer の選択が一元化され、共通 Runtime からモデル factory、具体 family、具体型 accessor への逆依存がない。metadata/diagnostics と既存対応範囲が保持される。

## 7. G5-F: Family runtime/ の残存ファイルと CMake の整理

### 7.1 具体的な配置判断

| 元 ZIP の内容 | Gate 5 での処置（現行実装を優先） |
|---|---|
| `qwen35/runtime/executor_model.cpp` | Definition の残存実装を `qwen35/model/` へ。plan/create wrapper は削除 |
| 各 family の `runtime/tp_rank_model.cpp` / `pipeline_stage_model.cpp` | partition load と model owner は `weights/` または `model/`。adapter の共通部分はモデル接続の正本。Executor/Pool 生成は削除 |
| `qwen35moe/runtime/executor_footprint.cpp` / `qwen4exp/runtime/executor_footprint.h` | Gate 3 の正本との重複を削除。残存 estimate は用途ごとに整理 |
| `qwen4moe/runtime/executor.cpp` | 必要な Lowering producer を model/ へ。既存共通 API を直接利用 |
| `qwen4exp/runtime/ple_input.*` | 正本の forwarding なら削除。必要なモデル固有入力部品は model/ へ（Gate 6 で共有化） |
| `qwen35/runtime/{executor,continuous_batcher,prefix_cache,...}.h` | 共通型/関数の再公開を caller から除去。正本の namespace/header を参照 |
| family 固有の MTP graph/weights、loop adapter | model/weights/mtp 等の実責務に従い維持。共通 drafter lifecycle は `runtime/` |

この表は全ファイルの機械的な移動先指定ではない。model 固有処理と共通処理が一つの関数に混在するなら分離してから配置する。`runtime/` を `execution/` に改名しただけで成功扱いにしない。

### 7.2 目標（Gate 5 時点）

```text
src/shelf/models/
  qwen35/       model/ weights/ ...   # 既存 namespace を維持
  qwen35moe/    model/ weights/ ...   # Gate 7 まで identity 維持
  qwen4exp/     model/ weights/ ...
  qwen4moe/     model/ weights/ ...
  common/       ...                  # Gate 6 で qwen_backbone を確立
  loaded_model.cpp / model factory / ...
src/shelf/runtime/
  共通 compiler / MemoryPlan / LocalRuntime / Coordinator / speculation
```

`include/shelf/` も実装と対応させる。共通対象 family の独立 Runtime ディレクトリは原則廃止。残存するものがあればファイル/シンボル単位で必要性と後続 Gate を記録する。空ディレクトリや旧 forwarding include tree は残さない。

### 7.3 CMake

元 ZIP には `shelf_qwen35_runtime` があり、Qwen35 の `executor_model.cpp`、`tp_rank_model.cpp`、`pipeline_stage_model.cpp` を含む。`shelf_models`、`shelf_qwen4moe`、各種テスト/apps から利用されている。Gate 1〜4 後の target graph を再確認する。

1. 移動した model producer / weight adapter は対応する既存 family/model target に一度だけ登録する。新たな family runtime target を追加しない。
2. 共通実装は既存 `shelf_runtime`、`shelf_inference_execution`、`shelf_mtp` 等の正本に置く。元の target 分離にはビルド順序や依存サイクル回避の理由があり得るため、無条件に全 target を一つにしない。
3. `shelf_qwen35_runtime` の責務と実体がなくなった時点で削除し、consumer を必要な実体 target へ変更する。もし実際に必要な model adapter の build target を残すなら family model/adapter として正しい名前・依存・責務を持たせる。空 alias target や全リンクを引き込む互換 target の恒久化は禁止する。
4. `target_link_libraries` の PUBLIC/PRIVATE、推移的な依存、source registration、HIP architecture、`SHELF_HIP_GRAPH` の定義、compile flags を確認する。単に未解決シンボルを解消するため `shelf_runtime` から `shelf_models` や Qwen target へリンクしない。
5. test/apps/bench の link 先、`cmake/tests.cmake` の登録名/label/timeout/GPU resource wrapper、`cmake/apps.cmake` を維持する。ヘッダを正本へ変更しても build から落ちたテストを成功扱いにしない。

**完了条件:** family runtime target の不要な実体・alias・重複 source 登録がない。必要な model adapter は Runtime ではなく接続層に属し、依存方向を説明できる。

## 8. G5-G: 境界テストとコード重複の監査

既存 `tests/unit/test_architecture_boundaries.cpp` を拡張する。Gate 1〜4 の検査を維持する。文字列の名称禁止だけでなく、include/target dependency と production call site を検査する。

- 共通 Runtime/Inference/Weights/Kernels/Core が具体 family/backbone/factory を include/link しない。
- family の model producer が `create_executor_from_plan`、Pool allocation、共通 MemoryPlan の再計算、worker/transport/shutdown を所有しない。正当な weight allocation、モデル固有 host table、独自 Executor は区別する。
- family の `plan_*executor` / `create_*executor` が共通 target executor を別経路で構築していない。
- すべての共通対象 family が Gate 2 の Definition 正本と Gate 4 の LocalRuntime を使う。
- 旧 alias の削除により tests/apps が別 family の namespace から共通型を取得していない。
- CMake で production ソースの登録漏れ/重複登録/循環依存がない。rename しただけの target で境界をごまかさない。
- Gate 6/7 で解消予定の既存 Qwen family 間依存は正確な対象・理由・解消 Gate を台帳に残す。新規依存を追加しない。Gate 1 の Runtime 境界に例外を増やさない。

LOC は production の追加、削除、純増減を別々に記録する。共通化前後の target executor plan/create/owner 実装数、adapter virtual methods 数、alias/header 数、target 数も記録する。必要なテスト・Status・診断・性能最適化を削除して指標を達成しない。

**完了条件:** 新しい family を追加する際に共通 target Runtime を書く必要がないことをコードの構造とテストで確認できる。

## 9. G5-H: ビルド・回帰・性能検証

### 9.1 ビルド

Gate 4 と同一の正式 build 手順、gfx1201、Release、ROCm、HIP Graph の設定を使用する。例:

```bash
cmake -S . -B build-gate5 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSHELF_ROCM_ROOT="$(rocm-sdk path --root)" \
  -DCMAKE_PREFIX_PATH="$(rocm-sdk path --cmake)" \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT="$(rocm-sdk path --root)" \
  -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DSHELF_BUILD_TESTS=ON
cmake --build build-gate5 --parallel
ctest --test-dir build-gate5 -N
ctest --test-dir build-gate5 -L '^cpu$' --output-on-failure
ctest --test-dir build-gate5 -R '^test_architecture_boundaries$' --output-on-failure
```

source 移動・target 削除後は clean build を実施し、旧 object や stale include がなくてもビルドできることを確認する。変更前後の `ctest -N` を比較する。GPU/外部 checkpoint の test は登録と必要資源を確認して実行し、未実行は未検証とする。

### 9.2 重点テスト（元 ZIP の登録名）

| 分類 | 既存テスト |
|---|---|
| identity / weights / partition | `test_model_identity`、`test_qwen35_tensor_parallel_plan`、`test_qwen35_tp_context`、`test_qwen35_pipeline_stage`、`test_qwen35moe_tensor_parallel_plan`、`test_weight_slot_validation` |
| Qwen35 Dense / MoE | `test_qwen35_tp_execution`、`test_qwen35_tp_e2e`、`test_qwen35moe_model_load`、`test_qwen35moe_executor`、`test_qwen35moe_exl3`、`test_qwen35moe_tp_execution`、`test_qwen35moe_rows_parity` |
| Qwen4 | `test_qwen4exp_load`、`test_qwen4moe_load`、`test_qwen4moe_fp8_grouped`、`test_qwen4exp_lower`、`test_qwen4exp_ple_site`、`test_qwen4exp_ple_prefetch`、`test_qwen4exp_qsa_layer`、`test_qwen4exp_hyper_site`、`test_qwen4moe_embedding` |
| 特殊機能 / spec | `test_looped_qwen_contract`、`test_looped_qwen4exp_contract`、`test_qwen35moe_spec_verify_rollback`、`test_qwen35_mtp_lowering`、`test_qwen4exp_mtp`、`test_mtp_parity`、`test_mtp_parity_tp2`、`test_dflash2_tp_e2e`、`test_prefix_cache_batcher` |
| 非 Qwen / 共通 | `test_plamo3_lowering`、`test_hunyuan_dense_config`、`test_hunyuan_dense_lowering`、`test_executor_move_assignment`、`test_architecture_boundaries`、Gate 4 の lifecycle 検証 |

実際の登録名・対応構成は現行 `cmake/tests.cmake` / `ctest -N` で確認する。旧名のテストを架空の新名で実行しない。

### 9.3 追加テスト（既存 fixture への追加を優先）

- Single、TP rank、PP stage が同じ family producer を使用し、同じ local weights/geometry なら一致する Definition を生成すること。Graph の order、slot ID/role、shape、policy、state requirement、Program/Kernel 選択を比較する。
- local model owner の生存期間、borrow view の無効化、private weights、stage first/last、rank/stage context、shared PLE table の lifetime。
- post_create の一回実行、前段 failure、after_batch 一回登録、prefix restore、QSA/PleConv rollback、Expert Cache の residency と host allocation。
- unsupported checkpoint/parallel/spec の拒否、identity gate の tensor open 前の実行、`num_experts` に基づく Dense/MoE の既存解決。
- 同じ物理 GPU に共通 target Executor を二重作成しない。Gate 4 の shutdown/partial failure test を各対象 family で再利用する。
- Runtime が具体 family 型なしで test fixture の中立 Definition を受理する。モデル名 bool/enum がないと kernel/Graph を選べない設計に戻っていないこと。

### 9.4 E2E / 性能

Gate 0/4 と同条件で対象 checkpoint（既存の Dense、MoE、Qwen4Exp、Qwen4MoE、非 Qwen）、利用できる Single/TP/EP/PP/混合 topology、BF16/FP8/EXL3/MXFP4、既存 spec/loop/cache の組み合わせを比較する。実際に対応している組み合わせだけを受入対象とする。未対応と未検証は区別する。

Token/Logits/層 trace、State Commit/Rollback、KV pages/slots、Prefill/Decode/Verify tok/s、TTFT、model load/compile/初期化時間、VRAM resident/peak、Arena used/committed、host pinned/PLE/expert bytes、kernel launch/同期/通信、hook 回数を記録する。CPU/GPU 両方の回帰を調べる。性能劣化ゼロを目標とし、Gate 4 と同じばらつき・要調査閾値を使用する。有意な劣化は原因解消まで完了としない。

## 10. コミット・成果物・終了条件

| 工程 | 推奨 commit 内容 |
|---|---|
| G5-A | producer/adapter/owner/consumer/target 台帳と baseline |
| G5-B | 既存 model 接続契約の最小化、lifetime 検証 |
| G5-C | Qwen35 Dense/MoE の残存 runtime wrapper 除去 |
| G5-D | Qwen4Exp/MoE の残存 runtime wrapper 除去、hook 検証 |
| G5-E | Factory/LoadedModel/rank/stage の接続重複削減、非 Qwen |
| G5-F | family runtime ディレクトリ、不要 target/header、caller の整理 |
| G5-G/H | 境界テスト・文書、clean build、受入結果 |

各工程は独立したレビュー単位とする。既存不具合を発見した場合は構造移行と別 commit にし、再現テストを添付する。`docs/developer/architecture.md` と関連 docs、AGENTS.md の古い runtime family 説明は本 Gate の実態と既存 qwen35 名前制約に整合させる。未実装の Gate 6/7 を完了済みと記述しない。

```text
# Gate 5 実施結果
- base commit / final commit:
- Gate 4 の共通 owner/construct API:
- family ごとの loader / Definition producer / owner / hook の正本:
- 削除した plan/create/reserve/adapter/wrapper/target:
- 残存する runtime/、例外と理由、削除予定 Gate:
- CMake/include の依存検査:
- production LOC 追加/削除/純増減と生成経路数の比較:
- correctness / lifecycle / unsupported の検証結果:
- E2E / performance / VRAM / host memory / startup の比較:
- 未検証項目、既存不具合の独立修正:
- Gate 6/7/8 への引継ぎ:
- 判定: PASS / FAIL / 未検証
```

### 最終チェックリスト

- [ ] 全共通対象 family が Gate 2 の Definition と Gate 4 の LocalRuntime を利用する。
- [ ] family 別 target Executor の plan/create/Pool/budget/lifecycle の production 実装がない。
- [ ] Single/TP/PP で必要な model-specific load/partition/geometry は保持する。
- [ ] model owner は一つ、borrow の寿命、private weights、rank/stage view が安全。
- [ ] PLE/QSA/HyperConnection、Expert Cache、MTP、Looped、Prefix の機能・hook・状態が欠落していない。
- [ ] 共通型の正本を直接参照し、不要 alias と forwarding を残さない。
- [ ] Runtime から factory/具体 family への逆依存、第二の Runtime、巨大 Config/基底クラスがない。
- [ ] 既存 unsupported/capability、identity gate、`num_experts` の判定契約を維持。
- [ ] 不要な family runtime target を削除し、clean build と全 test 登録を確認。
- [ ] production 重複削減を確認し、診断/性能/精度/所有権を維持。
- [ ] Inkling2 等の正当な独自 Executor の例外は明記しており、強制統合していない。
- [ ] 未実施・未測定・skip を PASS としていない。

## 11. Gate 6 以降への引継ぎ

Gate 5 の到達点は **family は定義するだけ、共通 Runtime がコンパイル・計画・生成・実行を担当する** 状態である。これでモデルのディレクトリを動かしても Runtime の生成実装が増えない。

Gate 6 に、現在の `common/qwen_hybrid` / `common/qwen4_hybrid` と各 family に残る独立部品（GDN、GatedAttention、RoPE、QSA、PLE、HyperConnection）の API、Config 依存、weight binding、caller を渡す。`models/common/qwen_backbone` では部品のみ共有し、具体 family への逆依存や全機能必須の基底モデルを作らない。

Gate 7 に、Qwen35 Dense/MoE、Qwen4Exp/MoE の checkpoint identity、config/weight/loader の差分と重複、残存 family 間依存を渡す。Dense/MoE は family 内の構造差分、weight encoding は独立とし、未公開 Qwen4 Dense の先行実装は行わない。

Gate 8 に、既存 MTP/DFlash2/N-gram の proposal、target verify、commit/rollback、aux executor、state/owner、prefix/transport の契約と重複の台帳を渡す。Gate 5 では方式固有の実行 lifecycle を無理に統合しない。
