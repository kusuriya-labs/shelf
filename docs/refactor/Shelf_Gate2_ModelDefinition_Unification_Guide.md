# Shelf Gate 2 実施手順書 — Model Definition / Lowering 契約の統一

対象: `feature/qwen4-35b-fp8` を起点とする Gate 1 完了後のブランチ  
目的: モデルの定義・Lowering と共通 Runtime のコンパイルを分離し、同じモデルの Single GPU / TP / PP 用の定義生成を重複させない。

## 0. 作業指示と前提

以下を順に読み、整合性を確認する。

1. `AGENTS.md`、`docs/developer/architecture.md`、関連する性能・モデル対応文書。
2. `Shelf_Runtime_Architecture_Principles.md`（上位設計方針）。
3. `Shelf_Gate1_Runtime_Decoupling_Guide.md` と Gate 1 の実施結果・コミット・検証記録。
4. 本書。

本書は添付 ZIP `shelf-feature-qwen4-35b-fp8.zip` の Gate 1 前の実装に基づく。Gate 1 完了後のソースは未取得である。旧パス・型・関数名は調査の起点であり、現在の正本と突き合わせること。旧型、旧 alias、Qwen 固有 Config を復活させてはならない。

Gate 1 が実質的に完了していることを先に確認する。共通 Runtime の具体 family 依存や checkpoint identity による実行分岐が残っている場合は、Gate 1 の未完了項目として記録し解消する。Gate 1 の GPU 検証が未実施ならその事実を引き継ぎ、Gate 2 の最終判定を保留する。CPU 作業を進めてもよいが未測定を PASS にしない。

`<repo>/.worktrees/` に専用 worktree を作り、既存作業を破壊しない。各小工程の差分、ビルド、テストを記録してから次へ進む。回答・文書・コメントは自然な日本語とする。

### 0.1 Gate 2 の範囲

| 今回実施する | 次 Gate に残す |
|---|---|
| モデル非依存の定義生成契約を一つにする | 容量算出・MemoryPlan の統一（Gate 3） |
| family の Lowering producer とコンパイル処理を分離する | Single/TP/PP のリソース生成・所有権統合（Gate 4） |
| 同じ model instance の rank/stage/single 定義生成を同じ実装へ寄せる | family 別 Runtime の最終廃止（Gate 5） |
| Plan 作成時に埋めているモデル固有の初期化契約を定義へ移す | backbone 移動、Qwen4Exp/35B 統合、MoE ディレクトリ統合（Gate 6〜7） |
| MTP 等が既存共通 Executor を使う場合の入力契約を揃える | 投機推論の方式間統合（Gate 8） |

未公開 Qwen4 Dense の実装、新しい並列構成・量子化対応、Kernel の修正、演算の再構成は行わない。Inkling2 等の独自 Executor は適合性評価の例外とし、強制移植しない。

## 1. 目標アーキテクチャ

```mermaid
flowchart TD
    A[Checkpoint / Config / weights] --> B[Family adapter]
    P[Local partition / Stage / Lower options] --> B
    B --> D[中立な Model Definition]
    D --> C[共通 plan_executor]
    R[Runtime options / max_sequences] --> C
    C --> E[ExecutorPlan / ProgramSet]
    E --> F[既存 create_executor_from_plan]
    F --> G[Executor]
```

Family は「何を実行するか」を定義する。Runtime は「どうコンパイルして実行するか」を決定する。重みをロードする機構、状態の意味、演算順序を共通化の名目で変更しない。

### 1.1 正本の選定（最重要）

Gate 1 で中立化された `ExecutorModelInput` と関連する Geometry / State / I/O / policy 型を最優先で使用する。既存 `ExecutorConfig` のうち Lowering が参照する設定は、現段階では読み取り用の既存型・狭い view として利用してよい。

- `ModelDefinition` は概念名である。`ExecutorModelInput` が十分なら、その型を正本とする。別の `ModelDefinition`、`LoweredModel`、`CompiledModel` を連鎖させない。
- 定義生成により解決された `ExecutorConfig` の値が必要な場合、既存型を内包・移動する最小限の戻り値を用いるか既存入力へ統合する。どちらか一方を選び、全 producer で揃える。
- `ExecutorPlan` は唯一のコンパイル済み計画とする。新しい ProgramSet、IR、Graph、Compiler を追加しない。
- `plan_executor` がコンパイルの正本、`create_executor_from_plan` が計画に基づく Executor 構築の正本である。既存関数の改名は必須でない。
- runtime から `LoadedModel`、具体 family、checkpoint loader への依存を作らない。Factory/engine がモデルを選択して、解決済み値だけを Runtime へ渡す。

概念上の呼び出し:

```cpp
// 名前・型は例。Gate 1 後の実装を優先する。
auto definition = model.build_executor_input(lower_options);
if (!definition.ok()) return definition.status();
// definition が保持する解決済み config と input を利用する。
auto plan = runtime::plan_executor(/* resolved input */, max_sequences,
                                   /* resolved config */);
if (!plan.ok()) return plan.status();
// 既存の pool / arena を用いる。Gate 2 では生成順序を変更しない。
```

実装する `build_executor_input` 相当は、モデルに対する初期化時の関数であり、毎レイヤー・毎トークン呼ばれるインターフェースではない。

### 1.2 入力契約の責務表

| データ | 生成者 | 利用者 | 所有権・注意事項 |
|---|---|---|---|
| PrimitiveGraph、weight slots、static parameter slots | family Lowering | plan_executor | 既存順序・ID・binding を保存し、move する |
| layer output / trace / override mapping | family Lowering と共通 resolver | plan_executor | trace 名や ID 解決順序を維持 |
| global/local geometry、GDN/KV/QSA/PLE layout | family | runtime / pool planner | 同じ定義から取得。コピーされた Config を解釈しない |
| RoPE profile、stage、pipeline/external/draft hidden 幅 | family が確定 | compiler | global hidden と wide residual 等を混同しない |
| partition / Collective の要件 | family の分割規則と runtime の topology | compiler | TP/EP rank、stage 範囲の意味を維持 |
| max rows / max outputs / max sequences、backend | runtime options | compiler | CLI・環境変数と既存優先順位を維持 |
| 特殊化条件、Looped 実行条件 | family が解決した中立契約 | compiler / executor | モデル名の判定を復活させない |
| 初期化 hook と外部入力契約 | family または model adapter | create_executor_from_plan | 安定した owner を保持し、一度だけ登録 |
| ProgramSet、workspace、staging、arena bytes | 共通 compiler | runtime | family が再計算しない（予約概算の整理は Gate 3） |

`max_context_tokens` は QSA、PLE/MTP 等の定義にも影響する。runtime option だからといって Lowering が参照できなくなる設計にしない。定義生成時に必要な値を明示的に渡す。

## 2. G2-A: 現行の producer / consumer の棚卸し

### 2.1 ZIP で確認した対象（Gate 1 前のパス）

| 実装 | 現在の入口・内容 | Gate 2 の処置 |
|---|---|---|
| `src/shelf/models/qwen35/runtime/executor_model.cpp` | `plan_model_executor` が override 読込、LowerOptions、loop 情報、validator、input 作成、plan を実施 | 定義生成を切り出す |
| `src/shelf/models/qwen35moe/runtime/tp_rank_model.cpp` | `plan_executor_impl`、`plan_moe_model_executor`、`create_moe_model_executor` | Single/TP/PP で定義生成を共有 |
| `src/shelf/models/qwen4exp/runtime/tp_rank_model.cpp` | `plan_qwen4exp_model_executor`、QSA/PLE layout、loop、PLE hooks | 定義生成と hook 設定を共通契約へ |
| `src/shelf/models/qwen4moe/runtime/executor.cpp` | `plan_model_executor`、`state_pool_layouts`、PLE hooks | 同じ契約へ。Exp とのモデル統合はしない |
| `src/shelf/models/loaded_model.cpp` | `LoadedModel::plan_executor` の family dispatch、PLaMo/Hunyuan の直組み、Exp の expert cache hook | 定義生成の dispatch に変更 |
| `src/shelf/models/*/runtime/tp_rank_model.cpp` | rank adapter の `plan_executor` / `create_executor` | rank の定義生成を公開 |
| `src/shelf/models/*/runtime/pipeline_stage_model.cpp` | stage adapter の `plan_executor` | stage の定義生成を公開 |
| `src/shelf/runtime/mtp/mtp_drafter.cpp` | single/shared draft の `ExecutorModelInput` 生成 | 同じ中立契約を使用。方式固有処理は維持 |
| `src/shelf/engine/compute_session.hip` | Single の plan 呼出し | runtime の共通 compiler に接続 |
| `src/shelf/runtime/tp/tensor_parallel.cpp` | TP rank の plan 呼出し | 同上 |
| `src/shelf/runtime/tp/pipeline_parallel.cpp` | PP stage の plan 呼出し | 同上 |
| `include/shelf/runtime/executor.h` / `src/shelf/runtime/executor.hip` | `ExecutorModelInput`、`ExecutorPlan`、`plan_executor`、`create_executor_from_plan` | 既存中立契約を正本化 |

Gate 1 で移動済みのヘッダは現行パスを使う。Gate 1 の境界テストの対象も確認する。

### 2.2 作業前のコマンド例

```bash
git rev-parse HEAD
git status --short
rg -n 'ExecutorModelInput|RuntimeModelView|ExecutorPlan' include src tests
rg -n 'plan_executor\(|plan_model_executor\(|plan_moe_model_executor\(|plan_qwen4exp_model_executor\(' include src tests
rg -n 'create_executor_from_plan\(|create_model_executor\(|create_moe_model_executor\(' include src tests
rg -n 'post_create|after_batch|external_input_preparer|external_prefix_restore|external_input_stateless|validate_geometry' include src tests
rg -n 'lower_.*to_primitives|LowerOptions|MtpDrafterInput|read_layer_override_sources' include src tests
rg -n 'shelf_runtime|shelf_models|shelf_qwen' cmake/targets.cmake
```

成果物: producer/consumer 一覧（production・tests・bench・apps の別、実際のファイル:行、現在の契約、変更先、例外）。`docs/developer/refactor/` 等、既存規約に沿う場所へ保存する。現在使われていない関数は呼出しとリンクの有無を確認し、推測で削除しない。

### 2.3 ベースライン

Gate 1 完了コミットを Gate 2 の比較基準として固定する。Gate 0 との比較記録も継続する。設定、実際の対応モデル、量子化、Topology、HIP Graph、Looped、MTP/DFlash2、seed、入力列、ROCm バージョン、GPU clock、ビルド条件を保存する。

Graph/Plan の比較用 snapshot はデバッグ・テスト専用にする。本番に常時 dump や hashing を追加しない。比較では生ポインタ、GPU address、unordered container の非意味的順序を正規化する。ただし演算順序、slot index、通信順序をソートで隠さない。

**完了条件:** 全入口と対応範囲が列挙され、同条件の baseline を再現できる。現行 Gate 1 の型を特定した。

## 3. G2-B: 共通 Definition 契約を確定する

### 3.1 実装順序

1. Gate 1 後の `ExecutorModelInput`、`ExecutorConfig`、`ExecutorPlan`、中立 state/geometry 型の全フィールドと読み書き箇所を一覧化する。
2. family が埋める値、呼出し側が指定する値、コンパイル後にのみ確定する値を区分する。
3. 既存 input がすべて保持できるなら型追加なしで使用する。解決済み config または初期化 hook の返却が必要なら最小の集約だけ追加する。
4. `plan_executor` に Definition を一度だけ渡せる API を用意する。既存 overload で足りる場合は新設しない。
5. common compiler に渡す前に失敗した場合、現在の Status とメッセージの意味を維持し、GPU allocation を始めない。

### 3.2 hook の扱い（移行時の落とし穴）

ZIP では Qwen4Exp/4MoE が plan 作成後に `ExecutorPlan::post_create` を設定し、`LoadedModel` は Exp の cache hook を後付けで合成している。単純に producer を `ExecutorModelInput` 返却へ変えると、PLE と expert cache の初期化が消える。

既存の `post_create` の意味を変えず、定義から Plan への移送または共通の一回限りの合成を行う。新しい汎用 plugin framework は不要。

- `post_create` は Executor 構築時に一度だけ実行する。計画作成時に PLE runtime を作らない。
- `PleInputRuntime::create`、`external_input_preparer`、`external_prefix_restore`、`external_input_stateless` の登録条件、所有権、呼出し順序を維持する。
- `LoadedModel` にある `moe_cache_` の `after_batch` 登録は元の適用範囲を維持する。既存の前段 hook が失敗したら後段を実行しない。
- rank/stage で同じ hook が二重に登録されないこと。過去に登録されなかった構成へ無断で拡張しない。
- lambda は stack の局所変数や一時的な config/span を捕捉しない。既存 shared owner（PLE table、cache 等）または保証された寿命の値を利用する。
- Gate 1 の `GeometryValidator` が解決済み形状を保持する契約を維持する。モデル Config を callback に隠さない。

### 3.3 エラーと所有権

定義は move 後に無効になる前提とし、一回の compile で消費する。借用 weight/parameter は `LoadedModel` / rank/stage model / arena の寿命を越えない。Plan と Executor の move assignment、明示 `executor_shutdown`、破棄順序を変更しない。後から別 GPU 用に定義をコピーしない。

`max_sequences`、stage、TP context などの有効期間を監査する。既存 TP context を借用する場合、rank owner が Executor より先に破棄されないことをテストする。

**完了条件:** 共通 compiler が具体 family を参照せず Definition を受理できる。必要な hook、geometry、I/O、weight binding を欠落なく保持し、旧契約と重複する IR が存在しない。

## 4. G2-C: Qwen35 Dense / MoE の producer を分離する

### 4.1 Dense

旧 `qwen35/runtime/executor_model.cpp::plan_model_executor` の処理を、定義を作る処理と共通 compiler の呼出しに分ける。既存 `Qwen35LowerOptions` と `lower_qwen35_to_primitives` を維持する。

保持項目:

- `read_layer_override_sources` を一度だけ呼び、override layer の ID/span と host データを対応付ける。
- RoPE profile、stage、`emit_normed_token_hidden`、target hidden tap、TP context、`tp_combine_f32` を Lowering に渡す順序・値。
- Looped adapter、`loop_depth`、gate、`loop_cd_alpha`、core range、think token ID、追加 GDN/KV layer 数。Gate 1 の値解決を使い、再計算の正本を作らない。
- `validate_geometry` の適用条件とエラー。stage 有効時の loop 対応範囲を勝手に広げない。
- `exl3_linear_shape` は従来の解決済み値と一致させる。ロード済み weight の参照を保持する。

定義生成は Single (`LoadedModel`)、Dense TP rank、Dense PP stage のすべてで同じ本体を呼ぶ。stage/rank に固有な config 変換は薄い adapter に残す。

### 4.2 MoE

旧 `qwen35moe/runtime/tp_rank_model.cpp::plan_executor_impl` を定義生成の正本にする。`Qwen35MoeLowerOptions` と `lower_qwen35_moe_to_primitives` を維持する。

- TP size/rank、EP size/rank/enabled、stage、RoPE attention factor、hidden tap、override layers を欠落させない。
- grouped expert の `global_num_experts` / expert range 契約、MTP と TP の既存非対応条件を維持する。
- shared expert、routed expert、vocab の replicated/sharded 契約を変更しない。
- `LoadedModel` と MoE rank/stage が同じ producer を使用する。Dense 用 Lowering へ無理に統合しない。

同じ定義生成のために Dense/MoE 共通の巨大な `Transformer` 基底クラス、万能 options、template 階層を追加しない。共通化するのは現に同一の処理（例: override の入力準備）だけとする。

### 4.3 検証

旧 producer と新 producer で Graph/Program、workspace、weight binding、GDN/KV layout、loop、TP/EP communication、trace、external I/O を比較する。テスト用の旧関数は差分検証後に消し、二重実装を残さない。

**完了条件:** 各 Dense/MoE の定義生成が一箇所。Single/rank/stage は定義を生成して共通 compile に渡す。従来の対応範囲と性能が維持される。

## 5. G2-D: Qwen4Exp / Qwen4MoE の producer を分離する

Gate 2 では family ディレクトリの統合を行わない。既存 `common/qwen4_hybrid` の `lower_qwen4_to_primitives` を引き続き使用する。

### 5.1 Qwen4Exp

旧 `plan_qwen4exp_model_executor`（`qwen4exp/runtime/tp_rank_model.cpp`）から次の処理を定義生成へ切り出す。

- `Qwen4LowerOptions` の組立て（context、TP/EP、stage、hidden tap、normed hidden、loop など現行全項目）。
- `qwen4exp_state_pool_layouts` の解決済み QSA/PLE layout（attention layer 数、loop による追加 state、compress ratio、max blocks、PLE channel）。
- `Qwen4TextConfig` の内容を中立型へ解決する Gate 1 のコード。
- `validate_geometry` の loop 有効時の挙動。
- `post_create` の PLE 初期化処理（G2-B の規則）。
- `pipeline_hidden_width`、`normed_token_hidden_width`、MTP の wide residual と通常 hidden の区別。

`LoadedModel` の cache hook の合成は producer/adapter の構築境界で行い、compiler 本体に Qwen4 専用処理を入れない。

### 5.2 Qwen4MoE

旧 `qwen4moe/runtime/executor.cpp::plan_model_executor` について同様に分離する。

- `state_pool_layouts` の stage 範囲、attention/PLE layer 数と `max_context_tokens` の fallback（ZIP では 512）を維持する。
- QSA の block 算出、PLE `hc_count * hidden_size` の幅、PLE hooks、FP8 weight binding と EP 条件を維持する。
- Exp にのみある loop/cache 等を MoE 側へ無断で移植しない。

### 5.3 実際に同じコードだけ共通化する

Exp と MoE の state layout 計算や PLE hook 組立てに重複がある。既存の共有部品を利用できる場合は一つにする。ただし、旧実装の対応条件・loop・stage・fallback の違いを明示し、単純なコピー削除で同じ動作と仮定しない。

共通化する値は解決済みの状態要件であり、Qwen35 MoE Config を仮造して渡さない。現在の `common/qwen4_hybrid` 内の変更に留め、`common/qwen_backbone` への再配置は Gate 6 に残す。

**完了条件:** Exp と MoE が同じ中立 Definition 契約を生成する。両者で共通 compiler が使われ、全 hook と QSA/PLE state が保持される。各 checkpoint の identity、量子化対応は変更なし。

## 6. G2-E: 非 Qwen モデルと MTP の移行

### 6.1 PLaMo3 / Hunyuan

旧 `LoadedModel::plan_executor` の PLaMo3/Hunyuan 分岐はその場で Lowering、profile 解決、`ExecutorModelInput` 作成、compile を行っている。

- 定義生成部分を各 family の既存 model/lowering コードまたは最小の adapter に切り出す。
- Hunyuan の `resolve_rope_profile`、PLaMo の local/full RoPE profile（YaRN、float32 frequency、theta、factor、beta、truncate 等）を変更しない。
- TP/PP、hidden taps、external hidden 等の未対応モードの拒否を従来どおり維持する。
- 特化 Megakernel・融合・EXL3 projection の選択は Gate 1 の意味的 policy を用いる。モデル名判定を再導入しない。
- family 内部の旧 hybrid config の整理が Gate 1 で未対象だった場合でも、中立契約の外へ漏らさない。

### 6.2 MTP / DFlash2

`runtime/mtp/mtp_drafter.cpp` の single/shared draft は既存 `ExecutorModelInput` を作る。Target と同じ正本を使い、drafter が必要とする external hidden/mask、normed hidden、RoPE、ring KV、wide residual の契約を明示する。既存 `MtpDrafterInput` は drafter 固有の契約として必要であれば残すが、中立 input と同じ Graph/slot を二重所有しない。

MTP の予約量計算は Gate 3。drafter の compile を予約のたびに実行するよう変更しない。DFlash2 の独自 proposal executor や target verify の処理は既存構造を維持し、共通 Executor を利用している箇所にのみ同じ契約を適用する。N-gram や DFlash2 を無理に Graph producer にしない。

### 6.3 独自 Executor の例外

`LoadedModel::create_inkling2_executor` は別の契約である。既存動作を保つ。Hy4 等の他の専用経路についても現在の dispatch と実行基盤を確認し、共通 Executor を使用しない経路を例外一覧へ記録する。例外は Runtime から family への逆依存を許す理由にしない。

**完了条件:** 共通 Executor 対応の全モデル/ドラフト producer が同一の入力契約を利用する。独自 Executor の例外と根拠が明記される。

## 7. G2-F: Factory / Single / Rank / Stage の呼出し経路を統一する

Gate 1 で中立化された `TpRankModel` / `PipelineStageModel` の API を再確認する。現行の startup-only polymorphism は無理に template/継承階層へ置き換えない。

1. `LoadedModel` の dispatch を「family の定義生成を選ぶ」に限定する。identity gate と `num_experts` の Dense/MoE 判定は現状維持。
2. rank/stage adapter の `plan_executor` 相当を、定義を返す中立入口へ変更する。family が共通 `plan_executor` の内部実装を選択するのではなく、解決済み定義だけを返す。
3. `engine/compute_session.hip`、`runtime/tp/tensor_parallel.cpp`、`runtime/tp/pipeline_parallel.cpp` の plan 生成を共通 compiler へ接続する。呼出し側の max rows / sequences / stage / tp / policy の値を保存する。
4. 既存テスト・bench・apps に残る family `plan_*` / `create_*` を移行する。公開互換 API が必要なら既存の単純委譲のみを一時的に維持し、根拠と削除 Gate を記録する。
5. family の処理が複製された plan 関数は削除する。Gate 4/5 で取り除くライフサイクル用 adapter は残してよいが、新しい恒久 wrapper を作らない。
6. `plan_executor` は各 executor の必要な計画構築につき一回。Gate 2 のために Graph を先に構築して破棄したり、別の path で再構築したりしない。

### 7.1 禁止例

```cpp
// 禁止: family が共通の名前で別実装を作る。
class Qwen4RuntimeCompiler { /* compile と memory plan のコピー */ };
// 禁止: ModelDefinition に checkpoint config や family enum を渡し、
// runtime で switch して元の producer を呼ぶ。
```

**完了条件:** Single/TP/PP が同じ共通 compiler に定義を渡す。モデル固有 producer は graph/geometry/weights/policy の生成まで。メモリ予約と Pool 作成の既存順序は未変更。

## 8. G2-G: 境界テスト、正しさ、性能検証

### 8.1 ビルドと静的検査

Gate 1 と同じ ROCm SDK、gfx1201、CMake 設定を用いる。既存の正式ビルド手順が優先。

```bash
cmake -S . -B build-gate2 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSHELF_ROCM_ROOT="$(rocm-sdk path --root)" \
  -DCMAKE_PREFIX_PATH="$(rocm-sdk path --cmake)" \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT="$(rocm-sdk path --root)" \
  -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DSHELF_BUILD_TESTS=ON
cmake --build build-gate2 --parallel
ctest --test-dir build-gate2 -N
ctest --test-dir build-gate2 -R '^test_architecture_boundaries$' --output-on-failure
ctest --test-dir build-gate2 -L '^cpu$' --output-on-failure
```

`cmake/tests.cmake`、`ctest -N` で label、GPU 資源 wrapper、外部 checkpoint、条件付き登録を確認する。GPU テストは既存 wrapper と計測手順に従う。

`test_architecture_boundaries.cpp` を更新し、Gate 1 の規則を維持する。共通 runtime/compiler が具体 family に依存しないことを include と CMake target の両方で検査。family が独立した Program コンパイルや ExecutorPlan の組立てを持ち込んでいないことを確認する。Graph を Lowering すること自体は family の正当な責務である。

### 8.2 既存テストの重点対象（ZIP の登録名）

| 領域 | 対象 |
|---|---|
| 境界・identity | `test_architecture_boundaries`, `test_model_identity` |
| Dense / TP / PP | `test_qwen35_lowering_contract`, `test_qwen35_pipeline_lowering`, `test_qwen35_tp_execution`, `test_qwen35_tp_e2e` |
| MoE | `test_qwen35moe_lowering`, `test_qwen35moe_executor`, `test_qwen35moe_rows_parity`, `test_qwen35moe_tp_execution` |
| Qwen4 | `test_qwen4exp_lower`, `test_qsa_indexer_lowering`, `test_qwen4moe_load`, `test_qwen4moe_fp8_grouped`, `test_qwen4moe_embedding` |
| Program | `test_program_workspace_lifetime`, `test_program_moe_plan`, `test_program_hyper_connection`, `test_program_quant_contract`, `test_program_activation_planes`, `test_program_block_scaled_lowering` |
| 非 Qwen | `test_plamo3_lowering`, `test_hunyuan_dense_lowering`, `test_plamo3_megakernel`, `test_hunyuan_dense_megakernel` |
| Looped/投機 | `test_looped_qwen_contract`, `test_looped_qwen4exp_contract`, `test_qwen35_mtp_lowering`, `test_qwen4exp_mtp`, `test_dflash2_tp_e2e` |
| state/所有権 | `test_qsa_state_pool`, `test_prefix_cache`, `test_prefix_cache_batcher`, `test_executor_move_assignment` |

上記は重点対象であって全テストの代替ではない。外部ファイル必須・GPU 数不足・skip は明示し PASS としない。

### 8.3 追加する検証（既存テストへ追加することを優先）

| ID | 内容 | 合格条件 |
|---|---|---|
| D1 | 旧 producer と新 producer の定義比較 | Primitive の順序・attr・shape・dtype・IO・state slot・weight binding が等しい |
| D2 | compile 後の ProgramSet 比較 | row bucket、op、fusion、launch 選択、workspace、staging、TP schedule、arena bytes が同じ |
| D3 | 同じ local partition を Single/rank/stage adapter から与える | 同一入力で同一定義、異なる stage/TP では意図した差のみ |
| D4 | PLE hook と cache hook | 一回だけ登録、prefix restore、stateless gather、after_batch の既存動作を維持 |
| D5 | hook のエラー | 元の Status を伝播し、後続 hook 未実行、既存 shutdown を維持 |
| D6 | move/lifetime | input/plan move 後に weight/context/table が有効。GPU 同期やコピーを増やさない |
| D7 | unsupported | 未対応 identity/TP/PP/Looped/hidden mode が以前と同様に拒否される |
| D8 | Looped/QSA/PLE/TP/EP | layer/state slot 数、境界 hidden 幅、MTP tap 数を baseline と比較 |
| D9 | Graph/Program 構築回数 | 同一 executor の通常構築で余分な Lowering/compile が発生しない |

### 8.4 E2E / 性能

Gate 0/1 と同じ代表チェックポイント、token 列、並列構成、量子化方式で Prefill/Decode/Verify を測定。Qwen35 Dense/BF16/FP8/EXL3、Qwen35 MoE、Qwen4Exp EXL3/MXFP4、Qwen4MoE FP8、PLaMo3/Hunyuan、既存対応の TP/EP/PP、Looped、MTP/DFlash2、prefix cache を対象にする。モデル×形式×構成の未対応直積はテスト対象にしない。

決定論的条件では token、logits、state 更新を比較する。ビット一致できない既存演算は既存基準と差分を記録する。TTFT、Prefill t/s、Decode t/s、Verify、launch 数、GPU allocation/peak、Graph capture、初期化時間、通信を比較する。旧 Gate の 2% は調査開始の暫定閾値であり許容劣化ではない。測定ばらつき以上の劣化は原因を解消するまで未完了。

## 9. コミット計画と成果物

| コミット単位 | 内容 |
|---|---|
| G2-A | 現状調査・baseline・producer 台帳 |
| G2-B | 正本契約と hook 移送、最小テスト |
| G2-C | Qwen35 Dense/MoE producer 移行 |
| G2-D | Qwen4Exp/MoE producer 移行 |
| G2-E | PLaMo/Hunyuan/MTP 等の移行・例外整理 |
| G2-F | factory/rank/stage/engine 呼出しの切替、不要入口削除 |
| G2-G | 境界テスト、回帰結果、文書更新 |

各コミットでビルド可能な状態を維持する。途中の移行用 shim は最小限・削除条件付き。コード量削減のためにテストを削除しない。

### 9.1 終了報告テンプレート

```markdown
# Gate 2 実施結果
- baseline commit / final commit:
- Gate 1 の未検証事項:
- 正本として採用した入力型 / compiler API:
- producer の移行一覧（旧入口 → 新入口、single/rank/stage の利用箇所）:
- hook と所有権の変更:
- 廃止した重複実装、残した adapter と理由:
- 例外の専用 Executor と根拠:
- production 差分行数（追加/削除、テスト別計上）:
- Graph/Program parity、正しさ、性能、初期化時間:
- PASS / FAIL / SKIP / 未実施の一覧:
- Gate 3 へ残す容量計算・予約 API の台帳:
- 総合判定:
```

### 9.2 最終チェックリスト

- [ ] 全共通 Executor 対応モデルが中立な Definition の同じ契約を利用する。
- [ ] `ExecutorModelInput` / `ExecutorPlan` と同じ責務の別 IR がない。
- [ ] family が別の compile/ProgramSet 生成経路を持たない。
- [ ] Single / TP / PP で同じモデル定義生成本体を共有する。
- [ ] Graph/slot/shape/state/通信/特殊化/hook が従来と一致する。
- [ ] unsupported の挙動が維持され、checkpoint 名を runtime の条件に使わない。
- [ ] 一時オブジェクトへの参照、重複 Lowering、二重 hook 登録がない。
- [ ] Gate 1 の境界テストと既存回帰が維持される。
- [ ] 精度・性能・メモリ・初期化時間が検証済み。skip は未検証と表示。
- [ ] Gate 3 の対象となる概算/実計画/予算の呼出し箇所が整理されている。

## 10. Gate 3 への引継ぎ

Gate 2 の結果は、どの family も同じ定義から共通の `ExecutorPlan` を生成できる状態である。まだ MemoryPlan の複数経路、MTP/DFlash2 reserve の概算、各 rank/stage のメモリ生成経路は残り得る。これらは Gate 3/4 の作業であり、Gate 2 の追加要求ではない。

Gate 3 には、各 Plan の `arena_bytes`、workspace/staging、state layout、IO shape、max_sequences、実割当量の比較、予約 API と用途の台帳を渡す。family のディレクトリ移動を前倒ししない。
