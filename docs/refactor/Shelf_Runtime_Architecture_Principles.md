# Shelf — Runtime 中心のアーキテクチャ設計大方針

## 0. 本文書の位置付け

本書は Shelf のモデルアーキテクチャおよび Runtime の整理における上位設計方針である。個別ファイルの移動や実装手順ではなく、将来のモデル追加・量子化方式追加・並列実行方式追加においても維持する責務と依存関係を定義する。

既存の `Shelf_ModelFamily_Refactoring_Guide_v2.md` は具体的な移行手順の参考とし、Runtime の構成・共通化の範囲については本書を踏まえて見直す。実装着手前に現行の `AGENTS.md`、設計文書、コード、テストとの整合性を確認すること。矛盾がある場合は根拠を明示し、解消せずに既存契約を変更しない。

本書に示す新規型名・ディレクトリ名・API は設計上の候補である。同等の既存機構がある場合はそれを正本として再利用し、同じ責務を持つ型や層を追加しない。

## 1. 目的

Shelf を、**AMD RDNA4 に特化した、モデルの演算グラフを高速な実行 Program に変換する推論コンパイラ兼 Runtime** として整理する。

モデルごとに推論エンジンを実装するのではなく、モデル固有の構造を共通の実行契約へ変換し、可能な限り同一の Runtime で実行する。

設計の優先順位は次のとおりとする。

1. 推論結果の正しさと状態の整合性を維持する。
2. RDNA4 上での推論性能・メモリ効率を維持する。共通化のために性能を犠牲にしない。
3. モデルアーキテクチャと実行機構の責務を分離する。
4. 同一の責務・契約・実装の正本を一つにし、コード重複を削減する。
5. モデル追加による Runtime 全体への修正波及を最小化する。

行数の削減やディレクトリの統合自体を目的としない。似ているだけで意味の異なる処理を、無理に共通化してはならない。

## 2. 基本アーキテクチャ

```mermaid
flowchart TD
    Q35[Qwen3.5] --> MD[Model Definition]
    Q4[Qwen4] --> MD
    OTHER[その他の対応モデル] --> MD
    MD --> COMP[Runtime Compiler]
    COMP --> PLAN[Execution Plan]
    PLAN --> RT[Runtime Executor]
    RT --> KERNEL[RDNA4 Kernels]
```

| 段階 | 責務 |
|---|---|
| Model Definition | checkpoint の解釈、重みの対応付け、モデル固有の演算グラフ、必要な状態・入出力・分割規則の定義 |
| Runtime Compiler | グラフから実行可能な Program を生成する。Kernel 選択、演算融合、実行計画、メモリ・通信計画を担当する |
| Execution Plan | Program、重みへの参照、状態レイアウト、Workspace、通信・実行条件等を保持する解決済みの計画 |
| Runtime Executor | 計画に従いリソースを確保し、Prefill・Decode・Verify を実行する |
| Kernels | GPU 上の演算とデータ移動を実装する。必要に応じて演算融合・形式別・形状別の特殊化を行う |

既存の `PrimitiveGraph`、`Program` / `ProgramSet`、`MatrixWeight`、`ScheduledBatch`、State Pool、`plan_executor()`、`execute_program()` 等を活用する。これらと並行する第二のグラフ IR、Program 実行器、メモリ管理機構を新設しない。

抽象化はロード・Lowering・計画生成時に解決する。ホットパスでは解決済みの計画を実行する。

## 3. 目標ディレクトリ構造

```text
src/shelf/
├── engine/                         # サービス、セッション、モデルとRuntimeの接続
├── models/
│   ├── common/
│   │   └── qwen_backbone/          # Qwen系で共有するアーキテクチャ部品
│   │       ├── gdn/
│   │       ├── gated_attention/
│   │       ├── rope/
│   │       ├── qsa/
│   │       ├── ple/
│   │       └── hyper_connection/
│   ├── qwen35/
│   │   ├── model/                  # Qwen3.5の構造・組み合わせ
│   │   ├── weights/                # checkpoint契約
│   │   └── moe/                    # MoE固有の構造・契約
│   ├── qwen4/
│   │   ├── model/                  # Qwen4の構造・組み合わせ
│   │   ├── weights/                # checkpoint契約
│   │   └── moe/                    # MoE固有の構造・契約
│   ├── plamo3/
│   ├── hunyuan_dense/
│   └── ...                        # その他の既存family・モデル選択機構
├── runtime/
│   ├── graph/                     # PrimitiveGraph、Emitter、Lowering結果
│   ├── program/                   # Program生成、最適化、実行計画への変換
│   ├── planning/                  # 状態、メモリ、実行計画
│   ├── executor/                  # ローカル実行単位、リソース所有、HIP Graph
│   ├── parallel/                  # TP、EP、PP、Topology、通信
│   └── speculation/               # 投機推論の共通実行管理・方式別戦略
├── inference/
│   ├── execution/                 # Kernel選択、Dispatch、演算実行
│   ├── state/                     # KV、GDN、QSA、PLE等の状態管理
│   ├── scheduling/                # Continuous Batching、Token Budget
│   └── prefix/                    # Prefix Cache
├── weights/                       # 重みの表現、ロード、配置、分割の実行
├── quantization/                  # 量子化形式、Codec
├── kernels/                       # GPU/CPU演算実装、Fused Kernel
└── core/                          # GPU、Arena、Tensor等の基礎機構
```

`include/shelf/` も同じ責務に従う。既存のディレクトリで同じ責務を持つものは、不要な名称変更や階層追加をせず活用する。小さな機能に専用ディレクトリを強制しない。

**family 配下の `runtime/` は原則として廃止する。** 現在そこに存在するモデル固有の実行要件の定義は `model/` 等へ、汎用の実行・初期化処理は共通 Runtime へ移す。ただし独自の実行契約を必要とする既存モデルを、性能や正しさを損なってまで統合しない。

## 4. Model Family と共有 Backbone

### 4.1 Family の責務

Family はモデル固有の数学的構造および checkpoint 契約のみを所有する。

- config の解釈、checkpoint identity の解決、tensor 名と重みの対応付け。
- モデル固有の形状検証、重みの分割規則、レイヤー構成、演算順序、Residual 接続。
- Attention、GDN、QSA、PLE、HyperConnection、Dense FFN、MoE 等の部品の組み合わせ。
- 必要な状態、モデル入出力、並列実行の制約、投機推論向けのグラフや tap などの定義。

Family は Executor の生成・管理、GPU メモリ容量の算出、状態 Pool の所有、Batch Scheduling、通信の実行を担当しない。

### 4.2 `common/qwen_backbone` の責務

`qwen_backbone` は Qwen 系アーキテクチャの再利用可能な部品群とする。全機能を必須とする巨大な Transformer 基底クラスにはしない。

- GDN、GatedAttention、RoPE、QSA、PLE、HyperConnection 等の Qwen 方式の演算構築・Lowering を置く。
- 各部品は必要な Geometry、Weights、設定、入出力のみを受け取る。具体 family の Config やモデル全体に依存しない。
- どのレイヤーにどの部品を適用し、どう接続するかは各 family が決定する。
- モデル非依存の演算 Kernel、状態管理、重みロード機構は backbone に置かない。
- Qwen3.5 と Qwen4 は兄弟 family とし、互いの具体モデル実装に依存させない。

`models/common` はモデル構築のための共有部品に限定する。Runtime の共有機能の置き場として使わない。

### 4.3 Dense / MoE / Weight Encoding

Family はアーキテクチャの分類とし、Dense / MoE はその内部の FFN 構造として扱う。EXL3、FP8、MXFP4 等の重み形式を family の分類に使用しない。

| 分類軸 | 例 | 解決箇所 |
|---|---|---|
| Model Family | Qwen35、Qwen4 | モデル選択・checkpoint 解釈 |
| FFN 構造 | Dense、MoE | config 解釈・Lowering |
| Checkpoint 契約 | Qwen4Exp、Qwen4MoE 等 | family の weights / checkpoint adapter |
| Weight Encoding | BF16、FP8、EXL3、MXFP4 | MatrixWeight、weights、quantization |
| Execution Strategy | Prefill、Decode、Verify | Runtime Compiler / Executor |
| Parallel Strategy | Single GPU、TP、EP、PP | Runtime の Topology / Planning |

既存の `num_experts` による Dense / MoE 判定を維持する。将来 Dense と MoE がレイヤー単位で混在する場合も、レイヤー構造として表現できる設計とするが、未公開仕様を推測した先行実装は行わない。

Qwen4Exp と Qwen4MoE は共通のアーキテクチャ実装を利用し、checkpoint 固有の差分だけを adapter に残す。将来の Qwen4 Dense のために、共通部分が MoE を必須としない構造を目指す。既存の Qwen4 checkpoint の妥当性検証を弱めてはならない。

## 5. Family と Runtime の契約を一本化する

すべての共通 Runtime 対応モデルは、Lowering の結果をモデル非依存の実行契約として渡す。

```cpp
// 概念例。既存の ExecutorModelInput 等を整理して利用する。
struct ModelDefinition {
    PrimitiveGraph graph;
    std::vector<WeightSlot> weights;
    std::vector<StaticParameterSlot> parameters;

    ModelGeometry geometry;
    StateRequirements states;
    ModelIOLayout io;
    ExecutionRequirements requirements;
};
```

```cpp
// 概念上の処理順序。実際のAPIと所有権は現行実装に合わせて定義する。
auto definition = lower_model(checkpoint, model_options);
auto plan = runtime::compile(std::move(definition), runtime_options);
auto executor = runtime::create(std::move(plan), resources);
```

既存の `RuntimeModelView` や `ExecutorModelInput` が持つ `QwenHybridConfig` 等への依存は排除する。型の名前だけを変更した巨大な `CommonModelConfig` は作らない。

Runtime へ渡すのは用途別に解決済みの値・契約とする。

| 情報 | 契約の例 |
|---|---|
| モデル形状 | hidden 幅、vocab 幅、レイヤー範囲 |
| 状態 | KV / GDN / QSA / PLE 等の必要容量・形状・レイヤー配置 |
| 入出力 | Token、Hidden、Logits、Pipeline 境界、Draft tap |
| 実行要件 | 対応する実行モード、Graph capture 条件、特殊化に必要な意味的制約 |
| 並列要件 | 分割済み形状、通信位置、Collective、Stage 境界 |

モデル名・checkpoint の `model_type` を用いた Runtime 内部の処理分岐を禁止する。必要な差分は演算、状態レイアウト、実行要件、能力条件として表現する。ただし診断・ログ表示の識別情報は実行条件に用いない限り保持してよい。

重み、静的パラメータ、Graph、Plan の所有権と参照の有効期間を明示する。実行中に参照するデータを一時オブジェクトへ保持しない。

## 6. Runtime Compiler と Executor の責務

Runtime Compiler はモデルの構造を変更せず、実行方法を決定する。

- PrimitiveGraph の検証と Program / ProgramSet への変換。
- 重み形式、演算形状、GPU 特性に応じた Kernel 選択・特殊化。
- 既存の融合規則・実行条件に基づく最適化。
- Workspace、Staging、状態レイアウト、通信、実行計画の確定。

Runtime Executor は計画とリソースを受け取り、実行時の状態を管理する。モデル固有の演算順序や checkpoint の解釈を再実装しない。

Prefill、Decode、Verify は可能な限り同じ実行基盤を利用する。各モードの最適化された Program や HIP Graph は維持し、同一の Kernel 列への強制統合は行わない。

既存の `inference` は Program 実行や Kernel Dispatch、状態・スケジューリング等の低位機構を提供する。`runtime` はこれらを組み立てて実行計画とリソースのライフサイクルを管理する。同じ機能を両方のディレクトリに実装しない。

## 7. Single GPU / TP / EP / PP のローカル実行単位を共通化する

既存の `ParallelTopology` / `ParallelShape` を活用し、Single GPU を特別な別 Runtime として扱わない。

```text
Runtime Coordinator
  ├── Topology / 通信 / 実行順序
  ├── LocalRuntime (rank / stage A)
  │     ├── Executor / Program
  │     ├── State / Workspace / Pools
  │     └── GPU リソース
  └── LocalRuntime (rank / stage B ...)
```

`LocalRuntime` は概念上の共通ローカル実行単位である。既存 Executor や rank runtime を再利用し、同じ役割の wrapper を重ねない。

| 構成 | ローカル実行単位への追加条件 |
|---|---|
| Single GPU | 1 rank / 1 stage。通信不要 |
| TP | Tensor の分割、Collective、rank 間同期 |
| EP | Expert の配置、Routing に伴う通信、必要な residency 管理 |
| PP | Stage 範囲、Stage 間の activation 転送、実行順序 |
| 混合構成 | 既存の対応範囲内で上記を組み合わせる |

モデル固有の分割規則は family、分割の実行は weights / parallel、通信と実行順序は Coordinator、各 GPU の実行リソースは LocalRuntime が担当する。

Single GPU、TP、PP の初期化で重複する、ExecutorPlan、メモリ予算、状態 Pool の生成、GPU リソースの確保を共通化する。差分は明示的な計画・ポリシーとして与える。

Single GPU では不要な Coordinator の通信経路、ワーカースレッド、バリア、GPU 同期を追加しない。全 Topology で完全に同じ実行経路を使うことよりも、共通の構築機構と契約を使うことを優先する。

新たな TP / EP / PP 組み合わせのサポートを本リファクタリングの必須要件としない。

## 8. メモリ計画と所有権の正本

メモリ容量の算出と割り当て判断の正本を Runtime の Memory Planner に統一する。

```text
Weight footprint / resident weights
            ↓
Program / Workspace / Staging の要求
            ↓
Sequence / KV以外のState / Prefix / Speculation の要求
            ↓
各rankのMemory BudgetとKV容量を計画
            ↓
Topology全体の整合性を確認
            ↓
実行リソース確保・必要な検証
```

上記は論理的な順序であり、重みの事前見積り、Workspace と Batch 容量の相互依存、Graph capture 時の追加メモリ、Expert の動的 residency などは既存要件に応じて段階的に計画・確定する。

メモリ計画には、重み、Workspace、Staging、Sequence State、Recurrent State、Prefix Cache、Speculation、KV Cache、通信バッファ、安全マージンなどを含める。共有・別名参照する領域は重複計上しない。

- Family は必要な状態・形状を定義するだけとし、空き VRAM からの容量決定や Pool 作成を行わない。
- 各 rank の計画に基づき、Coordinator が分散実行全体で整合する容量・スロット数を決定する。
- 重み、Arena、State Pool、Workspace、Stream、HIP Graph 等の所有者と破棄順序を明確にする。
- 部分的な初期化失敗・OOM・実行終了時に、確保済みのリソースを確実に解放する。

## 9. MoE、量子化、投機推論の独立性

### MoE

| 責務 | 所有者 |
|---|---|
| Router の数式、Top-K の仕様、Shared Expert、レイヤー接続 | Family / backbone |
| Expert のロード、量子化された重みの表現、分割 | Weights / Quantization |
| Grouped GEMM、Routing / Combine 等の GPU 演算 | Kernels |
| Expert Cache、Residency、CPU Offload の実行管理 | Runtime / Inference |
| Expert Parallel の通信・配置計画 | Runtime / Parallel |

モデルごとの MoE Executor を作らず、モデル固有の演算グラフと汎用実行機構を分離する。必要な MoE 専用 Kernel や最適化された実行経路は維持する。

### 量子化

重み形式の違いを `MatrixWeight` 等の物理表現と Kernel Selector で扱う。新しい Codec や Linear Kernel の追加を理由に family を増やさない。ただし checkpoint 固有の tensor 名、pack 構造、形状契約は adapter に残す。

### 投機推論

MTP、DFlash2、N-gram 等の方式固有の Proposal 生成を分離し、可能な範囲で Target Executor、Verify、採用 Token の確定、Commit / Rollback の共通機構を再利用する。

```text
方式別 Proposal 生成
          ↓
Target Executor / Verify Batch
          ↓
Accept / Commit / Rollback
          ↓
KV・GDN・QSA・PLE等の状態整合性の維持
```

各方式固有の Verify Graph、Tree 仕様、Hidden tap、状態履歴、サンプリング契約、専用 Kernel を無理に同一化しない。共通化できることと、すべてのモデル・並列方式で利用可能であることを混同しない。

## 10. 依存関係の規則

```text
engine / model factory（具体familyとRuntimeを接続）
    ├── models/<family> → models/common/qwen_backbone
    │         └── モデル非依存の実行契約・重み契約
    └── runtime → inference / weights / quantization / kernels / core
```

- `qwen35` と `qwen4` は互いに依存しない。共有部品は `common/qwen_backbone` を参照する。
- Backbone は具体 family に依存しない。
- Runtime、Inference、Weights、Quantization、Kernels、Core は具体 family および Qwen 固有の backbone に依存しない。
- モデル選択や checkpoint identity の解決は factory 等の接続層に限定する。Runtime が factory を逆参照しない。
- 共通型は正本のヘッダ・namespace を直接参照する。family 名前空間からの互換 alias、意味のない forwarding wrapper を恒久化しない。
- CMake target と include の依存方向を一致させる。リンク時の推移的依存も含めて循環依存を禁止する。
- 既存の `qwen35` の namespace / directory を維持する。

## 11. RDNA4 性能契約

**共通化するのは責務と実行契約であって、GPU の実行単位ではない。**

以下を設計上の禁止事項とする。

- 共通化のためだけの巨大な Transformer 基底クラス、継承階層、不要な仮想関数を導入する。
- ホットパスに新たな family 判定、不要な動的 Dispatch、メモリ確保、同期、コピーを追加する。
- 既存 Fused Kernel を共通化のためだけに分割し、Kernel launch 数やメモリトラフィックを増やす。
- 未対応の GPU や Backend のための先行抽象化を導入する。
- 型名やディレクトリ名を変更しただけで依存関係が解消されたと判断する。
- 性能・精度の変化を伴うアルゴリズム変更を構造リファクタリングに混在させる。

モデルロード時・コンパイル時の分岐や特殊化は許容する。実行時に必要な分岐は Batch 形状や実行モード等の意味的な条件に基づくものとし、不要な追加コストがないことを測定で確認する。

## 12. 移行の優先順位

詳細手順は現行ブランチを再調査して作成・更新する。本書では依存関係を解く順序を定める。

| Gate | 作業 | 完了条件 |
|---|---|---|
| 0 | ベースラインの固定 | 精度、性能、メモリ、対応構成、現状の依存を記録 |
| 1 | Runtime のモデル固有型への依存除去 | QwenHybridConfig 等を Runtime の契約から排除 |
| 2 | Model Definition / Lowering 契約の統一 | 既存の共通 Executor 対応モデルが同じ契約を利用 |
| 3 | ExecutorPlan / MemoryPlan の正本化 | 重複する容量計算・リソース計画を整理 |
| 4 | ローカル実行単位の共通化 | Single GPU、TP、PP の重複する初期化処理を共通化。既存 EP も整合させる |
| 5 | Family 別 Runtime の整理 | 共通化対象の family 別 Executor 生成・管理を廃止 |
| 6 | 共通 Qwen Backbone の確立 | 部品が具体 family に依存しない |
| 7 | Qwen35 / Qwen4 / MoE / Loader の整理 | 兄弟 family の直接依存をなくし、checkpoint 差分を限定 |
| 8 | 投機推論の共通ライフサイクル整理 | 方式固有の性能と状態契約を維持しつつ、共通部分を正本化 |
| 9 | 旧実装、alias、wrapper、CMake の整理 | 移行用の重複実装・不要な互換層を除去 |
| 10 | 受入検証と設計文書更新 | 依存境界、正しさ、性能、リソース管理の検証を完了 |

不要な alias の除去は依存関係の解消に必要な場合、早い Gate で実施してよい。各 Gate を独立してレビュー・検証できる変更に分割し、既存テストを削除・緩和して成功扱いにしない。

Inkling2 等の独自 Executor を持つモデルは、共通実行契約への適合性を別途検証する。既存機能を壊す強制統合は行わない。例外の理由・適用範囲・依存境界を記録する。

## 13. 受入条件

- 既存の `test_architecture_boundaries.cpp` を強化し、include と CMake target の依存方向を検証する。文字列検索だけで境界の成立を判断しない。
- 共通 Runtime への具体 family 型・モデル名による実行分岐がないことを確認する。
- 既存の対応 checkpoint、重み形式、並列構成、投機推論方式で回帰テストを実施する。未対応の組み合わせを新たにサポートしたと主張しない。
- 決定論的条件では既存契約に応じて Token、Logits、状態更新を比較する。ビット一致を要求できない演算は既存の精度基準を使用し、理由を明示する。
- Prefill / Decode / Verify の性能、TTFT、GPU メモリ使用量、Workspace、Kernel launch 数、通信・同期を変更前と同条件で比較する。
- 状態の再利用、Prefix Cache、投機推論の Commit / Rollback、複数リクエスト、初期化失敗時の解放を検証する。
- 性能劣化ゼロを目標とする。測定ばらつきと実際の劣化を区別し、有意な劣化は原因解消まで完了としない。GPU 実測ができない場合は未検証として扱う。
- 旧実装と新実装の恒久的な併存、移行用 alias、重複するメモリ算出・実行器を残さない。必要な例外は理由を記録する。

## 14. 将来の拡張時の判断基準

| 追加する機能 | 原則として変更する場所 |
|---|---|
| 既存演算で表現できる新モデル | models/<family>、モデル選択層 |
| Qwen 世代間で共有可能な新構造 | common/qwen_backbone、利用する family |
| 新規演算 | Primitive / Program / Kernel と、それを利用するモデル |
| 新規量子化形式 | Weights / Quantization / Kernel Selector / Kernel |
| 新規並列実行方式 | Runtime / Parallel / Planning と、必要なモデル分割契約 |
| 新規投機推論方式 | Proposal 戦略と、必要な Verify・状態契約 |

新モデル追加のたびに `Executor`、`Memory Planner`、Single GPU / TP / PP の初期化経路、Scheduler をそれぞれ修正する構造に戻さない。

## 15. 最終原則

- **Backbone はモデル構築部品を定義する。**
- **Family は部品の組み合わせと checkpoint 契約を定義する。**
- **Runtime Compiler は実行方法を決定する。**
- **Runtime Executor は確定した計画を実行する。**
- **Kernel は RDNA4 上で最速の実装を提供する。**

モデルの構造が変わればグラフが変わり、重み形式が変われば重み表現と Kernel が変わり、Topology が変われば実行・通信計画が変わる。これらの変更が独立して行えることを設計の成功条件とする。

---

作成時の前提：`feature/qwen4-35b-fp8` の添付 ZIP に関するこれまでの静的調査と、Runtime 中心の設計議論に基づく目標設計である。実際のソース変更・ビルド・GPU 性能測定は本書の作成範囲に含まない。ディレクトリ名、型名、API、および Gate の細分化は既存機構との適合性を確認して決定する。
