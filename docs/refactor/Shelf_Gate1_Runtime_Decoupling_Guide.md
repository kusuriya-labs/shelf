# Shelf Gate 1 実施手順書 — Runtime のモデル固有依存の除去

対象：`feature/qwen4-35b-fp8` / OpenCode 実装エージェント向け  
上位設計：`Shelf_Runtime_Architecture_Principles.md` §5、§10〜13  
本書の Gate 1 は **Runtime のモデル固有型への依存除去** である。旧 `Shelf_ModelFamily_Refactoring_Guide_v2.md` の Gate 番号とは異なる。

## 0. 実行指示（最初に読むこと）

本 Gate の目的は、既存の共通 Executor、TP/PP、MTP、DFlash2、Scheduler を、Qwen の Config、具体モデル型、checkpoint identity を知らずに動作できる実装に変更することである。

- `AGENTS.md`、上位設計、`docs/developer/architecture.md`、`runtime.md`、`multi-gpu.md`、`mtp.md`、`dflash2.md`、`docs/perf/methodology.md` を読み、現在のブランチとの差異を確認する。
- `<repo>/.worktrees/` に専用 worktree を作成する。未コミットの変更を上書きしない。Gate 0 の baseline revision、実行条件、結果を確定してから実装する。
- 本書の小工程 G1-A〜G1-H を順番に進める。工程内で依存が絡む場合は、一つのビルド可能な変更にまとめてもよい。各工程の検証結果を記録する。
- 既存の `PrimitiveGraph`、`Program`、`ExecutorModelInput`、`ExecutorPlan`、`ExecutorConfig`、各 State Pool を正本として使用する。二重の Runtime や IR を作らない。
- コードへのコメント追加禁止、日本語ドキュメント、`shelf/` prefix による include、既存 `qwen35` ディレクトリと namespace の維持等、`AGENTS.md` に従う。
- 本書の型名やファイル名は設計候補であり、既存の同等型があればそれを使用する。パスの整理自体を達成指標としない。
- ビルド・テスト・実測をしていない項目を PASS として記録しない。GPU やモデルが不足する場合は BLOCKED として残す。

### 0.1 Gate 1 の範囲

| 実施する | 実施しない（後続 Gate） |
|---|---|
| 共通 Runtime が参照する型・include・リンク依存の中立化 | Qwen35 / Qwen4 / MoE のディレクトリ統合（Gate 6〜7） |
| 解決済み Geometry、状態要件、実行条件への置換 | 全モデルの `ModelDefinition` 生成経路の全面統合（Gate 2） |
| checkpoint identity による実行分岐の除去 | Memory Planner の計算式・予算決定の統合（Gate 3） |
| TP/PP のモデル接続契約の分離 | Single/TP/PP の生成ライフサイクル統合（Gate 4〜5） |
| MTP / DFlash2 の入力と予算計算の型の中立化 | 投機推論アルゴリズムと Commit/Rollback の共通化（Gate 8） |
| 依存解消に必要な既存型の移動、alias の削除、境界テスト | 全 repository の不要 alias やディレクトリの一括整理（Gate 9） |

Qwen4 Dense の新規実装、未知の checkpoint の受入条件の緩和、対応していない TP/EP/PP 構成の新規対応、Kernel や量子化アルゴリズムの改変は行わない。Inkling2 の独自 Executor を強制統合しない。

### 0.2 到達状態

```mermaid
flowchart TD
    FACTORY[engine / models 接続層] --> Q[各 family の Config・Weights・Lowering]
    Q --> CONTRACT[既存 ExecutorModelInput と中立な実行契約]
    FACTORY --> TP[中立な rank / stage builder 契約]
    TP --> RT[共通 Runtime]
    CONTRACT --> RT
    RT --> INF[Inference / State / Dispatch]
    INF --> K[Kernels / Core / Weights]
```

Runtime が知るのは、演算グラフ、重み、解決済み形状、状態の必要量、実行ポリシー、入出力と並列条件だけである。family がその値をどのような checkpoint から解決したかを Runtime は知らない。

**Gate 1 で Runtime API を中立化することと、Gate 2 以降で生成経路を一本化することを混同しない。** 既存 family の `plan_executor` 等は一旦残してよいが、共通 Runtime がそれらの具体型を参照することは認めない。

## 1. ZIP の現状調査結果と必須の再調査

以下は添付された `shelf-feature-qwen4-35b-fp8.zip` を静的に調査した結果である。実際に作業する checkout が進んでいる場合は、記載された行番号よりも関数名・型名を基準に確認する。

### 1.1 依存の起点

| 現行の対象（`include/shelf/` または `src/shelf/` 以下） | 問題 |
|---|---|
| `runtime/executor.h` | `RuntimeModelView::config` が `const qwen_hybrid::QwenHybridConfig*`。`ExecutorModelInput::lowered`、`GeometryValidator`、`TensorParallelContext`、`PipelineStage` も Qwen 側の型を参照 |
| `runtime/executor.hip` | RoPE の解決、モデル形状、Graph capture、Hunyuan/PLaMo の特殊化を Config または identity から決定 |
| `runtime/gdn_state_layout.h` | Qwen の layer topology、GDN の既定値、PLaMo/Hunyuan の identity による空レイアウト分岐 |
| `runtime/executor_footprint.{h,cpp}` | 予約容量計算の引数が `QwenHybridConfig`。実際の主要依存は hidden / vocab と別引数の FFN 幅 |
| `runtime/mtp/mtp_drafter.{h,cpp}` | Qwen Config の複製・書換え、draft KV 形状、reserve、EOS |
| `runtime/dflash2_spec_decoder.cpp` | target Config の layer 数、vocab、GDN key head 数 |
| `runtime/continuous_batcher.cpp` | EOS が Qwen 名前空間。N-gram tree の適用条件に `declared_model_type == "qwen3_5"` |
| `runtime/{continuous_batcher,dflash2_spec_config,dflash2_spec_decoder,spec_decode,runtime_request}.h` | `qwen_hybrid/stop_tokens.h` |
| `runtime/dflash2/executor.h` | `models/common/drafter/linear.h` |
| `runtime/tp/{tensor_parallel,pipeline_parallel}.{h,cpp}` | Qwen Config / load options / stage / context、具体モデルが露出した `models/*_model.h` |
| `models/{tp_rank_model,pipeline_stage_model}.h` | 抽象インターフェースでありながら具体 family の型とヘッダを公開 |
| `inference/execution/program_executor.h` と `optimized_dispatch.hip` | `hunyuan_dense` フラグが RMSNorm 起点の融合経路を選択 |
| `cmake/targets.cmake` | `shelf_mtp` が `shelf_qwen_hybrid` にリンクし、共有 Linear の実装を `models/common/drafter/` からコンパイル |
| `tests/unit/test_architecture_boundaries.cpp` | 既存境界テストを Gate 1 の型・include・リンク制約へ拡張する必要がある |

### 1.2 作業前の棚卸しコマンド

リポジトリルートから実行する。検索結果がゼロ件の場合の終了コード 1 と、検索自体の失敗を区別する。`rg` はチェックアウト済みのソースとヘッダに限定する。

```bash
mkdir -p /tmp/shelf-gate1

git status --short
git rev-parse HEAD
rg -n '#\s*include.*shelf/models/' include/shelf src/shelf \
  > /tmp/shelf-gate1/model-includes.before.txt
rg -n 'QwenHybridConfig|HybridLoweredPrimitives|qwen_hybrid::|qwen35::|qwen4exp::|qwen4moe::' \
  include/shelf/runtime src/shelf/runtime include/shelf/inference src/shelf/inference \
  > /tmp/shelf-gate1/runtime-symbols.before.txt
rg -n 'declared_model_type|declared_text_model_type|model_type|hunyuan_dense|qwen4exp_model\(' \
  include/shelf/runtime src/shelf/runtime include/shelf/inference src/shelf/inference \
  > /tmp/shelf-gate1/model-policies.before.txt
rg -n 'model\.config|hybrid_config\(|validate_geometry|mtp_batch_reserve|make_gdn_state_layout|stage_attention_layers|stage_gdn_layers|executor_reserve_bytes' \
  include/shelf src/shelf tests \
  > /tmp/shelf-gate1/callers.before.txt
rg -n 'target_link_libraries|add_library|SHELF_QWEN.*SOURCES' cmake/targets.cmake \
  > /tmp/shelf-gate1/targets.before.txt
```

`->model.config` も `model.config` の検索に含まれるが、別名参照、aggregate 初期化、typedef、テンプレート、forward declaration は検索だけでは十分でない。実際にコンパイルされる TU、テスト、アプリの参照を追う。CMake で有効化されるオプションの違いも確認する。

棚卸し表を作り、各利用箇所を以下のいずれかに割り当てる。

1. 単なる中立型の配置ミス → 正本を移す。
2. Qwen の構造解釈 → モデル側に残し、解決した値だけを渡す。
3. 汎用演算・状態・実行機構 → Runtime/Inference/Weights の正本へ移す。
4. checkpoint による実行分岐 → 既存の Graph/Program の条件または狭い実行ポリシーへ置換。
5. model factory の具体型アクセス → 接続層のみに残す。

## 2. Gate 1 の実装順序

| 小工程 | 作業 | ビルド可能な完了状態 |
|---|---|---|
| G1-A | 中立な既存型と共有 Linear の移動 | Config を除く単純型の依存が消える |
| G1-B | Geometry・RoPE・State 要件の解決 | Qwen の規則を Runtime で解釈しない |
| G1-C | Executor 契約・全 producer の移行 | `RuntimeModelView` 等に Qwen Config が存在しない |
| G1-D | モデル名による実行ポリシーの除去 | Graph・融合・N-gram の判定が構造・能力・実行条件のみ |
| G1-E | MTP/DFlash2・reserve の中立化 | 投機推論側が Qwen Config を所有しない |
| G1-F | TP/EP/PP 接続の中立化 | rank/stage の runtime 契約から具体モデル型が消える |
| G1-G | CMake・include 境界の強制 | Runtime の直接・推移的な family 依存がない |
| G1-H | 回帰・性能・所有権確認 | Gate 1 の受入表を埋め、未検証を明示する |

G1-B〜C、G1-E〜F は同じ API に触れる。G1-B で中立な値型・変換を先に作り、G1-C で既存 producer/consumer を同時に切り替えること。MTP/TP がビルドできなくなる場合は、それらの必要部分を同じ変更で切り替え、G1-E/F で残存依存を清掃する。ビルド不能な中間コミットや、長期間の二重 API を残さない。

## 3. G1-A：既にモデル非依存な型の正本を移す

### 3.1 対象と移動先

新しい階層を量産しない。以下の配置先は既存の関連ファイルに合わせて決定する。

| 現在 | 処置 | 正本候補 |
|---|---|---|
| `models/common/qwen_hybrid/lowered_primitives.h` | `HybridLoweredPrimitives` を中立型 `LoweredPrimitives` として移す。全 vector の意味と順序は維持 | `runtime/graph/lowered_primitives.h` |
| `models/common/qwen_hybrid/stage_range.h` | `StageRange`、`PipelineStage` と汎用 stage 分割を移す | `runtime/parallel/stage_range.h` |
| `models/common/qwen_hybrid/stop_tokens.h` | `StopTokens`、`is_stop_token`、`primary_stop_token` を移す | `inference/scheduling/stop_tokens.h`（namespace は既存 scheduling に合わせる） |
| `models/common/qwen_hybrid/tensor_parallel_context.h` | `TensorParallelContext` の値型のみ移す。`make_qwen_hybrid_tensor_parallel_context` は Qwen 側に残す | `runtime/parallel/tensor_parallel_context.h` |
| `models/common/qwen_hybrid/weight_loader.h` | `HybridLoadOptions` の中立なロードオプションを独立させる。Qwen の tensor prefix、reader 選択、body ロードはモデル側に残す | `weights/` 内の既存オプション型、または `weights/model_load_options.h` |
| `models/common/drafter/linear.h` / `src/.../linear.hip` | 実際の利用者を確認して中立な Linear helper に移す。CMake の登録元を更新 | `inference/execution/`（または既存の演算実行モジュール） |

`HybridLoadOptions` の現行フィールドは `verify_quantized_payload_crc`、`vocab_parallel_lm_head`、`load_embedding`、`load_lm_head`、`load_final_norm`、`quantize_lm_head_int8_w32`、`embedding_host_pinned`、`weights::WeightLoadOptions` である。TP/PP に必要なオプションを落とさない。Qwen 固有の意味がある項目が見つかった場合はモデル接続層で解決し、中立型への移動を強制しない。

### 3.2 作業手順

1. 元の型定義の利用者を全て列挙する。特に `using` 宣言、テストの直接初期化、オーバーロード、forward declaration を確認する。
2. 正本を移動し、include と namespace を変更する。既存 `runtime::TensorParallelContext` alias 等は正本そのものに置き換える。
3. 旧 namespace に同じ構造体をコピーしない。新旧間の値コピー adapter を恒久化しない。
4. `StopTokens` は複数 EOS、負の token ID、先頭 EOS の意味を保持する。Qwen 固有の説明ではなく一般の生成停止契約として扱う。
5. `TensorParallelContext` の TP/EP/overlap、expert TP、local/global 幅、vocab 分割、expert 範囲を変更しない。Qwen の分割ルールを Runtime に移動しない。
6. 共有 Linear の移動はカーネル起動・引数・workspace・stream を変更しない。既存 DFlash2/MTP のリンク先から両方使えるようにし、同一 `.hip` を二重コンパイルしない。
7. 旧ヘッダ・不要 alias の削除は参照が無くなったことを確認して行う。独立した Qwen API として意味のある関数は残す。

### 3.3 完了条件

- Runtime の `lowered_primitives.h`、`stop_tokens.h`、`stage_range.h`、`tensor_parallel_context.h` 等に `models/` からの逆依存がない。
- 移動した型の構造、既定値、エラー条件、計算式、データ順序が変わらない。
- 全 producer が中立型を直接利用する。必要な CMake ターゲットをビルドし、既存の CPU テストを通す。

## 4. G1-B：Config から解決済み実行要件を取り出す

### 4.1 禁止する設計

```cpp
struct CommonModelConfig : QwenHybridConfig {};
```

または、`QwenHybridConfig` を全フィールドごと `runtime/` に移し、名前だけを変更する案は不採用とする。`layer_types`、`full_attention_interval`、`partial_rotary_factor`、checkpoint identity は Runtime の入力として必要ない。

### 4.2 契約は用途別に分ける

以下は設計例。既存の `GdnStatePoolLayout`、`EffectiveRopeProfile`、`ExecutorConfig`、`TensorParallelContext` を使い、既存の同じ情報を二重管理しない。

```cpp
struct ModelGeometry {
    std::size_t hidden_size = 0;
    std::size_t vocab_size = 0;
    std::size_t num_layers = 0;
};

struct KvGeometry {
    std::uint32_t num_attention_layers = 0;
    std::uint32_t kv_heads = 0;
    std::uint32_t head_dim = 0;
};

struct ResolvedRopeGeometry {
    std::uint32_t rotary_dim = 0;
    float legacy_theta = 0.0f;
};

struct StateGeometry {
    KvGeometry kv;
    state::GdnStatePoolLayout gdn;
};
```

値型は必要な項目だけとする。例えば KV geometry の既存型があれば `KvGeometry` の新設は不要。QSA/PLE は既存の `ExecutorModelInput` の状態フィールド、既存 State Layout の契約を維持し、この Gate では全面的な State Requirements 統合をしない。

`ModelGeometry` の `num_layers` は既存コードが stage 判定・layer override・hidden tap で参照する論理 layer 数に相当する。ローカル state slot 数や loop 展開後の実行レイヤー数に勝手に置き換えない。vocab は既存の global/local/logits width の区別を維持する。

### 4.3 Config フィールドの取り扱い

| 現在の `QwenHybridConfig` 項目 | Runtime に必要な情報 | 解決する側 |
|---|---|---|
| `hidden_size`, `vocab_size`, `num_hidden_layers` | 論理形状 | family/model adapter |
| `num_key_value_heads`, `attention_head_dim` | stage/rank で解決済みの KV geometry | family の分割規則 |
| `num_attention_heads` | 既存ローカル分割情報や graph 形状 | family |
| `linear_num_key_heads`, `linear_num_value_heads`, `linear_*_head_dim`, `linear_conv_kernel_dim` | GDN layout と投機履歴に必要な明示的な key head 数 | family |
| `layer_types`, `full_attention_interval` | stage 内の KV/GDN の必要数、必要に応じて loop 展開後の state 形状 | family |
| `partial_rotary_factor` | 解決した `rotary_dim` | family |
| `rope_theta` | 既存の単一テーブル用 theta / profile | family |
| `stop_tokens` | 中立な `StopTokens` | checkpoint 解釈層 |
| `rms_norm_eps` | graph の演算パラメータ | family lowering |
| `tie_word_embeddings` | weight binding/alias、loader の判断 | family/weights |
| `declared_model_type`, `declared_text_model_type`, `declared_architectures`, `identity_declares_routed_experts` | Runtime の実行データとして不要 | モデル選択・validation・診断のみ |

### 4.4 GDN/KV layout をモデル側で解決する

現行の `runtime/gdn_state_layout.h` にある以下の関数を対象にする。

- `stage_layer_count`、`stage_gdn_layers`、`stage_attention_layers`
- `make_gdn_state_layout`、`make_gdn_state_layout_local`
- `make_gdn_state_layout_stage`、`make_gdn_state_layout_tp`

Qwen の `layer_is_gdn` / `count_layer_topology` や checkpoint 由来の既定値が必要な計算を、Qwen 側の geometry adapter に置く。`PipelineStage` の範囲計算、明示値からの `GdnStatePoolLayout::make`、Pool の確保・検証は中立側で再利用する。

注意：現行コードは以下の異なる扱いを持つ。安易に統一すると結果が変わる。

- `make_gdn_state_layout`：GDN が 0 の PLaMo3/Hunyuan は空 layout、それ以外で 0 の場合は 1 state を使用する旧経路がある。
- `make_gdn_state_layout_local` / `stage`：0 state の場合も 1 に丸める経路がある。
- `make_gdn_state_layout_tp`：TP=1 は global layout をそのまま使用する。
- Qwen の既存 fallback は key/value heads 16、head dim 128、conv kernel 4 等。すべてのモデルに適用される値ではない。
- Qwen35/Qwen4Exp の Looped モデルは通常のレイヤー数とは別に追加 GDN/KV state を必要とする。`count_loop_core_layers`、loop depth/core range、追加 state 数を維持する。
- MTP は draft 自身の KV/GDN layout と target の履歴用 GDN layout を区別する。

これらの差分は、**各 producer が旧呼び出し箇所と等価な明示値を提供する**ことで Gate 1 では保持する。無駄と思われる dummy state、stage 間で異なる予約、fallback の削除は、数値的・状態的な同等性を確認する後続 Gate で扱う。既存の状態表現が誤っている疑いがあれば別件として記録する。

### 4.5 RoPE

`plan_executor()` の旧計算は以下である。

```cpp
const uint32_t rope_dim = static_cast<uint32_t>(
    static_cast<double>(tc.attention_head_dim) * tc.partial_rotary_factor);
```

この丸め方のまま family 側で解決する。Runtime は解決済み `rotary_dim` を検証し、既存の `EffectiveRopeProfile` を用いて逆周波数テーブルを作る。

以下の契約は変更禁止。

- 2〜256 の偶数次元という現行検証。
- profile の次元整合、NTK-alpha、YaRN、float32 frequencies、truncate の分岐。
- 単一 profile の legacy theta、複数 profile の theta 選択、非正値の fallback。
- table stride、table count、アップロード順、RoPE position、Graph cache と位置入力の関係。

profile ごとの theta を無条件に単一 theta へ丸めない。

### 4.6 完了条件

- 全対象 family の同じ checkpoint/TP/stage/loop 条件で、旧実装と新 adapter の解決結果（Geometry、GDN/KV layout、RoPE）が一致するテストがある。
- Config の topology と identity に依存した計算を Runtime の API から呼ばない。
- 旧関数との比較は migration 中の一時コードまたは baseline fixture で行い、同じ計算を恒久的に二重化しない。

## 5. G1-C：Executor の中立契約へ切り替える

### 5.1 変更対象

`include/shelf/runtime/executor.h` の `RuntimeModelView`、`ExecutorModelInput`、`ExecutorConfig`、`GeometryValidator`、`ExecutorPlan`、`Executor` と、`src/shelf/runtime/executor.hip` を変更する。

旧契約：

```cpp
struct RuntimeModelView {
    const shelf::qwen_hybrid::QwenHybridConfig* config = nullptr;
    const shelf::weights::MatrixWeight* embed_tokens = nullptr;
};
```

目標契約の例：

```cpp
struct RuntimeModelView {
    ModelGeometry geometry;
    const weights::MatrixWeight* embed_tokens = nullptr;
};
```

`stop_tokens`、RoPE、speculation 用 geometry、実行ポリシーは用途別に既存 `ExecutorModelInput` / `ExecutorConfig` / `ExecutorPlan` の適切な場所へ置く。名称の `View` を変更するかは、既存の所有権とコード変更量を基に決定する。

**値として所有すべき設定を model adapter の stack 上の一時構造体への pointer にしない。** `ExecutorModelInput -> ExecutorPlan -> Executor` の移動後も有効な値・参照にする。重みへの参照は既存の model/arena の寿命を保持し、コピーしない。EOS vector を所有する場合はロード/計画時に移動・コピーし、毎トークンのコピーを増やさない。

### 5.2 Consumer の切り替え表

| `executor.hip` の現行箇所（ZIP の目安） | 置換内容 |
|---|---|
| 123、690、1042 行付近の layer 数 | `geometry.num_layers` または既存の解決済み plan 値 |
| 1178 行付近の token bitmask 語数 | global vocab の解決済み値 |
| 1235、1300 行付近の hidden 幅 | 旧 `hidden_size` と同じ意味の明示値。pipeline/外部 hidden と混同しない |
| `plan_executor`（2259〜）の Config null 検証 | 入力契約の有効性・必須値の検証へ変更。以前に無効だった入力を黙って受け入れない |
| `plan_executor` の RoPE 次元、H/V、stage | G1-B で解決した値を利用。外部出力からの logits 幅補正と row bucket は維持 |
| `create_executor_from_plan` の RotG4 head_dim=256 検証 | 解決済み KV head_dim を利用。device 検証はそのまま |
| `GeometryValidator` | 後述の型中立化 |
| `create_executor_from_plan` の RoPE テーブル生成 | 明示済み RoPE 契約を利用 |
| 201、558、1098〜行付近の identity 判定 | G1-D の実行ポリシーへ |

`ExecutorPlan` の ProgramSet、weight/parameter slots、trace_values、外部 I/O、状態フラグ、workspace 計算はそのまま維持する。新しい `ExecutionPlan` を並列に導入しない。

### 5.3 GeometryValidator

現行 `GeometryValidator` は Qwen Config、TP context、stage、actual GDN layout、KV Pool を受け取る。`qwen35/runtime/executor_model.cpp` と `qwen4exp/runtime/tp_rank_model.cpp` にモデル固有の validator がある。

優先案：family が作った期待 GDN/KV geometry を中立値で保持し、既存の validator に渡すか汎用比較関数で検証する。

```cpp
using GeometryValidator = std::function<Status(
    const GdnStatePoolLayout&,
    const PagedKVPool&)>;
```

上記は型中立化の候補である。既存の callback を維持する場合、期待値と validation policy のみ値 capture し、Qwen Config への参照を callback 経由で復活させない。必要な中立値が他にあれば明示引数とする。既存の `empty_gdn` 許容、loop state 数、KV geometry mismatch の拒否、Qwen4Exp の loop 条件付き validation を変えない。全 family に新規 validation を強制して既存対応を狭めない。

### 5.4 Producer の全移行

最初の候補は以下。grep 結果を正本として、他の aggregate initializer・テスト用 producer も漏れなく変更する。

| Producer | 対象ファイル |
|---|---|
| Qwen35 | `src/shelf/models/qwen35/runtime/executor_model.cpp` |
| Qwen35 MoE | `src/shelf/models/qwen35moe/runtime/tp_rank_model.cpp` と関連 executor/PP builder |
| Qwen4Exp | `src/shelf/models/qwen4exp/runtime/tp_rank_model.cpp`（`input.model.config = &cfg`） |
| Qwen4MoE | `src/shelf/models/qwen4moe/runtime/executor.cpp`、rank builder |
| PLaMo3/Hunyuan | `src/shelf/models/loaded_model.cpp` の `plamo_->hybrid` / `hunyuan_->hybrid` を渡す箇所 |
| MTP | `src/shelf/runtime/mtp/mtp_drafter.cpp` の single/shared drafter executor（G1-E と同時） |
| テスト/ベンチ | `tests/` と `src/` の `RuntimeModelView`/`ExecutorModelInput` を構築する全箇所 |

PLaMo/Hunyuan の現行 `hybrid` 型がモデル内部に残ることは Gate 1 では許容する。共通 Runtime へ漏れなくなることが今回の目的である。

`executor_reserve_bytes()` は G1-E/F の caller と連動する。引数を `ModelGeometry` または既存の狭い geometry に置換する。`hidden_size == 0 ? 1`、vocab padding、row bucket、FFN 幅、TP 除算、EXL3/QSA workspace、安全余裕、alignment は変更しない。既存の見積りが実割当と異なる問題は Gate 3 へ分離する。

### 5.5 完了条件

- `RuntimeModelView`、`ExecutorModelInput`、`ExecutorPlan`、`ExecutorConfig`、`GeometryValidator` に Qwen 固有型がない。
- 共通 Executor の計画生成・作成・実行 API から checkpoint Config に到達できない。
- 重み、静的パラメータ、Graph、Plan の参照が Executor の生存期間中に有効。Move/Shutdown の契約を維持する。
- 既存 Graph/Program の内容、slot の index、workspace、pool geometry、row bucket、実行モードを同じ条件で比較する。

## 6. G1-D：checkpoint identity による実行分岐を除去する

Gate 1 の中で最も注意が必要な工程である。単なる `is_qwen35`、`is_plamo`、`is_hunyuan` への rename は依存解消ではない。`model_type` を別の enum や bit mask に詰め替えてホットパスで判定することも禁止する。

### 6.1 現状の分岐と移行先

| 現行箇所 | 現行動作 | 移行先の設計 |
|---|---|---|
| `executor.hip` 201 行付近 / `program_executor.h` / `optimized_dispatch.hip` | `hunyuan_v1_dense` の場合に `ctx.hunyuan_dense` を設定。RMS_NORM かつ actual_rows=1 で `try_hunyuan_decode` を試す | 解決済み Program の融合候補または狭い `decode_norm_fusion` 実行ポリシー。matcher と数式条件を保持 |
| `executor.hip` 558 行付近 | TP なし・trace なしの PLaMo3 で `try_plamo3_megakernel` を試す | megakernel eligibility。既存 matcher と fallback はそのまま |
| `executor.hip` 1098 行付近 | Qwen3.5 系の5 identity ＋ hidden tap count で Verify slot cache の既定値を選択 | Verify graph の default eligibility / tap 契約。既存の tap 条件は維持 |
| `executor.hip` 1125 行付近 | PLaMo3 の HIP graph は decode 1 row/1 request、可視 token 上限、専用 env flag で制限 | graph eligibility policy（decode-only、visible limit 等）として保持 |
| `continuous_batcher.cpp` 2256 行付近 | 特定 `qwen3_5` 宣言で N-gram tree の chunked GDN verify を使用可能にする | chunked recurrent tree verify の capability。既存の他の条件は維持 |
| `gdn_state_layout.h` | PLaMo/Hunyuan の 0 state の特別扱い | G1-B の解決済み空 layout |
| `ExecutorConfig` の loop think token default | `248068` / `248069` が Runtime の既定値 | 既存 tokenizer/model 側の解決済み token ID を渡す。数値そのものを変更しない |

### 6.2 ポリシーの設計原則

既存 Program/Kernel selector の構造的な条件が利用できる場合はそれを優先する。適格性の完全な判定に不足する情報がある場合は、必要な能力だけを plan に持たせる。

```cpp
struct ExecutionCapabilities {
    bool allow_specialized_decode_fusion = false;
    bool default_verify_graph_cache = false;
    bool allow_chunked_recurrent_tree_verify = false;
};
```

これは候補であり、巨大な capability registry を新設する指示ではない。例えば PLaMo の megakernel と HIP Graph の制約は別々の意味を持つため、同じ bool に集約しない。既存 matcher の入力と生成済み Program に適格性が表現されるなら bool も不要である。

実装前に **旧分岐の真偽表** を作る。特に Verify cache の旧 identity 集合は `qwen3_5`、`qwen3_5_text`、`qwen3_5_qsa`、`qwen3_5_moe`、`qwen3_5_moe_text` の5種であり、N-gram tree の判定は `qwen3_5` のみである。両者を「Qwen 系対応」として同じ条件にしてはならない。

構造から旧条件と完全に等価に判断できない場合、既存対応範囲を拡張しない。接続層で解決済みの意味的ポリシーとして現行動作を保持する。checkpoint identity の比較を単に factory の別関数へ移しただけの恒久実装は `AGENTS.md` の identity gate 原則に反する。意味的な条件を特定できず旧挙動との差が避けられない場合は BLOCKED とし、該当組み合わせと判断根拠を記録する。

### 6.3 具体的な検証項目

- `SHELF_HIP_GRAPH` の ON/OFF ビルド。`SHELF_GRAPH_VERIFY`、`SHELF_PLAMO_HIP_GRAPH`、`SHELF_QSA_HIP_GRAPH`、`SHELF_GDN_VERIFY_CHUNKED` の未設定・有効・無効で現行分岐を比較する。
- `options.use_verify_graph`、target hidden taps、Verify role、R/N、stochastic output、GDN history/compact history、QSA/PLE history、tree pointers、TP schedule、trace、外部入力の条件を維持する。
- DFlash2 verify row bucket の 4/8/10/16 条件、GraphCacheSlot の key（megakernel 選択、attention plan、role、履歴・tree pointer 等）を変更しない。Graph replay で異なる Program を誤って再利用しない。
- `try_plamo3_megakernel`、`try_hunyuan_decode` の symbol や専用 Kernel 名はそのままでもよい。これらは演算実装の名称であって、モデル Config への逆依存ではない。
- N-gram の既存条件（単一 request、RotG4 sink なし、k、match_len、temperature、TP hook なし、recurrent state、env）を維持する。chunked tree を未検証モデルへ拡大しない。
- ログ、環境変数、Kernel 名の文字列を機械的に禁止・rename しない。禁止対象は checkpoint identity による実行制御と具体モデル型への依存である。

## 7. G1-E：MTP・DFlash2 と reserve の依存を切る

### 7.1 MTP（`runtime/mtp/mtp_drafter.{h,cpp}`）

現行コードには `MtpSharedDraft::config` 等の共有 draft 状態、`MtpDrafter::config`、`MtpDrafterInput::config`、`mtp_drafter_reserve_bytes`、`mtp_shared_draft_reserve_bytes` が Qwen Config を参照する箇所がある。実際の型名・全参照は棚卸しで確定する。

`mtp_executor_config()` は旧 target Config をコピーし、`num_hidden_layers = 1`、`layer_types = {1}`、`full_attention_interval = 1` に変更して draft を表現する。Runtime が Qwen の構造を書き換える必要はない。

手順：

1. family の MTP adapter が、既存 draft graph、weights、外部 hidden width、draft 用 Geometry、RoPE、KV layout、必要な GDN layout を解決する。現行 draft の 1 layer/attention 契約を保持する。
2. `MtpDrafterInput` から Qwen Config pointer を除去する。既存 lowered graph と明示値を保持する。`wide_hidden`、`hidden_width`、`token_row_intermediate`、`grouped_executor_bytes`、`exl3_linear_shape` を保持する。
3. single draft / shared draft の create で、`options.local_kv_heads` による override と `kMtpKvLayers` の既存扱いを維持する。解決済み draft geometry に対して適用し、target の Config を変更しない。
4. `mtp_drafter_reserve_bytes()` と `mtp_shared_draft_reserve_bytes()` の入力を draft の geometry と target の履歴 layout に変更する。従来 `target_gdn == nullptr` の場合に target Config から生成していた layout も、caller 側で同等の値に解決する。
5. `executor_reserve_bytes()` は G1-C の中立型を利用する。reserve 側と実際の draft create が同じ解決値を使用していることを確認する。
6. EOS 判定を target の中立 StopTokens に切り替える。`ignore_eos`、共有 batch、複数 slot の stop 条件は変えない。
7. `models/loaded_model.cpp`、`models/model_policy.cpp`、Qwen4Exp/Qwen4MoE の `mtp_drafter_input`、engine の `speculation.hip` / `serve.hip`、TP rank builder、テストを合わせて変更する。

reserve の数式、`kMargin = 64 MiB`、ring pages / full pages、mask bytes、rows、history/compact log のバイト数、`allocate_spec_buffers` による差を変更しない。Qwen4 の pre-mixer wide residual、GDN/PLE/QSA の状態、target と draft の KV dtype、MTP TP の per-rank input を保持する。

MTP を別の実行器へ書き換えない。現行の共有 Executor を利用する構造を維持する。

### 7.2 DFlash2（`runtime/dflash2_spec_decoder.cpp` 等）

現行の `create_dflash2_spec_decoder` と `create_dflash2_spec_workspace` が target の Qwen Config に依存する。

| 利用箇所 | 置換する情報 |
|---|---|
| target config/embed の null 検証 | 明示的な target contract の有効性と embedding pointer の検証 |
| target layer 数と hidden tap | logical layer 数、既存 tap contract |
| `gdn_key_heads` | target の解決済み GDN key head 数（旧 global/fallback の意味を保つ） |
| device token bridge 等の token 範囲 | global vocab size |
| EOS | 中立 StopTokens |
| `runtime/dflash2/executor.h` の Linear include | G1-A の中立 Linear helper |

特に `gdn_key_heads` は `GdnStatePoolLayout::num_v_heads` で置き換えられない。現行コードは `tc.linear_num_key_heads != 0 ? tc.linear_num_key_heads : 16` を workspace と decoder に保持し、chunked geometry（単一 rank、16 heads）や commit/replay で参照する。global/local のどちらが必要かを実際の各利用箇所で確認し、rank 分割された状態を誤って global の値として解釈しない。

hidden tap の個数・順序、embedding shards の vocab 全域、target head の形状、tree+PLE の拒否、compact history、device/host bridge、TP hook、proposal shard、shared snapshot の所有権を維持する。

### 7.3 完了条件

- MTP/DFlash2 の public header、実装、footprint/decoder で `QwenHybridConfig` を使用しない。
- 旧 reserve 値を同じ入力で再現する。draft/target の形状、EOS、greedy token、Verify の受理長、Commit/Rollback の状態が既存契約に一致する。
- `shelf_mtp` が `shelf_qwen_hybrid` に依存しなくてもビルド・リンクできる（G1-G で確認）。

## 8. G1-F：TP / EP / PP のモデル接続を切り離す

### 8.1 原則

現在の `TpRankRuntime` / `PipelineStageRuntime` は既に model builder を受け取る設計になっている。これを活用し、新しい Coordinator や LocalRuntime は作らない。

`include/shelf/models/tp_rank_model.h` と `pipeline_stage_model.h` は、共通実行に必要な仮想関数と、具体モデルを返す accessor、factory、`LoadedModel` の生成を混在させている。

Gate 1 の目標は、**既存のインターフェースをモデル非依存な runtime contract と model-side 接続に分ける**ことである。

### 8.2 具体的な分離

中立な `TpRankModel` / `PipelineStageModel` の既存基底を runtime 契約として整理する。配置候補は `include/shelf/runtime/tp/`。名称・namespace の移動は必要最小限とする。

Runtime 側に必要な契約：

- 解決済み Geometry、stage/rank の KV/GDN geometry、StopTokens（既存の上位 caller が必要なら）
- 中立 `TensorParallelContext`、resident/host/offload bytes
- 既存の `plan_executor()` と `create_executor()`（後続 Gate で生成経路を統一するため、今回は中立な引数・戻り値へ変更）
- 既存の `lm_head()`、`embed_tokens()`、replicated head/embedding、EXL3 shape、state reserve、FFN workspace reserve
- MTP の中立 input、per-rank input の可否、normed token hidden width
- PP の pipeline hidden width

Runtime 側から除くもの：

- `hybrid_config()` を返すインターフェースと `Qwen35TensorParallelContext` 型名
- `dense_model()`、`grouped_model()`、`qwen4exp_model()`、`qwen4moe_model()` 等、具体モデル型への accessor
- `LoadedModel`、family factory、family ごとのヘッダ include

具体モデルを取り出して `LoadedModel::borrow()` する現在の動作は models/engine 側に残す。`models/tp_rank_model.cpp` の `TpGroup::create()` は rank0 の具体モデルを取得する。これを壊さないため、既存の polymorphic interface の model-side extension、または model factory が設定する型安全な接続 callback 等、**cold path だけの最小の機構**を選択する。既存に同等の仕組みがあれば使用する。

Runtime の public header に具体モデルの forward declaration を残して include だけ減らす案は不採用。`void*` や無検証の cast で具体モデルへ到達する汎用 accessor も禁止する。仮想呼び出しを新たに token/layer のホットパスに追加しない。

`LoadedModel` の借用期間は Coordinator が所有する rank model の寿命内とする。borrowed handle が rank model より長生きしないことを明示する。PP の stage model も同様に扱う。

### 8.3 TP の実コードに対する変更

`src/shelf/runtime/tp/tensor_parallel.cpp` の `TpRankRuntime::create()` を対象とする。

| 現行コード | 置換内容 |
|---|---|
| `rank->hybrid_config()` → `stage_attention_layers(tc, ...)` | builder が返す local KV geometry |
| `tc.attention_head_dim`、`context().local_key_value_heads` | 解決済み local head dim / KV heads |
| `make_gdn_state_layout_local(tc, stage_gdn_layers(...), ...)` | builder が返す local GDN layout。0 state fallback を維持 |
| `exec_config.tp = &rank->context()` | 中立 context。rank model の lifetime を保持 |
| `rank->model_->plan_executor()` | 中立 plan API。既存 plan.arena_bytes の計算・reserve 優先順位は維持 |
| `rank_model()->qwen4exp_model()` → `q4->weights().lm_head` | 「DFlash2 footprint 用 head」を明示した中立 accessor/weight binding。rank private head への既存 fallback を保つ |
| `MtpBatchReserveFn` が `models::TpRankModel` と `QwenHybridConfig` を参照 | 中立 rank model と解決済み draft geometry / target GDN layout に変更。`models::mtp_batch_reserve_bytes` は接続層で中立値を渡す |

DFlash2 head の例は注意が必要。現行コードは Qwen4Exp の場合に `weights().lm_head` を、それ以外では `private_lm_head()` を用いて `k_padded` と EXL3 format を判定する。これを無条件に `lm_head()` へ置き換えると、rank-private/replicated/vocab-shard の選択が変わり得る。既存の head 選択をモデル側の意味的な契約に変換してから中立化する。reserve に使う head と実行に使う head の整合をテストする。

TP/EP については `tp_size`、`ep_size`、`axes_overlap`、expert TP、collective、barrier、vocab shard、rank-local vs global の扱いを維持する。メモリ見積りの統合や EP の新規構成は対象外である。

### 8.4 PP の実コードに対する変更

`src/shelf/runtime/tp/pipeline_parallel.cpp` の stage 作成と Coordinator 初期化を対象とする。

- `PipelineStageRuntime::create()` の `hybrid_config()`、`count_attention_layers()`、`make_gdn_state_layout_stage()` を解決済み stage geometry/layout に変更する。
- PP 内の TP がある場合は rank0 の中立契約を利用する。既存の stage/TP の分岐を変更しない。
- Coordinator の hidden 転送幅は既存 `pipeline_hidden_width` と fallback を維持する。Qwen4 の HyperConnection で wide hidden が必要な場合に縮小しない。
- first/last stage の判定、embedding/final norm/lm_head のロード有無、stage 間転送バッファ、page 数の計算、GPU 選択、cleanup を保持する。
- `PipelineStageModelBuilder` / `TpRankModelBuilder` と load options を中立型に切り替える。factory の selector は `models/` に残す。

### 8.5 呼び出し側の移行

`engine/compute_session.hip`、`engine/speculation.hip`、`engine/serve.hip`、`models/loaded_model.cpp`、`models/model_policy.cpp`、`models/model_info.cpp`、`models/tp_rank_model.cpp`、`models/pipeline_stage_model.cpp`、各 family の rank/stage model を確認する。

`engine/compute_session.hip` の single GPU 経路も G1-B の adapter を使い、`runtime::make_gdn_state_layout(QwenHybridConfig)` 等を呼ばない。現行の Single GPU 生成経路は残す。

`stage0.hybrid_config().stop_tokens` と `rank0.hybrid_config().stop_tokens` は中立契約または既存 model-side 接続から取得する。engine/model layer の内部で `LoadedModel::hybrid_config()` を読むこと自体は Gate 1 では禁止しない。Runtime への依存の逆流だけを除去する。

### 8.6 完了条件

- `include/shelf/runtime/tp/` と `src/shelf/runtime/tp/` が具体モデルの型、Config、model factory を参照しない。
- runtime の rank/stage interface が中立型だけを返す。models 側の `LoadedModel` 生成と identity gate は従来どおり動作する。
- Single/TP/PP の既存各経路で同一の shape、割当容量、通信、hidden transfer を再現できる。新たな allocation/sync/dispatch を追加しない。

## 9. G1-G：CMake と境界テストを強制する

### 9.1 CMake

`cmake/targets.cmake` の現在の重要な点：

- `shelf_runtime` は executor、continuous batcher、DFlash2 spec decoder、TP/PP、graph/program 等をコンパイルする。
- `shelf_mtp` は `runtime/mtp/mtp_drafter.cpp` と `models/common/drafter/linear.hip` をコンパイルし、`shelf_qwen_hybrid` にリンクしている。
- `shelf_qwen35_runtime` は具体 Qwen35 の executor/rank/stage adapter をコンパイルする。後続 Gate まで family 側ターゲットとして残してよい。
- `shelf_models` と `shelf_engine` は具体 family を接続する層として、具体 family に依存してよい。
- `shelf_qwen4moe` から `shelf_qwen4exp` / `shelf_qwen35_runtime` 等への現行の family 間依存は後続 Gate の主対象。共通 Runtime への漏れを解消するために必要なものだけを今回修正する。

手順：

1. G1-A で移動した非ヘッダの `.cpp` / `.hip` を適切な既存ターゲットの source list に移す。共有 Linear に必要な symbol と link direction を確認する。
2. `shelf_mtp` から `shelf_qwen_hybrid` への不要依存を外す。解決できない symbol は所属の誤りまたは残存依存として調査する。aggregate `shelf` や `shelf_models` をリンクして隠さない。
3. 共通 Runtime/Inference/Weights/Quantization/Kernels/Core から具体 family と Qwen backbone（現行 `qwen_hybrid` / `qwen4_hybrid`）への直接・推移的な依存を検査する。Qwen 専用 Kernel の target 名と、モデル定義 target を区別する。
4. 現行の共通ライブラリ間の既存依存は Gate 1 の必須範囲と関係しない限り変更しない。静的 archive 間の既存依存を整理する場合も、新しい循環依存や aggregate 依存を追加しない。
5. `shelf-compute`、`shelf-server`、`shelf-bench` とテストのリンクを確認する。`SHELF_HIP_GRAPH` で設定されている source compile definitions を落とさない。

### 9.2 Architecture boundary test

`tests/unit/test_architecture_boundaries.cpp` を正本とする。現在の `code_only()` はコメント・文字列を除外するので、identity の比較を検査するには include 検査と別に識別子・比較の検査が必要である。

以下のテストを追加・強化する。

| ID | 検査内容 |
|---|---|
| B1 | 共通 Runtime/Inference 等の production source/header の `#include <shelf/models/...>` を禁止。Gate 1 のモデル接続 contract は中立パスへ移す |
| B2 | `qwen_hybrid::QwenHybridConfig` 等、具体 family の型・alias・forward declaration への依存を禁止 |
| B3 | 共通層のヘッダを起点に repository 内の include を再帰的に追い、間接的な family header 到達を検出 |
| B4 | CMake の model definition target への直接・推移的な link edge がないことを検証。構成に応じて実際の target graph を利用する |
| B5 | `declared_model_type` / `declared_text_model_type` 等を用いる実行分岐が共通層に存在しないことを検査 |
| B6 | 旧ヘッダや互換型を経由して具体 family に戻らないことを検査 |
| B7 | model adapter → runtime は許容し、モデル選択と checkpoint gate が動作することを確認 |

境界テストを「モデル名の文字列が含まれない」テストにしない。`looped_qwen_dispatch`、`try_plamo3_megakernel`、`try_hunyuan_decode`、既存 env 名などの Kernel 特化名称は正当な実装名である。

CMake は実際に configure した構成の graph（File API codemodel、必要に応じて `cmake --graphviz`）を使用し、target の名前だけでなく所有ソースと依存方向を確認する。`target_link_libraries` の単純な grep だけでは間接依存・変数・generator expression の検証にならない。既存テスト機構に合わせて永続的なチェックを追加する。単発の検証 script は `tools/` に残さない。

既存テストがファイルの移動や namespace 名を前提とする場合、対象を新しい正本へ更新する。既存テストの意図・対象範囲を狭めて成功扱いにしない。Gate 2 以降の family 間依存ルールを一斉に有効化し、現状非対象の箇所まで強制修正しない。

### 9.3 最終静的チェック

```bash
rg -n '#\s*include.*shelf/models/' \
  include/shelf/runtime src/shelf/runtime \
  include/shelf/inference src/shelf/inference \
  include/shelf/weights src/shelf/weights \
  include/shelf/quantization src/shelf/quantization \
  include/shelf/kernels src/shelf/kernels \
  include/shelf/core src/shelf/core

rg -n 'QwenHybridConfig|qwen_hybrid::|declared_model_type|declared_text_model_type|qwen4exp_model\(' \
  include/shelf/runtime src/shelf/runtime \
  include/shelf/inference src/shelf/inference

git diff --check
```

期待値は原則として該当依存ゼロ。正当な診断情報や演算名の検索ヒットは、実行条件・型依存ではないことを確認する。未解消箇所がある場合、例外として黙認せず、理由、影響、残りの作業を記録し Gate 1 を未完了とする。

## 10. G1-H：ビルド・正しさ・性能・ライフサイクルの受入

### 10.1 ビルド

既存 README の構成例（ROCm SDK がある環境）。Gate 0 と同じ compiler、ROCm、HIP arch、CMake options を使う。既存 build を再利用する場合は cache を確認し、baseline と candidate の成果物を混ぜない。

```bash
cmake -S . -B build-gate1 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSHELF_ROCM_ROOT="$(rocm-sdk path --root)" \
  -DCMAKE_PREFIX_PATH="$(rocm-sdk path --cmake)" \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT="$(rocm-sdk path --root)" \
  -DCMAKE_HIP_ARCHITECTURES=gfx1201 \
  -DSHELF_BUILD_TESTS=ON
cmake --build build-gate1 --parallel
ctest --test-dir build-gate1 -N
ctest --test-dir build-gate1 -R '^test_architecture_boundaries$' --output-on-failure
ctest --test-dir build-gate1 -L '^cpu$' --output-on-failure
```

`ctest -N` と `cmake/tests.cmake` で、各テストの label、外部 checkpoint 要件、GPU resource wrapper と skip 判定を確認する。HIP Graph OFF も別 build でコンパイルし、ON/OFF の既存経路を維持する。

### 10.2 既存テストの重点対象

以下は ZIP に存在する名称に基づく。CMake に登録されていない条件付きテストや外部ファイル必須のテストは、環境を準備して実行する。存在しないテストを実行済みとして扱わない。

| 領域 | 重点テスト |
|---|---|
| 境界・identity | `test_architecture_boundaries`, `test_model_identity` |
| 計画・予約 | `test_executor_footprint`, `test_executor_state_reserve`, `test_parallel_topology`, `test_mtp_reserve`, `test_dflash2_footprint` |
| Executor 所有権 | `test_executor_move_assignment` |
| Qwen35 TP/PP | `test_qwen35_tensor_parallel_plan`, `test_qwen35_pipeline_stage`, `test_qwen35_pipeline_lowering` |
| Qwen35 MoE | `test_qwen35moe_tensor_parallel_plan`, `test_qwen35moe_executor` |
| RoPE | `test_qwen35_rope_profile`, `test_qwen35_rope_selector` |
| Qwen4 | `test_qwen4exp_lower`, `test_qwen4exp_layer`, `test_qwen4exp_hyper_site`, `test_qwen4exp_gdn_gate`, `test_qwen4exp_qsa_site`, `test_qwen4exp_qsa_layer`, `test_qwen4exp_ple_site`, `test_qwen4moe_fp8_grouped` |
| Looped | `test_looped_qwen4exp_contract`, `test_looped_qwen4exp_kernels`、既存 Qwen35 looped 系テスト |
| MTP | `test_qwen35_mtp_lowering`, `test_mtp_reserve`, `test_qwen35_mtp_weight_load`、外部モデルがある場合は `test_mtp_parity`, `test_mtp_parity_tp2`, `test_qwen4exp_mtp` |
| DFlash2 | `test_dflash2_executor_alloc`, `test_dflash2_config`, `test_dflash2_bf16_geometry`, `test_dflash2_proposal_shard`, `test_dflash2_footprint`, `test_dflash2_tree`、外部モデルがある場合は `test_dflash2_target_taps`, `test_dflash2_batch_e2e`, `test_dflash2_mixed_batch` 等 |
| 状態 | `test_gdn_spec_history`, `test_qsa_state_pool`, `test_qsa_spec_state_replay`, `test_ple_conv`, `test_ple_gate`、既存 prefix/slot/rollback のテスト |
| 量子化/ロード | 既存 BF16 / FP8 / EXL3 / MXFP4 の test、外部ファイルがある場合 `test_qwen4exp_load`, `test_qwen4moe_load`, `test_qwen4moe_embedding` |

`required` は GPU が足りないため skip した場合も受入 PASS にしない。単体テストを目的とした合成 fixture だけで実 checkpoint の互換性や性能を証明したとしない。最終的に既存の required suite を全て確認する。

### 10.3 新規・強化テスト（既存テストへの追加を優先）

下記を最低限カバーする。期待値は Gate 0 の旧実装から取得する。Runtime の新契約をテストする際は可能なら具体 family をリンクしない。

| ID | テスト | 合格基準 |
|---|---|---|
| T1 | 中立 Geometry → ExecutorPlan の小型 graph | 具体 Config なしで plan 作成でき、旧 plan と workspace/形状が同じ |
| T2 | State geometry の解決 | Dense/MoE/QSA、GDN なし、0 state fallback、stage range、TP=1/2/4、loop depth の既存対応条件で同じ layout または同じ拒否 |
| T3 | Geometry mismatch | GDN/KV の不一致、RotG4 head_dim 不一致、無効 RoPE 次元を従来どおり拒否 |
| T4 | Policy の真偽表 | G1-D の全分岐・環境変数・旧適用範囲を保持。未対応モデルに特化経路が誤適用されない |
| T5 | Plan/Executor の所有権 | input/plan の move や adapter 一時オブジェクトの破棄後も中立値が有効。重み借用寿命、shutdown、partial init failure が正常 |
| T6 | Reserve 比較 | 同じ geometry/rows/TP/EXL3/QSA/MTP 条件の byte 数が旧実装と一致 |
| T7 | StopTokens | 複数 EOS、負値、空 vector、ignore_eos、primary token の現行動作 |
| T8 | Rank/stage contract | 具体モデルを include しない fake/test builder で契約を検証。実際の model-side borrow は別テストで寿命と対象型を確認 |
| T9 | DFlash2/MTP の geometry | global/local heads、draft 1 layer、wide hidden、tap 順序、target/draft の区別、ring/full KV の現行動作 |

エラー条件は `Status` の分類を含めて確認する。エラー文言が変わる必要がある場合は CLI/テストとの既存契約に留意し、不要な変更を避ける。

### 10.4 E2E 回帰マトリクス

実際に baseline が対応している組み合わせのみを必須対象とする。各条件を `PASS` / `FAIL` / `BLOCKED` / `N/A（baseline 非対応）` で記録し、N/A には根拠を付ける。

| モデル群 | 実行条件の観点 |
|---|---|
| Qwen3.5 / Qwen3.8 系 Dense | BF16/FP8/EXL3 の既存対応、Single/TP/PP、QSA、loop、DFlash2、MTP、N-gram |
| Qwen3.5 MoE | 既存 TP/EP/PP、expert 分割、grouped FFN、対応する投機方式 |
| Qwen4Exp | 既存 EXL3/MXFP4 等、QSA/PLE/HyperConnection、wide hidden、EP/TP、loop、expert residency、既存投機方式 |
| Qwen4MoE | FP8、既存 TP/EP/CPU offload/residency、QSA/PLE 等、対応する投機方式 |
| PLaMo3 | 既存 megakernel、HIP graph ON/OFF、空 GDN layout |
| Hunyuan | 既存 decode fusion、空 GDN layout |
| その他 | Gate 1 の変更が及ぶ既存共通 Executor 対応モデル。Inkling2 は独自経路の退行がないこと |

固定 token 入力、temperature=0、同一 seed/config、同一重みと KV dtype で greedy token 列を比較する。既存の決定論契約で一致する中間値は bitwise、非決定論が既知の箇所は既存の数値許容条件を使用する。Graph/Program の ID が移動で変更された場合は安定した演算順・形状・binding の意味で比較する。raw pointer 値や構造体 padding bytes の比較を合格基準にしない。

Prefill→Decode、mixed batch、複数 request、EOS、prefix hit/restore、sequence slot 再利用、Verify、accept/reject、tree、partial rollback、init failure、正常 shutdown を既存の対応範囲で確認する。

### 10.5 性能受入

`docs/perf/methodology.md` を正本として使用する。Baseline は production incumbent であり、reference kernel を比較対象にしない。

- 同一 R9700、同一 ROCm/build flags、同一 model/token file、KV dtype、Topology、sampling、Graph、env、batch 条件で比較。
- GPU 排他・warmup、baseline/candidate の AB/BA 交互実行、5-run p50 と run 間安定性。run 間変動が 30% 以上の場合は既存 methodology のとおり FAIL/BLOCKED として調査。
- Track A の既存 `pp`/`tg` と投機 fixed-check（対応モデル）を使用する。Scheduler の経路を変えた場合は Track D の代表条件も実行する。実際のコマンドは baseline で確定したものを流用する。
- tokens/s、TTFT、Verify/acceptance、arena 使用量、KV page 数、workspace、host pinned bytes、Kernel launch 数、HIP Graph capture/replay、通信と同期を比較。
- Gate 1 はアルゴリズムを変えないため、**説明のつかない容量増加・launch 増加・有意な性能劣化は FAIL** とする。測定誤差と劣化を区別し、任意の閾値を設定して通さない。
- 実測できない場合は未測定。実測していない `docs/perf/current.md` の数値を更新しない。

## 11. コミット・成果物・報告

### 11.1 コミットの単位

推奨順（各段階で build/test を通せる場合）：

```text
refactor(runtime): move family-neutral shared contracts
refactor(runtime): resolve model geometry at model boundary
refactor(runtime): remove family config from executor contract
refactor(runtime): replace identity-based execution policies
refactor(speculation): decouple MTP and DFlash2 inputs
refactor(parallel): decouple rank and pipeline stage contracts
test(architecture): enforce runtime model dependency boundary
```

相互依存のため一部を同一コミットにしてよい。名前変更だけのコミットにアルゴリズム修正や新機能を混ぜない。差分・テストの証跡を各コミットまたは R&D record に残す。

### 11.2 ドキュメント更新

`AGENTS.md` と `docs/developer/architecture.md`、`runtime.md`、`multi-gpu.md`、`mtp.md` 等のうち、今回変更した current contract の記述を更新する。変更経緯や各 Gate の履歴を current developer docs に混ぜない。実験経緯、差分検証、性能比較、採否判断は `docs/research/README.md` に従い記録する。単発 script、旧実装 archive、future placeholder を残さない。

旧文書と新しい設計が矛盾する場合、現行実装に即した契約だけを更新する。Gate 2〜10 が完了したかのように記述しない。`qwen35` 名の維持、identity gate、`num_experts`、ホットパス最適化、明示 shutdown の制約はそのまま。

### 11.3 OpenCode の終了報告テンプレート

```markdown
# Gate 1 実施結果
- Baseline revision / candidate revision:
- 作業範囲:
- 新しい中立型の正本と既存型の再利用:
- 削除した Qwen Config / 具体型 / identity 分岐:
- 残存するモデル側 adapter（後続 Gate の対象）:
- 追加・削除した CMake target edge:
- 所有権と破棄順の確認:

| 小工程 | PASS / FAIL / BLOCKED | 根拠 |
|---|---|---|
| G1-A | | |
| G1-B | | |
| G1-C | | |
| G1-D | | |
| G1-E | | |
| G1-F | | |
| G1-G | | |
| G1-H | | |

## ビルド・テスト
実行コマンド、条件、成功/失敗/skip、未検証理由。

## E2E・性能
同一条件の baseline/candidate の結果、状態比較、arena/launch/graph/通信の差。

## 未解消事項・次 Gate への引継ぎ
理由、該当ファイル、影響、再現手順。未測定は未測定と明記。

## 総合判定
PASS / FAIL / BLOCKED とその根拠。
```

### 11.4 最終チェックリスト

- [ ] Runtime/Inference から `QwenHybridConfig`、`HybridLoweredPrimitives` の旧型、Qwen 固有の Config/Weights への直接・間接依存がなくなった。
- [ ] `RuntimeModelView`、`ExecutorModelInput`、`ExecutorPlan`、`GeometryValidator` の契約が中立化された。
- [ ] Runtime に checkpoint `model_type` の実行分岐がない。identity allowlist による拒否はモデル側に維持されている。
- [ ] StopTokens、StageRange、TensorParallelContext 等の正本が一つである。
- [ ] GDN/KV/RoPE/loop layout の既存値と既存エラー条件を保持した。
- [ ] Hunyuan/PLaMo の融合、DFlash2 Verify graph、N-gram tree の既存適用条件と性能を保持した。
- [ ] MTP/DFlash2 の Config 依存を解消し、reserve、history、state の契約を保持した。
- [ ] TP/EP/PP runtime から具体 family accessor とモデル選択がなくなった。
- [ ] `shelf_mtp` と共通 Runtime の直接・推移的なモデル定義 target 依存がない。
- [ ] 移行用の旧 alias・二重契約・別実行器を残していない。
- [ ] 既存 required tests、重点 E2E、性能、リソース管理が受入条件を満たす（不足時は BLOCKED）。
- [ ] `git diff --check`、境界テスト、全 entrypoint ビルドが成功した。
- [ ] docs は実装済みの契約を反映し、次の Gate の設計を先行実装していない。

## 12. Gate 2 への引継ぎ境界

Gate 1 が完了しても、現行の family ごとの `plan_executor()`、`create_executor()`、rank/stage adapter、MemoryPlan の複数経路は残り得る。これは Gate 1 の失敗ではない。**Runtime にモデル固有の型が漏れず、各 adapter が同じ中立契約を使っていれば Gate 2 に進める。**

Gate 2 はこの中立な `ExecutorModelInput` 等を用いて Model Definition / Lowering の生成契約を統一する。Gate 3 でメモリ計画、Gate 4〜5 で Single/TP/PP の初期化機構と family 別 Runtime を整理する。今回の作業に混在させない。

---

作成時の前提：添付 ZIP、`Shelf_Runtime_Architecture_Principles.md`、現行 `AGENTS.md`、CMake、該当ヘッダ・実装・テスト・測定文書の静的調査に基づく。ここで示した型名、分離方法、工程の細分化は実装候補である。実際のコード変更、ビルド、R9700 実測は手順書作成時には実施していない。対象ブランチが進んだ場合は G1-A 着手前に依存表を更新すること。
