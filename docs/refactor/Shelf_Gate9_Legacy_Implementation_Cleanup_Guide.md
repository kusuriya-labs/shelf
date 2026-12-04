# Shelf Gate 9 — 旧実装・Alias・Wrapper・CMake の最終整理

対象: `feature/qwen4-35b-fp8` を起点とする Gate 1〜8 完了後の Shelf。
根拠: 元の `shelf-feature-qwen4-35b-fp8.zip` のソース、ヘッダ、CMake、AGENTS.md、既存の境界テストと Gate 1〜8 の設計文書。Gate 8 完了後のソースは未取得であるため、元 ZIP のパス・symbol は調査起点であり、その時点でも残存していることを前提としない。

## 0. OpenCode への実行指示

Gate 9 は Gate 1〜8 の途中で残った移行用の実装、不要な互換層、重複する API/target、古い依存方向を解消する最終構造整理である。新しい機能や抽象化を追加する工程ではない。

- `AGENTS.md`、`Shelf_Runtime_Architecture_Principles.md`、Gate 1〜8 の手順書、実施結果・残存事項台帳を読む。Gate 8 が完了していることを確認する。
- `<repo>/.worktrees/` に専用 worktree を作り、Gate 8 終了コミットを基準にする。別の開発者の作業、未追跡データ、model files、bench の記録を削除しない。
- 「古い名前」「family 名」「参照が少ない」という理由だけで削除しない。正本、呼出し元、公開互換性、所有権、build matrix を確認する。
- 各削除は対応する caller の移行と同じコミット、または依存する直後のコミットで実施する。各小工程で build/test を実施する。
- Gate 9 は構造的な終了判定を行う。全体の最終受入と設計文書の最終確定は Gate 10 に引き継ぐ。

### 0.1 作業範囲

| 行うこと | 行わないこと |
|---|---|
| 旧 alias/forwarding wrapper と重複実装の除去 | 全 namespace の機械的な改名 |
| family/Runtime/CMake の正本化 | 未対応機能・platform の追加 |
| 古い include/target/test fixture/設計文書参照の更新 | 既存テスト・公開契約・特殊化を削除して成功扱い |
| 依存境界を継続的に検査する仕組みの強化 | 精度・性能を変える最適化の混在 |
| Gate 10 用の検証証跡・残存例外の確定 | 実測していない性能値の更新 |

## 1. 最終到達構造と依存規則

```text
src/shelf/
├── models/
│   ├── common/
│   │   └── qwen_backbone/  # GDN / GatedAttention / RoPE / QSA / PLE / HyperConnection
│   ├── qwen35/
│   │   ├── model/
│   │   ├── weights/
│   │   └── moe/
│   ├── qwen4/
│   │   ├── model/
│   │   ├── weights/
│   │   └── moe/
│   └── other model families / model factory
├── runtime/              # compiler / planning / local execution / parallel / speculation
├── inference/            # state / execution / scheduling / prefix
├── weights/
├── quantization/
├── kernels/
└── core/                 # device / memory / tensor
```

`include/shelf/` は公開・内部ヘッダの既存方針に合わせる。実装のない空ディレクトリを作らない。`engine`、IO、その他既存の正当な層は省略している。独自 Executor を持つ既存モデルは、Gate 2/5 等で合意した例外を維持し、強制統合しない。

```text
engine / model factory: 具体 family と共通 runtime を接続
  family → common/qwen_backbone → 中立な graph/weights/operation 契約
  runtime → inference / weights / quantization / kernels / core
```

- `qwen35` と `qwen4` は兄弟 family。直接の依存を禁止する。
- `common/qwen_backbone` は具体 family を知らない。
- Runtime/Inference/Weights/Quantization/Kernels/Core は、具体 family および Qwen 固有 backbone のヘッダ・型・link target に依存しない。
- Factory 等の接続層には具体 family の選択を許容する。ただし runtime が逆参照しない。
- checkpoint identity（`model_type` 等）は loader/factory の契約を維持する。FFN 種別と weight encoding から独立させる。
- `qwen35` の namespace / directory は AGENTS.md に従い維持する。ファイル移動後も真正な Qwen3.5 数式・lowering・tensor 名・固有 Kernel を消さない。

## 2. G9-A — 残存物の台帳化と削除判定

### 2.1 元 ZIP の主要調査対象

| 対象 | 元 ZIP で確認した状態 | Gate 9 の処置 |
|---|---|---|
| `include/shelf/models/qwen35/runtime/executor.h` | Runtime/State/Execution/Scheduling の多数の `using` | 正本ヘッダを直接参照するよう caller を移行 |
| `qwen35/runtime/execution_types.h` | `using namespace ::shelf::runtime` と多数の再公開 | 型の真正な owner を確認し facade を除去 |
| `qwen35/runtime/executor_footprint.h` | `qwen35_padded_row_count` 等の forwarding helper | 同じ契約なら runtime の正本に統一 |
| `qwen35/dflash2/` | 共通 DFlash2 型の再公開 | 共通 DFlash2 ヘッダへ直接参照 |
| `qwen35/runtime/{continuous_batcher,selector_types,scheduling_types,spec_decode,prefix_cache,...}.h` | 共通 Runtime の alias/wrapper が存在 | 個別に内容を確認、移行済みなら消滅を確認 |
| `qwen35/runtime/` の .cpp | executor_model / tp_rank_model / pipeline_stage_model | Gate 5 で生成経路を廃止した結果を確認 |
| 旧 `qwen35moe`、`qwen4exp`、`qwen4moe` | 具体 family、Loader、Runtime adapter | Gate 7 の統合後の残存物を調査 |
| `common/qwen_hybrid`、`common/qwen4_hybrid` | 旧共通アーキテクチャと中立型が混在 | Gate 6/7 の移行先を確認し旧実装を削除 |
| `common/moe`、`common/drafter` | expert cache / linear helper 等 | Gate 1〜8 の正本を確認。真正な汎用処理を誤削除しない |
| `cmake/targets.cmake`、`cmake/tests.cmake` | 旧 family target と依存関係 | source ownership / link closure を整理 |

上表のディレクトリが既に無い場合、その作業は確認済みと記録し、再作成しない。新設された正本の型名・パスは Gate 1〜8 の実施結果に従う。

### 2.2 調査コマンド

以下は検索用であり、結果を一括置換・一括削除するコマンドではない。

```bash
git status --short
git ls-files src/shelf include/shelf cmake tests docs tools
rg -n 'using namespace|using ::shelf::|using [A-Za-z0-9_]+\s*=' include/shelf/models src/shelf/models
rg -n 'qwen35moe|qwen4exp|qwen4moe|qwen_hybrid|qwen4_hybrid' src include cmake tests tools docs AGENTS.md README*
rg -n 'shelf_qwen35_runtime|shelf_qwen35moe|shelf_qwen4exp|shelf_qwen4moe|shelf_qwen_hybrid|shelf_qwen4_hybrid' . --glob '!vendor/**' --glob '!build*/**'
rg -n 'plan_.*executor|create_.*executor|TpRankModel|PipelineStageModel' src include tests
rg -n 'declared_model_type|model_type|QwenHybridConfig' src/shelf/runtime src/shelf/inference include/shelf/runtime include/shelf/inference
rg -n 'deprecated|compatibility|legacy|TODO|FIXME' src/shelf include/shelf cmake tests
```

git 管理下の production code と build scripts を主対象とする。`rg` の検索結果に含まれる vendor、歴史的 docs、checkpoint 名、テストの negative fixture、実測データは区別する。

### 2.3 台帳の形式

| 旧パス/symbol | 正本 | 現行 caller | 意味差分 | 互換性/ABI | owner/lifetime | 処置 | 検証 |
|---|---|---|---|---|---|---|---|
| 例: 旧 alias header | 現行 runtime header | production/test | なし | internal | borrowed | migrate/delete | build + include check |

分類は `DELETE`（参照なし・契約なし）、`MIGRATE_THEN_DELETE`、`KEEP_SPECIALIZATION`（固有処理）、`KEEP_COMPAT`（証明された互換性要求）、`BLOCKED`（情報不足）とする。`KEEP_COMPAT` には利用者/契約、最小委譲、期限または再判定条件を記録する。推測による不要な互換層の維持は認めない。

### 2.4 baseline

Gate 8 終了時点の source list、build target、CTest 一覧、公開 CLI/serve protocol、対応 checkpoint/encoding/topology、kernel selection と性能記録を保存する。production LOC は Git 管理の C/C++/HIP source/header を同一条件で集計する。生成コード、vendor、test、docs を分離する。

完了条件: 削除候補が台帳化され、各項目に正本、caller、削除可否、検証方法がある。削除の根拠が不明なものをまとめて消さない。

## 3. G9-B — 互換 Alias と Forwarding Wrapper の廃止

### 3.1 Alias の判定

元 ZIP の `include/shelf/models/qwen35/runtime/executor.h` は `Executor`、`ExecutorPlan`、`ExecutorConfig`、`ScheduledBatch`、`GdnSpecHistoryDeviceView`、`KernelDispatchCounters` 等を複数の namespace から再公開している。共通型の正本が確立した後は、これを include して利用する必要はない。

| 判定 | 例 | 方針 |
|---|---|---|
| 純粋な型・関数再公開 | `using ::shelf::runtime::Executor` | caller を正本に変えて削除 |
| namespace 全体の再公開 | `using namespace ::shelf::runtime` | 必要な直接 include と明示 namespace に変更 |
| 同じ引数・戻り値を渡すだけ | `qwen35_padded_row_count()` のような helper | underlying API を直接呼ぶ |
| 追加の前提条件・設定・形状変換 | family 固有 Weight/Geometry 変換 | 真正な adapter として残すか責務分離 |
| 公開 ABI/protocol を維持する委譲 | 既存の外部契約が確認された場合 | 必要最小限の互換入口に限定 |

型 alias が C++ template、強い意味を持つ ID、scalar type、device view の表現契約に必要なら削除対象ではない。`using` の件数をゼロにすることは目的ではない。

### 3.2 Caller 移行手順

1. 一つの旧 header/API を選び、定義元、実装、全 include と参照、CMake 利用者を列挙する。
2. 各 caller に必要な正本ヘッダを直接 include する。単に旧 umbrella header を新 umbrella header に差し替えない。namespace を実際の owner へ変更する。
3. unqualified name、ADL、overload、default argument、inline、template instantiation、forward declaration の意味が変わらないことを確認する。
4. 旧 facade が偶然提供していた transitive include に依存しないことを確認する。ヘッダの standalone compile、clean build を利用する。
5. production、tests、bench、tools、CLI を移行し、旧 wrapper を削除する。旧 wrapper 自体をテストするためだけに残っている fixture は正本の契約テストに移す。テストする意味を削除しない。
6. 外部 API の互換が必要なら、互換入口は owner が明確な接続層にのみ残す。内部 caller は使用しない。対応表を記録する。

完了条件: 旧 alias/wrapper を通る production 経路が消滅し、canonical header を直接使用する。意味のある alias、特殊化、確認済み外部契約だけが残る。

## 4. G9-C — 重複実装・旧生成経路の最終除去

### 4.1 確認する正本

| 責務 | 正本を確認する Gate | 削除候補 |
|---|---|---|
| Model Definition | Gate 1/2 | family の Executor 用契約の重複、旧 Qwen config 互換層 |
| ExecutorPlan / MemoryPlan | Gate 3 | 旧容量計算、二重 reserve、同じ見積のコピー |
| LocalRuntime / resource owner | Gate 4 | Single/TP/PP の旧生成・破棄経路 |
| Model adapter / factory | Gate 5 | family 別 `plan_*` / `create_*` / runtime wrapper |
| Qwen component | Gate 6 | 旧 hybrid 内の同一部品、再公開 header |
| Family / Loader | Gate 7 | Qwen4Exp/FP8 専用の同一 orchestration、重複 validation/name mapping |
| Speculation | Gate 8 | 旧 decision/verify/commit helper、不要な共通処理の方式別コピー |

### 4.2 削除手順

- function signature が似ていることだけを根拠に同一実装と判断しない。副作用、エラー、alignment、state row、stream/device、prefix/Expert Cache/MTP hook、unsupported 条件まで比較する。
- 一つの責務につき canonical implementation と production caller を明示し、完全に置換済みの旧実装を削除する。
- old/new flag、暫定 fallback が残る場合は、構造移行のための flag なのか、実行 mode/kernel strategy のための flag なのかを区別する。前者は検証後に除去、後者は必要性がある限り維持する。
- correctness/reference Kernel、oracle、低速だが仕様上必要な fallback、CPU 実装、異なる GPU shape に対する最適化は「重複」ではない。EXL3/FP8/MXFP4 等の異なる物理形式も無理に統合しない。
- unused symbol の判定は source 参照だけでなく、link/export、function pointer、registration、template、条件付き build、script/CLI、外部契約を確認する。static archive の symbol が link されていないことだけでは削除の証明にならない。
- Inkling2 等の既存独自 runtime を Gate 1〜8 の例外台帳に従って維持する。不要な「共通化対象」への変更を追加しない。

完了条件: 同一責務の old/new 実装が恒久併存しない。残存特殊化には明確な機能・性能上の根拠があり、呼出し経路が台帳で追跡できる。

## 5. G9-D — Directory / Namespace / Model Identity の整合

### 5.1 旧ディレクトリ

Gate 7 で合意した `models/common/qwen_backbone`、`models/qwen35`、`models/qwen35/moe`、`models/qwen4`、`models/qwen4/moe` を正本とする。旧 `qwen35moe`、`qwen4exp`、`qwen4moe`、`qwen_hybrid`、`qwen4_hybrid` の独立実装は残さない。

- `src/shelf`、`include/shelf` の一方にだけ残った旧 header/implementation を調べる。
- family に残る `runtime/` について、モデル固有 Definition/weight mapping だけなら適切な model/weights/moe に置く。実行リソースの生成・管理なら Gate 4/5 の正本へ接続する。
- 共有する Qwen 数式・構築部品を `common/qwen_backbone` から具体 family へ逆戻りさせない。逆に中立な State/Kernel/Weight 処理を backbone に移して依存規則を迂回しない。
- ファイル数を減らすための巨大な .cpp への結合、細かすぎる空 module、不要な namespace 階層の新設を避ける。

### 5.2 変更してはならない名前

| 名前 | 方針 |
|---|---|
| HF `model_type` / tensor 名 / config field | checkpoint 契約として維持 |
| モデル名、checkpoint path、encoding 名 | 既存の識別を維持 |
| CLI option、環境変数、serve protocol の field | 外部互換性を維持 |
| metrics/log key | 既存の測定・解析 script との互換性を維持 |
| test name | 原則維持。改名が必要なら旧→新と coverage の対応表を作る |
| 過去の性能記録、歴史的変更履歴 | その時点の名前を維持 |

`qwen4exp` という文字列が全リポジトリから消えることは完了条件ではない。実装の ownership と identity/compatibility の文字列は別物である。

## 6. G9-E — CMake target / Build Graph の整理

### 6.1 元 ZIP の調査起点

元 ZIP の `cmake/targets.cmake` には `shelf_qwen35_runtime` が Qwen35 専用の executor/rank/stage adapter を所有し、`shelf_qwen4moe` が `shelf_qwen4exp` と `shelf_qwen35_runtime` に依存する構造が存在した。さらに `shelf_mtp` が `shelf_qwen_hybrid` にリンクし、`models/common/drafter/linear.hip` を source として含む。

Gate 1〜8 の実装後にこれらがどう変わったかを確認する。目標は target 名を変更することではなく、依存方向と source ownership を実態に一致させること。

### 6.2 実装手順

1. `CMakeLists.txt`、`cmake/targets.cmake`、`cmake/tests.cmake`、その他 include される CMake module を棚卸しする。旧 target を参照する bench/test/aggregate/install/export/script も調べる。
2. source list、compile definition、HIP architecture、include directory、compile option、link dependency の変更前後を記録する。object/static/interface の違いと generator expression を考慮する。
3. production `.cpp` / `.hip` が意図した target に登録されていることを確認する。二重コンパイル・二重 symbol、未登録 source、旧 source の参照を検査する。意図的な構成別ビルドは根拠を記録する。
4. 旧 family target を正本へ移行し、caller をすべて更新する。必要のない `ALIAS` target や空 static library を残さない。正当な公開 CMake target 契約がある場合は最小限の alias を許容し、内部の依存経路から外す。
5. `PUBLIC` / `PRIVATE` / `INTERFACE` を実際の header/link 契約に合わせる。単に PUBLIC を PRIVATE にして表面上の依存検査を回避しない。static library の PRIVATE link も最終 link closure では必要となり得る。
6. HIP Graph 用 compile definition、ROCm/HIP 設定、gfx1201、RPATH、visibility、CPU/GPU test label、resource wrapper、外部 checkpoint 条件を維持する。元 ZIP の `SHELF_HIP_GRAPH` による `program_executor.hip` / `runtime/executor.hip` / `runtime/dflash2/executor.hip` の条件を調べ、移動後の source に反映する。
7. clean configure/build で stale object に依存していないことを確認する。CMake の実際の target graph/compile commands を収集し、既存 test と組み合わせて推移的依存を検証する。

例（実行時は現行 build path と正式 SDK 環境を使う）:

```bash
cmake --graphviz=gate9-targets.dot -S . -B build-gate9
cmake --build build-gate9 --target help
ninja -C build-gate9 -t targets all
ctest --test-dir build-gate9 -N
```

CMake File API codemodel、compile_commands.json、Ninja の実際の graph 等を利用する場合、対象 configuration と解析対象の限界を記録する。`--graphviz` の図だけで include closure の正しさを証明したことにしない。

完了条件: 旧 target に実装が残らず、production source の正本が一つ。共通 runtime の推移的 link closure に具体 family が侵入していない。既存の build/test configuration が維持されている。

## 7. G9-F — Architecture Boundary Test の最終強化

### 7.1 既存テストを適応させる

対象: `tests/unit/test_architecture_boundaries.cpp`。

元 ZIP のテストには旧 `shelf_qwen35` と `shelf_qwen35moe` の相互依存禁止、`shelf_qwen_hybrid` の依存検査、production source 登録検査、モデル層から Executor 等への依存検査がある。また、旧 `models/qwen35` 配下に `MoE`/`moe` が出現することを禁止する検査もある。

この旧 Dense/MoE 分離ルールは Gate 7 の `qwen35/moe` 構成と矛盾する。旧検査の意図（Dense の汎用部分に MoE 固有実行を持ち込まないこと、具体 family の境界を守ること）を保ちながら、現在の責務・依存方向に合わせて置き換える。単に検査を削除して PASS にしない。

### 7.2 必須の検査

| 検査 | 完了条件 |
|---|---|
| family 間 | `qwen35` ↔ `qwen4` の直接・推移的な禁止依存なし |
| backbone | 具体 family header/target への逆依存なし |
| 共通 runtime 等 | 具体 family / Qwen backbone の include・型・link closure なし |
| factory 接続 | identity/family 選択は合意された接続層に限定 |
| FFN | MoE 固有の処理が family 内の適切な部品に属し、共通 FFN 組立から明示選択される |
| 実行分岐 | runtime 内の checkpoint 名による実行判定なし。能力/shape/plan が正本 |
| 旧 facade | 内部から廃止済み alias header/API/target を参照しない |
| production source | 対象 `.cpp/.hip` の CMake 登録漏れ・意図しない重複登録を検出 |
| link graph | 禁止された循環・推移的な family 依存を検出 |
| 新旧重複 | 同じ責務を持つ旧実装を再導入しない |

### 7.3 文字列検査の限界を補う

- `#include <...>` と `#include "..."`、相対パス、src/private header を考慮する。可能な範囲で実際の compile dependency を検査し、間接 include も確認する。
- 旧 symbol の denylist だけでは改名で迂回できるため、path/ownership/target graph に基づく検査を追加する。
- 既存の `cmake/targets.cmake` の文字列解析は単純な direct-edge 検査に利用できるが、変数、interface、条件付き依存、generator expression の解決には限界がある。実際に configure した graph と併用する。巨大な CMake parser を新規開発しない。
- README やコメント、checkpoint fixture、診断文中のモデル名と、production の実行分岐を区別する。過剰な grep 禁止ルールを追加しない。
- 例外は exact path/target と理由を限定し、ディレクトリ全体の wildcard allowlist を避ける。例外を新規追加したら報告する。
- 必須 negative test を設ける。テスト用 fixture に禁止依存、旧 alias、未登録 source 等を注入した場合に検査が失敗し、正常な `qwen35/moe` と canonical include は成功することを確認する。実 production tree を汚したままにしない。

完了条件: Gate 1〜8 の設計境界が継続的に検査され、今回の構造変更によって検査の強度が下がっていない。

## 8. G9-G — 参照文書・Tools・テストの整合

- `AGENTS.md` の既存方針を保持しつつ、旧 runtime family 説明と identity gate の実際の namespace/path を確認する。ユーザーが合意した設計方針に反する規則を残さない。未知の仕様を補完しない。
- `docs/developer/architecture.md`、`runtime.md`、`multi-gpu.md`、`qwen35.md`、`qwen35moe.md`、`qwen4exp.md`、`mtp.md`、`dflash2.md`、`online_ngram.md`、`prefix_cache.md`、`tensor_partition.md` 等の source map/API/target 参照を現行実装に合わせる。文書名そのものは公開リンク互換性を確認して判断する。
- 古い design doc が過去の設計を説明する資料なら、歴史資料であることを明示し、内容を事後的に書き換えない。現行の設計正本を明示する。
- README（日本語/英語）、テストの実行方法、`tools/gen_cli_docs.py`、quality/bench/test scripts の旧参照を確認する。生成 CLI 文書は正式 generator があるならそれを使い、CLI の仕様を変えない。
- test file/target の改名が必要な場合は、CTest label、timeout、resource lock、GPU count、cost、optional/external_files 条件、期待エラー、fixture を維持する。旧 test のケースを新 test で引き継いだことを報告する。
- `docs/perf/current.md` の数値と過去の生データは、新規測定なしに変更しない。Gate 10 で最終設計と検証結果を確定する。

完了条件: 現行設計を説明する文書・コード・build/test/tool の参照が一致し、過去資料と外部 API の互換性を破壊していない。

## 9. G9-H — Clean Build・回帰・削減効果の検証

### 9.1 Build

Gate 8 と同じ SDK、Release、gfx1201、compile options で実行する。専用の新規 build directory を用いる。

```bash
cmake -S . -B build-gate9 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSHELF_ROCM_ROOT="$(rocm-sdk path --root)" \
  -DCMAKE_PREFIX_PATH="$(rocm-sdk path --cmake)" \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT="$(rocm-sdk path --root)" \
  -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DSHELF_BUILD_TESTS=ON \
  -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
cmake --build build-gate9 --parallel
ctest --test-dir build-gate9 -N
ctest --test-dir build-gate9 -R '^test_architecture_boundaries$' --output-on-failure
ctest --test-dir build-gate9 -L '^cpu$' --output-on-failure
```

HIP Graph ON/OFF の既存設定、各実行モード、GPU resource wrapper に従った GPU test も確認する。ROCm/GPU/checkpoint が無い場合は実行不能と報告し、PASS としない。

### 9.2 重点回帰（元 ZIP の登録名・Gate 1〜8 の結果を照合）

| 分類 | テストの例 |
|---|---|
| architecture | `test_architecture_boundaries`、追加した依存 graph/negative fixture |
| model/loader | Qwen35 Dense/MoE、Qwen4Exp/Qwen4MoE の既存 Loader/Lowering/Validation。現行の改名対応表を確認 |
| Runtime/Topology | `test_parallel_topology`, `test_executor_move_assignment`, `test_tp_transport`, `test_kv_pages`, `test_arena_budget`, `test_gpu_memory_manager` |
| State/Spec | `test_qwen35_spec_verify`, `test_qwen35moe_spec_verify_rollback`, `test_qsa_spec_state_replay`, `test_gdn_spec_history`, `test_mtp_reserve`, `test_dflash2_footprint`, `test_online_ngram` |
| Prefix/TP/MTP/DFlash2 | `test_prefix_cache`, `test_prefix_cache_batcher`, `test_mtp_parity`, `test_mtp_parity_tp2`, `test_dflash2_batch_e2e`, `test_dflash2_mixed_batch`, `test_dflash2_tp_e2e` |
| 外部契約 | 現行 CLI/serve-stdio/grammar/sampling/unsupported の既存テスト、実モデル smoke |

旧テストの登録名が変わっている場合は `ctest -N` と Gate 1〜8 の結果から引き継いだテストを特定する。旧名称が無いというだけで該当テストを省略しない。

### 9.3 削減効果の報告

Gate 0、Gate 8、Gate 9 終了の比較を同じ集計方法で行う。`git diff --stat`、`git diff --numstat`、rename 検出を併用し、source/header と test/docs を分離する。

```bash
git diff --stat -M <gate8-end>..HEAD
git diff --numstat -M <gate8-end>..HEAD -- src/shelf include/shelf
git diff --name-status -M <gate8-end>..HEAD -- src/shelf include/shelf cmake tests docs tools
```

| 指標 | Gate 0 | Gate 8 | Gate 9 | 根拠 |
|---|---:|---:|---:|---|
| production source/header LOC | | | | 同一集計条件 |
| 実際に消滅した重複関数/生成経路 | | | | symbol/caller 台帳 |
| 内部互換 alias/wrapper 数 | | | | 台帳 |
| 旧 family target 数 | | | | configured graph |
| 依存境界違反数 | | | | test/graph |
| 残存例外数 | | | | 理由付き台帳 |

単なるファイル移動・改名・空行削減を重複削減として報告しない。LOC の目標値を満たすために可読性、test coverage、固有最適化を犠牲にしない。

### 9.4 正しさと性能

Gate 8 の同一 checkpoint、prompt、seed、GPU/topology、sampling、KV/weight encoding、HIP Graph 設定で smoke と代表的な性能回帰を確認する。量子化形式・kernel dispatch・launch/copy/sync 数・VRAM・state ownership が変わっていないことを確認する。Gate 9 が「削除のみ」に見えても、link/compile option や inline 変更による性能差が起き得る。

2% はこれまでの手順書で採用した暫定要調査閾値であり、許容劣化量ではない。既存の測定規則に従い、未測定値は記載しない。Gate 10 で Gate 0 との全体比較を実施できるよう、コマンド・ログ・設定・commit を保存する。

## 10. コミット順序と終了報告

| 工程 | コミットの例 |
|---|---|
| G9-A | `docs: inventory legacy paths and compatibility contracts` |
| G9-B | `refactor: remove obsolete aliases and forwarding headers` |
| G9-C | `refactor: remove superseded runtime and model implementations` |
| G9-D | `refactor: finish model namespace and source ownership cleanup` |
| G9-E | `build: remove obsolete targets and verify dependency closure` |
| G9-F | `test: enforce final model and runtime architecture boundaries` |
| G9-G | `docs: align source maps and test references` |
| G9-H | `test: verify clean build and cleanup regressions` |

実際には caller の移行・source 移動・CMake 修正・境界テスト更新を、build が成立する最小単位で同一コミットに含める。上記は責務別の順序であり、途中の build failure を強制するものではない。

```markdown
# Gate 9 実施結果
- 基準 commit / 最終 commit:
- 削除した旧 header / API / 実装 / target:
- 各旧項目の正本・caller の移行結果:
- KEEP_SPECIALIZATION / KEEP_COMPAT / BLOCKED の一覧と根拠:
- 依存 graph と source ownership の検証結果:
- 旧 test → 新 test の対応、テスト件数、coverage:
- Gate 0 / Gate 8 / Gate 9 の production LOC と重複削減:
- Clean build / CPU / GPU / E2E / perf: PASS / FAIL / BLOCKED / NOT RUN:
- 設計文書・CLI/protocol・checkpoint identity の互換性確認:
- Gate 10 への未解消事項・検証証跡:
- 総合判定:
```

### 最終チェックリスト

- [ ] 旧実装・wrapper の削除根拠と caller 移行が確認できる。
- [ ] family の Runtime 生成・MemoryPlan・Executor 所有の重複が復活していない。
- [ ] Qwen35 / Qwen4 / MoE / qwen_backbone の境界を満たす。
- [ ] 共通層に Qwen 固有型・checkpoint identity による実行分岐がない。
- [ ] CMake と include の直接・推移的依存が一致し、source 登録漏れ/重複がない。
- [ ] 既存の高速経路、reference/oracle、unsupported、公開契約を維持する。
- [ ] 実装の不要な移行用 alias/target が残らない。例外は限定して記録されている。
- [ ] 旧テストを弱めていない。新しい境界の negative test がある。
- [ ] Clean Build と現行回帰テストを実施し、未検証を PASS としていない。
- [ ] Gate 10 で再現可能な証跡と最終受入対象を用意した。

## 11. Gate 10 への引継ぎ

最終 commit、Gate 0 基準 commit、全 Gate の実施結果、対応構成 matrix、canonical API/source/target、例外台帳、全テスト・性能・メモリ計画と実割当・kernel dispatch の記録を引き渡す。

Gate 10 は全体の受入検証と上位設計文書/AGENTS.md/現行 capability・性能記録の最終確定を行う。Gate 9 の途中で未解消事項を隠さない。必要な検証が FAIL/BLOCKED の場合は、最終完了を宣言しない。
