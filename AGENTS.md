# AGENTS.md

---

本ドキュメントは、コントリビューターおよびAIコーディングエージェント向けのエンジニアリング哲学を記述する。

| 作業内容 | 参照先 |
| --- | --- |
| 使い方と CLI の早見表 | [docs/user/README.md](docs/user/README.md) |
| リポジトリ構成・依存関係・include 規則・CMake ターゲット | [docs/developer/architecture.md](docs/developer/architecture.md) |
| 変更内容に応じた検証 | [必須項目と推奨項目](docs/developer/workflow.md#1-変更内容別の検証項目) / [着工前の事前診断（Gate 0）](docs/developer/workflow.md#着工前の事前診断gate-0) / [CPU から始める検証手順](docs/developer/workflow.md#2-cpu-から始める検証手順) |
| 新規モデルファミリー対応 | [新規モデルファミリー対応時の必須対応範囲](docs/developer/workflow.md#6-新規モデルファミリー対応時の必須対応範囲) |
| カーネル最適化と既定値の再評価 | [性能と品質の測定](docs/developer/workflow.md#3-性能と品質の測定) / [既定ポリシー](docs/developer/default_policies.md) |
| GPU-MCU・協調カーネル | [検証時の注意点](docs/developer/workflow.md#5-検証時の注意点) / [テストの詳細](docs/developer/testing.md) |

---

# worktree

`<repo>/.worktrees/` に作成すること（`.gitignore` では `/.worktrees/` と `/worktrees/` の両方を無視する）。

---

# Language

* すべての回答、説明、コメント、ドキュメントは、自然で標準的な日本語で記述する。
* 中国語および韓国語の語彙、表記、文字を、日本語の文章に混在させない。
* 日本語として一般的でない簡体字、繁体字、ハングルを使用しない。
* 漢字は日本語で一般的に使用される字体を使用する。

  * `说明` ではなく `説明`
  * `处理` ではなく `処理`
  * `确认` ではなく `確認`
* 日本語に存在しない語彙を、中国語や韓国語から推測して生成しない。
* 日本語訳が不明確な技術用語は、無理に翻訳せず英語の原語を使用する。
* 固有名詞、API名、ライブラリ名、ソースコード、コマンド、ファイル名、エラーメッセージなど、原文を維持すべきものはこの制約の対象外とする。
* 出力前に、日本語以外のCJK表記が意図せず混入していないか確認し、混入している場合は自然な日本語へ修正する。

---

# プロジェクト哲学

実用性・透明性を最重視し、本番環境・サービングを想定した最適化と品質維持を行う。

汎用性は目標ではない。特定のハードウェアプラットフォーム（AMD RDNA4）向けに、実用的な高性能推論ランタイムを構築する。

---

# 対象プラットフォーム

サポートするのは以下のみ:

- AMD RDNA4 GPU
- ROCm
- HIP
- Linux

未サポートのハードウェア向けに抽象化レイヤーを導入しない。

別のプラットフォームのサポートが実装を低速化または複雑化する場合は、それを拒否する。

## R9700 (gfx1201) Spec

- 32 WGP × 2 CU = 64 CU（driver の `multiProcessorCount` は WGP 数）。
- 2 SIMD/CU、32 wf/CU、max workgroup 1024 スレッド、L1 32KB/CU、L2 8MB、L3 64MB。
- GDDR6 公称帯域 640 GB/s、streaming read 実測 623.82 GB/s、
  L3（32-64MB バッファ）1263-1378GB/s。
- decode の per-token weight traffic は model の weight 全体であり、現行主要モデル（Qwen4-35B-A3B・Qwen3.8-Flash-Next・Hy4-flash 等の EXL3-INT8 4bpw / MXFP4 等）でも活性重みは L3 64MB をはるかに超える。
  かつ各 weight は 1 トークンに 1 回のみ参照 →
  decode GEMV の天井は L3 ではなく **DRAM 640GB/s**。

---

# サポート対象モデル

コード上の runtime family は `src/shelf/models/` 配下の以下で構成する:
`qwen4/`（`Qwen4-35B-A3B`・`Qwen3.8-Flash-Next`）、`hy4_flash/`（`Hy4-flash`）、`mistral5/`（`Mistral 5` / `NemoChonk`）、`muse_glimmer/`（`MuseGlimmer 1.5`）、`qwen35/`（`Qwen3.8-27B` 等）、`inkling2/`（`Inkling-2-Mini`）、`hunyuan_dense/`（`Hy-MT3`）、`plamo3/`（`PLaMo-3-Translate`）。

現在の主要 performance target は、1〜4× R9700 上での `Qwen4-35B-A3B`・`Qwen3.8-Flash-Next`・`Hy4-flash`（および `Qwen3.8-27B` 等）の EXL3-INT8（`mul24`）実行である。
投機デコードは MTP / DFlash2 / DFly2 および Online N-gram ハイブリッドに対応する。
対応する量子化・圧縮フォーマットは BF16 / FP8 E4M3 / MXFP4 / EXL3-INT8（`mul24`） / `Int8W32` / Ngram4・Ngram5（PLE・Engram）、KV キャッシュは BF16 / FP8 / `rotg4:k4v4` / `rotg4:k5v4` 等である。

- 既存 `namespace / directory`（`qwen35` 等）をむやみに rename しない。
- capabilities と詳細性能値の正本は README ではなくそれぞれの `docs/` に置く。
- checkpoint がどのアーキテクチャか（identity）は `config.json` の `model_type` を
  allowlist gate として読み、この build が実装していない宣言は tensor を開く前に
  `Status::unsupported` で拒否する（`shelf::models::check_config_identity`）。
  identity で code path を選ばせない。dense / MoE の判定の正本は `num_experts` のまま。

モデル固有の最適化は奨励される。

計測可能なオーバーヘッドがゼロでない限り、汎用的なtransformer抽象化は避ける。

---

# 性能優先

常に以下を優先する:

- 単純なkernel
- 少ないlaunch数
- 少ないメモリ割り当て
- 少ない抽象化
- 予測可能な実行
- 200行の高速コードを2000行の汎用コードより優先する

以下を避ける:

- 仮想ディスパッチ
- 不要なtemplate
- ランタイム多態性
- ホットパスでの汎用テンソルライブラリ

---

# メモリ哲学

メモリレイアウトはアルゴリズムの一部である。

ホットパスでの不要なコピーを避ける。

以下を優先する:

- 連続アロケーション
- 固定レイアウト
- 事前割り当て済みワークスペース

---

# Kernel哲学

GPU kernelは一級市民である。

CPUの抽象化が効率的なGPU実装を妨げる場合は、CPUの抽象化を再設計する。

非効率なGPU実行を強制するようなAPIを設計しない。

---

# Topology哲学

Schedulerの実行単位は `ScheduledBatch` である。

`ScheduledBatch` はDecode / Prefill requestを同時に含められる。

publicなExecutor / state ownershipはphase別にしない。

phase / work-kind固有のGPU topologyは、executor内部のexecution strategyとして許可する。

Mixed batch内部は必要に応じてdecode region / prefill regionへ分解できる。

scheduler contractへhardware execution topologyの都合を漏らさない。

GPU効率のためなら内部sub-planを作ってよい。

つまり:

> phase固有のtopologyはexecution strategyであり、
> ownershipやschedulingのAPI境界ではない。

将来のscheduling機能もこの設計を維持しなければならない。

---

# 依存関係

推論コア（shelf-compute / shelf-bench）の依存関係を最小限に保つ。

以下を導入しない:

- 重量級のframework
- 不要なビルドシステム
- ランタイムコード生成

ネイティブHIP実装を優先する。

---

# ベンチマークルール

すべての最適化は計測可能でなければならない。

直感だけに頼った変更はマージしない。

性能に関する主張には、可能な限りベンチマーク結果を含める。

測定は `docs/perf/methodology.md` の原則に従う。現在の性能値は
`docs/perf/current.md` を正本とし、新しい計測をしていない数値を更新しない。
新規モデル対応・GPU-MCU 導入・投機予算設計に着手する前は、[着工前の事前診断（Gate 0）](docs/developer/workflow.md#着工前の事前診断gate-0) に従い `tools/perf_model/roi_oracle.py` で理論ベースライン・ROI・`VerifyBudget` 初期値を確認する。

性能に関する主張には出力一致・精度（KLD 等）・VRAM・再現条件を併記し、都合のよい条件だけを選別しない。

## 最適化後の既定ポリシー再評価チェック

Verify / AllReduce / Megakernel / KV / Prefix Cache の性能改善を入れた際は、必ず [docs/developer/default_policies.md](docs/developer/default_policies.md) を確認する。
既定値（`auto_verify_budget (B)`・Dyn-K・Graph ON/OFF・Megakernel・推奨トポロジ）およびベンチマーク設定の再評価要否を判断し、結果（変更あり／見直し不要の根拠）をレポートに明記すること。
既定値を変更した場合は、`docs/developer/default_policies.md` の該当行・最終チューニング SHA・日付・見直し候補を同一コミットで同期する。

---

# リソースライフサイクルルール

- 所有するGPUリソースには明示的なshutdown経路を用意する
- destructorは最終フォールバック
- cleanup失敗を通常経路で無視しない
- cleanup途中で失敗しても残りを解放する
- cleanup順序を決定的にする

---

# テンソルバッキングルール

- production Tensorをraw pointerから生成しない
- physical deviceを呼び出し側の自己申告にしない
- arena allocation viewから生成する
- ホットパスでpointer attributesを再問い合わせしない

---

# テスト受入ルール

- GPU不足によるskipは開発者ローカルテストでは許容
- required acceptanceではskipを失敗として扱う
- 性能テストと正しさテストを混同しない

---

# リポジトリ衛生ルール

- 非アクティブな実装をリポジトリ内のarchiveとして保存しない
- historyはGitで管理する
- 仮定の将来機能を軸にアーキテクチャを再設計せず、production 到達不能な future placeholder を作らない
- 外部参考リポジトリや第三者コードを本リポジトリ内に混入させない

## docs lifecycle

`docs/` は次の役割に分離する。

- `docs/user/` — 現在ユーザーが使用する操作方法のみ
- `docs/developer/` — 現在実装されている architecture / runtime / server / kernel contract のみ
- `docs/perf/` — 現在の性能値、再現条件、benchmark methodology のみ
- `docs/research/` — R&D 記録の正本（実験の経緯・採否判断）。配置規約は `docs/research/README.md`

古い実装を保存する archive directory は作らない。過去のコードは Git history へ任せる。
`docs/wait_review/` のような曖昧な lifecycle directory を残さない。

## document semantic rule

- `docs/developer/` は現在の contract のみを書く。完了した Gate の経緯・PASS/FAIL 履歴・
  過去 benchmark・「次の Gate で行う」・revert 済み方式・採用されなかった候補を残さない。
- Gate 終了時は「current contract」と「R&D record」を分離する。現在も有効な contract は
  現在形で `docs/developer/` へ、経緯と採否判断は `docs/research/` へ任せる。
- performance number の正本は `docs/perf/` に置く。`README.md` / `README.en.md` の比較表は最新ベンチマーク結果の抜粋サマリーのみとし、
  developer doc に残してよいのは contract に必要なサイズ・容量・ABI 定数などに限る。
- `docs/user/` に internal implementation history を書かない。
- current docs で同一仕様を複製せず、single source of truth へリンクする。
- test 件数など自動的に変化する値を Markdown の見出しへ hard-code しない。
- commit hash は contract として必要な場合を除き current docs へ書かない。

## tools ルール

`tools/` に残してよいものは、少なくとも次のどれかを満たすものだけ。

- tests / CMake / CI から利用される
- current `docs/user` / `docs/developer` から利用される
- 現在サポートしている artifact 生成に必要
- 現在繰り返し実施する benchmark / qualification に必要

単発 Gate 終了後の script は残さない。R&D 記録からしか参照されない script は、
現在もその workflow が必要な場合を除いて削除する。

---

# コーディングルール

- 読みやすいコード・明示的な ownership・決定論的な実行・キャッシュフレンドリーなレイアウトを優先し、性能挙動を不明確にする clever なコードを避ける
- ドキュメントは日本語で書く
- コードにはコメントを書かない
- 編集前に既存ファイルを読む
- entrypointは `shelf-compute` / `shelf-server` / `shelf-bench` の3つのみ（cmake/apps.cmake）
- publicヘッダのincludeは必ず `shelf/` プレフィックスを使う。相対includeや `src/...` パスは使用しない。
