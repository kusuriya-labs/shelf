# 開発・検証・計測ワークフロー

変更内容に合わせて、検証項目と実行順を選ぶ。テストの対象と合格条件は [testing.md](testing.md)、性能比較の条件は[測定原則](../perf/methodology.md)を参照する。

## 1. 変更内容別の検証項目

**必須**の項目は、該当する変更を受け入れるための条件である。複数の行に該当する場合は、それぞれの必須項目を確認する。**推奨**の項目は、変更に伴うリスクに応じて追加する。

| 変更内容 | 必須 | 推奨（任意） |
| --- | --- | --- |
| 文書のみ | 相対リンクと見出しへのリンクを確認し、オプション・環境変数・スクリプトのパスを実装と照合する。`git diff --check` で空白の不備を調べる | 変更したコマンドを実行し、手順を再現する |
| CPU 側の処理（CLI・スケジューラー・サーバー・量子化器など） | Release ビルドで警告を増やさず、必須の CPU テストと関連する Python テストを通す。CLI 変更時は[オプション表を同期する](#5-検証時の注意点) | 境界処理や状態遷移にはサニタイザーを使う。サーバー変更時は `tests/server/run_server_regression.py` で回帰を調べる |
| GPU カーネル・GPU を使う量子化処理 | Release ビルドで警告を増やさず、カーネルの資源・静的 ISA 検査（スピル 0・Waterfall 0）と[必須テスト一式](testing.md#required-acceptance)を通す | `tools/analyze_kernel_isa.py`（`loop` / `trace` / `diff`）で GPU 投入前に方向・ボトルネック変化を確認し（採否は実機 ABBA）、`rocprofv3` と実モデルで KLD と出力 ID を確認する |
| GPU-MCU・協調カーネル | GPU の必須項目に加え、着工前に `tools/perf_model/roi_oracle.py` で MCU 天井 ROI を確認する（`LOW_ROI` 時は別目的を設計メモに明記）。さらに[CPU での事前検査](testing.md#gpu-mcu-の完全-cpu-事前防御ゲート)を通し、[上流実装規約](#gpu-mcu-と-aql-の上流実装規約)を守る。協調カーネルや常駐 AQL を使う新規 GPU テストに `RESOURCE_LOCK qwen4_megakernel` を設定する | サニタイザーで検査し、形式検証の対象を変更した場合は Lean 4 で証明を再確認する |
| 投機デコード | GPU の必須項目に加え、ロールバックと状態の整合性を検証する | `tools/perf_model/roi_oracle.py --model-dir` で `VerifyBudget` 初期値と `session_pool_slots` 超過崖を事前確認し、実モデルで受理数、出力 ID、KLD、終了時のリソース使用数を確認する |
| 新規モデルファミリー対応 | GPU・CPU 側の必須項目に加え、初期対応計画時に `tools/perf_model/roi_oracle.py --model-dir` で理論ベースラインと `VerifyBudget` 初期値を算出する（実測が理論比 -15% 超なら融合落ち・非最適経路を調査）。さらに[新規モデルファミリー対応時の必須対応範囲](#6-新規モデルファミリー対応時の必須対応範囲)の全必須項目（モデル機能に応じた条件付き必須を含む）を通す | 次段最適化の候補を整理し、計測条件と既定ポリシーの採否根拠を記録する |

文書だけの変更にビルドや GPU テストは不要である。必須テストの失敗を隠すために、しきい値を緩めたりテストをスキップしたりしてはならない。

Verify / AllReduce / Megakernel / KV / Prefix Cache の最適化後は、[既定ポリシー](default_policies.md)を確認し、既定値を変更するかどうかとその理由を記録する。変更する場合は同じコミットで表も更新する。

## 2. CPU から始める検証手順

コード、カーネル、AQL・GPU-MCU、テストを変更した場合は、**GPU テストを 1 本も実行する前に**、必ず CPU 上で Release ビルド（警告を増やさないこと）、カーネルの資源検査、GPU-MCU・協調カーネルの静的検査、CPU テスト、関連する Python テストをすべて通す（該当する場合はサニタイザーと Lean 4 の検証も先に済ませる）。リポジトリのルートから、変更内容に該当する手順を次の順序で実行する。

### 着工前の事前診断（Gate 0）

新規モデルファミリー対応、GPU-MCU / 協調カーネルの新規導入、投機デコードの予算設計に着手する前に、CPU 上で `tools/perf_model/roi_oracle.py` を実行して ROI・`VerifyBudget` 初期値・理論ベースラインを算出する。実測済みハードウェアプロファイル（`tools/perf_model/profiles/r9700_gfx1201.json`）と `config.json` / `safetensors` JSON ヘッダのみを参照し（重み本体は読み込まない）、モデル固有のフィッティングなしで数秒以内に完了する。

```bash
python3 tools/perf_model/roi_oracle.py \
  --model-dir path/to/model_dir \
  --drafter-dir path/to/drafter_dir \
  --tp 1 \
  --candidate-budget 30
```

- **GPU-MCU の Go / No-Go 判定**: `gpu_mcu_ceiling.roi_verdict` が `LOW_ROI` の場合、スループット向上目的だけの GPU-MCU 導入は原則見送る。レイテンシ安定化や Sampling 経路の Eager 解消など別の目的で着工する場合は、その理由を設計メモに明記する。
- **逆方向の実装バグ検出**: 実装後の実測 AR スループットが `roi_oracle.py --model-dir` の理論ベースラインを **15% 超下回る** 場合は、融合落ち、不要なホスト同期、想定外の Eager フォールバック、あるいは TP 間の同期偏りがないか調査する。
- **事前凍結（Prospective Freeze）規約**: 予測モデル自体の精度検証やプロファイル更新を行う際は、採点・実機計測の前に予測結果 JSON を出力して凍結し、その SHA-256 を記録してから実測値と照合する。

### Release ビルド

次は `rocm-sdk` と `ccache` を使う例である。ROCm の場所を直接指定する方法や必要なパッケージは[ビルド手順](../user/build.md)を参照する。

```bash
export ROCM_PATH="$(rocm-sdk path --root)"

cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
  -DCMAKE_HIP_COMPILER_LAUNCHER=ccache \
  -DSHELF_ROCM_ROOT="${ROCM_PATH}" \
  -DCMAKE_PREFIX_PATH="${ROCM_PATH}" \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT="${ROCM_PATH}" \
  -DCMAKE_HIP_ARCHITECTURES=gfx1201
cmake --build build --parallel
```

### カーネルの資源検査・静的 ISA 診断

製品用 GPU カーネルで VGPR と SGPR のスピル数および `private_segment_fixed_size` が 0、`uses_dynamic_stack` が偽であることを確認する。併せて `tools/analyze_kernel_isa.py resources` で VGPR・SGPR・LDS の使用量、占有率の段差（occupancy cliff）、および全カーネルで **Waterfall = 0** であることを検証する（`gfx1201` / `gfx1200` 両アーキテクチャ対応）。

```bash
python3 tools/check_kernel_spills.py --build-dir build
python3 tools/analyze_kernel_isa.py resources --build-dir build --sort waterfall --fail-on-waterfall
```

`--filter '<正規表現>'` で変更対象のカーネル群に絞り込める。`--fail-on-waterfall` は表示件数を制限しても対象全体で判定し、検出時は非ゼロで終了する。`gfx1200` 用のビルドでは ISA と MCU の検査に `--arch gfx1200` を指定する。単一の `.hip.o` や実行ファイル、`.hsaco` を直接渡すこともできる。ツール自体の回帰確認は `pytest tests/python/test_analyze_kernel_isa.py tests/python/test_analyze_kernel_isa_predict.py` で行う。

カーネルの書き換え前後で GPU 投入前に方向とボトルネック変化を確認する場合は、`predict` / `diff` サブコマンド（非ブロッキングのスクリーニング）を併用できる。永続アトミックスピンループやレジスタスピルを含むカーネルは `REFUSED` となる。

```bash
python3 tools/analyze_kernel_isa.py predict path/to/kernel.hip.o --kernel '<pattern>' --grid 2048 --block 256 --show-phases
python3 tools/analyze_kernel_isa.py diff --ref path/to/ref.hip.o::<kernel> --cand path/to/cand.hip.o::<kernel> --grid 2048 --block 256
```

### GPU-MCU・協調カーネルの静的検査

同時に常駐できる CTA 数、VGPR の使用量、非一様なバリアの有無、ポーリングループからの脱出経路を調べる。`--build-dir` ではビルド成果物を、`--binary` ではリンク済み実行ファイル内の HSACO を検査する。両オプションは別々に指定する。Mistral 5 の 8 本の HSACO は `shelf-compute` に埋め込まれる。P2P カーネルは逆アセンブルした関数名でも識別し、埋め込み時にファイル名が失われても `global_inv` の DEVICE への降格を検出する。以下は `gfx1201` 用である。`gfx1200` 単独のビルドを手動で検査する場合は、どちらのコマンドにも `--arch gfx1200` を追加する。CTest では埋め込みイメージと同じアーキテクチャを自動で指定する。

```bash
python3 scripts/check_mcu_hsaco_static_safety.py --build-dir build
python3 scripts/check_mcu_hsaco_static_safety.py --binary build/shelf-compute
python3 scripts/check_mcu_hsaco_static_safety.py --binary build/shelf-bench
pytest -v tests/python/test_check_mcu_hsaco_static_safety.py
```

### CPU テスト

```bash
ctest --test-dir build -L '^cpu$' -L '^required$' --output-on-failure
pytest tests/python
```

この CTest の対象には `test_gpu_mcu_fsm_fault_injection_cpu`、`test_gpu_mcu_bounds_fuzz_cpu`、`test_gpu_mcu_policy_cpu`、`test_gpu_mcu_batch_mtp_cpu`、`test_mcu_hsaco_static_safety` と `test_mcu_hsaco_static_safety_unit` が含まれる。CPU テストだけでは GPU を含む必須テスト一式の合否は判定できない。

### サニタイザーによる検査（推奨）

状態遷移、引数や作業領域の境界、パーサーを変更した場合は、ホスト側の対象を `-fsanitize=address,undefined -fno-sanitize-recover=all` 付きで別途ビルドする。
`ASAN_OPTIONS=detect_leaks=1:abort_on_error=1:halt_on_error=1` と `UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1` を設定し、メモリリークや未定義動作がないことを確認する。[GPU-MCU の検査手順](testing.md#gpu-mcu-の完全-cpu-事前防御ゲート)も参照する。

### Lean 4 による形式検証（推奨）

`formal/gpu_mcu/` の契約や対応する計画生成処理を変更した場合は、証明とテスト用の入力を CPU で検証する。[実行手順](gpu_mcu_formal_verification.md#実行手順)に個別の検証例がある。

```bash
(cd formal/gpu_mcu && lake clean && lake build)
python3 tools/check_lean_hygiene.py --axioms --verbose
python3 tests/unit/test_gpu_mcu_lean_verify.py --require-lake
```

### GPU を含む必須テスト

GPU での検証が必要な場合は、次のコマンドで `shelf-required-tests` をビルドし、CPU と GPU の両方を含む `required` テストを実行する。単一 GPU での並列実行を防ぐため、CTest の並列度を 1 にする。

```bash
CTEST_PARALLEL_LEVEL=1 python3 tests/run_required_acceptance.py --build-dir build
```

必須テストではスキップ（終了コード 77 を含む）も失敗として扱う。単一 GPU のテストだけを調べる場合は `ctest --test-dir build -L '^gpu1$' -j 1 --output-on-failure` を使う。

## 3. 性能と品質の測定

### 性能比較の必須条件

- 同一 GPU で現行版と変更版を交互に計測する（ABBA 等で実行順を入れ替える）。入力、シード、量子化方式、KV 設定、生成トークン長（`tg`）をそろえる。
- **速度連動の生成長（`tg`）と非反復プロンプト**: 短い固定生成長（`tg64`/`tg128` 等）は高速モデルで計測窓が 1 秒未満となりブレが大きくなるため、想定／事前プローブ速度（`tok/s/req`）に応じて目標計測窓（スクリーニング約 3 秒・最終監査約 5 秒）を満たす離散生成長（`{128, 256, 512, 1024}`、投機デコード時は受理長収束のため下限 `256`〜`512`）を選ぶ。A/B 比較では基準側で決まった `tg` を候補側へ固定し、同一条件で比較する。プロンプトは短文のコピペ反復を避け、実モデルの公式テンプレートとトークナイザで整形した非反復・多カテゴリ入力を使う。
- **Greedy 主体＋参考 Sampling 1 回**: 回帰判定・決定論パリティは Greedy（`temperature=0`）の複数反復中央値と変動係数（`CV%`、試行間ノイズとカテゴリ間分散を分離集計）で行い、あわせて各モデル公式推奨の Sampling 設定（固定シード）で代表条件を最低 1 回計測して対 Greedy 比・受理長 $\tau$・非有限エラー 0 を併記する。
- GPU ごとに計測プロセスを 1 つに限定し、ウォームアップを計測から除く。共有環境では GPU を排他的に確保し、終了時は全応答を読み切って `shutdown` 応答後にプロセス終了を待つ（残留プロセス・未解放リソース 0）。
- 計測条件、出力の一致状況、精度、VRAM 使用量、採否とその理由を記録する。未測定の条件は明記する。[現在の基準値](../perf/current.md)を更新する場合は新しい実測値を使う。

同じモデルで複数の条件を測る場合は、[shelf-bench suite](../user/bench.md#suite) や待機時 `reconfigure` を使ってモデルの読み込みを 1 回に集約する。

### 投機デコードの評価

ラウンドの処理時間が短くなったのか、受理されたトークン数が増えたのかを区別するため、次の指標を併記する。

| 指標 | 意味 |
| --- | --- |
| `ms/round` | 1 ラウンドあたりの平均処理時間。ドラフト生成と検証の両方を含む |
| `accepted` | 受理されたドラフトトークンの総数 |
| `tok/round` | 出力トークン総数をラウンド数で割った値。ドラフト以外の出力も含む |
| `tok/s` | 1 秒あたりの生成トークン数。どの区間を測ったかも記録する |

### 品質とリソースの解放

- [実モデルでの比較](testing.md#実モデル同一入力-kld--ロジットパリティスモークゲート)では、`scripts/check_real_model_kld_smoke.py` の `--mode quality+compute` で、同じ入力に対する KLD（`mean_kld` / `max_kld`）、Top-1 一致率、貪欲生成の出力 ID を確認できる。終了後の KV ページ、系列スロット、GDN スロットの使用数は `(0, 0, 0)` に戻ることを確認する。
- 品質の回帰試験には `shelf-bench quality` と `tools/quality_gate.py` を使う。比較条件は[品質の回帰試験](testing.md#quality-regression)を参照する。

### カーネル最適化の前後

プロファイル駆動の最適化と ISA 証跡の確認は、`rocprofv3` と `tools/analyze_kernel_isa.py`（`trace` / `loop` / `resources` / `predict` / `diff`）を組み合わせて進める。

1. **実行トレース集計とアイドルギャップ分析（`trace`）**: 着手前に `rocprofv3 --kernel-trace --output-format csv` で取得したトレースへ `analyze_kernel_isa.py trace` を適用し、定常実行窓におけるカーネル別の実行時間・占有率（share）・起動回数およびディスパッチ間のアイドルギャップ（launch 隙間）上位ペアを特定する。

```bash
python3 tools/analyze_kernel_isa.py trace path/to/kernel_trace.csv --split-gap-ms 0.4 --burst -1 --top 30 --top-gaps 15
```

2. **ホットループの静的 ISA 診断（`loop`）と前後比較スクリーニング（`predict` / `diff`）**: 対象カーネルについて、転送バイト数と実行時間から実効帯域を見積もり[律速の分類](kernel_optimization_and_fusion.md#2-律速の-4-分類)を確定したうえで、`analyze_kernel_isa.py loop` により内側 K ループの WMMA 密度および VALU / LDS / VMEM / WAIT / BAR 比率を抽出する。最適化の前後で同じコマンドおよび `analyze_kernel_isa.py diff`（必要に応じて `--l2-reuse-ratio` を指定）を実行し、命令構成・支配ボトルネックの変化と `resources` の VGPR・LDS・占有率・Waterfall = 0 を突き合わせる。`diff` は方向確認用の非ブロッキング指標であり、スピンループやレジスタスピルがある場合は `REFUSED` を返す。

```bash
python3 tools/analyze_kernel_isa.py loop --build-dir build --kernel '<pattern>'
python3 tools/analyze_kernel_isa.py diff --ref path/to/ref.hip.o::<kernel> --cand path/to/cand.hip.o::<kernel> --grid 2048 --block 256
```

WMMA 以外のループ（要素演算・結合・正規化など）を診断する場合は `--anchor '<命令パターン>'` を指定する。`--all-loops` でそのパターンを含む最内ループをすべて表示できる。なお、メモリ帯域律速のカーネルでは占有率を下げる二重バッファリングや空データへの無条件展開が逆効果になりやすいため、静的 ISA 指標だけで採否を決めず、[正しさと性能の検証手順](kernel_optimization_and_fusion.md#5--検証ゲート)に従って実モデルの交互計測と `trace` で効果を確かめる。

## 4. 独立レビュー（推奨）

大規模な変更や GPU カーネル、並行処理の変更では、実装者とは別の担当者によるレビューを推奨する。

1. 実装者は変更の意図、検証条件、結果とログをまとめる。
2. レビュー担当者は差分と実装を読み、境界条件、エラー処理、リソース解放、文書との整合性を確認する。不備を修正したら、変更内容に応じて再ビルドし、最終成果物で必要な検証をまとめて実行する。
3. 統合前に、修正後の差分、検証結果、未検証の条件を共有する。

## 5. 検証時の注意点

### GPU-MCU と AQL の上流実装規約

GPU-MCU や生 AQL の変更では、実機ハングを未然に防ぐため次の 4 点を守る。

1. **生 AQL 起動時の kernarg 検証を必須とする。** `validate_aql_kernarg_buffer`、`prepare_and_build_aql_packet`、`submit_host_checked` などの共通の `kernarg_segment_size`・hidden args 検証経路を必ず経由し、手組みの短い kernarg 確保を行わない。
2. **無期限のストリーム待機を置かない。** 常駐 FSM やホスト同期経路に無期限の `hipStreamSynchronize` を置かず、常駐セッションでは `GpuMcuPersistentSession::wait_stream`、単発の待機では `gpu_mcu_wait_stream_bounded` を使う。完了を確認できなければ、転送中の領域を再利用しない。
3. **常駐 FSM 稼働中の再確保と未同期 H2D を避ける。** 常駐 FSM の稼働中に `hipMalloc`、バッファ再確保、未同期の H2D 転送を行わない。再確保が必要な場合は FSM を一時停止し、安全に解放してから行う。
4. **協調カーネルと常駐 AQL のテストを直列化する。** 同じ GPU でグリッド同期や WGP の取り合いによる停止を防ぐため、協調カーネルや常駐 AQL を使う新規 GPU テストには [既存のメガカーネル試験](testing.md#qwen4-35b-のメガカーネル試験)と同じ `RESOURCE_LOCK qwen4_megakernel` を `cmake/tests.cmake` で必ず設定する。単一 GPU の CTest は `-j 1` で直列実行する。

### 実行基盤とランナー側の GPU ハング隔離と保護

ソフトウェア側の上流対策だけでは防ぎきれないハードウェアやドライバ起因の SMU 無応答、リング固着、PCIe バス脱落に備え、テストランナーやジョブスケジューラーなどの下流側では次の方針をとる。

1. **ジョブ前後の GPU 健全性確認と異常時の自動隔離。** 負荷実行中ではないジョブ開始前と終了直後に、PCIe・DRM デバイスの存在、アイドル時のリング固着（実行プロセス 0 件で高使用率が継続する状態）、`amd-smi` の応答タイムアウトを確認する。異常を検知した場合は後続の GPU ジョブ投入を自動で一時停止し、被害の連鎖を遮断する。
2. **実行中ハングの早期検出と段階的停止。** 異常の継続や長時間の無出力を検知しても、最初から `SIGKILL` を送って複数 KFD キューの同時破棄やリセット失敗を誘発しない。まず `SIGTERM` でクリーンアップの猶予を与え、未終了の場合のみ `SIGKILL` へ昇格したうえで、終了直後に GPU の健全性を再確認する。監視処理は、**GPU 負荷実行中は SMU メトリクス（`rocm-smi`、`amd-smi metric`、`gpu_metrics`）を読み出さない**制約と両立させる。
3. **投入前ガード。** 単一 GPU 割当に対する `ctest -L gpu -j 2` 以上の並列実行指定は投入前に拒否し、`-j 1` での直列実行へ誘導する。
4. **段階的な実機検証。** 未検証の GPU-MCU、生 AQL、協調カーネルの変更は、直接再起動できないリモート環境や共有環境へいきなり投入しない。CPU ゲートをすべて通した後、まず再起動可能な手元環境で単体スモークとパリティ通過を確認してから次段階へ進める。

### 監視・文書・計測の注意点

- **GPU の負荷実行中は SMU メトリクスを取得しない。** `rocm-smi`、`amd-smi metric`、`gpu_metrics` の読み出しで異常終了するおそれがある。温度は負荷をかける直前と直後だけ `amd-smi metric -t` で確認する。[監視上の制約](testing.md#gpu-負荷をかけている間の監視制約)を参照する。
- **CLI の自動生成部分は手で編集しない。** オプション変更後は `python3 tools/gen_cli_docs.py --build-dir build` で表を再生成し、同じコマンドに `--check` を付けて確認する。`test_cli_docs_sync` は C++ 側を検査する。[オプション表の同期](testing.md#cli-option-表の同期)を参照する。
- **診断時の実行時間を性能比較に使わない。** `SHELF_OP_DUMP=1` や `SHELF_POISON_WORKSPACE_7F=1` は診断用である。マイクロベンチマークでは L3 キャッシュの再利用で順位が逆転する場合もあるため、[実モデルでの交互測定](kernel_optimization_and_fusion.md#時間計測の禁則)で採否を判断する。
- **静的予測の速度比を最終採否や公開性能値に使わない。** `tools/analyze_kernel_isa.py diff` の予測倍率 `S = T_ref / T_cand` や `tools/perf_model/roi_oracle.py` の理論値は GPU 投入前の方向確認・ROI 判定用であり、変更の最終採否や [docs/perf/current.md](../perf/current.md) への記載には必ず実モデルの ABBA 計測を用いる。
- **ハードウェア校正プロファイルの再取得トリガー。** `tools/perf_model/profiles/r9700_gfx1201.json` は通常変更のたびに再計測しない。`tools/perf_model/calibrate.py`（`calibrate_r9700.hip`）による再校正は、① 新規 GPU SKU の追加、② ROCm メジャーバージョンの更新、③ コア量子化・WMMA プリミティブの刷新、のいずれかに該当する場合にのみ実施する。

## 6. 新規モデルファミリー対応時の必須対応範囲

本節の必須対応範囲は Agent 向け汎用 LLM を対象とする。翻訳特化・短文特化・埋め込み専用など Agent 向け LLM 以外のモデルについては、用途・文脈長・運用形態に応じて必須範囲を個別に検討する。

新しいモデルファミリーを本体へ受け入れる際の対応範囲は、次の 3 層で区分する。第 1 層と該当する第 2 層をすべて満たすことを初期対応の完了条件とし、第 3 層は初期対応のブロッカーにしない。

### 1. 全新規モデルで必須（受け入れ下限）

- **識別・量子化**:
  - `config.json` の `model_type` allowlist ゲートを実装し、未対応の構成は重みを開く前に `Status::unsupported` で拒否する。
  - 量子化器（`tools/quantize/`）および 128 整列パディング済み `lm_head` に対応し、`tools/quantize/validate_exl3.py` を通す（[quantization.md](quantization.md)）。
- **コア精度・資源**:
  - 実モデルの HF / Oracle 出力とのロジット・ID パリティ（KLD・Top-1 一致率）を確認する（[testing.md](testing.md#実モデル同一入力-kld--ロジットパリティスモークゲート)）。
  - 終了時に KV ページ、系列スロット、状態スロット（GDN / GDP 等）、VRAM の残留リークがいずれも 0（0 B）へ戻ることを確認する。
- **KV キャッシュ（`rotg4` 必須）**:
  - Attention KV を持つ全モデル（`head_dim = 64 / 128 / 256`）で、`rotg4:k4v4`・`rotg4:k5v4`（および `fp8`・`bf16`）の読み書きに対応し、長文（`64K–128K`）Decode のパリティおよび速度劣化の有無を確認する。
  - `--kv-cache-dtype auto` の選択対象に `rotg4` を含めて解決経路を実装し、標準入出力で通信する実行経路では解決結果を `pong.capabilities` へ反映する（[default_policies.md](default_policies.md#5-サーバーと計算プロセスの既定値)）。
- **融合 Megakernel（FusedMK）**:
  - Decode 経路の融合 Megakernel を実装する（単一 GPU モデルは永続 FusedMK、`TP >= 2` モデルは融合層カーネル＋HIP Graph または協調 FusedMK）。
  - 投機デコード対応モデルでは Verify 側も融合／永続 MK に対応する（詳細は第 2 層を参照）。
- **サンプリング完全対応**:
  - Greedy および公式推奨設定に加え、**`top_p < 1.0`・`min_p`・`temperature`・`presence_penalty`** の全組合せで CPU 参照と 100% ID 一致することを確認する（[sampling.md](sampling.md)）。
  - **マルチ CTA 並列実装により `c=1` の生成速度を大幅に落とさないこと**を必須とし、1-CTA の素朴な実装は許容しない。
- **サーバー・プロトコル（対話モデル）**:
  - 実 `chat_template.jinja`、思考チャネル（[reasoning.md](reasoning.md)）、ツール呼び出し、`tool_choice`、構造化出力（XGrammar）に対応する（[server_status.md](server_status.md)）。
  - **非ストリームと任意分割ストリームの完全一致**（ByteLevel UTF-8 マルチバイト境界を含む）を検証する。
  - VRAM の許容範囲で連続バッチング（`c=1..16` 以上）を動作させる。
- **ベンチ・文書同期**:
  - [§3 性能と品質の測定](#3-性能と品質の測定)に従い、標準ベンチ（Greedy 複数回＋公式推奨 Sampling 1 回＋長文＋並列）を実測して記録する。
  - `docs/developer/` 配下のモデル固有文書、[default_policies.md](default_policies.md)、[AGENTS.md](../../AGENTS.md) を同期し、`python3 tools/gen_cli_docs.py --check` を通す。

### 2. モデルの機能に応じて必須（条件付き必須）

- **投機デコード（MTP / DFlash2 / DFly2）**:
  - 検証および全状態（KV / GDN / GDP / PLE）のロールバックで AR 基準と完全一致させる。
  - Verify 側も融合／永続 MK に対応し、`ms/round` と受理長 $\tau$（`accepted`・`tok/round`）を計測する。
  - 並列実行時の `verify_budget` 動的制御（高並列での自動縮退・Auto-AR 退避を含む）を実装し、`c=8..16+` 等で投機 ON が AR を下回る逆転を防ぐ（初期値と `session_pool_slots` 超過崖は[着工前の事前診断（Gate 0）](#着工前の事前診断gate-0)の `roi_oracle.py` で事前見積もりし、確定値は[default_policies.md](default_policies.md#自動予算の適用条件)へ反映する）。
  - **ドラフター KV は `FP8`（`FP8_E4M3`）を標準とする**: 主層は `rotg4`（`k4v4` / `k5v4`）＋`fp8` / `bf16` を必須とする一方、通常の 1 層 MTP・多層 DFlash2 / DFly2 ドラフターの KV キャッシュは **`FP8`（`FP8_E4M3`）を標準**とし、`--kv-cache-dtype auto` で主層 `rotg4` を選択した際はドラフター `fp8` と自動組合せする（独立小型 LLM ドラフター等の例外を除きドラフターの `rotg4` 化は不要とし、受理長 $\tau$ の維持とロールバック簡潔性を優先する。[default_policies.md](default_policies.md#5-サーバーと計算プロセスの既定値)）。
- **Vision**:
  - 画像エンコーダおよびプロジェクタの実画像 E2E パリティとサーバー経由の画像入力に対応する（VRAM 制約に応じて CPU ViT オフロードを含める）。
- **単一 32 GB R9700 超過モデル**:
  - `TP=2`（必要に応じ `TP=4`）での P2P 実行に対応し、2-GPU 試験および P2P 異常中断試験を通す（[multi-gpu.md](multi-gpu.md)）。

### 3. 次段最適化（初期対応のブロッカーにしない）

- GPU-MCU / 生 AQL 自律バースト（着工前に[着工前の事前診断（Gate 0）](#着工前の事前診断gate-0)の `roi_oracle.py` で天井 ROI を確認し、導入時は [Lean 4 形式検証](gpu_mcu_formal_verification.md)と [HSACO 静的安全性ゲート](testing.md#gpu-mcu-の完全-cpu-事前防御ゲート)の通過が必須）
- Prefill Sequence Parallelism
- `c=32` 以上の高並列拡張など
