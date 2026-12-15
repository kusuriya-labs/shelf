# 開発・検証・計測ワークフロー

変更内容に合わせて、検証項目と実行順を選ぶ。テストの対象と合格条件は [testing.md](testing.md)、性能比較の条件は[測定原則](../perf/methodology.md)を参照する。

## 1. 変更内容別の検証項目

**必須**の項目は、該当する変更を受け入れるための条件である。複数の行に該当する場合は、それぞれの必須項目を確認する。**推奨**の項目は、変更に伴うリスクに応じて追加する。

| 変更内容 | 必須 | 推奨（任意） |
| --- | --- | --- |
| 文書のみ | 相対リンクと見出しへのリンクを確認し、オプション・環境変数・スクリプトのパスを実装と照合する。`git diff --check` で空白の不備を調べる | 変更したコマンドを実行し、手順を再現する |
| CPU 側の処理（CLI・スケジューラー・サーバー・量子化器など） | Release ビルドで警告を増やさず、必須の CPU テストと関連する Python テストを通す。CLI 変更時は[オプション表を同期する](#5-検証時の注意点) | 境界処理や状態遷移にはサニタイザーを使う。サーバー変更時は `tests/server/run_server_regression.py` で回帰を調べる |
| GPU カーネル・GPU を使う量子化処理 | Release ビルドで警告を増やさず、カーネルの資源検査と[必須テスト一式](testing.md#required-acceptance)を通す | `rocprofv3` で律速箇所を特定し、実モデルで KLD と出力 ID を確認する |
| GPU-MCU・協調カーネル | GPU の必須項目に加え、[CPU での事前検査](testing.md#gpu-mcu-の完全-cpu-事前防御ゲート)を通す。協調カーネルや常駐 AQL を使う新規 GPU テストに `RESOURCE_LOCK qwen4_megakernel` を設定する | サニタイザーで検査し、形式検証の対象を変更した場合は Lean 4 で証明を再確認する |
| 投機デコード | GPU の必須項目に加え、ロールバックと状態の整合性を検証する | 実モデルで受理数、出力 ID、KLD、終了時のリソース使用数を確認する |

文書だけの変更にビルドや GPU テストは不要である。必須テストの失敗を隠すために、しきい値を緩めたりテストをスキップしたりしてはならない。

Verify / AllReduce / Megakernel / KV / Prefix Cache の最適化後は、[既定ポリシー](default_policies.md)を確認し、既定値を変更するかどうかとその理由を記録する。変更する場合は同じコミットで表も更新する。

## 2. CPU から始める検証手順

次の順序を推奨する。リポジトリのルートから、変更内容に該当する手順を実行する。GPU-MCU と協調カーネルの事前検査は、実機での実行前に済ませる。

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

### カーネルの資源検査

製品用 GPU カーネルで VGPR と SGPR のスピル数および `private_segment_fixed_size` が 0、`uses_dynamic_stack` が偽であることを確認する。

```bash
python3 tools/check_kernel_spills.py --build-dir build
```

### GPU-MCU・協調カーネルの静的検査

同時に常駐できる CTA 数、VGPR の使用量、非一様なバリアの有無、ポーリングループからの脱出経路を調べる。`--build-dir` ではビルド成果物を、`--binary` ではリンク済み実行ファイル内の HSACO を検査する。両オプションは別々に指定する。

```bash
python3 scripts/check_mcu_hsaco_static_safety.py --build-dir build
python3 scripts/check_mcu_hsaco_static_safety.py --binary build/shelf-bench
pytest -v tests/python/test_check_mcu_hsaco_static_safety.py
```

### CPU テスト

```bash
ctest --test-dir build -L '^cpu$' -L '^required$' --output-on-failure
pytest tests/python
```

この CTest の対象には `test_gpu_mcu_fsm_fault_injection_cpu`、`test_gpu_mcu_bounds_fuzz_cpu`、`test_gpu_mcu_policy_cpu`、`test_mcu_hsaco_static_safety` と `test_mcu_hsaco_static_safety_unit` が含まれる。CPU テストだけでは GPU を含む必須テスト一式の合否は判定できない。

### サニタイザーによる検査（推奨）

状態遷移、引数や作業領域の境界、パーサーを変更した場合は、ホスト側の対象を `-fsanitize=address,undefined -fno-sanitize-recover=all` 付きで別途ビルドする。
`ASAN_OPTIONS=detect_leaks=1:abort_on_error=1:halt_on_error=1` と `UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1` を設定し、メモリリークや未定義動作がないことを確認する。[GPU-MCU の検査手順](testing.md#gpu-mcu-の完全-cpu-事前防御ゲート)も参照する。

### Lean 4 による形式検証（推奨）

`formal/gpu_mcu/` の契約や対応する計画生成処理を変更した場合は、証明とテスト用の入力を CPU で検証する。[実行手順](gpu_mcu_formal_verification.md#実行手順)に個別の検証例がある。

```bash
(cd formal/gpu_mcu && lake clean && lake build)
python3 tools/check_lean_hygiene.py --axioms --verbose
pytest tests/unit/test_gpu_mcu_lean_verify.py
```

### GPU を含む必須テスト

GPU での検証が必要な場合は、次のコマンドで `shelf-required-tests` をビルドし、CPU と GPU の両方を含む `required` テストを実行する。単一 GPU での並列実行を防ぐため、CTest の並列度を 1 にする。

```bash
CTEST_PARALLEL_LEVEL=1 python3 tests/run_required_acceptance.py --build-dir build
```

必須テストではスキップ（終了コード 77 を含む）も失敗として扱う。単一 GPU のテストだけを調べる場合は `ctest --test-dir build -L '^gpu1$' -j 1 --output-on-failure` を使う。

## 3. 性能と品質の測定

### 性能比較の必須条件

- 同一 GPU で現行版と変更版を交互に計測する。実行順はペアごとに入れ替え、入力、シード、量子化方式、KV 設定をそろえる。
- GPU ごとに計測プロセスを 1 つに限定し、ウォームアップを計測から除く。共有環境では GPU を排他的に確保する。
- 計測条件、出力の一致状況、精度、VRAM 使用量、採否とその理由を記録する。未測定の条件は明記する。[現在の基準値](../perf/current.md)を更新する場合は新しい実測値を使う。

同じモデルで複数の条件を測る場合は、[shelf-bench suite](../user/bench.md#suite) にまとめるとモデルの読み込みを 1 回にできる。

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

着手前に `rocprofv3` のトレースで対象カーネルが全体の処理時間に占める割合を調べる。転送バイト数と実行時間から実効帯域を見積もり、[律速の分類](kernel_optimization_and_fusion.md#2-律速の-4-分類)に沿って改善方法を選ぶ。最適化後は[正しさと性能の検証手順](kernel_optimization_and_fusion.md#5--検証ゲート)に従い、実モデルで効果を確かめる。

## 4. 独立レビュー（推奨）

大規模な変更や GPU カーネル、並行処理の変更では、実装者とは別の担当者によるレビューを推奨する。

1. 実装者は変更の意図、検証条件、結果とログをまとめる。
2. レビュー担当者は差分と実装を読み、境界条件、エラー処理、リソース解放、文書との整合性を確認する。不備を修正したら、変更内容に応じて再ビルドし、最終成果物で必要な検証をまとめて実行する。
3. 統合前に、修正後の差分、検証結果、未検証の条件を共有する。

## 5. 検証時の注意点

- **協調カーネルと常駐 AQL のテストを同じ GPU で同時に実行しない。** グリッド同期や WGP の取り合いで停止するおそれがある。新規テストには [既存のメガカーネル試験](testing.md#qwen4-35b-のメガカーネル試験)と同じロックを `cmake/tests.cmake` で設定する。単一 GPU の CTest は `-j 1` で実行する。
- **GPU の負荷実行中は SMU メトリクスを取得しない。** `rocm-smi`、`amd-smi metric`、`gpu_metrics` の読み出しで異常終了するおそれがある。温度は負荷をかける直前と直後だけ `amd-smi metric -t` で確認する。[監視上の制約](testing.md#gpu-負荷をかけている間の監視制約)を参照する。
- **CLI の自動生成部分は手で編集しない。** オプション変更後は `python3 tools/gen_cli_docs.py --build-dir build` で表を再生成し、同じコマンドに `--check` を付けて確認する。`test_cli_docs_sync` は C++ 側を検査する。[オプション表の同期](testing.md#cli-option-表の同期)を参照する。
- **診断時の実行時間を性能比較に使わない。** `SHELF_OP_DUMP=1` や `SHELF_POISON_WORKSPACE_7F=1` は診断用である。マイクロベンチマークでは L3 キャッシュの再利用で順位が逆転する場合もあるため、[実モデルでの交互測定](kernel_optimization_and_fusion.md#時間計測の禁則)で採否を判断する。
