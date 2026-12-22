# Testing

## required acceptance

必須テストにはリポジトリ、ROCm、GPU 1 台と Python 3 のテスト環境を使用する。外部モデルは不要。
`cpu;required` の量子化契約テストには NumPy、PyTorch（CPU 版で可）、safetensors が必要。
`test_pillar_c_quantizer_contracts` は GPU の量子化演算と順伝播を代替し、実際のシャードの保存、検証、再利用判定と障害時の入力保護を検査する。
`test_pillar_d_sampling_guard_contracts` は HIP ヘッダーにある乱数生成関数のホスト版を呼ぶ。
`test_pillar_d_stream_parser_contracts` は合成トークンをサーバーの増分パーサーと生成処理に渡す。
canonical source は `tests/run_required_acceptance.py` である。runner は
`shelf-required-tests` target を build し、`required` label の CTest を実行する。

required の集合は `cmake/tests.cmake` の `required` label と
`shelf-required-tests` target が正本である。件数は build 構成
（benchmark build の有無）で変わるため、ここに固定しない。

`test_local_runtime_lifecycle` は CPU でメモリ計画と未初期化時の終了処理を検査する。実際の GPU アリーナで KV プールの確保に失敗した後の状態と終了処理は、`gpu1` の必須テスト `test_local_runtime_kv_failure` が検査する。

一覧の取得:

```bash
ctest --test-dir build -L required -N
```

実行:

```bash
python3 tests/run_required_acceptance.py --build-dir build
```

**skip / failure / error はすべて acceptance failure である。** GPU 不足などで
test binary が exit 77 を返した場合も required acceptance では失敗として扱う。
実行前に CTest から必須テスト名を列挙し、今回生成された JUnit XML と照合する。
テストが 0 件、名前の過不足・重複、CTest の異常終了はいずれも失敗となる。

required は CPU contract test（safetensors writer、FPX layout、量子化 payload /
codec、selector、architecture boundary 等）と、gfx1201 限定の GPU kernel /
runtime test、bench `--help` smoke からなる。
条件付きカーネルを含む翻訳単位にデバイスイメージがない場合、同じコンパイル条件で
デバイスコードを生成し、その構成でカーネルが生成されないことを確認する。
全製品 GPU kernel には ISA 資源契約があり、`tools/check_kernel_spills.py` が
`compile_commands.json` に含まれる全製品 `.hip.o` からビルド対象の各アーキテクチャの code object と、埋め込み用 GPU-MCU HSACO を
直接検査し、`VGPR` / `SGPR` spill・`private_segment_fixed_size`・
`uses_dynamic_stack` がすべて 0 / false であることを検証する
（`test_kernel_spill_contract`、label `cpu;required`）。
ソースより古い object・object 欠落・管理外 `.hip.o`・`.hip_fatbin` 展開失敗・metadata 欠損も失敗とする。
arch 非適合の kernel test は非適合 arch では CTest レベルで DISABLED にし、
external model 不在・GPU 不足などによる exit 77 は `SKIP_RETURN_CODE 77` で
CTest の Skipped として扱って、plain `ctest` が誤った FAIL を出さないようにしている。
Skipped は開発者ローカル向けの表示にすぎず、required acceptance は JUnit の
`<skipped>` を failure として数えるため通らない。

### 実行状態とワークスペースの回帰試験

- Mistral 5 の `test_mistral5_gather_topp_tp2_gpu` は P2P 対応の GPU 2 台で、各ランクのストリームからランク 0 の受信領域に語彙の半分ずつを書き込む。外部モデルは不要。514 語と 262,144 語で 1・17・31・32・63・64 行を処理し、受信領域の再利用、前後の番兵、全要素のビット一致、非有限値の扱い、Top-P / Min-P の選択 ID、テストが所有する GPU 資源の解放を検査する。`test_mistral5_cpu` は同じ入力で参照値を検査する。2 GPU の割り当て後に単独で実行する場合は `ctest --test-dir build -L '^gpu2$' -R '^test_mistral5_gather_topp_tp2_gpu$' -j 1 --no-tests=error --output-on-failure` を使う。
- `test_pillar_b_workspace_lifetime_cpu` は同じ命令で終了・開始する領域を同時に生存すると扱い、ビューの参照元、融合列、MoE の計画領域を検査する。融合候補の量子化領域は先頭の演算から線形演算まで確保する。
- `test_pillar_b_p2p_protocol_cpu` は反転符号とゼロの位置を示すマスクの全到着順、世代番号の周回、MTP の値と ID の世代一致を検査する。
- `test_pillar_a_state_rollback_gpu` は合成モデルの投機実行を逐次実行と照合し、QSA の状態を別途検査する。HIP Graph 有効時には複数要求の再生を確認する。L3 のヘッダーと CRC の検査は外部ストレージを必要としない。既存の保存形式とのバイト単位の互換性は `test_kv_tier_adapter` でも検査する。
- `test_pillar_b_workspace_poison_gpu` は通常実行と、実行前にワークスペースを `0x7F` で埋めた場合の出力を比較する。調査時にはプロセス起動前に `SHELF_POISON_WORKSPACE_7F=1` を指定する。既定は無効で、最初の参照時に設定を読み込む。MoE の計画領域は書き込み後にゼロで初期化する。HIP Graph は設定ごとに区別する。テスト用の切り替えは実行の合間に行う。
- `SHELF_BUILD_OPTIONAL_TESTS=ON` で登録する `test_pillar_b_poison_p2p_gpu` は、P2P 対応の GPU 2 台で上記の比較に加え、AllReduce、バリア、Qwen4 の送受信関数によるデータ交換、中断と再構築を検査する。

### GPU-MCU の完全 CPU 事前防御ゲート

GPU 実行を伴わずに GPU-MCU のハングおよびメモリ境界障害をビルド・CPU テスト段階で遮断するため、次の 3 本の `cpu;required` ゲートを常設する。

1. **FSM 障害注入・ライフサイクル試験 (`test_gpu_mcu_fsm_fault_injection_cpu`)**:
   - 模擬制御 CTA の起動と停止には `GpuMcuFsmHostOps` の既定の待機時間を使う。タイムアウトを注入する試験だけ、対象の操作の待機時間を短縮する。制御バリアの障害注入では、制御キューの排出処理に到達し、ワーカーキューの排出には進まないことを確認する。
   - `GpuMcuFsmHostOps` seam 経由の `FakeAqlRuntime`（モック制御 CTA スレッドとメモリ生存トラッカ）で、`GpuMcuFsm` および `GpuMcuFsmResidentController` の永続再利用、制御 CTA 停止タイムアウト時の `poisoned` 遷移とリソース保持、制御／ワーカー AQL バリア未完了時およびワーカーキュー未指定 `shutdown(nullptr)` 時の早期解放検出、非ゼロ 32-bit 世代番号周回（`0xFFFFFFFE -> 0xFFFFFFFF -> 1`）と停止後リセット（`0` / `1` 巻き戻し）拒否、二重起動・二重減算・同時常駐上限超過の拒否を検証する。
   - 常駐 FSM の停止時には、ワーカーキューが完了シグナルを確保し、GPU が最後のパケットとしてシステムスコープの `BARRIER_AND` を発行する。ホスト側停止ハンドシェイク（`stop_requested` 公開、`started == 0` 観測、停止バリア信号設定・完了確認、`fsmPhaseStep` による `stop_requested → cta_stopped → ctrl_barrier_done → worker_barrier_done → initialized_idle → destroyed` 遷移およびタイムアウト時の `poisoned` 資源保持）は Lean 生成 `verified_sync_ops.h` 経由で統一し、`test_gpu_mcu_verified_control_plane` でもホスト単体検証する。未発行の場合は制御側の停止確認後にホストがバリアを発行する。起動済みの FSM の `stop` と `shutdown` には設定済みのワーカーキューを渡す。未指定・不一致・停止や排出のタイムアウトでは資源を保持し、再起動と解放を拒否する。
   - ホストは 250 ms 進行がなく未処理パケットがある場合だけ、書き込み位置を再確認して Doorbell を再通知する。`SHELF_MCU_DEBUG_KICKS=1` で実際のホスト再通知を記録する。GPU 内部の再通知はこの回数に含まれない。模擬キューでは、停止が続く場合の期限切れと、2 回目の通知で完了する場合の通知回数を別々に検査する。
2. **HSACO / 協調 ELF 静的常駐・デッドロック検査 (`scripts/check_mcu_hsaco_static_safety.py`, `test_mcu_hsaco_static_safety`, `test_mcu_hsaco_static_safety_unit`)**:
   - `--build-dir` は GPU-MCU の HSACO と、`COOP_ELF_SOURCES`・`P2P_ELF_SOURCES` に登録した協調処理、CPU 通知、Split-K、P2P 転送・バリアの各 `.hip.o` を検査する。`compile_commands.json` で同じソースから複数のオブジェクトを生成する場合はすべて調べる。登録漏れによる検査の省略を防ぐため、登録済みソースのビルド情報や `.hip_fatbin` がない場合、指定アーキテクチャとの不一致、カーネルの逆アセンブル欠落は失敗とする。`--binary` の対象は実行ファイルの `.rodata` に埋め込まれた MCU 用 HSACO に限る。
   - メタデータと逆アセンブルから、RDNA4 の最大同時常駐 CTA 数、スピル・プライベート領域・動的スタックの不使用、EXEC 縮小区間の非一様バリア、ポーリングループの脱出経路を検査する。Qwen4 の動的グリッドでは、同じ HSACO で Shared-WGP 128+1 CTA（`VGPR <= 120`）と隔離 31 WGP の 124 CTA を検証する。`gfx1200` はそれぞれ 64+1 CTA と 60 CTA を検証する。
   - `--build-dir` と `--check-source-only` は `src/`・`include/`・`tests/`・`tools/`・`scripts/` の C/C++・HIP・CUDA ソースとヘッダを字句解析する。`__scoped_atomic_*` には `__MEMORY_SCOPE_*`、`__hip_atomic_*` には `__HIP_MEMORY_SCOPE_*`、`__opencl_atomic_*` には `__OPENCL_MEMORY_SCOPE_*` を末尾引数に直接指定する。数値、別名、テンプレート引数による間接指定、スコープ定数の再定義は拒否する。任意のプリプロセッサ展開は行わない。
   - ISA 検査では Lean 生成契約 `formal/gpu_mcu/generated/verified_isa_contracts.json`（スキーマ v1、規則 S1〜S4）を直接読み込み、契約 JSON と生成ヘッダに記録した全体ハッシュの一致、全 Lean ソースの一覧と `source_sha256` の鮮度（S4）、`global_*`・`flat_*`・`buffer_*` の読み書きと代表的な P2P 受信経路の `SCOPE_DEV` 降格およびフラグ公開バリア前／専用送信カーネルでの `global_wb scope:SCOPE_SYS` 欠落（S1）、`shelf_gpu_mcu_fsm_kernel` における 32-bit DW0 公開前の `global_wb scope:SCOPE_SYS`＋`s_wait_storecnt 0x0` 支配および 64-bit `SCOPE_SYS` ストア（`write_index`／Doorbell）前の `s_wait_storecnt 0x0` 支配（S2）、`s_dcache_inv` 後の後続 `s_load_*` までの `s_wait_kmcnt 0x0` 対（S3）を検証する。S2 はオフセットなしの 32 ビット global ストアから分岐を越えて次の 64 ビット公開を探し、DW0 と書き込み位置の各公開で直前のストア以降に書き戻しと待機があるかを調べる。アドレスの同一性は推定せず、スコープ付きの 64 ビットストア全体で降格と待機漏れを検査する。MCU の 128 ビット転送と同一 GPU 内の制御変数を区別する。SYS 書き戻し後のストア完了待機は同じ基本ブロック内で検査し、SYS 読み取りから SYS 無効化までのロード完了待機は分岐先も追跡する。ポーリング後の追跡は出口から深さ 8、バリア越え 1 回までで、全経路のメモリ順序を証明するものではない。
   - Hy-MT3 の永続デコードは単独起動の協調カーネルとして、`gfx1201` で 128 CTA、`gfx1200` で 64 CTA の常駐可否を検査する。実行時には HIP の occupancy 照会結果を上限とする。
   - 意図的な違反フィクスチャ（VGPR 超過による常駐不能、バッチ MTP 常駐超過、PR #64 型 SGPR スピル、`__noinline__` 関数内スピンループ・非一様バリア、ソース定数混用、P2P `SCOPE_DEV` 降格および `global_wb scope:SCOPE_SYS` 欠落、S2 AQL 発行順序違反、S3 `s_dcache_inv` 後の `s_wait_kmcnt 0x0` 欠落、S4 契約 JSON 改ざん・鮮度不一致）の検出能力は `tests/python/test_check_mcu_hsaco_static_safety.py` で固定する。
3. **MCU 引数・スクラッチ境界ファジング (`test_gpu_mcu_bounds_fuzz_cpu`)**:
   - 決定論的シードで 12,000 パターン以上（`c=1..16`, `M=1..64`, `pp=1..131072`, `K=1..3`, `BURST=1..32`, `page_tokens=16`, `mtp_window=0/4096`, 欠番スロットマスク, `max_tokens=1..3`, `splits=1/2/4`）を生成し、`Yprime`・スクラッチ・バッチ MTP `Yprime`/`emitted_cap`・In-WGP サンプリング領域と単一 WGP 計算予算・`page_table`・`gdn`/`qsa`/`ple`・`draft_kv`・出力リング・メタデータ・`DeviceBatchContext`・AQL/kernarg/`McuChainRec` のオーバーフロー不在、容量内収容、同時生存領域の 1 バイト非重複を検証する（1 バイト境界超過・重複およびサンプリング過大ループ予算の負例自己検証を含む）。

実行例（GPU 不要）:

```bash
ctest --test-dir build-release -R "test_gpu_mcu_fsm_fault_injection_cpu|test_gpu_mcu_bounds_fuzz_cpu|test_gpu_mcu_policy_cpu|test_mcu_hsaco_static_safety" --output-on-failure
pytest -v tests/python/test_check_mcu_hsaco_static_safety.py
python3 scripts/check_mcu_hsaco_static_safety.py --check-source-only
python3 scripts/check_mcu_hsaco_static_safety.py --build-dir build-release
python3 scripts/check_mcu_hsaco_static_safety.py --binary build-release/shelf-bench
```

ASan + UBSan 検証（`test_gpu_mcu_fsm_fault_injection_cpu` / `test_gpu_mcu_bounds_fuzz_cpu` / `test_gpu_mcu_policy_cpu`）は、`-std=gnu++20 -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all` でホスト側実装（`micro_fsm.hip`・`aql.hip` の `-Xarch_host -fsanitize=address,undefined` コンパイルを含む）と合わせて単独ビルドし、`ASAN_OPTIONS=detect_leaks=1:abort_on_error=1:halt_on_error=1`・`UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1` で実行してエラー 0 件を確認する。

## test tree の区分

- `tests/support` — テスト共通ヘルパー（`shelf-gpu-test-runner`、RAII 一時ディレクトリ `temp_dir.h`、CPU テストハーネス・数値比較 `test_harness.h`、config/TP fixture）。`tests/unit` / `tests/kernels` の各テストは固定 `/tmp` パスや Release で消える `assert()` を使わず、これらの共通ヘルパーを用いる。
- `tests/unit` / `tests/kernels` — current の contract / regression / kernel 単体。通常構成と `SHELF_HY4_ONLY` の全 CTest 登録は tier（`required` / `optional`）と資源（`cpu` / `gpu1` / `gpu2` / `gpu4`）を各 1 つ持ち、性能系は `perf` ラベルへ統一する（`test_cmake_test_taxonomy` で検証）。
- `tests/server` — Python 経路の contract test。protocol 層の入力検証と HTTP 400
  回帰は `test_server_input_types.py`（両 HTTP API、GPU / model 不要）と
  `test_server_issue13_content_validation.py`（GPU / model 不要）が固定し、reasoning は
  `tests/server/test_reasoning_parser.py`（GPU / model 不要）と
  `test_reasoning_request.py`（model のみ）、E2E が `test_server_reasoning*.py` である。
  推論予算と thinking 予算は `test_inference_budget.py`（protocol / model のみ）と
  `test_compute_thinking_budget.py`（compute E2E）が固定する。
  `test_compute_thinking_budget.py` の DFlash2 経路は `SHELF_DFLASH2_MODEL_DIR` と
  `SHELF_TEST_TP_DEVICES`（例 `0,1`）を設定した時だけ実行され、未設定では skip を表示する。
  27B FP8 target に drafter を足すと 1 枚では収まらないため、DFlash2 経路は TP=2 の
  GPU 2 枚が必要な test である。KV auto-fit が drafter 分を確保計算に織り込むので、
  `--working-set-reserve-gib` の計算式は [runtime.md](runtime.md) の arena budget。
  この case は production と同じ 4 GiB を明示する。1 GiB まで下げると drafter ではなく
  plan 後の executor workspace が不足して起動しない。
  この case は `--arena-gib` を渡さず auto にする。TP2 の rank arena で固定値を渡すと
  物理 commit と競合して weight load が失敗するためである。
  decode 経路と DFlash2 経路の token 列は比較しない。TP の reduction 違いで
  分岐しうるため、each 経路で thinking 予算の contract だけを検証する。
- `tests/correctness` — CPU fixture と GPU correctness path の突き合わせ。
  `SHELF_MODEL_DIR` を要求する optional test である。
- `tests/quality` — quality regression の runner。`quality` ラベルで選択でき、
  external model を要求する。性能 test とは分離する。
- `tests/fixtures/` — commit する合成 fixture。fixture ごとに 1 directory を作り
  （`rope_cap` / `qwen35`）、JSON の `file` のような directory 内相対参照は
  basename で解決できる同一 directory に揃える。生成器は `tools/` に置き、再生成コマンドは
  その fixture の contract doc に書く。`*.safetensors` は LFS（`.gitattributes`）。

R&D Gate / 診断用 test は旧 `tests/rnd` に置いていたが削除済みである。
経緯は Git history を参照する。

### 複数のファイルで構成するテスト

Hy4 Graph、prefix cache、paged attention、Qwen4 megakernel、重みの読み込み、
Inkling2、EXL3 線形演算、アーキテクチャ境界のテストは、
既存の実行ファイルごとにケースの呼び出し順をエントリーポイントで管理する。
各ケースと合成データの生成は、隣接するディレクトリの翻訳単位に置く。
CPU と GPU のホスト側で判定を集計するには `shelf_test::TestContext` を使う。
`compare_f32` で誤差を検査する場合は、非有限値の個数も確認する。

`test_prefix_cache` は `SHELF_ENABLE_KV_TIER=ON` のとき、FP32 と INT8 の
チェックポイントを同じ L3 に保存し、形式をまたぐ復元と名前空間の分離を検査する。
`test_kv_tier_adapter` は読み込みバッチの前後でページ順と出力範囲を検査する。
`test_paged_attention` は QSA マスクが 32 ビットの境界をまたぐ場合も CPU 参照と照合する。
`test_hy4_graph packed-kv` はモデル不要で実行できる。Graph replay と eager 実行の
比較には、本体とドラフトの両モデルのディレクトリをこの順に渡す。

`test_server_ignore_eos_readiness` は HTTP エラーと待機中の要求の取り消しを、
`test_quantizer_cli_boundaries` はデバイス配分・射影レートの入力エラーを CPU で検査する。

埋め込み量子化の `test_quantize_embed.py` は、量子化と読み込みの検査に加え、
公開先と権限、書き込み失敗時の復元を検査する。単体実行と pytest はどちらも
`TestQuantizeEmbed` の全ケースを収集する。

### 依存パッケージを使う Python テスト

`SHELF_BUILD_OPTIONAL_TESTS=ON` で量子化、XGrammar、Hy4 の Python テストを登録する。
CMake の `Python3_EXECUTABLE` でテスト用の Python を選べる。

```bash
cmake -S . -B build -DSHELF_BUILD_TESTS=ON -DSHELF_BUILD_OPTIONAL_TESTS=ON \
  -DPython3_EXECUTABLE="$(command -v python3)"
cmake --build build
ctest --test-dir build -L '^optional$' -L '^cpu$' --output-on-failure
```

各テストの起動時に必要なモジュールを読み込む。N-gram の検証には同じビルドの
`shelf_ngram_quant_c` を渡す。依存パッケージや共有ライブラリがない場合は終了コード 77 で
スキップし、依存検査を通ったテストの失敗は CTest に伝える。HunYuan の量子化と
EXL3 タイルの往復検証は CPU の検証から分け、GPU を予約して `gpu1;optional` で実行する。

HunYuan Dense と PLaMo3 の合成 EXL3 テストは `gpu1;required` に含まれる。
Python 標準ライブラリで一時ディレクトリに設定と重みを生成し、`shelf-compute` の
greedy 生成結果と、不正な mul24 マーカーを渡したときのエラーを確認する。

### required 外の E2E は変更内容で実走を決める

external checkpoint と複数 GPU を要求する E2E（`test_qwen35_tp_e2e`、
`test_dflash2_tp_e2e` など）は `required` 集合に
含まれない。required acceptance が通っても、これらは自動では走らない。

model invariant・共有 weight load / validation・executor 経路・apps の load 経路を変える変更は、
統合の前に `test_qwen35_tp_e2e`（TP=1 と TP=2 の greedy 列一致）を実走させて確認する。
Dense と Qwen4 の一方しか通していない変更で既存 family の経路を触った場合は、もう一方の
実 model E2E も同じ条件で走らせる。実測が未取得なら、その旨を R&D 記録に書いて
性能主張・正しさの主張をしない。

## quality regression

性能 regression（`perf` label）とは別に、model の品質を測る `quality` label を置く。
速度の数値と混ぜず、品質の合否だけを扱う。

正本は `tools/quality_gate.py` である。BF16 KV と FP8 KV を同一 corpus・同一位置で
比較し、次を出す。

- teacher-forced perplexity（`shelf-bench quality --compare`）
- mean KL（BF16 の分布を p、FP8 を q とする）
- top-1 一致率 / top-5 overlap
- greedy 生成 token の prefix 一致率
- 固定 reasoning / code / gsm8k end-task の正解数

固定データ:

- corpus: `vendor/BetterBench/corpus/v1` の 8 category（chat / code / file_edit /
  json / math / prose / reasoning / summarization）を chat template で token 化して
  連結する。token corpus は commit せず、`run` が work dir に生成する
- end-task: `tests/data/quality/reasoning.json`（10 問、数値の完全一致）および
  `tests/data/quality/gsm8k.json`（openai/gsm8k test split 全1319問。既定は先頭50問、
  `--gsm8k-limit` で変更、末尾の #### 数値で照合）

実行:

```bash
SHELF_MODEL_DIR=models/Qwen3.8-27B-FP8 \
  python3 tests/quality/run_quality_gate.py

ctest --test-dir build -L quality
```

`SHELF_MODEL_DIR` が無い場合は exit 77 で skip する。GPU 30 GiB を予約し、
`test_quality_fp8_kv` として実行する。

report には corpus の token 数・SHA256・source を残す。BetterBench corpus と
tokenizer の版が変わると tuple が変わるため、perplexity の絶対値ではなく
同一 run 内の BF16 KV との差分を gate にする。corpus だけを生成する場合:

```bash
python3 tools/quality_gate.py corpus \
  --model-dir models/Qwen3.8-27B-FP8 --out build/quality/corpus.psktok
```

合否は絶対値ではなく BF16 に対する差分で判定する。既定の閾値は
ppl 劣化 1% / mean KL 0.05 / top-1 0.95 / 生成 prefix 一致 0.90 /
end-task は reasoning / gsm8k それぞれで BF16 から後退を許容し、
既定の許容問数は reasoning 1 問、gsm8k 2 問である。実測 baseline を採った後は
その値を記録し、必要なら閾値を厳しくする。
実行時間・tok/s は品質 gate の対象ではなく、性能値として引用しない。

dump 形式と PPL / KL / top-1 の計算は `test_quality_metrics`（required）が固定し、
fixture の回答照合と parse は `test_quality_gate_selftest`（required）が固定する。

### 採点位置の固定

`--context` を変えると既定の採点範囲（`context+1` 以降）も変わるため、ctx 間の
数値をそのまま比較できない。`--score-start-position N`（1 始まりの絶対 position）で
採点開始位置を固定すると、context だけを変えた比較ができる。prefill 後、採点開始
位置までは同じ corpus を decode で進め、ログ採点だけを遅らせる（KV / GDN 状態を
飛ばさない）。

```bash
./build/shelf-bench quality \
  --model-dir models/Qwen3.8-27B-FP8 --tokens-file "$CORPUS" \
  --context 1600 --score-start-position 1601 --positions 448 \
  --kv-cache-dtype fp8 --dump /tmp/fp8.psq --compare /tmp/bf16.psq
```

dump header の `reserved` に採点開始位置を記録する（version は 1 のまま）。
`--compare` は baseline の値と一致しない場合にエラーにする。`reserved` が 0 の
旧 dump は未記録として扱い、警告のみ出す。出力には `QUALITY_SCORE_START` と
`QUALITY_NLL_DELTA_MEAN` を含める。

### fp8 paged attention の単体テスト判定

`test_paged_attention` は bf16 / fp8 の両方で次を固定する。

- K を全て 0 にした一様 attention（V の layout と正規化の検査）
- V を全て 0 にしたケース（出力が 0 で非有限値を含まないこと）
- 長文脈 decode（`visible=8192`）の同条件

`test_paged_attention_split_reduce_exact` は全 split の max が `-FLT_MAX`、
sum が 0 の partial を与え、reduce が出力を書かず非有限値も残さないことを固定する。

`test_paged_attention` の `fp8 PREFILL` ケースは、参照計算に Q の行単位量子化を
含めたうえで、行単位の相対 L2（`||got-ref|| / max(1,||ref||)`）で判定する。
基準は mean 1e-2 以下かつ max 0.6 以下、および非有限値なしである。P の量子化は
実装仕様であり、要素単位の許容値では表現できない。非有限値の混入は必ず失敗させる
（NaN は要素単位比較が常に偽になるため、明示的な検査が必要）。

## CLI option 表の同期

`docs/user/` の option 表は `tools/gen_cli_docs.py` が各 entrypoint の `--help-all`（compute / server）または `--help`（bench サブコマンド）から
生成する。手で表を編集しない。option を追加・変更したら次を実行する。

```bash
python3 tools/gen_cli_docs.py --build-dir build
```

`test_cli_docs_sync`（required）が compute / bench の表を、`test_cli_docs_sync_python`
（optional）が cli / server の表を `--check` で検査する。

## GPU 予約

`GPU_COUNT > 0` のテストは `shelf-gpu-test-runner` で wrap され、
GPU を論理 VRAM で予約してから実行する。予約できないままで
`SHELF_TEST_GPU_RESERVE_TIMEOUT`（既定 900 秒）を経過すると失敗する。

- 予約量は `GPU_COST_GB`（既定 1 GiB）。上限は各 GPU の実 VRAM
  （`/sys/class/drm/<node>/device/mem_info_vram_total`）から求める。
  明示指定は `--budget-gb` と `SHELF_TEST_GPU_BUDGET_GB`。
- iGPU は候補から外す。判定は `/sys/class/drm/<node>/device/firmware_node` の有無で、
  iGPU のみの環境では外した後の空リストを避けて iGPU を候補にする。
- `SHELF_TEST_GPUS` / `HIP_VISIBLE_DEVICES` が指定されている場合は
  明示指定として扱い、iGPU 除外を適用しない。

### Qwen4-35B のメガカーネル試験

`test_qwen4_35b_megakernel`、`test_qwen4_flashnext_megakernel`、`test_qwen4_35b_hc_parity_gpu` は、同じ GPU でグリッド全体の同期が競合するのを避けるため、CTest の `RESOURCE_LOCK qwen4_megakernel` を共有する。

`test_qwen4_35b_hc_parity_gpu` は協調カーネルの起動ごとにホスト側から同期カウンターをゼロに戻す。
BF16 と Int8W32 の重みで 1、2、3、4、5、6、8、16 行の HC 出力を CPU 参照値と比較し、非有限値も失敗とする。

`test_qwen4_35b_megakernel` は TP、単一リクエスト、複数リクエストの検証、
バッチ処理を別プロセスで順に実行する。各プロセスの終了時に HIP の資源を解放し、
大容量のアリーナを次の試験に持ち越さない。MultiVerify は 6 GiB、BatchDecode は
重みと作業領域を合わせて 11 GiB を各試験群で一度だけ確保し、条件ごとに先頭まで戻す。
同じ条件の基準実行とメガカーネルの間では重みを残し、作業領域を同期・初期化して再利用する。
確保に失敗した場合はデバイス番号、要求バイト数、エラー、空き VRAM を標準エラーに出力する。

`cvec_decode` は独立したプロセスで第 1 層と第 39 層（0 始まり）に F16 と BF16 の単位ベクトルを設定し、
固定入力の 6 ステップで通常経路とメガカーネルの全 logits を比較する。
BF16 KV は Top-1 の一致を必須とする。RotG4 KV は最大絶対差 0.008 以下、差の RMS 0.0015 以下、
コサイン類似度 0.9999 以上を全ステップに求める。順位の入れ替わりは最大 1 ステップに限り、
両経路で上位 2 語が同じで、各経路の 1 位と 2 位の差が 0.001 以下かつ差の RMS 以下、
2 位と 3 位の差が全語の最大絶対差を超える場合にのみ許容する。
`test_cvec` では同じ単位ベクトルを使い、通常の射影とレジスタ内射影の双方で先頭成分だけがゼロになり、
ほかの成分はビット単位で保持されることを検査する。

通常の `gpu1` では 1 枚でマスクと中断を検査する。双方向の P2P を利用できる 2 枚を
予約して同じバイナリを実行すると、片方の不正トークンによる両ランクの中断を検査し、
通信領域と状態を初期化して Decode と Verify をそれぞれ 128 回連続実行する。
本番と同じく中断語は両 GPU で共有するホストメモリに置く。連続実行の投入後、5 秒を過ぎても
完了しなければ中断を通知して失敗とする。同期や読み戻しの失敗時には比較結果を出力しない。
両方の `Live 2-GPU P2P` 出力で連番の周回後にランク間の差と受信領域の残留がないことを確認する。

### GPU 負荷をかけている間の監視制約

GPU に負荷をかけている間は **SMU metrics を取得してはならない**。
`rocm-smi` / `amd-smi metric` / `/sys/class/drm/*/device/gpu_metrics` の読み出しは
SMU へ metrics export を要求し、応答が無いと次が出る。

```text
SMU: No response msg_reg: 12 resp_reg: 0
Failed to export SMU metrics table!
```

このとき得られた異常値から `GPU over temperature range(SW CTF)` が宣言され、
`System is going to shutdown due to GPU SW CTF!` でマシンが落ちる事故を観測している。

- 温度は **負荷実行の直前と直後だけ** で取る。実行中は打たない。
- 温度取得の正本は `amd-smi metric -t`（root 不要。EDGE / HOTSPOT / MEM を返す）。
  `rocm-smi --showtemp` は dGPU を返さない（iGPU のみ）ため正本にしない。

```bash
amd-smi metric -t        # 実行前
<負荷テスト>
amd-smi metric -t        # 実行後
```

### GPU ハング時の収手順

GPU が wedge して `devcoredump` が作られたら、**再起動する前に** 取る。再起動で消える。
`card` は PCI アドレスで選ぶ。

| HIP device | PCI | drm |
|---|---|---|
| 0 | `0000:07:00.0` | `card1` |
| 1 | `0000:0a:00.0` | `card2` |
| 2 | `0000:0f:00.0` | `card3` |
| 3 | `0000:12:00.0` | `card4` |
| iGPU | `0000:83:00.0` | `card5` |

```bash
for c in /sys/class/drm/card*/device; do printf '%s -> ' "$c"; readlink -f "$c"; done
sudo cat /sys/class/drm/card<N>/device/devcoredump/data \
  > amdgpu-devcoredump-$(date +%Y%m%d-%H%M%S).bin
```

あわせて kernel log を保存する。再起動後は `journalctl -k -b -1` で前 boot のログが読める。

```bash
journalctl -k -b -1 > amdgpu-kernel-prev-boot.log
```

## optional tests

`SHELF_BUILD_OPTIONAL_TESTS=ON` で external model を要する heavy test
（DFlash2 gate、TP、MTP weight contract 等）が build される。
性能テスト（`perf`）と `shelf-bench` を使う FP8 KV 品質テストには、
さらに `SHELF_BUILD_BENCHMARKS=ON` が必要である。
`test_online_ngram_perf` は単独で実行し、共有キャッシュ更新と照合の平均時間の上限を検査する。
必須の `test_online_ngram` は照合の成否、採用件数、統計を検証する。

external test の model directory はすべて環境変数で指定する。
`SHELF_MODEL_DIR`（Qwen3.5 系の既定）、`SHELF_MODEL_DIR_MTP`、
`SHELF_MODEL_DIR_DFLASH2`、`SHELF_MODEL_DIR_DFLASH2_TARGET`、
`SHELF_TP_MODEL_DIR`。cmake option に model directory は持たない。

Qwen3.5-4B full application E2E は削除済みである。外部 model が無い環境で
skip を垂れ流さないため、実行できない suite は repository に残さない。
generation stop token contract（`test_server_eos_contract.py`）は model の
`generation_config` / tokenizer と実際の generation だけを使い、model 固有の
oracle fixture に依存しない。

## server regression

server / compute E2E は `tests/server/` の Python suite で検証する。
`shelf-server` は `shelf-compute` を subprocess として起動するため、
追加の frontend は要らない。model directory は `SHELF_MODEL_DIR` で指定する。

canonical runner は `tests/server/run_server_regression.py` である。glob ではなく明示 manifest を
持ち、group 単位で subprocess として順次実行する。各テストには既定 600 秒のタイムアウト
（`--timeout` / `SHELF_SERVER_TEST_TIMEOUT`）を適用し、超過時はプロセスグループ単位で回収する。
終了コード 77 は skip として集計する。タイムアウトと、それ以外の非ゼロ終了は失敗として集計し、runner は 1 を返す。

```bash
SHELF_MODEL_DIR=$PWD/models/Qwen3.8-27B-FP8 \
SHELF_TEST_DEVICE=1 \
SHELF_TEST_ARENA_GIB=31 \
SHELF_TEST_WORKING_SET_RESERVE_GIB=1 \
  python3 tests/server/run_server_regression.py --all
python3 tests/server/run_server_regression.py --group tools --group agent
python3 tests/server/run_server_regression.py --list
```

`SHELF_MODEL_DIR` は runner が test を別 directory で起動するため絶対 path で渡す。
既定の harness は 24 GiB arena を前提にするため、27B の FP8 重みを載せるホストでは
`SHELF_TEST_ARENA_GIB` で容量を合わせる。working set は compute 側の auto（`0`）に
委ねるため、通常 `SHELF_TEST_WORKING_SET_RESERVE_GIB` は設定しない。明示した場合は
harness が compute へ渡す。値を変えたら起動 log の `MEMORY_PLAN` で実際の割当を確認する。
KV auto-fit が入れる drafter 分の計算式は `tests/unit/test_dflash2_footprint.cpp`、
auto の working set reserve は `tests/unit/test_executor_footprint.cpp`（いずれも cpu）が
固定する。

group と test 一覧は `tests/server/run_server_regression.py` の `GROUPS` が正本である。
現在の group は `core` / `tools` / `reasoning` / `unsupported` / `concurrency-cancel` / `agent`。
`concurrency-cancel` の `test_server_context_boundary.py` は 32K BF16 KV を前提にする。
27B FP8（約 27 GiB の重み）は 32 GiB 1 枚に収まらないが、重みが小さい checkpoint
（EXL3-INT8 など）なら `SHELF_SERVER_MODEL_DIR` で実行できる。
2026-11-22 に EXL3-INT8-4bpw を `SHELF_TEST_DEVICE=2` / `SHELF_TEST_ARENA_GIB=30` で
指定し、14/14 PASS を確認した。

prefix cache の JSONL contract は
`tests/server/test_compute_prefix_contract.py` が固定する。

## 実行層

2 層を混同しない。

```
required acceptance   self-contained C++ / GPU suite（tests/run_required_acceptance.py）
server regression      model + compute E2E（tests/server/run_server_regression.py）
```

`support.py` は共有 helper であり test ではない。manifest へ入れない。

## 実モデル同一入力 KLD / ロジットパリティスモークゲート

合成小モデル単体テストを通過する一方で、実モデル（例: `Qwen4-35B-A3B` の 256 エキスパート MoE + FWHT128 動的 INT8）で 1-ULP 誤差が増幅して `KLD` や Top-1 反転を起こす回帰を早期に検知するため、`scripts/check_real_model_kld_smoke.py` を用意している。追加の C++/HIP 変更なしで既存の `shelf-bench quality`（全語彙 FP32 `PSQUAL01` ダンプ）および `shelf-compute`（`--dump-logits` / `GENERATED_IDS` / 終了時プールリーク検査）を呼び出す。

主なモードとプロファイル:

- `--mode quality`（既定）: 同一プロンプトに対する教師強制デコードの全語彙 FP32 ロジットを比較し、FP64 log-softmax による `KL(ref || cand)`（`mean_kld` / `max_kld` / `p95_kld`）、`top1_match_rate`（`top1_flips`）、`max_abs_logit_diff`、`mean_rel_l2`、`token_id_match_len` を計測する。
- `--mode compute`: `shelf-compute --dump-logits` で自己回帰ステップのロジットと `GENERATED_IDS`、および終了時プールリーク `(KV, seq, GDN) == (0, 0, 0)` を比較する。
- `--mode quality+compute`: `shelf-bench quality` の全語彙 KLD 計測と、`shelf-compute`（`SHELF_MCU_MTP=2` 等の `--mtp` 経路を含む）による貪欲出力 ID 一致・プールリーク `(0, 0, 0)` 検査を 1 コマンドで実行する。
- `--mode compare-files`: 保存済みの `.psqual` / 生 `.f32` / `.npy` ロジットファイルを CPU のみで比較する。
- `--profile bit-exact`: 厳密ビット一致（`mean_kld == 0`, `max_abs == 0`, `flips == 0`, リーク 0）。
- `--profile mcu-parity`（既定）: `mean_kld <= 0.005`, `max_kld <= 0.015`, `top1_flip_rate <= 0.02`, `max_abs_logit_diff <= 0.50`, `mean_rel_l2 <= 0.02`, リーク `(0, 0, 0)`。各しきい値は CLI オプションで上書きできる。

実行例（1 GPU スモーク・`SHELF_MCU=0` vs `SHELF_MCU=auto`）:

```bash
python3 scripts/check_real_model_kld_smoke.py \
  --mode quality+compute \
  --profile mcu-parity \
  --bin-dir /path/to/shelf-binaries \
  --model-dir /path/to/Qwen4-35B-A3B-EXL3-INT8-4bpw \
  --kv-cache-dtype rotg4:k4v4 \
  --context 64 --positions 32 --max-new-tokens 32 \
  --ref-env SHELF_MCU=0 \
  --cand-env SHELF_MCU=auto \
  --out /tmp/kld_smoke_report.json
```

CPU 単体テストは `tests/python/test_real_model_kld_smoke.py` にあり、`pytest tests/python` で自動実行される。
