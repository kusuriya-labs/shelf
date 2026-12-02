# `Looped-Qwen3.8-Flash-Next` (`alesha_v3`) 後付け中間層ループ実装・検証記録

MIT ライセンスの公開アダプタ [`sliderforthewin/Looped-Qwen3.8-Flash-Next`](https://huggingface.co/sliderforthewin/Looped-Qwen3.8-Flash-Next)（`ckpt_final.safetensors`, 約268 MiB, `version: 3` `alesha_v3`, 全 863 テンソル, SHA256: `43d88b48fac6721978301cb424fdf7fffc5617653df03fd211b2a4fa467aca81`）に基づく後付け中間層ループ推論を `qwen4exp`（`Qwen3.8-Flash-Next`）へ統合し、単一 R9700 GPU での動作および非回帰を検証した。

第2節と第3節は独立監査前の実装（`c85e5b41`）の測定記録である。複数パスの数値には、Entry、Mixer、Router の投影重みを BF16 に丸めていた版の結果が含まれる。

## 1. アーキテクチャと `alesha_v3` 数式仕様

### 1.1 層分割・ゼロオーバーヘッド不変条件

`Qwen3.8-Flash-Next`（全 48 層、3:1 GDN:QSA、PLE 注入層 `ple_layer_ids=[2]` すなわち 0 始まり `L1`、`hc_count=4`, `hidden_size=2560`, 結合幅 `10240`, MoE 512 experts top-10 + Shared Expert）に対して以下を構成する：

- **Prelude (`L0..15`)**: アダプタなし（1 回のみ実行）。PLE テーブル参照と Short Conv 状態更新は `L1` で 1 回だけ行うため、$T \ge 2$ でも追加の PLE コストや `PleConvState` スロット増加が発生しない（Core 区間に PLE 層を含む構成はローダおよび lowering 時に拒否）。
- **Middle Core (`L16..31`)**: 16 層（GDN 12 層 + QSA 4 層）を $T \ge 1$ 回反復（`num_passes=2`, `max_passes=8`, `T_max=9`）。$T \ge 2$ の各追加パス $e \in \{0, \dots, T-2\}$ に独立した論理 GDN スロット（合計 $36 + 12(T - 1)$）と論理 KV / QSA key state スロット（合計 $12 + 4(T - 1)$）を割り当てる。
- **Coda (`L32..47`)**: `coda_lora_layers = 8` に従い `L32..39` にのみ Coda LoRA を適用し、`L40..47` は凍結する。
- **ゼロオーバーヘッド不変条件**: `--loop-adapter` 未指定または `--loop-depth 1` 指定時は、`lower_qwen4exp_to_primitives`・状態レイアウト・HIP Graph・VRAM 配置・logits を単一パスと完全に同一に保つ。

### 1.2 4-stream HyperConnection 数式と MoE Router LoRA

- **Slot Clamping**: `ckpt_final.safetensors` のパス依存デルタ（`pass_delta` / `rem_delta` / `g_*_pass` / `gamma_pass`）は先頭次元 `7`（`min(max_passes - 1, T_max - 1) = 7`）であり、`clamp_loop_slot(..., 7, 9)` により $\hat{p} = \min(e, 6)$, $\hat{q} = \min(T - 2 - e, 6)$ で展開する。
- **`WorkspaceEntry`（`hc_count=4`, `entry_rank=128`, `s_hat_mode="mul_ref_rms"`, $\epsilon=10^{-6}$）**:
  stream $s \in \{0,1,2,3\}$ ごとに独立した 2560 要素 RMSNorm を適用し、`s_hat[s] = (m_prev[s] * inv_rms_s[s] * norm_s[s]) * sqrt(mean(anchor[s]^2) + eps)` を構成して $\text{anchor} + g_{\text{state}} \odot (\hat{s} - \text{anchor}) + g_{\text{mix}} \odot (\text{entry\_b} \cdot (\text{entry\_a} \cdot [n_s; n_a]))$ を計算する（`alesha_v3` の norm 重みは既に約 `1.0` のため `+1.0` オフセットなし）。
- **`CrossPassMixer`（`hc_count=4`, `mixer_rank=128`, `mixer_source="core_exit"`, $\epsilon=10^{-6}$）**:
  すべての Core 層 `0..15` において直前パス末尾出力 $s_{p-1}$ を `m_prev` として受け取り、stream ごとに 2560 要素単位の RMSNorm とゲート付き残差混合を行う。
- **Pass-Conditioned LoRA & MoE Router LoRA（`lora_rank=16`, `lora_alpha=32.0`）**:
  GDN（`in_proj_qkv`, `in_proj_z`, `in_proj_b`, `in_proj_a`, `out_proj`）、QSA（`q/k/v/o_proj`）、Shared Expert（`gate/up/down_proj`）、および MoE Router（`mlp.gate`, **F32 logits 出力維持**）に対し `LINEAR -> LOOPED_LORA_ADD` を適用する。
- **LoopCD-Hidden と `dflash_bridges.*`**:
  `--loop-cd-alpha < 0`（auto）時はアダプタ JSON の `loop_cd_omega`（`ckpt_final.json` では `0.0`）を使用する。正値指定時は結合幅 `10240` に対して global RMS 正規化付き外挿を適用する。また `dflash_bridges.layer_{25,35,45}.{norm.weight,proj_a,proj_b}`（9 テンソル）を含む全 863 テンソルをローダが完全検証し、未知キー・欠損・不正形状・非有限値を拒否する。

### 1.3 変更ファイル一覧

| コンポーネント | 主なファイル |
| --- | --- |
| 共通 Looped I/O 基盤 | [looped_adapter_io.h](../../../include/shelf/models/common/qwen_hybrid/looped_adapter_io.h), [looped_adapter_io.cpp](../../../src/shelf/models/common/qwen_hybrid/looped_adapter_io.cpp), [gdn_lowering.h](../../../include/shelf/models/common/qwen_hybrid/gdn_lowering.h) |
| `qwen4exp` `alesha_v3` ローダ | [looped_adapter.h](../../../include/shelf/models/qwen4exp/model/looped_adapter.h), [looped_adapter.cpp](../../../src/shelf/models/qwen4exp/model/looped_adapter.cpp), [qwen4exp_model.h](../../../include/shelf/models/qwen4exp/model/qwen4exp_model.h) |
| 4-stream HIP カーネル・Dispatch | [looped_qwen.h](../../../include/shelf/kernels/fused/looped_qwen.h), [looped_qwen.hip](../../../src/shelf/kernels/fused/looped_qwen.hip), [primitive_node.h](../../../include/shelf/runtime/graph/primitive_node.h), [program.cpp](../../../src/shelf/runtime/program/program.cpp), [looped_qwen_dispatch.hip](../../../src/shelf/inference/execution/looped_qwen_dispatch.hip) |
| `qwen4exp` Lowering・Executor・状態管理 | [lower_to_primitives.h](../../../include/shelf/models/qwen4exp/model/lower_to_primitives.h), [lower_to_primitives.cpp](../../../src/shelf/models/qwen4exp/model/lower_to_primitives.cpp), [moe_lowering.h](../../../include/shelf/models/qwen4exp/model/moe_lowering.h), [moe_lowering.cpp](../../../src/shelf/models/qwen4exp/model/moe_lowering.cpp), [tp_rank_model.cpp](../../../src/shelf/models/tp_rank_model.cpp) |
| モデル境界・ポリシー・セッション・CLI | [model_policy.h](../../../include/shelf/models/model_policy.h), [model_policy.cpp](../../../src/shelf/models/model_policy.cpp), [loaded_model.h](../../../include/shelf/models/loaded_model.h), [loaded_model.cpp](../../../src/shelf/models/loaded_model.cpp), [compute_session.hip](../../../src/shelf/engine/compute_session.hip), [tg.hip](../../../src/apps/bench/tg.hip), [compute_cli.cpp](../../../src/apps/compute/compute_cli.cpp), [shelf_server.py](../../../src/apps/server/shelf_server.py) |
| ドキュメント・単体テスト | [compute.md](../../../docs/user/compute.md), [qwen4exp.md](../../../docs/developer/qwen4exp.md), [test_looped_qwen4exp_contract.cpp](../../../tests/unit/test_looped_qwen4exp_contract.cpp), [test_looped_qwen4exp_kernels.hip](../../../tests/unit/test_looped_qwen4exp_kernels.hip), [tests.cmake](../../../cmake/tests.cmake) |

## 2. 初回実装のビルド・ISA Spill・CPU/GPU 単体テスト結果

- **CPU 全量テスト（`job-20261202T122942Z-7823e010`, `shelf-lab --class cpu`, ROCm 10.2, `gfx1201`, Release, `exit_code=0`, `run_sec=95.56s`）**:
  - `ctest --test-dir build --output-on-failure -L '^cpu$' -LE optional` → **164 / 164 PASS**（`test_looped_qwen4exp_contract`, `test_looped_qwen_contract`, `test_qwen4exp_lower`, `test_architecture_boundaries`, `test_cli_docs_sync`, `test_fp8_kernel_spill_contract` を含む全必須テスト通過）。
- **Python CLI ドキュメント同期（`job-20261202T123211Z-53c016ed`）**: `test_cli_docs_sync_python` → **1 / 1 PASS**（0.60s）。
- **CLI 不正指定拒否チェック（`job-20261202T122819Z-0c1670b8`）**: `shelf-compute` / `shelf-bench tg` / `shelf_server.py` に対する `--loop-depth 2`（アダプタなし）・TP=2・MTP 併用（$T=2$）の **8 / 8 ケースをすべて明示エラー拒否**。
- **ISA Spill 検査（`job-20261202T123145Z-9b063e4a`, `python3 tools/check_kernel_spills.py --build-dir build --list` → `kernel spill / private segment contract: OK`）**:
  新規 4-stream 分割カーネルを含む全 `looped_*` カーネルで `VGPR spill = 0`, `SGPR spill = 0`, `private = 0` を確認：

| 新規カーネル名 | VGPR | VGPR spill | SGPR | SGPR spill | Private | LDS (B) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `looped_ws_entry_grouped_stats_kernel` | 17 | 0 | 32 | 0 | 0 | 32 |
| `looped_ws_entry_grouped_proj_a_kernel` | 23 | 0 | 73 | 0 | 0 | 768 |
| `looped_ws_entry_grouped_out_kernel` | 23 | 0 | 38 | 0 | 0 | 4608 |
| `looped_mixer_grouped_stats_kernel` | 7 | 0 | 18 | 0 | 0 | 32 |
| `looped_mixer_grouped_proj_a_kernel` | 18 | 0 | 50 | 0 | 0 | 512 |

- **GPU 単体テスト・回帰チェック（`job-20261202T122555Z-f4a4dcd1`, `shelf-lab --class shared`, `ROCR_VISIBLE_DEVICES=GPU-a8e9ddefa2d60f55`, `exit_code=0`, `contamination_flag=0`, `run_sec=1.86s`）**:
  - **11 / 11 PASS**（`test_looped_qwen4exp_kernels` 0.76s, `test_looped_qwen_kernels` 0.67s, `test_qwen35_lowering_contract`, `test_qwen4exp_{hyper_site,gdn_gate,layer,ple_site,qsa_site,qsa_layer,lower}`, `test_executor_state_reserve`）。
  - `test_looped_qwen4exp_kernels` ではバッチ行 $\{1, 5, 16\}$・`hc=4`・結合幅 `10240`・`rank=128` における `mul_ref_rms` `WorkspaceEntry` と `CrossPassMixer`、F32 出力の MoE Router LoRA（512 experts）、`in_proj_z` LoRA（6144 次元）、global `10240` 幅の `LoopCD-Hidden`（HIP Graph capture 含む）について FP64 CPU 参照と一致し、欠損・未知テンソルを含む不正 `.safetensors` が `GpuArena` ローダで拒否されることも確認した。

## 3. 初回実装の R9700 実機 `Qwen3.8-Flash-Next` 検証結果

### 3.1 `T=1` 非回帰検証（アダプタなし vs `--loop-adapter ... --loop-depth 1`）

実機 R9700（`a08-flash-next-4bpw` + `ckpt_final.safetensors`, `--moe-host-experts 416`, `short_geo.ids` 17 tokens, `--max-new-tokens 16`, `--kv-cache-dtype bf16`, `--prefix-cache 0`, `--temperature 0`, `--dump-logits`, `job-20261202T123102Z-144a18b5`）にて以下を確認した：

- **FP32 logits ビット完全一致**: 68 行 × 248,320 語（65 MiB）の `--dump-logits` 出力について、`t1_base_logits.bin` と `t1_adapter_logits.bin` の SHA256 が完全に一致し（`bd4489dbc91f58f9ed67f9dcfbdd869c52560d772ed8b7c52422441a49fe6f60`）、`cmp` 差分ゼロで **T=1 LOGITS BIT-EXACT PASS** を達成した。
- **VRAM / 状態配置ゼロオーバーヘッド**: 両実行で `MEMORY_PLAN`（`target weights=13.83 GiB`, `runtime workspace=0.46 GiB`, `KV budget=16.26 GiB (710416 tokens)`, `required=30.56 GiB`, `arena capacity=30.99 GiB`, `KV_POOL_RESERVED_BYTES=17459576832`）および `GENERATED_IDS=760,1156,369,9859,264,29350,57879,3296,883,279,6511,314,9564,13,561,4087` が完全に一致した。

### 3.2 `T=2` 品質・`T=3` スモーク・`shelf-bench tg` 計測結果

`job-20261202T130637Z-fa90619c`（`a08-flash-next-4bpw`, `--moe-host-experts 416 --ple-hot-cache-gib 4 --arena-gib auto`）で以下を取得した（同バッチ末尾に積んだ `octave:c5v5` 条件は `bench_t3_bf16` 完了直後の 3600 秒上限でタイムアウトしたため未実測）：

1. **数学・コーディング・論理比較（`--serve-stdio`, `--max-new-tokens 1024`, `--max-seq-len 1536`, `--kv-cache-dtype bf16`, `--prefix-cache 0`）**:
   - **`MEMORY_PLAN`**: `T=1` は `target weights=13.83 GiB`, `runtime workspace=0.96 GiB`, `KV budget=16.09 GiB (702768 tokens)`, `required=30.88 GiB / available=30.99 GiB`、`T=2` は `target weights=13.95 GiB`（`+0.12 GiB`）, `KV budget=15.93 GiB (521920 tokens)`, `required=30.84 GiB / available=30.99 GiB`（いずれも `host memory=47.24 GiB`）。

| プロンプト | 構成 | 生成長 | `finish` | `</think>` 位置 | 所要時間 | Decode 速度 | 出力所見 |
| --- | --- | ---: | --- | ---: | ---: | ---: | --- |
| `math_crt`（53 tok） | `T=1` | 1024 | `length` | 756 | 108.13 s | 9.66 tok/s | `<think>` で `423` 到達、出力は Step 1 (`k = 11m + 5, giving $`) で上限到達 |
| `math_crt`（53 tok） | `T=2` | 1024 | `length` | 658 | 129.87 s | 8.03 tok/s | `</think>` が 98 tok 早期完了し `<think>` で `1001j + 423` 到達、出力も Step 2 (`m ≡ 5 (mod 13)`) まで前進 |
| `coding_parens`（41 tok） | `T=1` | 444 | `stop` | 117 | 45.39 s | 10.11 tok/s | O(1) 空間 C++ `isValid` 正常終了 |
| `coding_parens`（41 tok） | `T=2` | 347 | `stop` | 112 | 46.20 s | 7.81 tok/s | O(1) 空間 C++ `isValid` 正常終了（生成トークン **-21.8%** で端から端までの経過時間はほぼ同等） |
| `logic_knights`（65 tok） | `T=1` | 629 | `stop` | 328 | 52.80 s | 12.38 tok/s | 正解（Alice=Knight, Bob=Knave, Charlie=Knight） |
| `logic_knights`（65 tok） | `T=2` | 574 | `stop` | 306 | 63.70 s | 9.34 tok/s | 正解（Alice=Knight, Bob=Knave, Charlie=Knight、生成トークン **-8.7%**） |

2. **`T=3` スモーク（`short_geo.ids` `17` tok, `--max-new-tokens 16`, `--max-seq-len 256`）**:
   - `MEMORY_PLAN`（両構成共通）: `target weights=13.96 GiB`, `runtime workspace=0.46 GiB`, `KV budget=15.85 GiB (415504 tokens)`, `required=30.27 GiB / 30.99 GiB`, `KV_POOL_RESERVED_BYTES=17019699200`。
   - `--loop-depth 3`（既定 `loop_cd_omega=0.0`）: `PREFILL_MS=1397.0`, `DECODE_MS=2882.3`, `DECODE_TOKENS_PER_SEC=5.20`。
   - `--loop-depth 3 --loop-gate think --loop-cd-alpha 0.15`: `PREFILL_MS=1439.2`, `DECODE_MS=3081.8`, `DECODE_TOKENS_PER_SEC=4.87`。
   - 両者とも同一の `GENERATED_IDS=760,1156,369,9859,264,4145,57879,3296,25,279,6511,314,9564,13,561,4087`（`"The user is asking a simple factual question: the capital of Germany. The answer"`）を生成し、`T=1` 出力とは位置 4 で分岐しつつ破綻なし。

3. **`shelf-bench tg`（`context=128`, `warmup=2`, `tokens=16`, `--moe-host-experts 416 --ple-hot-cache-gib 4 --arena-gib auto`）**:

| 構成 | KV 形式 | `gpu_tokens_per_sec` | `wall_tokens_per_sec` | `gpu_us_per_token` | `kv_reserved_bytes` | 備考 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `T=1`（アダプタなし） | `bf16` | 10.27 | 10.26 | 97406.56 | 4,325,376 | 論理 Attn 12 層 |
| `T=2`（`--loop-depth 2`） | `bf16` | 7.41 | 7.41 | 134969.27 | 5,767,168 | 論理 Attn 16 層（`1.333x`） |
| `T=3`（`--loop-depth 3`） | `bf16` | 5.85 | 5.84 | 171070.10 | 7,208,960 | 論理 Attn 20 層（`1.667x`） |
| `T=2`（`--loop-depth 2`） | `octave:c5v5` | - | - | - | - | 未実測（`job-20261202T130637Z-fa90619c` 3600s 上限到達により中断） |

## 4. 独立監査で修正した点

参照実装 `176ba965` の [loop_math.py](https://github.com/jasontitus/loopedqwen-next/blob/176ba965a80715074766bf5e1a3b8bef4d2418bc/src/looped_qwen_next/loop_math.py) と [model.py](https://github.com/jasontitus/loopedqwen-next/blob/176ba965a80715074766bf5e1a3b8bef4d2418bc/src/looped_qwen_next/model.py) を静的に読み、公開チェックポイントと照合した。Entry、Mixer、Router の A・B は F32 で保存されており、BF16 に変換すると重みの下位ビットが失われる。これらの投影は F32 で保持するよう修正した。Router 以外の LoRA は参照実装の BF16 推論順序に合わせ、B に係数を掛けてから BF16 に変換する。Core のパスゲートは A 投影の後に適用する。

公開設定の LoopCD は既定で無効だが、CLI で有効にした場合の RMS 補正にも差があった。結合幅 10240 の各トークンについて、外挿前後それぞれの平均二乗に ε を加えてから平方根を取るよう修正した。最終状態がゼロで直前パスの状態が小さい例を GPU テストに加え、従来の式と区別した。

ローダはパス依存テンソルのスロット数を JSON の `max_passes - 1` と照合する。lowering はゲートを準備した深さと実行時の深さが一致することを検証する。公開チェックポイントの DFlash bridge は L25・L35・L45 にあり、いずれも norm が 2560 要素、投影の rank は 64 だった。

- Release ビルド、ISA 検査、CPU 必須 CTest 164 件、CLI 文書同期 1 件はすべて成功した（`job-20261202T155341Z-772cb6c2`）。両系列の GPU カーネルテストも R9700 で成功した（`job-20261202T155534Z-cf67af42`）。
- R9700 の独立した `shelf-bench tg` で `T=2`、`octave:c5v5`、context 16、greedy 3 トークンを検証した。生成 ID は `248046,198,248045`、最終位置は 19、KV 予約量は 497,664 バイトだった（`job-20261202T153603Z-ef7d2797`）。ベンチの `git_sha` は CMake 構成時の `ab3e9b3b` だが、実行ファイルは上記 Release ジョブで修正後のソースから再ビルドした。
- `T=2 --loop-gate think --loop-cd-alpha 0.15` の BF16 KV・slot 方式の prefix cache を検証した（`job-20261202T170658Z-4249a3ce`）。先頭がそれぞれ `<think>` と `</think>` の65トークンの要求を個別に処理した後、各64トークンを復元して2要求を同時に実行した。各要求の生成4トークンは初回と一致した。初回の検証用ジョブではEOSで生成が1トークンで終了したため、比較では `ignore_eos` を有効にした。
- `T=1` は `--arena-gib 30`、BF16 KV、同じ入力でアダプタあり（`job-20261202T164918Z-dfbd1d7e`）となし（`job-20261202T171935Z-cc2c31ba`）を比較した。F32 logits 15,892,480 バイトは `cmp` で一致し、SHA256 はともに `a6649971fd9cebe00a98a8f712528c89bcfdb5806cbfb34f884d426b0d92054b` だった。生成 ID は `60,271,550`、実行用ワークスペースは 0.44 GiB、KV 予約量は 16,106,913,792 バイトで一致した。アダプタなしの初回はモデル読み込みとメモリ計画中に900秒の上限に達したため、上限を延ばして再実行した。
