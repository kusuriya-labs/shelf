# GPU-MCU の形式検証（Lean 4 Stage A / Stage B / Stage C）

`formal/gpu_mcu/` では、GPU-MCU 実行基盤の安全契約を `lean-toolchain` に固定した Lean 4 v4.36.0 と同梱ライブラリ（`Init` / `Std` / `Lean.Data.Json`）のみで機械証明する。Mathlib や GPU は不要で、CPU のみで検証できる。

Stage A は AQL リング、完了番号の周回、協調起動の容量、連鎖カウンタと引数領域を扱う。Stage B は、ホストの介入なしで動く P2P 分散バリア、複数リクエストの同時デコード、WGP 内の制約付きサンプリングをモデル化する。Stage C は、永続 `GpuMcuFsm` の起動・再利用・停止・制御/ワーカー両キューの AQL バリア完了後の解放、`poisoned_` 状態の吸収性、原子的常駐数 `active_fsms` の単一減算、非ゼロ 32-bit 世代番号周回をモデル化する。

`shelf-mcu-cert` は入力した計画や実行トレースを検査する。`verify` と `verify-batch` は `checkPlan` を呼ぶ。Stage B の各コマンドは `checkStageB` を通じて `checkP2pPlan`、`checkMultiReqPlan`、`checkSamplingPlan` のいずれかを呼ぶ。Stage C の `check-fsm-lifecycle` は `checkStageC` を通じて `checkFsmLifecycleTrace` を呼び、受理した実行トレースが永続 FSM ライフサイクル契約を満たすことを `checkStageC_sound` が保証する。`constants` は ABI とモデルの定数を JSON で出力する。

## 実行手順

以下はすべてリポジトリのルートから実行する。`lake` と `lean` は PATH に追加しておく。

```bash
(cd formal/gpu_mcu && lake clean && lake build)
python3 tools/check_lean_hygiene.py --axioms --verbose
(cd formal/gpu_mcu && lake exe shelf-mcu-cert codegen --check)
cert=formal/gpu_mcu/.lake/build/bin/shelf-mcu-cert
"$cert" constants
"$cert" verify formal/gpu_mcu/fixtures/qwen4_35b_mtp_k2_valid.json
"$cert" verify-batch formal/gpu_mcu/fixtures/qwen4_35b_mtp_*.json
"$cert" verify - < formal/gpu_mcu/fixtures/qwen4_35b_mtp_k3_valid.json
"$cert" verify formal/gpu_mcu/fixtures/qwen4_35b_mtp_k4_valid.json
"$cert" check-p2p formal/gpu_mcu/fixtures/p2p_tp2_valid.json
"$cert" check-p2p formal/gpu_mcu/fixtures/p2p_tp4_valid.json
"$cert" check-multireq formal/gpu_mcu/fixtures/multireq_c4_valid.json
"$cert" check-sampling formal/gpu_mcu/fixtures/inwgp_sampling_valid.json
"$cert" check-fsm-lifecycle formal/gpu_mcu/fixtures/fsm_lifecycle_reuse_valid.json
"$cert" check-fsm-lifecycle formal/gpu_mcu/fixtures/fsm_lifecycle_poisoned_valid.json
pytest tests/unit/test_gpu_mcu_lean_verify.py
```

各検証コマンドは受理時に標準出力へ `VERIFIED`（Stage B は `VERIFIED_P2P` / `VERIFIED_MULTIREQ` / `VERIFIED_SAMPLING`、Stage C は `VERIFIED_FSM_LIFECYCLE`）を出し、終了コード 0 を返す。契約違反は標準エラーへ `REJECTED` を出して 1、引数、読み込み、JSON 構文、スキーマのエラーは 2 を返す。`verify-batch` は指定順に各入力を検査し、最大の終了コードを返す。

## Stage A の入力（`verify` / `verify-batch`）

[K=4 の正例](../../formal/gpu_mcu/fixtures/qwen4_35b_mtp_k4_valid.json) は、隔離した 31 WGP で 124 CTA を使い、ドラフト 4 個と 5 行の検証を 1 ラウンド分に展開した計画である。共有 WGP での 128 CTA の常駐可否は HSACO の静的検査で、実行時の早期終了と乱数位置は別途テストで確認する。

[正例](../../formal/gpu_mcu/fixtures/qwen4_35b_mtp_k2_valid.json)は手作りの検証用データである。各コマンドでファイル名に `-` を指定すると標準入力を読む。`verify --plan <path>` も使用できる。ファイルと標準入力に共通で、上限は 16 MiB、文字コードは UTF-8。オブジェクトのキーは重複不可で、未知のフィールドも拒否する。整数は符号、小数部、指数のない 20 桁以内の十進表記に限る。

| 必須フィールド | 条件 |
|---|---|
| `ring_cap`, `queue_ahead_depth` | `1 ≤ queue_ahead_depth ≤ ring_cap < 2^32`。JSON には解決済みの深さを指定する。 |
| `total_wgps`, `mcu_wgps`, `max_coop_per_wgp` | `0 < mcu_wgps < total_wgps`。WGP 当たりの常駐上限は正。総 CU 数、常駐上限、ワーカー容量は各 32 ビットに収める。 |
| `kernarg_slot_stride` | 正の 16 バイト倍数。最大スロット数を掛けたバイト数が 64 ビットに収まること。連鎖使用時は 416 バイト以上。 |
| `nodes` | 実行順の配列で 1～16384 件。`end` は末尾の 1 件だけ。 |

各ノードには `kind`、真偽値の `barrier`、`chain_capable`、`coop_launch`、自然数の `grid_blocks`、`kernarg_bytes` が必要。任意の文字列 `name` は表示用で、識別子として使わない。同じディスパッチを繰り返してもよい。

- `dispatch` と同期処理を伴う `sync_chain` はディスパッチとして扱う。ブロック数は 1～4294967295。協調起動時はワーカー容量以下とする。
- `wait`、`wait_chain`、`in_wgp`、`end` はブロック数と引数サイズを 0、`barrier` を真、ほかのフラグを偽とする。`wait` は有効なディスパッチを消費し、`in_wgp` でも通常の待機対象を解除する。`wait_chain` には先行する連鎖加算が必要。
- 単一レーンかつ通常のバリア設定を想定する。`chain_capable` は行数や強制バリアなどを解決した後に実際にカウンタへ加算するディスパッチを示す。`barrier=false` は自ノードが連鎖対象で、先行する連鎖状態が有効な場合だけ許す。先頭、通常の `wait` 直後、非連鎖ディスパッチ直後では許さない。
- `kernarg_bytes` はメタデータ追加前の引数セグメント長。上限は 384 バイトで、16 バイトに切り上げてさらに 16 バイト加えた領域がスロットに収まること。プラン中に連鎖があれば、非連鎖を含む全ディスパッチでこの領域を 384 バイト以内に収め、`McuChainRec` の区間 `[384, 416)` を空ける。

## Stage B の入力

Stage A と同じ文字コード、サイズ上限、十進表記、キーの重複・未知フィールドの禁止が適用される。以下の正例にある全フィールドは、機能の有効・無効を問わず必須である。フラグには JSON の真偽値を使う。整数は配列要素も含めて符号なし 32 ビットで、`barrier_epochs`、各バッファの基点とサイズ、`seq_id` だけが符号なし 64 ビットである。型やビット幅の違反は終了コード 2、以下の契約違反は 1 になる。

### 分散バリア（`check-p2p`）

[TP=2 の正例](../../formal/gpu_mcu/fixtures/p2p_tp2_valid.json)と [TP=4 の正例](../../formal/gpu_mcu/fixtures/p2p_tp4_valid.json)を参照。

- `tp_ranks` は 2 または 4。`rank_ids` は 0 から `tp_ranks - 1` までを重複なく一度ずつ含む。
- `epoch_bits` は 32 または 64。`1 ≤ barrier_epochs < 2^(epoch_bits - 1)` とし、`timeout_poll_limit` は正とする。
- `local_branch_buf_base` と `p2p_comm_buf_base` から始まる半開区間の長さを、それぞれ `local_branch_buf_bytes` と `p2p_comm_buf_bytes` で指定する。両方の長さが正で、基点と長さの和はそれぞれ `2^64` 未満、両区間は重複しないこと。
- `p2p_buffer_slots` は `overlap_enabled=true` なら 2 以上、偽なら 1 以上で、通信領域のバイト数以下とする。各スロットの実データが収まること、単一スロットを使う場合に再利用前の読み取りが完了することは呼び出し側が保証する。

### 複数リクエスト（`check-multireq`）

[4 リクエストの正例](../../formal/gpu_mcu/fixtures/multireq_c4_valid.json)では 4 スロットから計 16 行を処理する。

- `1 ≤ capacity ≤ 16`、`slots` の長さは `capacity`、`output_ring_cap` は正とする。`active_mask` のビット i は `slots[i].active` と一致し、上位の未使用ビットは 0 とする。
- 有効なスロットの `active_rows` は正で、合計は `max_batch_rows` 以下、`max_batch_rows` は 1～64。合計 0 は拒否する。無効なスロットは行数 0、`kv_pages` は空とし、それ以外の識別子は参照しない。
- 有効なスロット間で `seq_id`、`gdn_state_slot`、`output_ring_slot` はそれぞれ一意とする。後者二つはそれぞれ `max_gdn_slots`、`max_output_slots` 未満とし、`output_ring_pos < output_ring_cap` とする。平坦化した書き込み位置は 64 ビットに収める。
- 有効な各スロットの `kv_pages` は重複のない配列で、全要素は `max_kv_pages` 未満とし、`kv_write_page` を含める。スロット間のページ共有は許さない。
- `0 < mcu_wgps < total_wgps ≤ 32`、`1 ≤ max_coop_per_wgp ≤ 4`。使用する `worker_wgps_used` は正で残りの WGP 数以下、`worker_cus_used` はその 2 倍。`worker_grid_blocks` は正で、`coop_launch=true` なら `worker_wgps_used × max_coop_per_wgp` 以下とする。出力の `coop_blocks` の分母は区画全体の容量を示す。

#### Qwen4-35B-A3B のバッチデコード

`SHELF_MCU_BATCH_DECODE=1` のとき、単一 GPU の 2～16 リクエストを各 1 行ずつ処理する。`SHELF_MCU_BATCH_DECODE_MIN_ROWS=1` で 1 件も対象にできる。Prefill、Verify、TP、動的 MoE との併用は対象外とする。GPU-MCU の MTP と同時に設定できるが、両方の制御ループを同一の Executor で同時に常駐させない。制御用の 1 WGP は連続するデコード中に限って再利用する。対象外のバッチではグラフを選ぶ前に制御処理を停止し、通常の協調カーネルへの切り替え時にも停止を確認する。キャンセル、エラー、各リクエストの終了、Executor の終了でも解放する。既定ではワーカーは 31 WGP で 124 ブロックを常駐させる。標準の 128 ブロックの実行と HIP Graph の再生に制御用 WGP を持ち越さない。

共有 WGP の 128 ブロック版バッチデコードは、検証用カーネルとソースを共有する。
通常のデコード行には兄弟候補がないため、QSA のツリー末端用処理は検証用のイメージだけに組み込む。

単一 GPU の Qwen4-35B-A3B で `SHELF_MCU_SHARED_WGP=1` を指定すると、GPU-MCU バッチデコードと MTP は制御用の 1 WGP を含む全 32 WGP にワーカーを配置できる。制御用 CTA の起動待ちと停止を区別し、デバイスが初期化後に公開する `started=1` をホストが確認してから実行要求を送る。制御用 CTA やワーカーを再作成するときも同じ順序を守る。

共有の可否は埋め込み HSACO の各シンボルについて検査する。256 スレッドは SIMD 当たり 2 ウェーブを使う。制御側の動的 LDS 2 KiB を加えてから LDS を 1 KiB、VGPR を 24 個単位で切り上げる。SIMD 当たり 16 ウェーブ・VGPR 1536 個、WGP 当たり LDS 128 KiB から常駐分を引き、各資源の残量と HIP の常駐数の最小値を取る。さらに専用 WGP は最大 5、同居 WGP は最大 3 ブロックに制限する。したがって 5 ブロック構成の上限は 158、4 ブロック構成は 127 である。これは起動判定の保守的な上限であり、実際の配置を指定するものではない。

128 ブロックを許可できなければ 1 WGP を隔離する。バッチデコードでは 124 ブロックの専用カーネルを再検査する。単発の MTP は 128 ブロックを維持するため、隔離後の容量も不足する場合は起動を拒否する。Lean の具体例は有効な資源属性と制御側の LDS 18 KiB を仮定し、両構成の許可と拒否の境界を検査する。

ホストは予約済みのページ表と世代付きハンドルを検査する。GDN、QSA、PLE と出力リングは同じ物理スロットを使い、リングの書き込み位置は世代が変わると初期化する。スロット番号が 16 以上、リング形式の KV、共有ページを含む場合は標準経路に戻る。EOS・長さ上限・キャンセルによる実際の解放はスケジューラーが担当する。Lean の検証対象は入力計画であり、デバイス上のメモリアクセスやスケジューラーの実装は実機試験で検査する。

Attention、GDN の主要射影と MoE の積和には固定 4・5・6 bpw の EXL3 を要求する。半ビット、ブロックごとの混合レート、未対応の形式は制御カーネルの起動前に除外する。埋め込み、ルーター、GDN の補助射影、ハイパーコネクション、PLE は各演算が対応する BF16 や INT8-W32 も使える。サンプル ID だけが必要な貪欲生成では、1～16 行に対する 6 bpw の出力層と Bit3 HeadScreen の組み合わせ（5～16 行は WMMA を使い、再評価する語彙ブロック数の上限は 1,024）、または 1～16 行に対する INT8-W32 出力層（1～4 行はスカラ経路、5～16 行で hidden が 256 の倍数かつ語彙ブロック数 32 以上は WMMA 経路）を GPU-MCU に連結できる。それ以外の出力は通常の HIP 経路で処理する。本体メガカーネルは 1～4 行用の軽量経路（1～2 行は dot 積、3～4 行は WMMA）と 5～16 行用の 16 行 WMMA 経路を分離し、共有時は 2～16 行で 128 ブロックを使う。1 行では全 32 WGP を使える状態のまま、隔離時と同じ 124 ブロックのカーネルで計算順をそろえる。RotG4 の 1 行専用カーネルは通常の単一要求デコードと同じスカラー演算で KV ヘッドごとに 64 分割し、62 CTA のうち先頭の 2 CTA が 2 分割ずつ処理する。常駐容量は各グリッドで確認し、到着数と世代のカウンターも別々に保持する。隔離時は全行数で 124 ブロックを使う。

ホストは GPU-MCU が有効で複数歩の実行条件を満たす場合に限り、連続生成の作業領域を初期化する。連続生成の上限は `SHELF_MCU_BATCH_BURST`（1～32、既定 16）で指定する。待機要求、プレフィックスキャッシュ、階層 KV、投機、トークン制約などがある場合は 1 歩に戻す。全行の残り生成数と系列長、空きページ数、Banker の安全性に合わせて予約を縮める。どれかの行が EOS、生成上限、予約の末尾に達したら全行を止める。ホストは完了通知を取得し、実行歩数に合わせて未使用ページを返し、PLE 履歴に入力済みトークンだけを加える。キャンセルは同期的な `step()` の間で受け付ける。

INT8-W32 のブロック数は実機の常駐上限から後続の 1 ブロックを引き、最大 216 とする。HeadScreen は選択、重複排除、最終処理の分を確保し、再評価が同時に常駐できない場合は AQL バリアで区切る。候補数の上限が 1,024 を超える設定では出力層を通常の HIP 経路で処理する。全候補が非有限値の行ではエラーで停止する。

`test_gpu_mcu_multireq_cpu --dump-plans <ディレクトリ>` は、初期状態、EOS 解放、圧縮、再利用の各計画を出力する。出力先を事前に作成し、各 JSON を `shelf-mcu-cert check-multireq` に渡す。

#### Qwen4-35B-A3B のバッチ MTP

[`SHELF_MCU_BATCH_MTP`](../user/env_vars.md) は統一ポリシー [`SHELF_MCU`](../user/env_vars.md) に追従する（ヘッドレス `gfx1201` の `SHELF_MCU=auto` で既定有効、`SHELF_MCU=0`・個別 `SHELF_MCU_BATCH_MTP=0`・画面出力あり／判定不能／`gfx1200` では安全側で無効）。単一 GPU で 1～16 件、各 1～3 候補の同じ長さを使い、検証行を最大 64 行に収める。ドラフトの KV は FP8、出力層はターゲットと共通の 6 bpw EXL3 と Bit3 HeadScreen を使う。貪欲生成に加え、全要求が `temperature > 0` かつ同一の `1 <= top_k <= 64` を使う確率的同質バッチ（`top_p` / `min_p` / `presence_penalty` を含む）にも対応し、既定の投機サンプリングカップリング（`Auto`）でドラフトと検証の Gumbel-Max 乱数を共有する（`presence_penalty` 有効時の検証段は全語彙 6-bit 精査＋16 分割 Top-K を使用する）。異なるドラフト長、`top_k == 0` や `top_k > 64`、混在バッチ（Greedy と確率的生成や異種 `top_k` の混在）、`frequency_penalty` / `repetition_penalty` / `penalty_last_n`、トークン制約、`c<=4` の貪欲生成でオンライン N-gram コピー一致が待機中の場合、階層 KV、未対応の重みや履歴、残り枠の不足時は通常処理に戻る。制御用 WGP を共有できる場合は 128 ブロック、隔離する場合は 124 ブロックの常駐容量を確認する。

各系列の確定済み行を詰めて最初のドラフトに渡し、各系列の最終行から次の候補を生成する。検証側の RMSNorm は標準の検証カーネルと同じ二乗和の計算順を使う。部分受容や EOS では受容済み候補と先頭入力だけを確定する。GDN の再帰状態は直前の確定行の FP32 差分を次の検証の先頭で反映する。継続時は記録先を切り替え、終了時は最終バンクの反映と隠れ状態の退避が終わってからホストに通知する。生成枠、ページ予約または 32 トークンの出力領域に次のラウンドが収まらない場合も全系列を同時に止める。

バッチコンテキストがキューと作業領域を所有する。単一要求の MCU MTP を併用する場合、1 件では単一要求用の経路を優先し、その適用外では通常処理に戻る。2 件以上では単一要求用の制御カーネルと AR の停止を確認してからバッチ MTP を開始する。単一要求に戻る前にもバッチ側の制御カーネルを停止し、ワーカーキューのバリア完了を待つ。単一要求用の制御キューとコードは停止中も保持する。バッチ用の制御カーネルは連続実行中だけ再利用し、停止後は制御キューを作り直す。再開時は完了記録と信号を初期化し、開始信号の世代番号は前回から進める。事前充填やウォームアップ、他の処理が待機中なら 1 ラウンドでホストへ戻り、バースト上限によって新しい系列の参加時点が変わるのを防ぐ。新規要求の受け入れ、系列解放、通常処理への切り替えでは制御カーネルの停止を確認する。これにより、同期呼び出しの間にキャンセル、事前充填、AR への移行を行える。検証に失敗した行は確定せず、書き込み後の異常では対象系列の再利用を禁止する。起動前に重みと正規化・畳み込み用パラメーターの型と要素数、系列ごとの KV・GDN・QSA・PLE 領域を検査する。RotG4 と BF16 の検証では標準の並列 QSA インデクサーと同じタイル分割を使う。RotG4 は低 VGPR の WMMA、FP8 は専用の KV 読み書きを使う。終了時と制御エラー時は制御カーネルの停止後にワーカーキューへ AQL バリアを投入し、完了信号を確認してから作業領域を解放する。5 秒以内に完了を確認できない場合は、信号と作業領域を保持したままエラーを返す。

### WGP 内サンプリング（`check-sampling`）

[正例](../../formal/gpu_mcu/fixtures/inwgp_sampling_valid.json)では、4 状態と 3 トークンクラスの DFA を検査する。

- `1 ≤ lds_budget_bytes ≤ 131072`。履歴とペナルティ表に `4 × (history_ring_len + penalty_table_entries)` バイトを割り当て、`scratch_bytes` を加える。`dfa_enabled` と `in_wgp_execution_allowed` がともに真の場合は `dfa_table_bytes` も加え、合計を予算内に収める。
- `presence_penalty_finite=true` かつ `presence_penalty_abs_milli ≤ 2000`。`dry_enabled=true` の場合は `history_ring_len > 0`、`dry_penalty_finite=true`、`dry_max_match_len ≤ history_ring_len`、`dry_penalty_cap_milli < 2^31` を要求する。
- `host_fallback_enabled` と `in_wgp_execution_allowed` の少なくとも一方を真とする。`unsupported_constraints=true` の場合はホストだけを許す。DFA を有効にする場合は、候補がなくなったときに備えて必ずホストへの退避を許す。
- DFA が有効なら状態数 `S = dfa_num_states`、クラス数 `C = dfa_num_token_classes` は正で、`dfa_start_state < S`。`dfa_transitions` は長さ `S × C` の配列で、添字は `state × C + class`。各値は遷移禁止を表す `null` または `S` 未満の状態番号とする。
- モデルでは禁止を含む各遷移に 4 バイトを確保し、`4 × S × C ≤ dfa_table_bytes` とする。WGP 内で実行する場合はさらに `dfa_table_bytes ≤ dfa_max_table_bytes` が必要。ホスト専用でも表の形と遷移先を検査する。DFA が無効なら両次元、開始状態、表の使用バイト数は 0、遷移配列は空とする。容量の上限値は残してよい。

## Stage C の入力（永続 FSM ライフサイクル `check-fsm-lifecycle`）

[再利用＋正常解放の正例](../../formal/gpu_mcu/fixtures/fsm_lifecycle_reuse_valid.json)と[タイムアウト後 `poisoned` 吸収の正例](../../formal/gpu_mcu/fixtures/fsm_lifecycle_poisoned_valid.json)を参照。Stage A/B と同じ UTF-8、16 MiB 上限、厳格十進整数、重複キー・未知フィールド禁止を適用する。

- 必須トップレベルフィールドは `base_active_fsms`（`base_active_fsms + 1 < 2^32`）、`initial_generation`（符号なし 32 ビット、`0` なら `init` で `1` を採用）、`events`（1 件以上の配列）。
- 各イベントは `action`、`observed_active_fsms`（uint32）、`observed_aql_create_count`（uint64）、`observed_generation`（uint32）、`observed_gpu_resources_held`（bool）を持つ。
- 状態遷移は `Uninitialized → InitializedIdle → Starting → Running → StopRequested → CtaStopped → CtrlBarrierDone → WorkerBarrierDone → InitializedIdle`（再利用）および `InitializedIdle → Destroyed`（`free_gpu_resources`）を強制する。タイムアウト系イベントで `Poisoned` に遷移した後は、再起動・再利用・資源解放を含む一切のアクションを拒否し、`gpu_resources_held=true` を保持させる。
- 早期解放（両キュー AQL バリア完了前または `Poisoned` 中の `free_gpu_resources`）、`active_fsms` の二重減算・不一致、初期化後の世代番号 `0`、2 回目の `init` / `aql_create` はすべて終了コード 1 (`REJECTED`) で拒否する。

## Proof-to-Code の単一ソース

`ShelfMcu/VerifiedControlPlane.lean` の型付き式を `Expr.eval` が Lean の `UInt32`、`UInt64`、`Bool` で評価し、`Codegen.cpp` が同じ式を C++/HIP に変換する。AQL の使用数は 64 ビットの符号なし差で求める。空き判定と通知の上限は別々に扱う。P2P と AQL のスロット数が 0 なら添字関数は 0 を返す。これは不正な構成でのアクセスを許可するものではない。引数領域の自然数モデルとの一致は、実際のメタデータに格納できる 32 ビットのサイズについて証明する。

FSM の遷移表は完全な状態遷移からフェーズだけを取り出したものである。成功するすべての遷移が表に含まれ、表の各遷移に対応する状態が存在する。ホストの `GpuMcuFsm::start` は起動の可否をこの表で判定する。資源の保持、常駐数、バリアの通過などの条件はフェーズだけでは判定できない。世代更新は起動判定から独立している。

仕様を変更するときは次の順で再生成して差分を確認する。通常の検査では `--check` だけを使う。

```bash
(cd formal/gpu_mcu && lake exe shelf-mcu-cert codegen)
(cd formal/gpu_mcu && lake exe shelf-mcu-cert codegen --check)
```

生成先の `include/shelf/components/gpu_mcu/generated/verified_control_plane.h`、`include/shelf/components/gpu_mcu/generated/verified_sync_ops.h`、および `formal/gpu_mcu/generated/verified_isa_contracts.json`（スキーマ v1）の 3 成果物は Git で管理する。ヘッダ先頭および契約 JSON の `source_sha256` に生成に使う全 Lean ソースの SHA-256 を記録し、`shelf-mcu-cert codegen --check` で 3 ファイル一括の全バイト照合を行う。

`verified_sync_ops.h`（`namespace shelf::runtime::gpu_mcu::verified::sync`）は、層 1 効果付き命令列 IR（`SyncIr`・`MemScopeContract`・`AqlProtocolSafety`・`SlotReuseSafety`・`P2pProtocolSafety`・`ShutdownBridge`）から生成される AQL パケット発行・32-bit `dw0` `Release(System)`・`write_index` `Release(System)`・`s_wait_storecnt 0`＋64-bit `Relaxed(System)` HW Doorbell・停止用 `BARRIER_AND` 発行・RDNA4 スカラーキャッシュ無効化（`s_dcache_inv`＋`s_wait_kmcnt 0x0`）・P2P システムスコープ送受信／32・64-bit 周回耐性世代待機／アボート伝播・ホスト側永続 FSM 停止ハンドシェイクの単一ソースである。`verified_isa_contracts.json` は層 2 の `scripts/check_mcu_hsaco_static_safety.py` が直接読み込み、ビルド済み `gfx1201`/`gfx1200` 逆アセンブリに対して規則 S1〜S4（P2P `SCOPE_SYS` 維持、AQL プロデューサ順序、`s_dcache_inv`＋`s_wait_kmcnt 0x0` 対、ソース定数混用・契約鮮度）を裏取りする。

生成器、C++ の関数宣言、コンパイラ、実機での実行は Lean の証明の対象外である。ABI の静的検査、境界値テスト、3 成果物の改変検出、HSACO/ELF の層 2 ISA 静的検査を併用する。

生成器は `CommitSpec` の発行列、`P2pSyncSpec` の送信バリアとアボート伝播、`ShutdownSpec` の停止要求と停止確認を C++/HIP に変換する。受信ループやキュー操作の組み合わせは呼び出し側が実装する。IR では送信側の SYSTEM Release と CTA バリア、フラグ公開、アボート監視付き SYSTEM Acquire、受信側の CTA バリアと SYSTEM Acquire フェンス、読取、再利用前の CTA バリアの順を要求する。単調な世代カウンターの到達条件は、符号なし差が半周未満であること。4 スロットのペイロードと再生時に 0 へ戻すフラグは、指定世代との完全一致を要求する。

停止時の制御キューとワーカーキューは同じ FSM の生産側と消費側を表す。各キューの完了観測は、完了シグナルと読み取り位置の両方を確認したという抽象事象である。ストリーム起動では制御キューの代わりにストリーム完了を確認する。IR は実アドレスや複数 GPU のランク間での同時停止を証明しない。起動待ち期限を過ぎた場合も停止要求と両方の排出確認が可能なら解放できるが再起動はできない。停止または排出のタイムアウトでは資源を保持する。

## 検証証明書

追跡ファイルが HEAD と一致する状態で、対象コミットから単一アーキテクチャの Release ビルドを完了してから実行する。アーキテクチャごとにビルドディレクトリを分ける。

```bash
python3 tools/generate_mcu_verification_manifest.py --build-dir build-gfx1201 --arch gfx1201
python3 tools/generate_mcu_verification_manifest.py --build-dir build-gfx1200 --arch gfx1200
python3 tools/generate_mcu_verification_manifest.py --verify --build-dir build-gfx1201 --arch gfx1201
python3 tools/generate_mcu_verification_manifest.py --verify --build-dir build-gfx1200 --arch gfx1200
```

各ビルドディレクトリの `verification_manifest.json`（スキーマ v2）はビルド成果物として保存し、Git では追跡しない。通常の CTest は保存済みの証明書に依存しない。証明書には HEAD、アーキテクチャ、Lean のツールチェーンとソース、3 件の生成成果物（`verified_control_plane.h`・`verified_sync_ops.h`・`verified_isa_contracts.json`）、層 1・層 2 契約検査の状態、CMake の `gpu_mcu_images.txt` に列挙した HSACO の SHA-256、各検査の結果を記録する。別のコミットやビルドに対しては生成し直す。

`--verify` は HEAD とファイルを照合し、Lean のビルド、公理監査、生成ヘッダの照合、スピル・Waterfall・HSACO の静的検査を再実行して証明書全体を比較する。`--verify --quick` は自己ハッシュ、HEAD、対象ファイルと生成ヘッダを照合する。検査結果の再計算は省くため、公開判定には完全検証を使う。`certificate_sha256` は自己ハッシュであり、発行元の認証や、ソースからの再現ビルドを保証しない。

## 証明の範囲

| モジュール | 公開定理数 | 主な保証 |
|---|---:|---|
| `Constants` | 5 | 引数領域の境界とレコードの整列、Stage B 共通上限・P2P 半周定数。 |
| `AqlRingSafety` | 16 | `ringStep_preserves_wellFormed`、`ring_global_progress`、停止観測後の書き込み禁止、終了後の未通知 Doorbell ゼロの保存、任意周回（`4096`/`8192` 等）でのリングスロット非衝突（`ring_slot_no_collision_across_wrap`）、停止後の退役から導く未通知数ゼロと再開後の全到達状態の健全性（`restart_after_host_drain_wellFormed`）。 |
| `WraparoundArith` | 8 | 32 ビットの非零差が 1 周未満なら不一致を検出できる。64 ビットの `mcu_chain_pending` は符号なし差の最上位ビットで、差が半周ちょうどなら未達と判定する。 |
| `CuPartitionCoop` | 11 | CU 数の保存、R9700 の既定マスクの排他性、隔離および共有 WGP モードの協調起動容量判定（31×4=124、31×5+3=158、31×4+3=127）。 |
| `P2pBarrierSafety` | 22 | 世代差の保存、32・64 ビットの到達判定と論理世代の一致、前進可能性、領域の分離、アボート後の停止、`checkP2pPlan_sound`。 |
| `MultiReqSlotSafety` | 22 | スロット間の分離、二重解放の拒否、解放・圧縮・再利用時の生存スロットの保存、R9700 のワーカー上限（`c=4`/`c=16`）、`checkMultiReqPlan_sound`。 |
| `InWgpSamplingSafety` | 16 | LDS と遷移表の境界、有限候補の保存、DFA の遷移先と候補の検査、ホストへの退避、`checkSamplingPlan_sound`。 |
| `PersistentFsmLifecycle` | 24 | 早期解放禁止（No UAF）、`Poisoned` 吸収性と資源保持、`active_fsms` 単一減算・非負不変条件、非ゼロ 32-bit 世代周回、再利用時 AQL 再確保ゼロ、停止→制御/ワーカー AQL バリア順序、`checkFsmLifecycleTrace_sound`。 |
| `PlanAndAbiChecker` | 11 | Stage A の `checkPlan_sound`、連鎖カウンタの保存、Stage B の `checkStageB_sound`、Stage C の `checkStageC_sound`。 |
| `VerifiedControlPlane` | 15 | AQL の空き容量と周回境界、引数領域、P2P 世代判定、非ゼロ世代、FSM の遷移表と状態モデルの対応。 |
| `Codegen` | 3 | RDNA4 の AQL 公開列・P2P 送信可視化／アボート列・ホスト停止ハンドシェイク列のローワリング形状固定。 |
| `SyncIr` | 5 | 層 1 効果付き命令列 IR（`Actor`・`MemScope`・`MemOrder`・`ProtoState`・`execStmt`/`execProg`）の基本性質と最小スコープ対称性。 |
| `MemScopeContract` | 11 | Peer GPU・MCU/CP/Host 境界の `System` スコープ必須（`cross_gpu_requires_system_scope`・`mcu_cp_host_requires_system_scope`）、Clang/HIP マクロ体系分離健全性（`codegen_scope_macro_sound`）、降格反例拒否。 |
| `AqlProtocolSafety` | 14 | 未初期化起動禁止（`aql_no_uninitialized_launch`）、先行 Doorbell 禁止（`aql_no_premature_doorbell`）、未通知 `done` 禁止（`aql_no_unnotified_done`）、承認済み RDNA4 32-bit `dw0`＋`s_wait_storecnt 0`＋64-bit `Relaxed(System)` Doorbell および停止 `BARRIER_AND` 発行健全性、反例拒否。 |
| `SlotReuseSafety` | 12 | Acquire 観測前の `kernarg` 上書き禁止（`no_kernarg_overwrite_before_acquire`）、空き未確認スロット再利用禁止、P2P 受信・再利用順序、`s_dcache_inv` 前のスカラーロード拒否、連続再利用サイクル健全性。 |
| `P2pProtocolSafety` | 21 | 32/64-bit 周回耐性世代到達判定の `P2pBarrierSafety` 橋渡し、ペイロード `Release(System)`＋`ctaBarrier` 後のフラグ公開、アボート監視必須待機（`p2p_poll_always_abort_guarded`）、受信前観測・再利用前還元バリア必須（`no_p2p_read_before_peer_acquire`・`no_p2p_reuse_before_reduce_barrier`）、アボート伝播吸収性と有限収束接続、反例拒否。 |
| `ShutdownBridge` | 16 | `SyncIr` と `PersistentFsmLifecycle.fsmStepAt` の結合一貫性保存、両キュー AQL バリア完了後の解放必須（`shutdown_requires_both_aql_barriers`）、停止順序強制、タイムアウト時 `poisoned` 吸収と GPU 資源保持、GPU 停止バリア・ホストフォールバック両経路の健全性と反例拒否。 |

`p2p_forward_step_exists` は、世代がそろっていない場合も含め、健全な未アボート状態では少なくとも一つの通常遷移が可能であることを示す。全ランクが同じ世代なら、ランク数を R として高々 4R ステップで次世代へ進む経路が存在する。モデルでは最初のアボートが全ランクに見えた時点から停止処理を優先する。`p2p_abort_all_paths_bounded` と `p2p_abort_terminal_iff` により、その後のどの経路も高々 R − 1 ステップで、終端では全ランクが停止する。ポーリングの回数とモデルのステップ数は別であり、フラグの伝播や実機でのタイムアウト発火は仮定する。

スロットの解放と再利用は現在の添字に対する操作である。再利用前の遅延通知を識別する世代管理は扱わない。再挿入時には 64 行の上限を検査し、起動前には計画ごとの `max_batch_rows` も検査する。ロジットの有限値は任意精度整数で表し、IEEE 754 の丸めや桁あふれは扱わない。DFA のステップは文法上の許可集合と実際に選択できる候補の共通部分から選ぶ。共通部分が空ならトークンを出さずホストに戻す。CLI は表と退避設定を検査し、実行時のロジットは入力しない。

リングモデルは `micro_fsm_run_once.h` の通知判定と `micro_fsm_kernarg.h` の空き待ち判定を分ける。実装で深さ 0 は `max(1, ring_cap - 1)` を意味する。空き待ち側はさらに容量で上限を切る。ホスト側の検査を外して深さ 128、容量 64 とすると、未通知 64 件で満杯でも通知されない反例が成立する。進行性は通知をまとめるモードで読み取り位置を更新した時点から次の操作が可能という性質である。読み書き位置は自然数で表し、停止はプロデューサが停止を観測した時点とする。

## 監査と信頼境界

`lake build` では `ShelfMcu/AxiomAudit.lean` が読み込んだ証明モジュールの宣言を列挙し、非公開定理や自動生成された補題も含めて `Lean.collectAxioms` を実行する。許可公理は `propext`、`Classical.choice`、`Quot.sound` のみ。`--axioms` は再ビルド後、`Main` を含む全モジュールで監査を再実行し、ソース上の公開定理 232 件を `#print axioms` で個別に照合する。

Lean のカーネルと許可公理が証明の信頼基盤である。CLI の判定にはコンパイラ、ランタイム、JSON から各仕様構造体への変換も関わる。入力した機器構成や実効フラグが実機と一致すること、各ブロックがちょうど 1 回完了を通知すること、有限性の申告が実際の値と一致することは仮定する。C++ 全体との同値性、分岐や複数レーン、完了スロットの識別、実アドレスや HSACO、GPU のメモリ順序、スケジューリングや実行完了時間は検証範囲外である。

CPU 必須テスト `test_gpu_mcu_lean_static` は禁止構文と `unsafe`、`implemented_by`、`extern` の混入を検査し、公開定理数も照合する。C++ と照合する Lean 定数は GPU-MCU の 8 件、P2P の半周境界とランク上限、正負のペナルティ上限から求めた絶対値の計 11 件である。32 WGP、既定のワーカー 62 CU、協調起動 124 ブロック、LDS 128 KiB は R9700 向けモデルの条件である。16 スロットと `kMaxBatchRows = 64` は Stage B の検証上限である。

`lake` と `lean` の両方が CMake 構成時に見つかる場合に限り、`test_gpu_mcu_lean_verify`、`test_verified_control_plane_codegen`、`test_verified_control_plane_drift`（CPU・必須・formal）を追加する。証明書の一時生成と改変拒否は Lean がない環境でも `test_mcu_verification_manifest_unit` で検査する。単独実行には次のコマンドを使う。

```bash
python3 tests/unit/test_gpu_mcu_lean_verify.py --static-only
python3 tests/unit/test_gpu_mcu_lean_verify.py --require-lake
```
