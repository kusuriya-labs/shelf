# MTP speculative decoding

checkpoint の MTP block（`mtp.*`）を drafter として使う compute / serve 経路である。
DFlash2 とは排他的で、`--mtp` を指定したときだけ有効になる。

MTP block は checkpoint が `mtp.*` として持つ tensor から作り、dense model、Qwen4Exp で
load / lower / 実行できる。MTP block を持たない checkpoint で `--mtp` を指定すると
`LoadedModel::mtp_drafter_input` が `unsupported` を返す。dense model は
`--tensor-parallel 2` と併用できる。`--dump-logits` との併用は起動時に拒否する。

## 自律ドラフトの共有メモリ

Qwen4-35B の FP8 ドラフトでは、部分 RoPE で他の Wave の値を読み終えてから、同じ LDS 領域を K/V の絶対値最大値の集約に使う。CTA 内の全 Wave がこの境界で同期する。同じ CTA が次のヘッドを処理する場合は、スケールの読み出し後にも同期する。

## ドラフトの語彙射影と HyperConnection

非分割の MTP では、既定で Target の 3-bit 語彙表を共有する。[環境変数](../user/env_vars.md) で
`SHELF_MTP_DRAFT_HEAD_SCREEN_MODE=bit2` を指定した場合、ドラフトの Executor が初期化時に
専用の表をアリーナに構築する。表を確保できなければ共有可能な 3-bit 表を使う。
ドラフトの区別は Executor の設定から伝え、出力アドレスや呼び出し順に依存しない。
Target での 2-bit 起動は拒否する。提案の変化により、受容数や生成列が変わることがある。

既定の BF16 ドラフトは Target と同じカーネル選択と加算順序を使う。
以下の加算順序が変わる高速化は Bit2 を使うドラフトだけで有効になる。
INT8-W32 の融合読み出しは 1〜16 行に対応する。3〜8 行で出力領域に
FP32 部分和が収まる場合は Split-K を使い、集約の完了後に同じ領域に BF16 の結果を書く。
同期は処理済みタスク数で判定する。Target の加算順序は維持する。
BF16 の上向き射影と混合は 3〜32 行、隠れ次元が 16 の倍数、射影の入力幅が 32 の倍数で
整列条件を満たすときに小バッチ用 WMMA を使う。

## GPU-MCU の単発検証

Qwen4-35B-A3B の対象 Executor は、専用の制御キュー、ワーカーキュー、CU マスク、
実行状態を所有する。MoE も Executor の補助ストリームに対応する実行状態を持つ。
終了時は制御ループを停止してから作業領域を解放する。停止を確認できなければ
使用中の領域を保持し、エラーを返す。

単一 GPU で MCU の動的 MoE が有効な間と、MTP の制御ループが常駐している間は、通常の複数行実行に個別のカーネルを使う。
全ブロックの常駐を前提にする HIP の協調起動は、MCU の制御ループが動作する間に
グリッド全体のバリアを通過できない場合がある。専用 AQL 経路では、共通ヘルパー
`gpu_mcu_select_coop_grid`（`include/shelf/components/gpu_mcu/infrastructure/worker_runtime.h`）が
`gpu_mcu_coop_image_fits()` で埋め込み HSACO の物理資源（VGPR・LDS・同時常駐数）を検証し、
共有 WGP 0 共存が収まり `SHELF_MCU_SHARED_WGP` が有効な場合は全 WGP 共有（R9700 では 128 ブロック）、
収まらない場合または `SHELF_MCU_SHARED_WGP=0` 指定時は制御用 1 WGP を隔離した `N-1` WGP（R9700 では 124 ブロック）を
単一の動的グリッド対応 HSACO に `active_grid` として渡して自動選択する。
カーネル内のグリッド同期と分割計算はすべて `active_grid()`（`gridDim.x`）を参照し、`*_g124` / `*_g128` の二重 HSACO を持たない。
実機テストでは組み込み HSACO ごとに HIP から同時常駐数を取得し、共有 `N`-WGP と隔離 `N-1`-WGP の両方に収まることを確認する。
[常駐容量の検証範囲](gpu_mcu_formal_verification.md#監査と信頼境界)も参照。

検証では HC 活性を BF16 で保持し、線形層と MoE の分割・加算順を通常の 128 ブロック構成に合わせる。
EXL3 の積和では 4 行のときは 16 チャンク、5 行専用の Verify で 5 行をまとめて処理するときは 12 チャンクずつ LDS を再利用する。QSA は行と KV ヘッドの組に CTA を均等に割り当て、
選択済みの最大 512 ブロックと末尾の 1 ブロックを処理する。空の分割は正規化の重みをゼロにする。
自律ドラフトの候補や動的な検証行数が変わると、同じ生成済み接頭辞でも検証する行の組み合わせが変わる。
数値を照合する場合は、候補を含めて各回の入力列と行数をそろえる。

`mcu_mtp_tail` を渡したバッチは HIP Graph を使わない。MCU が処理を引き受けなければ
モデルを実行せず、系列の確定件数をゼロにして呼び出し元に戻す。自律ループの仮入力を
通常経路に渡すと、系列位置を戻しても GDN や畳み込み履歴が先に進むためである。
呼び出し元は仮予約を切り詰め、通常の検証を一度だけ実行する。実行後の異常時には
通常経路で再試行しない。

制約付き検証またはペナルティ付き検証（`presence_penalty` / `frequency_penalty` / `repetition_penalty` / DRY / DFA）では HeadScreen の 3 ビット粗選別・選択・重複除去ノードをスキップし、出力層の全 128 語単位のブロックを非一時ロードで直接再計算する。ペナルティなしの温度付きサンプリング（`temperature > 0` かつペナルティ・DRY・DFA なし）では通常 MTP と同じく HeadScreen の 3 ビット粗選別ロジット＋上位ブロック精製を使う。
各行の連続したロジットに対し、DFA で許可された有限値だけを対象に、反復、存在、頻度、DRY の順に
ペナルティを適用する。O(1) ビット集合のみで完結する条件（`frequency_penalty == 0`、`penalty_last_n == 0`、DRY・DFA なし）では、AQL 経由のマルチ WGP 並列サンプリング段（貪欲＋存在ペナルティ 64 分割、`1 <= top_k <= 128` は 32 分割の局所 Top-K＋WGP 内 32-way マージ、`top_k == 0` は 64 分割の `lmax`/`Z`/4 試行 Gumbel-Max 事前評価）で全 64 CU を使って縮約し、WGP 内で最終決定する。貪欲時は同点では小さい ID を選ぶ。温度付きサンプリング時は `1 <= top_k <= 128` で標準の `sampling_topk_active_row` と同一の Top-K + `top_p` / `min_p` + Gumbel-Max（`attempt=0`）、それ以外では `sampling_sample_row` と同一の棄却サンプリング（最大 32 試行、上限超過時は `SamplingBudgetExceeded` でホストフォールバック）を実行し、各ラウンド終了時に検証行数 `rows` だけ `sample_index` を進める。単一 WGP の計算量上限を超える履歴リング線形走査（例: `top_k == 0` や `top_k > 128` で `penalty_last_n > 0` または `frequency_penalty != 0` が大規模リング走査を要する条件）も実行前にホストフォールバックへ逃がす。反復と頻度は内部 API で指定できる。
また `serve` の `c=1` 自律ループでは `ngram` が有効（または `SHELF_MCU_MTP_NGRAM=1`）な場合にプロンプトおよび生成済み履歴を永続 Shadow N-gram リングへ供給し、同一要求のバースト境界ではリングとコピー状態を GPU 上に保持したまま増分運用し、要求切替・キャンセル・FSM 解放時に確実にリセットする。`SHELF_MCU_MTP_NGRAM` 未設定時に長尺一致（貪欲 8 語・確率 10 語以上で前方 5 語以上継続）を検知した場合はホスト側の多ドラフト Online N-gram 経路（最大 15 ドラフト）へ自動で譲り、一致終了後に GPU-MCU 自律ループへ復帰する。

単一要求の自律ループでは、Shadow の有効化と提案幅の指定を分ける。Shadow 単独では基本 K を上限とし、同じ幅の中で候補を置換する。[拡幅の明示指定](../user/env_vars.md) があるときは、基本 K、Elastic-K、Shadow の各上限の最大値に 1 を加え、隠れ状態、GDN 履歴行数 + 1、QSA・PLE 履歴、バッチ容量、残り位置、16 行の最小値で制限する。この行数で検証用履歴を確保し、検証側でも実際の各履歴の容量を再確認する。拡幅の対象は Greedy に限る。
反復係数は負値に掛け、非負値は係数で割る。存在判定は生成履歴全体のビット集合を使い、
窓を指定した場合と頻度の計算にはリングを使う。履歴・ビット集合のホストステージングは初期化時に固定ホストメモリとして 1 回だけ確保する。投機した接頭辞は受理済みの行だけを加える。
DRY は候補を含めた最長一致長を L とし、L が指定長 A 以上なら
`min(上限, 倍率 × 底^(L-A))` を引く。区切り ID は一致に含めない。

JSON のコンパイラは、各状態からの遷移先の列が同じトークンを一つの分類にまとめる。
文字列のエスケープ、UTF-8、リテラル、数値の途中の状態をトークン境界で保持する。
各状態から受理までの最短距離を遷移表から求め、残りの生成枠を超える遷移を除外する。
終了 ID を許すのは閉じたオブジェクトの後だけである。表の上限を超えたときはホストで選ぶ。
GPU が検証を開始した後に有効な候補がなくなった場合は退避を通知し、
確定済みの行があればそこまでを返す。未確定の検証によって状態が変わった場合は
再実行せずに要求をエラーで終了する。
[Stage B の検査](gpu_mcu_formal_verification.md)は履歴、表、スクラッチの予算を合算する。
実装では履歴と遷移表、語彙分類、全語彙のロジットをデバイスメモリに置き、DRY のハッシュ表と
集約用の作業領域に LDS を使う。

単一 GPU の単発生成では、ドラフターの作成直前にアリーナの使用位置を記録する。
要求終了時はドラフターと系列を解放し、検証用のポインターを保持するグラフを破棄してから
使用位置を戻す。同じ ComputeSession で次の単発要求を処理しても作業領域は累積しない。

自律ループは K=2 または 3 で、ターゲットとドラフト双方の系列上限、空きページ、
ドラフトのリングが線形に使える範囲に収まる分を予約する。1 回の予約は最大 256 行である。
GPU は各回に受理した入力行数に合わせて GDN の差分を確定し、部分受理時には
Conv1D、QSA、PLE の履歴を復元する。ホストは出力数と最終位置を検査し、
確定した入力だけを PLE の履歴に反映する。

単一 GPU の GPU-MCU 実行ポリシーは `include/shelf/components/gpu_mcu/mcu_policy.h` で一元解決する。`SHELF_MCU` の既定値は `auto` であり、`include/shelf/core/gpu/display_output.h` が対象 HIP デバイスの PCI BDF（`hipDeviceGetPCIBusId` が返す `dddd:bb:dd.f`）を `/sys/class/drm/card*/device` シンボリックリンクと厳密照合する。`*-Writeback-*` を除外した非 Writeback コネクタが 1 件以上あり、全件の `enabled` を読み取れて値が `"disabled"`のときに限り `Headless` と判定し、`gfx1201` で `mcu_mtp=2`・`mcu_batch_decode=true`・`mcu_batch_mtp=true`・`mcu_shared_wgp=true` を既定有効化する。画面出力あり（`ConnectedDisplay`）または `/sys/class/drm` 不在・照合不可・空コネクタ等の `Unknown` では安全側で無効化し、起動時に 1 回だけ stderr へ案内を出力する。`SHELF_MCU=1` は画面出力あり GPU でも opt-in で有効化し（警告を 1 回出力、16 WGP ガードは維持）、`SHELF_MCU=0` や不正値は全項目を無効化する。`SHELF_MCU_MTP`・`SHELF_MCU_BATCH_DECODE`・`SHELF_MCU_BATCH_MTP`・`SHELF_MCU_SHARED_WGP` 等の個別環境変数が明示指定された場合は、その項目について個別指定が `SHELF_MCU` に優先する。

貪欲生成のバッチ MTP は、オンライン N-gram の履歴があるスロットごとに、ピン留めしたホスト領域と GPU 上のバンクを割り当てる。初回確保や拡張の前に常駐 FSM を停止する。次のバーストでは、照合器・履歴の世代・系列スロット・同期済み履歴の指紋が一致し、追加トークンが 4 個以下ならバンクを再利用する。履歴をリセットした場合は再構築する。

- 自動設定では 1～4 件で GPU 内の Shadow N-gram を使う。2～4 件すべてで同時に 8 トークン以上（設定した最小一致長がこれより長ければその長さ）の一致と 7 トークン以上の続きがある場合に限り、ホスト側の一括コピーに切り替える。1 件の場合の条件は最小 4 トークン一致と 1 トークンの続きである。
- `SHELF_MCU_BATCH_MTP_NGRAM=1` は履歴のある最大 16 件で GPU 側の照合を有効にする。`0` は無効にする。GPU は全スロットで候補がそろった場合だけ後続のドラフト段を省く。完了したラウンドはコピーのクールダウンに算入する。
- `SHELF_MCU_BATCH_MTP_BURST` の既定値は 8（範囲は 1～16）。他の処理や Prefill、予熱の待ちがあれば 1 ラウンドに短縮する。キャンセルはホストへ戻った時点で処理する。EOS、残りの生成数、系列長、プレフィックスの保存境界、スロットごとの出力上限（32 トークン）に従って停止する。

生 AQL の投入前に `prepare_and_build_aql_packet` で HSACO の引数サイズと必須の隠し引数を検査する。`submit_host_checked` ではキューが確保した 1 スロットの範囲に制限する。連鎖時は `[384, 416)` バイトを `McuChainRec` 用に確保する。常駐セッションではテーブルの件数と引数領域の容量を転送前に、起動メタデータとの重なりを FSM 構成時に検査する。

単一 GPU の GPU-MCU パイプライン（`mcu_mtp_verify.hip`・`mcu_batch_decode.hip`・`mcu_batch_mtp.hip`）は、
共通の `GpuMcuWorkerSubstrate` と `GpuMcuPersistentSession`（`include/shelf/components/gpu_mcu/execution/persistent_session.h`）を通じて
CU 分割・AQL キュー・制御ループ・コマンドテーブル・固定ホストメモリ・単調世代番号を統一管理する。
サーバーの起動時には一時系列で通常の検証も予熱し、
ドラフターをリセットして一時系列を解放する。予熱の結果は要求統計に含めない。
制御 CTA の停止後に制御キューとワーカーキューの順でシステムスコープのバリア完了を確認し、
常駐数を一度だけ減らす。停止が確認できなければ資源を保持し、再起動を拒否する。
正常停止後の再起動では両キューを再利用し、完了通知、実行状態、障害情報を初期化する。
制御キューはワーカーキューと同じ通常優先度で作成し、RDNA4 MES の compute HQD 競合時に制御側がワーカー側の割当を阻害しないようにする。
制御 CTA は常駐開始直後にワーカーキューへ無害な全 WGP 向けの `KERNEL_DISPATCH`（`shelf_gpu_mcu_probe_worker`）と空のシステムスコープ `BARRIER_AND` プローブの 2 パケットを GPU 側から発行してワーカーキューの単一生産者性を保ち、ホストは `read_index` 到達とシェーダー完了通知の双方を 250ms 以内に確認する。
プローブが退役・完了せず MES/SPI 側の 0 消費停滞を検知した場合は、モデル状態を変更する前に制御 CTA を停止してワーカーキューを排出し、最大 4 回まで再起動を再試行する。
TP=2 のマルチ GPU 実行では、各 rank の起動プローブ完了後にランク間合意（`agree_on_megakernel` 等）を行ってから実エポックを起動し、片側失敗時は即座に `abort` してピア側の P2P バリア空回りを防ぐ。
常駐を継続する通常のラウンドではこのプローブを発行しない。
外部通知番号は 1 から始め、周回時も 0 を飛ばす。

FSM の制御分岐はスレッド 0 で実行する。制御専用の述語は最初のアクティブレーンの
値を使う。32 ビットの外部通知番号は未完了の要求が一つだけという前提で一致を調べる。
64 ビットのブロック完了数は未完了数が半周未満の範囲で符号付きの差に相当する比較を行う。
`tools/check_kernel_spills.py` は製品オブジェクトと CMake が列挙した埋め込み用 HSACO を検査する。

## Tensor parallel

dense model の TP=2 では、MTP block の重みは partition しない（TP partition plan に
`mtp.*` の entry は無い）。各 rank が MTP block を複製して load し、drafter executor は
rank0 だけで動かす。qwen4exp の単発生成と serve は、TP の構成に合わせて MTP block を分割する。

target の prefill / verify は `TpCoordinator::on_execute` で全 rank に同じ batch を流す。
speculative verify は rank ごとの `ExecuteBatchOptions` を渡し、各 rank の
`GdnSpecHistory` と compact log buffer を使う。GDN の復元と確定処理は
全 rank に対して実行する。受理数は rank0 の logits から決め、その値で全 rank の GDN を
同じ prefix に戻す。

coordinator の mirror sequence は `on_sequence_created` / `on_sequence_released` で
target sequence と対応付ける。MTP+TP のときは TP executor に
`emit_normed_token_hidden` を立て、rank0 の normed hidden を drafter に渡す。

MTP+TP では drafter と各 rank の GDN history / compact log 領域が KV pool の後ろに必要になる。
`TpRankRuntime` は `MtpBatchReserveConfig` を受け取り、次の 2 項を working set reserve に加える。
各 rank は verify 行分の共有 GDN history / compact log を
`mtp_batch_rank_state_reserve_bytes` で計上する。qwen4exp の TP 分割では各 rank が
`mtp_shared_draft_reserve_bytes` で drafter 領域を予約する。単発生成の request 数は 1 とする。verify 行は
`mtp_spec_rows(max_requests, num_drafts)` = `max_requests * (num_drafts + 1)` であり、
drafter の prefill 行数（`max_batch_rows`）とは独立である。drafter の executor は
MTP block 自身の `mtp_exl3_linear_shape` で staging plane を見積もる。leader と peer で
同じ drafter runtime 予算と共有 GDN history / compact log を計上するため、rank 間で
予約量の整合が保たれる。

qwen4exp の TP 構成ごとの対応範囲は[マルチ GPU 実行](multi-gpu.md)、実測条件は[性能の記録](../perf/current.md)を参照。

qwen4exp の単発生成と serve は、分割した MTP block と target の語彙射影を各 rank で共有する。
各 drafter executor は target と同じ rank の TP コンテキストで実行計画を作り、coordinator の
barrier に接続する。実行計画には attention 出力と expert 出力の加算、および語彙を分割した
構成の argmax が含まれる。GDN の受理済み行を再適用するときは各 rank の key head 数を使う。
語彙分割された EXL3-INT8 6-bit `lm_head` を持つマルチ GPU 構成（例: `TP=4`）では、
`SHELF_MTP_COARSE_HEAD` 既定有効かつ厳密 logits 不要時に、各 rank がローカル語彙シャードに対して
3-bit の粗い語彙表をアリーナに構築する。62,080 語・隠れ次元 2,560 ではコードとスケールが合計 62,080,000 バイト、アリーナの追加予約はこれに 1,024 バイトを加えた量となる。
精査ブロック数は全体の設定値を分割数で割って切り上げ、ローカルブロック数を上限とする。既定の 32 ブロックを 4 分割すると各 rank 8 ブロックとなり、全体で 4,096 語を 6-bit で再評価する。語彙全体の FP32 logits を集約する必要はない。各 rank のローカル argmax 候補と厳密 6-bit ロジットは、
システムスコープの 64 ビットアトミック操作で値と ID をそれぞれ世代番号と組にする比較カーネル
`launch_mtp_sharded_argmax_handoff`（`mtp_batch_ops.hip`、同率時は最小 ID 優先。64 行まで対応）で GPU 完結のまま集約し、
次段トークン入力と rank 0 のホストマップ済みピン留め提案バッファへ直接書き込む。
各段は連番の世代を全 rank に渡す。交互に使う 2 領域の各行で、値と ID の両方の世代が一致するまで待つ。世代は `(slot >> 1) + 1` とし、連番が周回しても初期値のゼロは使わない。使わない行も毎回更新し、全 64 行で相手の到着を確認する。先行 rank が同じ領域を再利用するには、全 rank が次の世代へ到達している必要がある。
また、target の verify / decode / prefill でも top-2 統計不要時は `sampled_ids_only` を有効にして
`tp_argmax_reduce` で GPU 上に留める。

qwen4exp のように QSA / PLE の per-row state を持つ target は、MTP block を 1 つの
共有 executor で動かす。request ごとの MTP KV / hidden / position は独立させたまま、
draft は depth 単位で request をまとめて 1 forward にする。draft 数 K に対して
MTP forward は最大 K 回であり、request 数 N に比例しない。

検証方式はエキスパートの実際の配置で決める。QSA / PLE の有無はドラフト実行器の共有条件である。
エキスパートがすべて GPU にある場合は既定で融合検証を使い、`SHELF_MTP_FUSED_VERIFY=0` で直列検証に切り替える。
Qwen4Exp でエキスパートをホストに退避した場合は、`SHELF_MTP_FUSED_VERIFY=1` を指定しても
要求ごとに `[pending, draft0, ...]` を 1 行ずつ通常の `DECODE` で検証する。
単体と TP の両方で、予約時と実行時に同じ配置情報を使う。共有ドラフトの直列検証では、
融合検証用の GDN 履歴、圧縮ログ、QSA / PLE 履歴を確保しない。
`SHELF_MTP_WAVEFRONT=1` では同じ深さの active な request を最大 4 request の
Wavefront batch にまとめる。Wavefront は forward 数を減らすが、near-tie で
target-only と分岐する prompt が残るため既定 off である。

融合検証は、各要求の K+1 行を下記のチャンク上限まで
まとめて処理する。単一要求でも通常の 1 行ずつの生成とは演算の順序が異なる場合があり、
生成 ID の一致は保証しない。TP serve の融合 verify は rank ごとに
`mtp_batch_rank_state_reserve_bytes` を MTP reserve へ加算する。

Qwen4-35B-A3B の受理数、速度、通常生成との ID 一致範囲は
[分割実行の実測](../perf/qwen4-mtp-ranks.md) を参照。

## serve-stdio

`--mtp --serve-stdio` は複数 request を同時に保持する継続バッチ serve である。
`shelf-server` の MTP 経路はこれを使う。

Qwen4-35B-A3B の単一 GPU では、[GPU-MCU の設定](../user/compute.md#gpu-mcu-による-mtp-の実験)に従い、
単一要求の実行中だけランク 0 の GDN、QSA、PLE 履歴とコミット用記述子を借用する。
生成した ID は順番にストリームと N-gram 履歴に反映する。プレフィックス保存時は対象のページ境界で
制御をホストに戻し、ターゲット状態を取得する。次の事前充填、バッチへの移行、キャンセル、終了時には
制御キューとワーカーキューの AQL バリアの完了を確認してから系列や作業領域を再利用する。
停止を確認できなかった場合は該当系列の再利用と要求の受付を停止する。

- 起動時に `MtpSpecBatchContext` を作る。request 数分の `MtpDrafter`、target verify 用の
  共有 GDN history / compact log、QSA / PLE の per-row history を持つ。
- prefix cache 無効時は admit した request を `pending_prefill` に積み、`ServeController::step()` が
  `prefill_decode_interval` と `max_num_batched_tokens` に従って複数 request の prompt を 1 回の
  target `PREFILL` batch にまとめて実行する。最終 chunk で anchor token を即座に `token` event
  として送出し、その chunk の MTP 41 層目ウォームアップは次の `step()` 先頭へ遅延させることで、
  初回トークン（TTFT）前の MTP ブロックを解消する。同時実行数が AR 領域かつ
  ring 窓が有効な場合は、MTP 41 層目ウォームアップ自体を省略する。prefix cache 有効時は
  page 境界を保存するため admit 時に `mtp_spec_prefill` を使う。スナップショットは有効な KV の開始位置と sink・境界整列の状態も保存する。
- 思考トークンの予算を指定した要求では、残りの予算で検証行数を制限する。予算を使い切った場合は次の生成位置に終了トークンを置き、その後のサンプリング設定を適用する。同じラウンドでは、検証バッチの空き枠に境界の要求を 1 行ずつ加える。入りきらない要求と、全要求のドラフト数が 0 のラウンドは `DECODE` で処理する。
- 各 round では共通の Verify 行予算アロケータ（`include/shelf/components/spec/speculative_budget.h`）により、全 active セッションの合計 Verify 行数 `Σ(1 + K_i) <= B` を満たすよう per-session のドラフト数 `K_i` を決定する。
  - `--spec-verify-budget B`（既定は 0 で自動）と `--spec-budget-policy auto|concentrate|balanced`（既定は `auto`）を指定できる。Qwen4-35B-A3B と Qwen3.8-Flash-Next の ROTG4 構成では、最大 4 GPU まで [自動予算の適用条件](default_policies.md#自動予算の適用条件) に従う。
  - `auto` ポリシーは余剰行 `B - c` が適格セッション数以上（`floor((B - c) / c) >= 1`）の間は `balanced` で均等配分し（`B = 64` では `c <= 21` で全員 `K = 2`、`c = 22..31` で `K = 2 / 1` 混在、`c = 32` で全員 `K = 1` の 1 ドラフト実行）、予算の指定値が 0、実効予算 `B > 0` かつ `policy = auto` の自動運用時に `c > B / 2`（`B = 64` では `c >= 33`）へ達した場合は安全に AR へフォールバックする。明示的に `--spec-verify-budget B` または `--spec-budget-policy concentrate` を指定した場合は自動 AR フォールバックを適用せず、逼迫域でも `concentrate` により上位セッションへフル `K` を集中配分できる。
  - `concentrate` は各セッションの受理率 EMA と粘着ヒステリシス（`fairness_quantum` ラウンド内の継続ボーナス＋待機セッションへの穏やかな aging）に基づき、上位の eligible セッションへ優先的にフル `K` を集中配分し、残りを `K = 0`（1 行アンカー）とする。`needs_block_align` 待ちで当ステップのドラフトが不可能なスロットは割当前に `eligible = false` として除外する。
  - `K = 0` のスロットはドラフタ forward を実行せず、同じ Target Verify チャンクに 1 行アンカーとして混載する（全スロットが `K = 0` のラウンドやチャンク超過分は単一のバッチ `DECODE` forward で実行する）。
  - AR 実行後に同時実行数が減って MTP へ復帰する際は、ring 窓マスクの 4-token ブロック境界
    （`last_position % 4 == 0`）に揃った時点で `kv_valid_from` を更新して未書込 KV 参照を防ぐ。ring 窓を使わずにドラフト KV に欠落が生じた要求は、終了まで AR を続ける。
  - 実効予算が 0 の場合、事前充填後の暖機と各ラウンドで同時要求数による制限を設けず、設定した K を上限にする。単一要求の GPU-MCU は [Dyn-K](../user/env_vars.md) により候補の得点差に応じて検証を早める。
- 融合 verify ではチャンク内の要求を 1 回の forward で検証する。
  ラウンドごとに要求数と検証幅が変わる（下記「verify の行数と出力の比較」）。
- `token` event を request ごとに emit し、`done` で `generated_ids` を返す。
- MTP block は backbone の TP 軸で分割する。TP を使う構成では全 rank が block の
  分割した重みを持ち、分割しない構成ではランク 0 がブロック全体を保持する。
- 融合 verify の TP では `TpCoordinator` の per-rank options 経路を使い、rank ごとの
  GDN / QSA / PLE history と compact log で rollback する。qwen4exp の Wavefront 検証は
  通常の TP decode 経路を使う。

## prefix cache

MTP の admit は通常の `PrefixCache` を lookup し、target の KV / GDN / QSA / PLE と
TP mirror を restore する。同じ checkpoint には `MtpDraftSnapshot` も保存する。

- snapshot は leader と全 peer の MTP KV ring、leader の hidden cache、last token /
  position、sample index を持つ。
- ドラフターに RotG4 を指定した場合は、注意窓の設定とは独立に先頭 16 トークンを含むページをリング内に固定する。各ランクの K と V のスナップショット末尾に FP16 の保護領域を 1 回ずつ保存する。復元先では物理ページに対応する新しいスロットへ書き戻す。
- キーはプレフィックスのトークン列と本体の位置から計算する。サーブ時の `MtpSnapshotCache` は保護領域を含めて最大 1 GiB、256 件まで保持し、参照・保存から最も時間が経ったものから破棄する。
- prefill の page-aligned chunk 境界で保存する。最初の境界、tail
  （`align_down(input_len - 1, page_tokens)`）、page-aligned な入力末尾は必ず保存し、
  以後は直前の保存から `prefix_cache_save_interval` 以上進んだ境界でも保存する
  （通常 decode の periodic checkpoint と同じく、間隔は下限である）。
- radix では復元位置より先にある共有 prefix の分岐点と tail の両方で prefill を区切る。
  途中の保存境界では drafter を target より 1 token 手前で保存し、次の token に依存する
  forward は保存後に行う。復元時も新しい suffix の先頭 token を使う。
- request の終了（stop / length）では、decode 中に最後に通過した page 境界を出力末尾
  として保存する。capture は prefill 完了時に開始し、round の先頭で position が page
  揃えのとき drafter snapshot と target state を同じ位置で取る。そのため prefix cache
  有効時は、1 round の draft 数を次の page 境界までに制限する。出力末尾の entry は、
  client が返した assistant メッセージを同じ token 列で再レンダリングしたときだけ
  一致する（[prefix_cache.md](prefix_cache.md)）。
- restore では target を復元した後、TP mirror と PLE などの token 履歴を復元 prefix で
  re-seed し、drafter の ring / position / hidden を戻す。single GPU の restore でも
  `Executor::external_prefix_restore` に復元 prefix を渡す。snapshot の MTP position が
  prefix - 1 のときは、suffix の先頭 token を 1 回だけ MTP forward してから suffix の
  prefill を始める。
- suffix が空になる prefix は restore しない。target の最後の logits を保存していない
  ため、pending token を作れないからである。
- suffix prefill は `mtp_spec_prefill` の `start_position` から実行し、prefix 部分の
  target forward を繰り返さない。

## verify の行数と出力の比較

検証行数は各ラウンドで実行する要求数と各要求のドラフト数で決まる。
実行器は `splitk_tuning_rows` を 0 に設定し、EXL3 の分割数の選択には実際の行数を使う。
ページ化された Attention の分割数を選ぶ際は、単一要求の verify で
`attention_tuning_rows = 1` を使い、複数要求では実際の行数を使う。

縮約順や実行カーネルが変わると、上位候補のスコアが近い位置で選択される ID が変わりうる。
通常の AR と MTP では事前充填と生成を組み合わせる順序も異なる。検証時は入力、生成長、行予算、Dyn-K の設定をそろえて生成列を照合する。
Wavefront は既定で無効であり、有効にすると最大 4 要求ずつ検証する。

## verify の 1 forward 上限

GDN の標準 verify kernel は **16 要求・64 行** を上限とする。
16 要求が K=2 または K=3 のときは、48 行または 64 行を 1 チャンクで検証できる。
Verify Megakernel の経路では、実行器が返す行予算と commit の 64 要求上限を使う。
共有 MTP drafter のバッチ HIP Graph は最大 16 要求まで対応する。
GDN の commit カーネルは `(num_v_heads * vgroups, num_requests, num_gdn_states)` の 3 次元グリッドで全要求を並列に確定し、2 ランク・4 ランクのワンショット AllReduce も `rows <= 64` まで単一カーネルで実行する。
事前充填を含まない複数要求の疎な QSA 検証は、合計 64 行まで各行のスロットと位置を参照して一括実行する。65 行以上では検証要求ごとに処理範囲を分ける。
Hyper-Connection の融合 INT8 射影は、gfx1201 で重みの読み出し境界を満たす 3〜16 行に WMMA を使う。W8A8 の Split-K は各区間で 32 要素ごとの整数内積にスケールを掛け、FP32 の部分和を 4 または 8 個保存して合計する。作業領域は出力要素数 × 分割数 × 4 バイト。容量不足の場合は非分割の WMMA を使う。加算順序が異なるため、BF16 出力の丸めが変わることがある。
融合検証では、この上限に従ってチャンクを分割する。

MTP の batch context 自体は `min(max_num_batched_tokens, 512)` 行まで request を保持でき、
各要求の検証列を分割せず、要求数と合計行数の両方が上限に収まるようにまとめる。
例えば 16 要求がすべて 7 個の候補を持つ場合、64 行ずつ 2 回の forward を実行する。

## Forward contract

MTP block は次の順で 1 token を予測する。

```text
x_embed = pre_fc_norm_embedding(embed(token))
x_hidden = pre_fc_norm_hidden(target_normed_hidden)
h = fc(concat(x_embed, x_hidden))
h = full_attention_decoder_layer(h)
h = mtp.norm(h)
logits = lm_head(h)
```

- `mtp.fc` の入力は `[embedding_norm | hidden_norm]` の順で、`hidden_size * 2` である。
- MTP 層は `full_attention` 固定で、`mtp.layers.0.*` の 1 層だけを使う。
- attention は gated query（`q_proj` 出力の head 内 `[q | gate]`）と
  `attention = attn * sigmoid(gate)` を持つ。target と同じ Qwen3.5 の full attention である。
- `pre_fc_norm_hidden` に入る `target_normed_hidden` は target の最終 RMSNorm 後である。
  target の pre-norm の body 出力ではない。

## target graph の normed token hidden

MTP は target の全 token row の最終 RMSNorm 後 hidden を必要とする。target graph は
通常、最終 RMSNorm を `OUTPUT_ROWS` にだけ適用する。`--mtp` のときは
`Qwen35LowerOptions::emit_normed_token_hidden` を立て、`TOKEN_ROWS` 全体に同じ
RMSNorm を適用した値をもう 1 つの external output として追加する。

external output の並びは固定である。

| index | 内容 |
| --- | --- |
| 0 | selected hidden（`OUTPUT_ROWS`） |
| 1 | logits（`OUTPUT_ROWS`） |
| 2 | sampled token（`OUTPUT_ROWS`） |
| 3 | body output（`TOKEN_ROWS`、pre-final-norm） |
| 4.. | target hidden taps（`target_hidden_tap_count` 個） |
| 4 + tap count | normed token hidden（`TOKEN_ROWS`。`emit_normed_token_hidden` のときだけ） |

`Executor` は normed token hidden を `normed_token_hidden` に書き、MTP drafter が
`input_hidden` へ D2D copy して読む。

MTP graph の external input は `[token_ids, hidden]` の 2 つである。executor は
external input index 0 を token buffer、index 1 以降を `input_hidden` に bind する。
`input_hidden` は graph が 2 つ以上の external input を持つときだけ確保する。

## KV cache

MTP 層は target とは独立した KV pool を持つ。

- pool は 1 attention layer、`num_key_value_heads`、`attention_head_dim` で作る。target が
  BF16 / FP8 のときは target と同じ KV dtype、target が RotG4 のときは既定で FP8（`FP8_E4M3`、`SHELF_MTP_KV_DTYPE=bf16|fp8|rotg4` で上書き可能）を使う。
  RotG4 target pool と MTP pool は所有権も page table も共有しない。FP8 ring の prefix cache スナップショットは K/V 本体と per-head スケールを併せて保存・復元する。
- `--mtp-window` が正の場合、先頭の sink はマスクの 4 トークン境界に切り上げ、その範囲を覆う物理ページを固定する。残りの物理ページを末尾の窓に循環割り当てする。循環部分のページ数は
  `ceil((window + verify_drafts + 4) / page_tokens) + 1`。固定部分を加えた全体は論理ページ数を上限とする。
  小さいリングで長い入力を処理するときは、先頭と末尾の有効範囲をウォームアップし、同じ forward の書き込みが参照中の KV と重ならない行数に分割する。中間チェックポイントを保存するときは、その境界を基準に窓を確保する。`--mtp-window 0` は全論理ページを使う。
- MTP 用の `SequenceSlotPool` / `GdnStatePool` / `PagedSequenceState` を別に持つ。
  単一 request では `GdnStatePool` は `create_executor` の geometry 検証を通すための
  1 state だけを持つ。batch の qwen4exp は request 数分の slot / GDN state /
  MTP page を 1 つの共有 executor に持つ。ring の page 数は request ごとの ring に
  reset 用の 1 ring を加えた `ring_pages * (max_requests + 1)` である。
- `mtp_spec_step` の各 round は MTP sequence を round 開始位置まで rewind してから
  first pass を実行する。ring では block table が固定の alias なので、rewind は
  physical page を release も truncate もせず `position` だけを戻す。ring を使わない
  ときは必要な page 数を残して余剰 page を release する。
- sequence の release は block table の alias を dedupe し、ring page を 1 回ずつ返す。
- GPU-MCU MTP（`mtp_spec_step_autonomous`・`mcu_batch_mtp`）もリング折り返し後の位置で動作する。`draft_ring_wraps` 時は固定 `ring_pages * page_tokens` で打ち切らず、ローリング領域の物理ページ数が `window_tokens + lookahead` を衝突なく収容できるか fail-closed 判定し、`block_table_stride * page_tokens` まで有効化する（余裕が狭い場合は `max_verify_rows` を安全側へ自動縮小する）。ドラフト側の FP8 窓注意（`mtp_draft_megakernel`・`mcu_batch_mtp_draft`）は `[0, sink_len) ∪ [win_beg, visible)` の 2 区間均等 split-K と `uint2` コアレス読込＋RDNA4 ハードウェア `v_cvt_pk_f32_fp8` 復号を用いる。
- Tree D2 では同じ位置の各候補を単独で実行した場合と集約順序をそろえるため、FP8 注意の分割数を候補数によらず位置 64 未満で 1、64 以上で 7 とする。
- `mtp_split` では rank ごとに local KV head 数の MTP pool と sequence を持つ（`tp_rank_model.cpp` の `load_mtp_layers` 有効時、Qwen4-35B の `TP=2` で各ヘッド数が 2 で割り切れる場合に既定で有効）。
  leader の `MtpDrafter` は peer の executor と sequence を保持し、既定の非同期マルチランク経路
  （`SHELF_MTP_MULTI_RANK_ASYNC=1`、既定有効。`0` で従来の同期フォールバックへ切替可能）では、
  常駐ワーカーが各 rank のストリームへ最大 4 段を連続投入する。K=2・3 では最終段で各ストリームの完了を待ち、全段の実行状態を検査する。
  各 rank は自身の target `normed_token_hidden` をローカル `hidden_cache` へ保持し、Depth 間の
  hidden 収集は各 GPU ローカルで `launch_mtp_depth_handoff` により完結させるため、Depth ごとの
  D2H / 3×H2D ブロードキャストとホスト同期が発生しない。窓マスクは 2 個のピン留めバッファにそれぞれ 2 段分の独立した領域を持ち、グループの完了後に再利用する。窓内に収まる区間では `mask_all_ones` により転送を省略する。
  マルチ GPU のドラフター executor では、ROCm CLR における `TpContinuousGraph` キャプチャ後の
  他ランク AQL カーネル間フェンス遅延増加が後続 target verify へ波及するのを防ぐため、
  `draft_executor` 側のみ HIP Graph キャプチャを無効化している（target 側の AR / DECODE / VERIFY
  グラフおよび単一 GPU ドラフターグラフは影響を受けない）。peer の position は
  leader と同じ値へ進め、rewind も同時に適用する。peer sequence は `mtp.active` の
  並びではなく drafter slot に対応させる。wide hidden の first pass が複数行を処理した場合、次の深さは
  その request の最終行から開始する。

## Round

`position` を target sequence が次に consume する絶対位置とする。

### prefill

prompt を `executor.config.max_batch_rows` 単位で chunk prefill する。

- 各 chunk は target の通常 prefill である。最終 chunk だけ logits / sample を計算し、
  anchor token を得る。
- 最終 chunk 以外は、その chunk の target normed hidden と
  `[prompt[i+1]]`（chunk 末尾は次 chunk の先頭 token）で MTP の first pass を実行し、
  MTP KV を構築する。logits は計算しない。
- 最終 chunk の MTP first pass は step の先頭まで遅延する。これは anchor token が
  prefill 完了後にしか決まらないためである。

### step

`K = min(num_drafts, remaining_tokens - 1, room - 1)`、`room = max_seq_len - position`。
`K == 0` のときは単一 target decode だけを行い、MTP KV は更新しない。

`K > 0` のとき:

1. **first pass**: 直前の target 実行の committed prefix `rows = position - last_position`
   について、入力 token を 1 つ shift し、末尾を pending token に置き換える。
   hidden は target の normed token hidden の同じ row を使う。positions は
   `last_position .. position-1`。これで MTP KV を committed prefix について更新し、
   draft 0 を得る。batch draft では全スロットが 1 行のときのみ `DECODE`（HIP Graph）
   を使い、複数行を含む場合は `PREFILL` で実行する。どちらも対応する形状では Graph を再利用する。
2. **draft loop**: `i = 1..K-1` について、token は `draft[i-1]`、hidden は直前の
   MTP normed hidden、position は `position + i - 1`。greedy で `draft[i]` を得る。
   単一 GPU で非分割の EXL3-INT8 6-bit `lm_head` を使う場合、target Executor がロード時に
   3-bit の語彙テーブルを構築する。通常のデコード、target verify、MTP ドラフトは同じ
   テーブルを参照する。マルチ GPU で語彙分割された EXL3-INT8 6-bit `lm_head` を使う場合も、
   各 rank の MTP ドラフターがロード時にローカル語彙シャード用の 3-bit テーブルを構築し、
   上位候補ブロックを 6-bit で厳密再評価した後に `launch_mtp_sharded_argmax_handoff` で
   各 rank の候補間の greedy argmax を取得する。1〜4 行は FP16 の積和、5〜64 行は gfx12 の INT8 WMMA で候補ブロックを選び、
   元の重みで精査する。65 行以上または厳密な logits を要求する場合はフル 6-bit 射影を使う。
   `SHELF_MTP_COARSE_HEAD_KEEP` でドラフト側の精査数を上書きできる。
   `SHELF_MTP_COARSE_HEAD=0` でドラフト側の射影をフル 6-bit に戻せる。
   `SHELF_MTP_MULTI_RANK_ASYNC=0` でマルチ GPU ドラフトのゼロホスト同期パイプラインを無効化できる。
   検証の行数やバッチ構成が変わると、近接した logits の丸めで greedy の生成列が変わる場合がある。
   [分割実行と greedy の実測](../perf/qwen4-mtp-ranks.md) を参照。
   同一 draft 長かつ単一 rank の batch / 単発 draft では、`submit_batch` と
   `release_pending_batch_async`、2 スロットのピン留めステージングおよび
   `draft_step_tokens_device`（`TokenIdsLocation::Device`）により Depth 0→1 を
   ストリーム同期なしでパイプライン化し、窓内に収まる区間では `mask_all_ones` で
   マスク転送を省略する。Depth 間のトークン受け渡し・ホストマップ済みピン留め候補書込・
   `input_hidden` 収集は融合カーネル `launch_mtp_depth_handoff`（`mtp_batch_ops.hip`）で
   1 起動にまとめ、複数要求の Depth 0 バッチは `prefix_rows` 降順の正規化ソートで
   HIP Graph キャッシュ形状の再利用性を高める（`SHELF_MTP_DRAFT0_GRAPH=0` で 5 要求以上の
   Depth 0 複数行グラフを無効化可能）。2 段ごとと最終段で完了を確認して候補を取得する。
   hidden の読み出し元と書き込み先は別のテンソルで、行を集める際に同じ領域を上書きしない。
   カーネルは整列した部分を 16 バイト単位でコピーし、非整列行と末尾は要素単位で処理する。
   ソート後も候補は元の要求番号に戻す。
3. **verify**: dense や qwen4exp では `[pending, draft0..draftK-1]` の `K+1` row（複数要求時は各要求の検証行）を
   `SPEC_VERIFY` で 1 forward に流す（qwen4exp の Verify は BF16 KV で 2～8 行、Qwen4-35B-A3B の ROTG4 KV で 2～64 行のとき、
   Verify Megakernel で融合実行する）。単一 GPU の Qwen4-35B は、通常の attention が部分和に使う領域の内部で先頭を 256 バイト境界にそろえ、検証に必要な容量が残る場合にその領域を再利用する。後続の語彙射影は同じストリームで実行する。単一 GPU 時は `submit_batch` にピン留め `host_sampled_staging`
   への非同期 D2H を連結して単一同期で回収し、`accept_verified` の `commit_request` H2D も
   ピン留めメモリから非同期投入する。Qwen4-35B-A3B の単発 greedy 生成は並列検証が既定で、`SHELF_MOE_SERIAL_VERIFY=1` で候補を 1 行ずつ検証する。Wavefront を明示的に有効にした場合は同じ列を深さごとに
   `DECODE` し、同じ深さの request を最大 4 request の Wavefront batch にまとめる。
4. **accept**: longest prefix を取る。full accept では bonus token、partial accept では
   correction token を次 round の pending にする。

すべての draft は target verify で棄却可能であり、出力の正しさは target が担保する。

## Partial reject

融合検証では GDN の畳み込み履歴と更新ログを記録する。通常は確定まで再帰状態を保持する（`defer_state_store = 1`）。4 ランクの Flash-Next では、バッチ検証で投機書き戻しを有効にする（`defer_state_store = 2`）。FP32 ベクトル経路と [Flash-Next の永続 Megakernel](qwen4exp.md#実行条件) では、要求ごとの検証幅が 1〜8 行で、先頭の減衰係数が有限かつ 0.85 以上のヘッドに限り、必ず確定する先頭 1 行の状態を先に書き込む。先頭の係数の符号で書き込み済みと示す。`SHELF_GDN_COMMIT_SPEC_WRITE=0` では全ヘッドで前方再生する。

1. partial accept（`accepted < K`）時は `restore_gdn_spec_conv`（バッチ経路ではチャンク全体を 1 起動で処理する `restore_gdn_spec_conv_batch`）で `gdn_history` から受理 prefix の conv を復元し、QSA / PLE history もバッチ融合カーネル `launch_mtp_restore_spec_state_batch`（`mtp_batch_ops.hip`）で最大 64 要求分を 1 起動で復元する。
   GDN の畳み込み履歴は各行の更新後、QSA の部分キーと個数および PLE の畳み込み履歴は各行の更新前に保存する。先頭行を `b`、受理したドラフト数を `a` とすると、部分棄却時に GDN は `b + a`、QSA と PLE は `b + a + 1` の履歴を使う。PLE は各チャネルの直近 9 要素を保持する。
   同じ起動の復元先スロットは要求ごとに独立し、読み出し元の履歴とは別のプール領域にある。
2. full accept（`accepted == K`）・partial accept（`accepted < K`）とも、`commit_gdn_compact_log`（バッチ経路ではスロットごとに異なる受理行数を単一カーネルで一括確定する `commit_gdn_compact_log_batch`）を実行して受理 `accepted + 1` row の recurrent state を確定する。バッチ経路はスロット番号、ログの先頭行、確定行数を最大 64 要求分まとめて渡す。先頭を書き込んだヘッドは受理したドラフトだけを順に適用する。受理がなければ追加の状態更新を省く。棄却した行は再帰状態に反映しない。他のヘッドは確定した行だけを先頭から再生する。停止トークンと生成上限を反映してから全ランクに同じ確定行数を渡す。ドラフト受理数が 0 でも先頭の 1 行は確定する。
3. target sequence の `position` を `position + accepted + 1` にし、必要な page 数まで
   rollback する。

target の再 forward は行わない。受理 row の target KV は verify が書いた値をそのまま
使う。compact log の commit descriptor は **target sequence の slot** でなければ
ならない。MTP drafter の slot を渡すと、state が別 slot に書かれて次の round の
verify が target-only と一致しなくなる。

## MTP prefill

target の prefill chunk は target-only と同じ `max_batch_rows` を上限にする。MTP 専用の
小さい chunk に変えてはならない。chunk を変えると prefill kernel の丸めが変わり、
target-only と `GENERATED_IDS` が一致しなくなる。prefix cache の tail では、通常 decode
経路と同じく chunk を分割する。

MTP 側の first pass は独立に `kMtpMaxPrefillRows`（512）行以下へ分割する。これに
より target executor と MTP executor の workspace を同時に確保しても 32 GiB に
収まる。最終 prompt chunk の最後の 1 row は anchor token が必要なため prefill では
実行せず、最初の step で 1 row だけ実行する。

## Sampling

- [サンプリングの設定](sampling.md#投機サンプリングカップリング) が有効な要求では、提案側が検証側と同じ温度、Top-K、Top-P、Min-P、シードを使う。存在ペナルティと日本語の混入抑止は検証側だけで適用する。既定の `auto` では、単一 GPU・非分割出力層の MTP-2 並列検証で、全出力要求が同じ `top_k`（1〜64）を使う確率的なバッチに限って乱数を共有する。事前計算した提案や、一部の要求だけを N-gram の提案に差し替えるバッチは対象外となる。
- 検証側は要求の設定で抽出し、提案と一致した先頭部分を受理する。提案のステップ `d` では検証側の `sample_index + d` を使う。次のラウンドに進むときは、検証で実行した行数を加算する。
- 提案の連続実行では 2 個のホスト側スロットを交互に使い、再利用前に完了を確認する。複数行の初回処理と後続の 1 行処理は、それぞれの形状に対応する HIP Graph を使う。

## CLI

- `--mtp`: MTP を drafter として有効化する。
- `--mtp-drafts N`: 1 round の draft 数（未指定時は自動選択: `Qwen4Exp` / `Qwen4Moe`
  の 1 層 MTP は基本値 2 とし、単一 GPU の GPU-MCU 自律ループ（`SHELF_MCU_MTP=2`・`c=1`）では
  自動的に `K=4`（`M==5` 高速 Verify）+ `Dyn-K`（`th1=1.0`, `th3=3.0`）を適用、同時実行
  （`c >= 2`）では `Dyn-K` をバイパスして固定 `K=2` を使用する。その他は `shelf-compute` 単発・
  `--serve-stdio` 単独時 7、`shelf-server` 経由時 4、指定範囲 `1..31`）。上限 31 は target verify の
  `K+1 <= 32` を WmmaVerify の M32 row 契約に合わせるためである。`--mtp-drafts N` を明示すると
  自動選択を上書きする。検証予算が 5 行未満の場合も自動昇格しない。
  `SHELF_MCU_MTP_DYN_K=1` は明示した幅を上限に Dyn-K を有効にする（`SHELF_MCU_MTP_DYN_K=0` / `SHELF_MTP_DYN_K=0`
  で自動 Dyn-K を無効化できる。両変数を設定した場合は前者が優先される）。
- `--mtp-stats 0|1`: `MTP_*` 統計行の出力（default 1）。

`--mtp` は `--dflash2-model-dir` と同時に指定できない。

## 統計行

```text
MTP_DRAFTS MTP_ROUNDS MTP_FULL_ACCEPTS MTP_PARTIAL_ACCEPTS
MTP_ACCEPTED_DRAFTS MTP_MEAN_ACCEPTED MTP_FULL_ACCEPT_RATE
MTP_EMITTED_PER_ROUND MTP_VERIFY_ROWS MTP_GDN_RESTORES
MTP_DRAFT_MS MTP_VERIFY_MS MTP_GDN_RESTORE_MS MTP_COMPACT_REPLAY_MS MTP_ROUND_MS
```

serve の終了時には
`MTP_BATCH rounds=... accepted=... emitted=... chunks=... draft_forwards=... max_active=...`
を 1 行出す。`chunks` は verify の target forward 数、`draft_forwards` は MTP draft の
forward 数、`max_active` は同時に進めた request 数の最大値である。qwen4exp では
draft が depth 単位で batch 化されるため、`draft_forwards` は round 数 × drafts 以下に
収まり、request 数には比例しない。

`GENERATED_IDS` の形式は target-only と同一である。

## 制約

- MTP block を持たない checkpoint では使えない。dense model と Qwen4Exp / Qwen4Moe は block が
  あれば load される。
- `--dump-logits` は未対応である。
- prefix cache は MTP 経路でも使う。target state に加えて、drafter の KV ring、
  hidden cache、last token / position を同じ checkpoint に保存し、復元後は suffix の
  prefill だけを実行する。
- 部分受理時は[履歴と更新ログを使って状態を確定する](#partial-reject)。target rerun や snapshot copy は行わない。
- MTP の prefill first pass は 512 行以下へ分割する。target の prefill chunk は
  target-only と同じ値を使う。
- MTP KV は target KV と独立した pool に保持する。window を指定すると、予約容量は
  `mtp-window` と `mtp-sink` から決めた ring のページ数に従う。
- RotG4 target と併用した MTP KV は既定で FP8（`FP8_E4M3`、`SHELF_MTP_KV_DTYPE` で切替可能）であり、target の descriptor を MTP block へ
  伝播しない。
- qwen4exp の drafter は pre-mixer の wide residual（`hc * hidden`）を入力に取る。
  TP の配置と検証方式は [Tensor parallel](#tensor-parallel) を参照。
  target の語彙分割 lm_head の出力を TP で集約して logits を得る。
  B=1 Megakernel の有無でも丸めが変わり得る。標準経路と比較するときは
  `SHELF_QWEN4_35B_MEGAKERNEL=0` を指定する。
- verify の split-K は行容量で固定する。mul1 / mul24 の両方と QSA sparse attention が
  この値に従う。融合 verify を使う family では、これがないと同居する request 数で
  argmax が変わる。
- 融合 verify を使う family では、split を固定しても MoE grouped path などの数値は
  完全な行数不変ではない。near-tie が多い checkpoint では target-only との bit 一致が
  保証されない。ホストにエキスパートを退避した場合は、上記の 1 行検証を使う。

## Source map

- `include/shelf/kernels/optimized/linear/exl3_family/types.h`（`splitk_tuning_rows`）
- `src/shelf/inference/execution/optimized_dispatch.hip`（mul24 split の容量固定）
- `src/shelf/inference/execution/paged_attention_dispatch.hip`（QSA split の容量固定）

- `include/shelf/kernels/arch/mtp/mtp_batch_ops.h` / `src/shelf/kernels/arch/mtp/mtp_batch_ops.hip`（`launch_mtp_restore_spec_state_batch` / `launch_mtp_depth_handoff` / `launch_mtp_sharded_argmax_handoff`）
- `include/shelf/runtime/mtp/mtp_drafter.h`（`MtpDrafterInput`、`mtp_drafter_rows`、`MtpBatchScratch`）
- `include/shelf/models/qwen35/model/lower_to_primitives.h`（`emit_normed_token_hidden`）
- `src/shelf/models/qwen35/model/lower_to_primitives.cpp`
- `include/shelf/models/loaded_model.h`（`has_mtp_block` / `mtp_drafter_input` / `mtp_drafter_reserve_bytes`）
- `include/shelf/models/qwen4/exp/weights.h`（`mtp_exl3_linear_shape`）
- `src/shelf/runtime/tp/tensor_parallel.cpp`（`load_mtp_layers` / `mtp_split` の rank 伝播、`on_execute_aux`）
- `include/shelf/runtime/tp/tp_batch_hook.h`（`TpAuxRank` / `on_execute_aux` / `attach_aux_executor`）
- `src/shelf/runtime/executor.hip`（hidden external input / normed output）
- `src/apps/compute/single_request.hip`（`run_mtp_shot`）
- `src/apps/compute/stdio_server.hip`（`serve_mtp_admit` / `serve_mtp_step`）
- `include/shelf/models/qwen4/model/executor_footprint.h`（`mtp_grouped_executor_bytes`）
- `include/shelf/inference/state/qsa_state_pool.h`（`restore_qsa_spec_state`）
- `include/shelf/inference/state/ple_conv_state_pool.h`（`restore_ple_conv_spec_state`）
- `src/apps/compute/compute_cli.cpp`（`--mtp*`）

required test:

- `test_qwen35_lowering_contract`
- `test_qwen35_mtp_lowering`
- `test_qwen35_mtp_weight_load`
- `test_compute_mtp_rejects_dflash2` / `test_compute_mtp_rejects_tp2` /
  `test_compute_mtp_drafts_reject_over_ceiling`
- `test_mtp_prefill_batch` / `test_mtp_prefill_1tok`（1 トークン prefill 時のバッチ集計・prefix-cache 残余 1 トークン回帰・複数スロット N-gram ハイブリッド検証）
- `test_mtp_batch_ops`（`launch_mtp_restore_spec_state_batch`・`launch_mtp_depth_handoff`・`launch_mtp_sharded_argmax_handoff` のビット一致および境界検証）
- `test_mtp_reserve`（マルチ GPU 3-bit `head_screen` 予約・精査ブロック配分・モデル構成の判定）

optional external test:

- `test_mtp_parity`（`SHELF_MODEL_DIR_MTP` または `SHELF_MODEL_DIR`）
  - dense と Qwen4Exp の checkpoint へ向けて成立する（`--mtp` の `GENERATED_IDS` が
    標準 target 経路の greedy — B=1 megakernel が有効な場合は `SHELF_QWEN4_35B_MEGAKERNEL=0`、
    有効時は浮動小数点 near-tie 差あり — と一致し、partial accept の GDN compact log replay が走る）。

MTP の verify は出力可能な残り token 数と停止 token の最初の位置で受理結果を
制限してから target の状態を確定する。停止 token 自体は出力し、その後の行は確定しない。round の入力 `pending_token` が停止 token の場合は、
step の先頭で何も draft せず `finished=true`（出力 0 個）を返す。

## Online N-gram との併用

単一 GPU 構成（`tp == 1`）では、`--mtp` 指定時に `--no-ngram` が無ければ Online N-gram ハイブリッド投機を既定で有効にする。単一要求時は強一致でのドラフタ省略・末尾連結（最大 15 候補）を行い、2〜4 要求時は全スロットが強一致した場合のみドラフタを省略して検証形状の乱れを抑え、5 要求以上では通常 MTP ドラフトを維持してバッチ処理と HIP Graph 効率を保つ。[照合と検証の仕様](online_ngram.md)
