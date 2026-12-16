# Multi-GPU Execution

PP / EP / TP の current contract である。weight storage 側の partition
（`TensorPartitionDesc` / manifest / materialization）は
[tensor_partition.md](tensor_partition.md) が正本で、本ドキュメントは runtime の
座標・所有構造・collective・比較条件を扱う。

## 1. Topology

複数 GPU で並列フラグを省略したときの[自動選択条件](../user/multi-gpu.md#複数-gpu-での自動選択)は `shelf-compute` が解決する。サーバーは `--resolve-parallel` の出力を使い、実行時の並列度を明示して子プロセスを起動する。

3 軸は `PP > EP > TP` の順に大きい。stage 内の device は次の rank 順で並べる。

```text
rank = (pp * ep + e) * tp + t
```

`--device` は `pipeline_parallel * expert_parallel * tensor_parallel` 個を
PP → EP → TP の順で指定する。8 GPU で PP=2 / EP=2 / TP=2 なら次のようになる。

```text
GPU   0 1 2 3 4 5 6 7
PP    0 0 0 0 1 1 1 1
EP    0 0 1 1 0 0 1 1
TP    0 1 0 1 0 1 0 1
```

`ParallelTopology`（`include/shelf/runtime/parallel/parallel_topology.h`）が
座標、GPU 割当、グループを一元管理する。GPU 初期化や通信は行わない。

- `ParallelShape { pp, ep, tp }`
- `ParallelCoord { pp, ep, tp }`
- `rank(coord)` / `coord(rank)` / `device(rank)`
- `tp_group(pp, ep)` — 同じ EP グループ内の TP rank 列
- `ep_group(pp, tp)` — 同じ TP lane の EP rank 列
- `stage_group(pp)` — 1 pipeline stage の全 rank

group は Topology だけが計算する。`TpCoordinator` は受け取った `RankGroup` から
`TpTransport` と `TpBarrierGroup` を作るだけで、rank 座標を再計算しない。

`ExpertPartitionMode`:

| mode | 意味 |
| --- | --- |
| `Replicated` | expert 軸を分割しない。全 expert を各 TP rank に置く |
| `AcrossEP` | routed expert を EP rank で分割する |

EP は expert ID の軸、TP は matrix 軸である。EP=1 では全 expert を各 TP rank に
複製し、TP が各 expert の gate/up の N と down の K を分割する。EP>1 では
EP が expert ID を分割した後、同じ TP が各 local expert の行列を分割する。
router は全 rank が同じ top-k を選ぶため replicated のままである。

EP>1 かつ TP=1 で、attention / GDN の head 数が EP で割り切れる場合、EP rank を
backbone の TP 軸にも使う（axes overlap）。backbone、lm_head は
EP グループ内で分割され、routed expert は EP 軸だけで分割される。
MTP block も `--serve-stdio --mtp` では同じ軸で分割する。
`num_key_value_heads` などが EP で割り切れない場合は、既定（`--backbone-tp 0`）で
backbone を複製しつつ、`vocab_size` が 128 × `world_size` で割り切れる場合は `lm_head` を
`world_size` で独立に語彙分割する。`--backbone-tp 2` を指定すると、4 GPU EP=4 構成で
隣接ペア（`[0,1]` / `[2,3]`）ごとに backbone を TP=2 分割し、MoE と `lm_head` を
4 GPU EP=4 で実行する 2 系統バリア構成（`tp_barrier` ペア + `ep_barrier` 全 4 GPU）になる。
`ep_enabled && expert_tp_size == 1` で共有行列を分割できない場合は、層ごとに単一オーナー
（`layer_idx % ep_size == ep_rank`）のみが計算し、`MoeCombineNode`（`ep_combine = 1`）へ
直接折り込んで直後の `HYPER_APPLY` と融合する。
axes overlap・`--backbone-tp` ハイブリッド・独立 `lm_head` 語彙分割を実装しているのは現在
qwen4exp である。qwen35moe の EP 単独構成は backbone を複製する。

## 2. Execution hierarchy

```text
ContinuousBatcher (global, 1 個)
      |
  ScheduledBatch
      |
  PipelineParallelCoordinator (PP>1)
    ├── stage 0: StageRuntime / layers [0, l1) / LocalRuntime or TpCoordinator
    ├── stage 1: StageRuntime / layers [l1, l2)
    └── stage K-1: StageRuntime / layers [lK-1, L) / final norm + lm_head
          |
        TpCoordinator (stage 内 EP x TP)
          ├── worker rank 0 ── TpRankRuntime / LocalRuntime
          └── worker rank N ── TpRankRuntime / LocalRuntime
```

- 1 rank = 1 device-local runtime。巨大な multi-device Executor は作らない。
- `PipelinePPCoordinator` は stage の順序と hidden hand-off、sampled token の返却を持つ。
- `TpCoordinator` は rank runtime 生成、同一 batch の配布、TP / EP reduce、
  rank failure の集約、rank 0 の結果返却を持つ。
- rank の model は `TpRankModel` interface 経由で注入する。runtime は checkpoint の
  family を知らない。builder の選択は `shelf::models::select_tp_rank_model` が行う。
- Single GPU（`LoadedModel`）、TP rank（`TpRankModel`）、PP stage（`PipelineStageModel`）は
  すべて `build_model_definition` で `runtime::ModelDefinition` を作り、共通
  `runtime::plan_executor(ModelDefinition&&, max_sequences)` に渡す。経路ごとの plan
  生成実装を持たない。
- 物理 GPU ごとの pool と Executor は `runtime::LocalRuntime` が一つだけ所有する。
  Single は `ComputeSession`、TP は `TpRankRuntime`、PP は `PipelineStageRuntime` が
  それぞれ一つ保持し、PP 内 TP の stage は先頭 rank の `LocalRuntime` を参照する。
- 構築は `compile_local_plan` → `prepare_local_runtime` → `finalize_local_runtime` の
  共通 3 関数を使う。topology 差は `MemoryTopology` と rank / stage 固有の入力だけである。
- `GpuMemoryManager` が device ごとの `GpuArena` と `hipStream_t` を所有し、
  各 runtime は借りるだけである。runtime は arena / stream を生成・破棄しない
  （[runtime.md](runtime.md)）。

## 3. Weight partition

### matrix axis（TP）

`TensorPartitionPlan` が backbone と、分割対象となる shared expert の matrix axis を
分割する。正本は [tensor_partition.md](tensor_partition.md)。

- dense MLP: gate/up は axis 0、down は axis 1
- full attention: q/k/v は axis 0、o は axis 1。GQA は q head と KV head の両方を割る。`num_key_value_heads < tp_size` かつ `tp_size % num_key_value_heads == 0` の構成（qwen4exp TP=4 等）では各 KV head を複数ランクへ複製する
- GDN: in_proj / conv は axis 0、out_proj は axis 1。recurrent state は rank-local
- routed expert: gate/up は N 軸（axis 0）、down は K 軸（axis 1）。EXL3 TP=2・4 の不均等分割には 128 要素単位の Mod-2 / Mod-4 を使う
- qwen35moe の shared expert: gate/up は axis 0、down は axis 1
- qwen4exp / qwen4moe の shared expert: `EP=1 / TP>1` および `axes_overlap`（`TP=1 / EP>1 / backbone_tp == ep_size`）で 128 要素ブロックを各ランクに配分できる場合は行列を分割し、全ランクが部分和を計算して合算する。エキスパート行列の TP が 1 で共有行列を分割しない `EP>=2` 構成（`EP=4 / backbone_tp=2` 等）では層番号の剰余（`layer % ep_size`）で所有ランクを輪番割り当てし、非所有ランクは当該層の共有エキスパート重みをロードしない
- lm_head: dense は vocab-parallel。qwen35moe は replicated。qwen4exp は
  checkpoint の量子化形式が許す場合に vocab-parallel
- embedding / norm / router は replicated。Qwen4 の `shared_expert_gate` は共有行列の所有ランクが全行を保持する

### expert axis（EP）

`MoeExpertGroupPlan` が expert ID を切り、同じ plan の `tp_size` / `tp_rank` が
各 expert の matrix 軸を切る。

```cpp
build_moe_expert_group_plan(config, layer, ep_size, ep_rank, tp_size, tp_rank);
```

- `experts * ep_size == global_experts`
- `expert_begin == ep_rank * experts`
- `w13_gate_rows` / `w13_up_rows` は `moe_intermediate_size / tp_size`
- `w2_cols` は `moe_intermediate_size / tp_size`
- 4 引数 overload は `ep_size = 1`, `ep_rank = 0` の TP-only 構成

`num_experts` が `ep_size` で割り切れない場合は `unsupported`。router は全 rank が
同じ logits と同じ top-k を持ち、所有範囲外の選択を `kMoeSlotNotOwned` にする。
qwen35moe の EXL3 は TP=1 が必須である。MXFP4 の TP では、分割後の expert の K は 128 の倍数とし、KV ヘッド数を含む各ヘッド数が TP で割り切れる必要がある。

Qwen4Exp の EXL3 INT8 は N と K が 128 の倍数で、分割軸にランク数以上の 128 要素ブロックを必要とする。
TP=2・4 でブロック数がランク数で割り切れない場合、VRAM 上の重みをロード時に分割する。
`expert_id % tp_size` のランクから順に余りを 1 ブロックずつ配り、作業幅は最大の分割幅に合わせる。
分割情報のビット 6 が 1 なら Mod-2、0 なら従来の Mod-4 を表す。

## 4. Collectives

MoE の FFN は次の順で reduce する。

```text
routed expert partial
  → TP reduce（同一 EP グループ内）
  → EP reduce（TP lane ごとの代表 rank）
  → shared expert contribution を加算
```

- `tp_group(pp, ep)` が TP reduce の group。EP=1 では全 expert を複製しているため、
  この reduce が routed expert の matrix tile を足し合わせる。
- `ep_group(pp, tp)` が EP reduce の group。TP lane ごとに独立しており、同じ
  lane の全 EP rank が参加する。全 rank がちょうど 1 回ずつ EP barrier に参加する。
  EP=1 では EP reduce は存在しない。
- axes overlap（EP>1, TP=1）では EP group が backbone の TP group も兼ねる。
  backbone の `tp_combine` は EP group で reduce する。qwen4exp では routed と shared の
  両方を含む 1 個の MoE combine に `ep_combine` を付け、EP group で 1 回だけ reduce
  する。これにより routed 用と shared 用の 2 barrier を 1 barrier に畳む。
- qwen4exp / qwen4moe で routed expert のエキスパート行列の TP が 1 で共有行列を分割しない `EP>=2` 構成では、共有行列を分割しない層について担当 EP rank（`layer % ep_size`）だけが加算し、共有行列を列分割する構成（`EP=1 / TP>1` や `EP=2 / backbone_tp=2`）では全ランクが部分和を計算して合算する。いずれの `EP>=2` 構成でも MoE combine 後の `TpCombineFusion::HyperApplyRmsNorm` 融合を有効化する。
- 加算は FP32 で行い、融合時は残差加算または HyperApply まで和を FP32 で保持する。
  `HipPeerTpTransport` が P2P を検証できない場合は `HostMediatedTpTransport` を使う。
  `SHELF_TP_TRANSPORT=auto|p2p|host` で選択できる。
- 65 行以上の BF16 入力では、全方向の P2P と細粒度の同期領域が利用可能で、入力が 16 バイト境界にあり、
  出力が他の行の入力と重ならない場合に、次の単一カーネルを使う。
  - 4 ランクでは、PCIe の経路から同じ深さのスイッチ配下に 2 組のペアを特定でき、特徴幅が 32 の倍数で、
    行数の半分（切り上げ）に相当する FP32 領域が既存の各受信バッファに収まることが条件となる。
    行を二分し、ペア内で担当外の行を BF16 で相互に送り、担当行の部分和を計算する。
    スイッチ間で部分和を交換した後、ランク 0 を含むペアの部分和を左辺にして足し、FP32 の結果をペア内に配信する。
    各ランクの出力をそろえるため、送信側も受信側と同じ表現を復号する。
    `SHELF_TP_PREFILL_TI8=1` では[部分和を圧縮](quantization.md#ti8)する。
    `fp32` では同じ順序で圧縮せずに交換する。いずれもランク順の逐次加算と丸め位置が異なる。
    `SHELF_MOE_DOWN_COMBINE_FUSE=1` で入力の型と領域が条件を満たすと、MoE の重み付き和と共有ゲートもこのカーネルで計算する。
  - 2 ランクでは、特徴幅が 8 の倍数で、相手側への直接書き込みが未実施の場合だけ、ランク 0 と 1 の順に非圧縮で加算する。
    直接書き込み済みの場合は既存の同期経路を使う。条件を満たす MoE の重み付き和と共有ゲートは `PairIntra` に融合できる。
    HyperApply 後の RMSNorm は通常の 2 ランク経路と同じ 4 要素単位で二乗和を求める。
    隠れ幅が 4,096 を超える場合は HyperApply の出力を同期後に読み直して正規化する。
  - 同期にはランクごとに到着フラグ 24 KiB と完了カウンター 128 バイトを確保する。各段階で全スレッドが
    システムスコープの release フェンスを通過してからタイルの世代を公開し、受信側は acquire で確認してフラグを 0 に戻す。
    世代は 0 を飛ばして周回する。交互の受信領域を連続使用する場合を除き、再利用前に直前の完了世代を待つ。
    タイムアウト時は共有の中断フラグを立てる。中断した通信グループは再利用せず、再開時に作り直す。
  - `SHELF_TP_PREFILL_TI8=0` または条件外では階層通信や標準経路を使う。連続 HIP Graph の記録ではホストで採番する
    2-Shot 経路を使わず、グラフ内で世代を進める。
- MoE の集約と直前の共有ゲートのシグモイドは、TP（2 または 4 ランク）または EP（4 ランク）の通信グループで、出力と未読入力が重ならない場合に通信と融合できる。65 行以上では、バックボーンの分割数によらず実際の通信グループのランク数で経路を選び、2 ランクではローカルの中間出力と MoE 入力の重なりも検査する。ランク数が不明な場合は通常の集約を実行する。
- 4 rank の全方向 P2P が有効な構成で、BF16 入力が既定で 256 KiB 以上の場合にトポロジ認識の 3 段階階層
  ReduceScatter + AllGather 通信を選択する（`SHELF_TP_HIER` で制御）。行数は 4 以上、行ストライドは 8 要素の倍数、
  入力の先頭は 16 バイト境界とする。連続 HIP Graph は独自のバリアを使用する。
  第 1 段階で各ランクが担当外 3 四分区間を 1 回のカーネル（`tp_hier_scatter3_u4_kernel`）で各担当ランクの inbox へ直接送出し、
  第 2 段階で担当四分区間を rank 0、1、2、3 の順に FP32 で厳密加算しつつ自ランク、同一スイッチの相手、対向スイッチの相手の 3 スロットに同時に書く
  （`tp_hier_sum_quarter_bcast3_kernel`）。第 3 段階では残る区間を同一スイッチの相手から転送する。融合なしの場合は 4 四分区間を出力へ収集し、
  融合あり（`ResidualAdd` / `HyperApply` / `HyperApplyRmsNorm`）の場合は FP32 保持のまま 4 四分区間を直接消費する融合カーネル
  （`launch_tp_quad_residual_bf16` / `launch_tp_quad_hyper_apply_bf16`）で最終出力と正規化出力を生成する。
  行数が 4 の倍数かつ細粒度同期メモリを利用できる場合は、各ランクが CPU ミューテックスバリアおよびデバイス間 `hipEvent` を経由せず
  `try_direct_sum` がホスト上のランク別スロットで形状・融合種別・経路の一致を確認してから、GPU 側原子バリアで同期・実行する。行数が 4 の倍数でない場合や rank 間で融合種別が異なる場合は、
  フォールバック経路へ安全に切り替える。
- `TpCombineFusion::HyperApplyRmsNorm` は、`HYPER_APPLY` 直後の BF16 `RMS_NORM`（`ONE_PLUS`、特徴ごとの重み）を融合する。
  単独 RMSNorm と同じブロック幅と 4 要素単位の二乗和縮約を使う。幅 4,096 以下で整列条件を満たす場合は適用結果をレジスタに保持し、
  その他の幅や非整列のビューには単独 RMSNorm と共通の行演算を使う。正規化結果を別領域に書けない場合は正規化を独立して実行する。
- 全方向 P2P が検証された 2 rank および 4 rank 構成の低〜中バッチ BF16 通信（`rows <= 64`、`SHELF_TP_ONESHOT=1` 既定）では、
  細粒度デバイスメモリ上のリングバッファとステップ信号を使う単一カーネルのワンショット AllReduce
  （`tp4_oneshot_ar_bf16_kernel<kMode, kHasMoe, kRanks>`、`grid = min(rows, 32)` のロックステップ行ループ）を eager 経路および連続 HIP Graph 内の双方で選択する。
  複数行で出力が未読の MoE 入力と重なる場合は先に通常の combine を実行する。
  MoE 末尾の `MOE_COMBINE`（および inline `SIGMOID` 付き `shared_gate`）が直前にある場合は、
  `moe_combine + shared_gate + 2/4-rank P2P AllReduce + hyper_apply` を 1 カーネルで実行する。
  producer が peer へ直接書ける場合はその経路を優先する。4 rank の 16 行以下では RMSNorm も通信と融合する。
  2 rank および 4 rank の 17〜64 行では、同じストリームの後続カーネルで通常の RMSNorm と同じ 4 要素単位・スレッド順で二乗和を縮約する。
  各行は独立した 32 bit の通番を持ち、下位 2 bit で 4 個の受信スロットを選ぶ。
  各ランクが同じ順序で同じ行を処理し、全ピアの当該通番を受信してから次へ進む。
  送信側はデータのストアをシステムスコープで完了させてからフラグを公開し、受信側は同じスコープで取得する。
  中断フラグを確保できない場合や、初期検査でスロットを再利用して書き込みを確認できない場合は既存の集団通信を使う。
- `SHELF_MCU_TP_P2P=1` は 2 ランクの上記ワンショット経路に限り、1〜4 行、幅 8〜2,048（8 の倍数）の BF16 転送を 1 行 1 ブロックで実行する。受信領域、4 スロットの通番、全ランク共通の中断フラグを従来経路と共有し、各行の通番は完全一致で判定する。MoE はエキスパートの格納行順に積和し、正規化も従来と同じ順で計算する。Qwen4-35B では該当行数でワンショットの同期領域を利用できるときに通常の TP セグメントを選ぶ。未設定、`0`、対象外のランク数や形状では既存の選択規則が適用される。環境変数は初期化前に設定し、グラフ再生中は変更しない。タイムアウト後は中断した通信グループを破棄し、再作成する。
- 独立した `GpuMcuP2pRing` は連続 AllReduce と CU 分割の検証用で、実モデルのワンショット経路とは別に動く。[分散バリアの契約](gpu_mcu_formal_verification.md#分散バリアcheck-p2p)に加え、周回前後で隣り合う世代の書き込み先が重ならないよう、スロット数を 2 以上の 2 の累乗に限る。各ランクは同じ初期世代、ビット幅、データ型、要素数とラウンド数を使う。送信側は細粒度メモリへの全ウェーブの書き込みを完了し、システムスコープの release とブロック同期後に世代を公開する。受信側は全ランクの通知を acquire で確認し、ブロック同期と acquire の後に自 GPU の受信領域を読む。待機回数に上限を設け、中断時は全ランクの出力を破棄する。再利用時には `reset_controls` で全ランクを同期して初期世代を設定する。Lean の検証範囲は抽象的な遷移と入力条件であり、実機のメモリ順序や PCIe 転送の完了は含まない。
- RCCL は必須 dependency にしていない。all-to-all は未実装。

R9700 では kernel からの peer load が壊れるため、transport は peer store のみで
構成する。詳細は [../research/](../research/) の P2P transport 記録を参照する。

### 方向ごとの検査と語彙出力

peer 書き込みを送信元・宛先の方向ごとに検査し、使えない方向では送信元からホスト、ホストから宛先の順に転送する。ホスト領域は方向とバリアの世代ごとに分け、宛先が消費を終えてから再利用する。2台の StreamSignal は双方向を利用できる場合に使う。

等分割された語彙投影の直後に最終サンプリングがあり、全出力に対して制約なしの greedy ID だけを要求した場合、明示指定により各 rank の最大値とグローバル ID を交換する。同点は ID の小さい方を採る。送信完了と消費完了のイベントを生成したデバイスのストリームで記録し、相手のストリームから待機する。全 logits を要求した場合は従来の和を返す。指定方法は [環境変数一覧](../user/env_vars.md) を参照。

### TP inbox の事前確保

TP の inbox は `TpCoordinator::initialize` で確保する。推論中の `hipMalloc` は行わない。

- `tp_inbox_bytes()` が全 program / TP schedule の combine 値から最大 byte 数を求める。
  起動時に `TP_WORKSPACE inbox_bytes=... groups=...` を stderr に出す。
- `TpTransport::reserve(bytes)` が `verify()` の後、worker 起動前に inbox と
  世代ごとの送信・消費完了イベントを確保する。
- 語彙の argmax が有効で対応するスケジュールがある場合は、最大出力行数に対して送受信・行内部分和の領域とイベントを起動時に確保する。
- 実行中の `sum_hidden` / `peer_write_target` は容量を
  検査する。容量不足の場合、`peer_write_target` は空のポインタを返し、通常の集約も収まらなければ `sum_hidden` がエラーを返す。
- `TpCoordinator::attach_aux_executor` は drafter の program から必要量を再計算し、
  worker 起動前に reserve する。

### StreamSignal combine（2 rank）

送信側は、同じ偶奇番号の inbox を相手ランクが読み終えたことを示す `consumed` イベントをストリームで待つ。双方向 P2P が有効な 2 ランクでは、対応する EXL3 射影または MoE combine が、同じ BF16 ベクトルをローカル出力と相手の inbox に書き込み、システムスコープの release fence を実行する。

両ランクがバリアに到着すると、直接書き込みを完了していないランクの部分和をコピーする。送信完了イベントを記録し、各ストリームで相手のイベントを待ってから加算する。`TpBarrierGroup::arrive` はロックを保持したままバッファの世代を進め、待機中のランクに完了を通知する。

途中で失敗した場合はバリアを閉じ、待機中の worker に最初の失敗を返す。既に投入した待ちは記録済みのイベントだけに依存する。失敗したバッチの出力は破棄する。

### 連続 HIP Graph（GraphSignal combine、2 / 4 rank）

全方向で peer 書き込みが検証された 2 / 4 rank 構成では、既定（`SHELF_TP_CONTINUOUS_GRAPH=1`）で
全セグメントとデバイス間同期・末尾 `tp_argmax` までを単一の `TpWholeProgramGraphSlot` に
連続キャプチャして再生する。

- 通常の部分和の通信境界は、プロデューサからの直接書き込みまたはピアへのコピー（`tp_broadcast_copy_peers_kernel`）→
  coherent mapped ホストメモリ上の `tp_graph_barrier_kernel`（system-scope release/acquire）→
  `tp_combine` / `HyperApply` 融合カーネルの順でストリームへ記録される。
- `inbox` は世代偶奇（`parity`）によるダブルバッファとし、単一グラフ内の連続ステップ間の
  上書き競合を防ぐ。各送信 wave は書き込み後に system-scope release、各受信 wave は読み出し前に acquire を実行する。
  各グループはグラフの入口と出口でも同期する。グラフ内の偶奇番号は捕捉時に固定され、通常実行との切り替えや別グラフの再生をまたいでも、前回の読み出し完了後に inbox を再利用する。
  同期用のホストメモリをマップできない場合は分割経路を使う。ランクが失敗した場合はホストが中断フラグを設定し、GPU のバリア待ちを解除する。
- 全ランクのキャプチャ可否・再生一致・インスタンス化成功は `TpBarrierGroup::agree_on_continuous_graph`
  でロックステップ合意し、異常時は中断伝播と分割経路へのフォールバックを行う。
- `TpSegmentGraphKey` にはサンプリング実装・ビットマスク有無・`graph_flags`（`sampled_ids_only` /
  `greedy_argmax_allowed` / `block_mask_all_ones`）および `tp_buffer_generation` / `ep_buffer_generation`
  を含め、バッファ再確保やモード変化時に古いグラフを無効化する。

DFlash2 の語彙分割ヘッドは各区間から代表 rank を一つ選び、その rank と先頭 rank の間で往復の peer 書き込みが検証できた場合に使用する。区間の重複数や被覆が不整合の場合、または片方向でもホスト経由を必要とする場合は初期化時にエラーを返す。

## 5. Pipeline parallel

- `--pipeline-parallel K` は `even_stage_ranges(L, K)` で layer を均等に割る。
- 先頭 stage が embedding、最終 stage が final norm / lm_head / sampling を持つ。
- stage 間は bf16 の hidden を pinned host 経由で直列に受け渡す。
- stage 内の EP / TP は stage ごとの `TpCoordinator` が持つ。PP + EP / TP を
  同時に指定できる。
- stage 間の hidden 幅は model の hidden と限らない。Qwen4Exp は
  HyperConnection の stream 全体（`hc_count * hidden_size`）を渡す。
  `ExecutorConfig::pipeline_hidden_width` が transfer buffer の幅を決める。
- 最終 stage の sampled token だけを stage 0 の device へ戻す。
- `PipelineStageRuntime` は arena / stream を所有しない。`GpuMemoryManager` から借り、
  pool と Executor は `LocalRuntime` が一つだけ持つ。PP 内 TP の stage は
  `TpCoordinator` が保持する先頭 rank の `LocalRuntime` を参照し、stage 専用の
  追加 Executor / Pool を作らない。
- PP ではステージごとに入力を処理する。ランク別の実行オプションを必要とするバッチャーの PLE 先読みは行わない。
- 各 stage の容量は内部の全 rank で確保できる最小ページ数と最小予算で決まる。要求のミラーは先頭 rank のハンドルをキーに管理し、実行時には所有 rank のハンドルを渡す。
- KV page 数は stage 0 の auto-fit を全 stage で共有する。block table の page ID を
  stage 間で一致させるためである。stage 0 より容量の小さい stage が同じ page 数を
  保持できない場合、`SHELF_KV_POOL_PAGES` で全 stage の page 数を明示する。
- **TP / EP / PP における RotG4 L2 ホスト KV オフロード（`--kv-vram-tokens`）**:
  - `TpCoordinatorConfig` / `TpRankRuntimeConfig` / `PipelineParallelConfig` へ `kv_vram_tokens`・`kv_vram_sink_tokens`・`kv_l2_cache`（環境変数 `SHELF_KV_VRAM_TOKENS` / `SHELF_KV_SINK_TOKENS` / `SHELF_KV_L2_CACHE_MB`）を一貫配線し、`shelf-compute`・`shelf-bench`・`shelf_server.py` から全ランク・全ステージへ適用できる。
  - `TpCoordinator` は全ランクの `prepare` を並列実行した後、全ランクで同一の `vram_pages`・`host_pages`・`min(far_lru_slots_per_layer)` へ揃えてから `finalize` する（`topology_capacity` でも全ランクの階層 KV 容量一致を厳密検証する）。全ランク合計の Pinned Host KV 必要量は `check_host_kv_memory_budget` で `MemAvailable` に対して事前検査する。
  - PP はステージごとの確保直前の空き RAM と、最初のステージで取得した空き RAM に対する累計の両方を検査する。ステージ間で VRAM、ホスト、各層の Far-LRU の容量が異なる場合は起動を拒否する。
  - 階層 KV またはページ回収が必要になり得る場合、複数ランク同時実行時の `reserve_sequence_append`（VRAM→Host 退避、Prefix Cache の `reclaim_pages` / `page_migrator_` 更新）は `TpCoordinator::on_execute` / `on_execute_aux` でコーディネータスレッド上に直列化し、ランク間のページ再回収・マイグレーション競合を防止する。予約失敗またはワーカー失敗時には追加ページを逆順に解放し、転送済みの既存ページは移行先に保持する。PP ミラーでは `import_sequence_block_table` が VRAM→Host 退避を後続ステージへ同期する。

## 6. 比較基準

TP は部分和の reduce 順序が single device と変わるため、TP=2 の logits は single と
bit 同一にならない。token 列の完全一致を要求してよいのは、分割軸と reduce 順序が
同じ構成どうしだけである。

| 比較 | 判定 |
| --- | --- |
| single と PP=2 | token 列の完全一致（PP は層の配置だけを変える） |
| TP=2 と PP=2 + TP=2 | token 列の完全一致（同じ TP グループ、同じ reduce 順序） |
| single と TP=2 | 許容誤差。routed expert も matrix 分割されるため、logits の相対誤差・top-1・必要なら KLD で判定し、token 列の完全一致を要求しない |
| single と EP=2 | 許容誤差。expert ID の部分和の順序が変わる |
| TP=2 と EP=2 + TP=2 | 許容誤差。expert の group と reduce 順序が変わる |
| EP=2 と EP=2 + TP=2 | 許容誤差。expert の matrix 分割が加わる |

TP=2 どうしでも、prompt の logits margin が小さい場合は丸め差で greedy token が
分岐し得る。E2E の採否は上表の組で行い、単一 GPU との token 一致を TP の
正しさの条件にしない。誤差の測り方は
[../perf/methodology.md](../perf/methodology.md) §10 に従う。

## 7. Numerical compatibility

partition された GEMM の出力（bf16）と barrier の SUM で丸めが入るため、
TP=1 と TP=2 は bit-identical ではない。MoE の routed expert も TP で matrix 分割
される場合は、combine の TP reduce で同じ丸めが入る。Qwen3.8-27B FP8（64 層、
prefill 5 tokens / greedy 16 tokens）の layer ごとの相対 drift:

```text
layer  0: rel=0.6%
layer  3: rel=2.1%
layer  7: rel=2.2%
layer 15: rel=1.4%
layer 31: rel=1.3%
layer 62: rel=2.7%
final hidden: rel=4.4%   prefill logits max abs diff=0.70 (argmax 一致)
```

特定層での跳躍がなければ、partition / collective の bug ではなく bf16 丸めの累積と
判断する。rank 0 と rank 1 の final hidden / logits は SUM 以降 replicated なので
bit-identical である。

MXFP4 dense の TP=2 は同じ partition / preshuffle / GEMM 経路を使うが、W4A8 の
活性 quantization が rank-local の K 範囲を入力にするため、TP=1 と TP=2 で活性
plane の row reference が一致しない。MXFP4 の drift は FP8 と同じ帯に収まることを
要求しない。

## 8. 対応範囲

| model | PP | EP | TP |
| --- | --- | --- | --- |
| Qwen3.8-27B dense（MXFP4 / EXL3 / FP8） | 2 | — | 2 |
| Qwen3.8-27B QSA | 2 | — | 2 |
| Qwen3.8-Flash-Next（qwen4_exp MoE） | 2 | 2 / 4 | 2 / 4 |
| Qwen3.8-Flash-Next-DFlash2 drafter | — | — | 1 |
| Qwen4-35B-A3B（qwen4_moe EXL3） | — | 2 | 2 |

- EP は routed expert を持つ model だけに意味がある。dense は EP で分割せず、
  EP グループごとに同じ計算を複製する（高速化しない）。
- Qwen4Exp の EXL3 TP=4 は KV ヘッド複製と Mod-4 128 要素ブロック分割（`moe_intermediate_size % 128 == 0`）により、`intermediate = 640` / `num_key_value_heads = 2` の checkpoint をそのままロード時シャーディングで実行できる。
- Qwen4Exp の EXL3 TP=2 は幅 640 を Mod-2 で分割する。Flash-Next でこの構成を使うには `--tensor-parallel 2 --expert-parallel 1` を指定する。
- qwen35moe の MXFP4 routed expert も local の K が native group alignment（128）を
  満たす必要がある。
- `--tensor-parallel 1|2|4` は CLI で受け付ける。実際に起動できるかは model の
  head 数、intermediate width、lm_head の分割条件で決まる。
- dflash2 は drafter を分割せず、target verify のみ TP=2 で実行する。
- Qwen4-35B-A3B の TP=2 単発 MTP は候補を逐次検証する。単発実行時の MTP block は partition しない（`--serve-stdio --mtp` 時のみ backbone と同じ TP 軸で分割する）。
- `Qwen4-35B-A3B`（`qwen4_moe` EXL3）の `TP=2` / `EP=2`（`gfx1201`、2 rank P2P）では、`B=1` decode および複数行 Verify / BatchDecode（`ROTG4` KV は `M <= 64`、`BF16` KV は `BatchDecode M <= 16` / `Verify M <= 8`）をインカーネル細粒度 P2P AllReduce（`hipDeviceMallocFinegrained` で確保した受信バッファと同期フラグを使用）付き融合 Megakernel で実行し、`lm_head` テール以降は `execute_program_tp_ranges` へ接続する（[qwen4exp.md](qwen4exp.md)）。
- PP + prefix cache、PP + DFlash2、PP + MTP、PP + hidden taps、PP + `--dump-logits`
  は併用できない。
- decode と prefill が同じ batch に混在する実行は未対応。
- 異種 GPU は未サポート（同一 RDNA4 を前提）。

## 9. Tests

| test | label | 内容 |
| --- | --- | --- |
| `test_parallel_topology` | cpu;required | PP / EP / TP の座標変換と `tp_group` / `ep_group` / `stage_rank` |
| `test_qwen35_tp_context` | cpu;required | TP local geometry / schedule / collective boundary |
| `test_tp_reduction` | cpu;required | f32 accumulate、1 回だけの bf16 丸め |
| `test_qwen35_tensor_parallel_plan` | cpu;required | Qwen35 matrix partition plan |
| `test_tensor_partition` / `test_canonical_partition` | cpu;required | weight storage 側の partition |
| `test_weight_load` | gpu1;required | single-GPU 回帰 + partition plan なし経路 |
| `test_qwen35_tp_weight_load` | gpu1;required | rank-local weight load |
| `test_tp_transport` | gpu2;optional | `sum_hidden` の CPU reference oracle |
| `test_qwen35_tp_execution` | gpu2;optional | tiny model の TP 実行、rank 間 logits 一致、layer drift |
| `test_qwen35_tp_e2e` | gpu2;optional;external_files | 実 model の TP=1 / TP=2 greedy |
| `test_qwen35moe_tensor_parallel_plan` | cpu;required | MoE の rank plan（routed expert の matrix TP / shared expert / router 非分割） |
| `test_qwen35moe_tp_execution` | gpu2;optional | MoE fixture の TP 実行、routed expert の N/K 分割、局所 geometry |
| `test_qwen4exp_load` | gpu2;optional;external_files | EXL3 expert TP の 128 alignment 条件。満たさない checkpoint は load 時に拒否される |
| `test_moe_router` | gpu1;required | routing / group plan / 非所有 slot |

GPU2 テストは `ctest -L gpu2` で実行する。GPU 不足時は exit 77 で skip し、required
acceptance には含まれない。

## 10. TP / EP decode の segment graph

`tp_schedules` を持つ Executor でも、decode の compute 区間は HIP graph に capture される。
単位は program 全体ではなく `TpExecutionSchedule` の segment で、collective は従来どおり
CPU 側の `arrive()` が担う。

- cache は `Executor::tp_segment_graphs`（program index × segment index）。
- capture は staging pool が warm になった後の run から。`ctx.capturing_graph` を立てる。
- node が 0 の segment は capture せず eager で実行する。
- 値が変わり得る入力（row 数 / request 数 / device pointer 群）を key にし、
  一致しない run は eager に落とす。既定で有効であり、`SHELF_TP_HIP_GRAPH=0` で無効化する。
- 対象は `ExecutionRole::Decode` および既定 `actual_rows <= 64` の `ExecutionRole::Verify`。
  `SHELF_TP_HIP_GRAPH_VERIFY=0` で Verify の graph 化を無効化でき、`=1` で行数上限を解除する。prefill は常に eager。
- 実行方針は `TpGraphPolicy` の 3 値。
  - `Disabled`: 事前充填、プレフィックスの保存中、実行計画の署名が取得できない場合、`SHELF_TP_HIP_GRAPH=0`、グラフ失敗時は通常実行する。
  - `ReplayOnly`: 登録済み graph のみ replay し、未登録なら eager。DFlash2 の単発 target
    decode (`run_single_target`) が `ExecuteBatchOptions::tp_graph_replay_only` で指定する。
  - `CaptureAndReplay`: 未登録なら capture。通常の Decode と対象の Verify。
- capture は同じ key の run が 2 回続いた後にだけ許可し、1 run あたりの登録数を
  `SHELF_TP_GRAPH_CAPTURE_BUDGET`（既定 1,024）に制限する。dispatch 数の多い segment から
  登録するので、途中の run でも効き始める。
- key は role / 行数 / request 数 / slot の device pointer / tree metadata /
  GDN history / QSA history / PLE conv state と、program 内の attention plan 署名
  (`paged_attention_plan_signature` と QSA select の分岐) から作る。context 長そのものは
  含めず、可視範囲に応じた分割数、密・疎の切り替え、QSA のウィンドウ数を区別する。要求別の開始行・行数・実行区分・出力数、TP と EP のランクおよび通信バッファの世代も照合する。
- PLE の external input は graph の外で毎 step upload されるので、`external_input_preparer`
  を持っていても section graph は使える。
- collective（`tp_copy` / `tp_sum_*`）と zero fill は graph の外に残る。graph 内へ
  閉じ込めるには cross-device 同期を kernel で表現する必要があり、現行 transport では
  可視性を保証できない（`docs/research/20261124/tp_hip_graph.md`）。

graph は GPU の kernel 数を減らさない。消えるのは host 側の投入待ちで生じる GPU idle で
ある。dispatch 数そのものを減らすには kernel 融合が別途必要になる。

## 11. 非目標

- Multi-GPU Executor の一般化
- RCCL backend（AllReduce / AllGather / AllToAll）
- all-to-all expert dispatch
- 通信と計算の本格的な overlap
- collective を graph 内に閉じ込めた full decode graph
- distributed sampling / structured generation
